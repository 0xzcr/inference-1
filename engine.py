"""
A from-scratch inference engine for SmolLM2-135M (a Llama-architecture model).

Phases built here, in order:
  4. the transformer forward pass, checked layer by layer against Hugging Face
  5. a KV cache, so each new token costs one token of work instead of the whole sequence
  6. sampling (temperature, top-k, top-p, repetition penalty) and stopping on an end token
  7. a slot KV cache and a continuous-batching scheduler: many requests decode together
     in one forward pass, and new requests join the batch between steps
Phase 8 (the streaming HTTP server) lives in server.py and drives the scheduler from phase 7.
"""

import collections
import math

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from tokenizers import Tokenizer

NAME = "HuggingFaceTB/SmolLM2-135M"
N_LAYERS, N_HEADS, N_KV, HEAD_DIM = 30, 9, 3, 64
THETA, EPS = 100000.0, 1e-5


def load_tokenizer():
    """The model's own tokenizer, read from tokenizer.json on the Hugging Face hub."""
    return Tokenizer.from_pretrained(NAME)


# ---- weights (loaded once, as float32; roughly 0.5 GB of memory) ----
_f = safe_open(hf_hub_download(NAME, "model.safetensors"), framework="pt")


def W(name):
    """Read one weight tensor from the safetensors file as float32."""
    return _f.get_tensor(name).float()


embed = W("model.embed_tokens.weight")          # also the output matrix (tied)
final_norm = W("model.norm.weight")
layers = []
for i in range(N_LAYERS):
    p = f"model.layers.{i}."
    layers.append(dict(
        ln1=W(p + "input_layernorm.weight"),
        ln2=W(p + "post_attention_layernorm.weight"),
        Wq=W(p + "self_attn.q_proj.weight"), Wk=W(p + "self_attn.k_proj.weight"),
        Wv=W(p + "self_attn.v_proj.weight"), Wo=W(p + "self_attn.o_proj.weight"),
        Wg=W(p + "mlp.gate_proj.weight"), Wu=W(p + "mlp.up_proj.weight"),
        Wd=W(p + "mlp.down_proj.weight"),
    ))


# =====================================================================
# Phase 4: building blocks and the whole model (each verified earlier)
# =====================================================================

def rmsnorm(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * weight


def rope_cos_sin(positions):
    """cos and sin tables for any shape of positions: [T] or [B, T] -> [..., HEAD_DIM]."""
    inv_freq = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    angles = positions[..., None].float() * inv_freq
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x, cos, sin):
    # x has a heads axis just before the last axis; cos/sin get a size-1 axis there
    return x * cos.unsqueeze(-2) + rotate_half(x) * sin.unsqueeze(-2)


def attention(h, L, cos, sin):
    T = h.shape[0]
    q = apply_rope((h @ L["Wq"].T).view(T, N_HEADS, HEAD_DIM), cos, sin)
    k = apply_rope((h @ L["Wk"].T).view(T, N_KV, HEAD_DIM), cos, sin)
    v = (h @ L["Wv"].T).view(T, N_KV, HEAD_DIM)
    rep = N_HEADS // N_KV
    k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(HEAD_DIM)
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    weights = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
    out = torch.einsum("hts,shd->thd", weights, v).reshape(T, N_HEADS * HEAD_DIM)
    return out @ L["Wo"].T


def mlp(h, L):
    return (F.silu(h @ L["Wg"].T) * (h @ L["Wu"].T)) @ L["Wd"].T


def layer(x, L, cos, sin):
    x = x + attention(rmsnorm(x, L["ln1"]), L, cos, sin)
    x = x + mlp(rmsnorm(x, L["ln2"]), L)
    return x


def forward(ids):
    """ids: 1D tensor of token IDs -> logits [T, vocab]. Recomputes the whole sequence."""
    cos, sin = rope_cos_sin(torch.arange(len(ids)))
    x = embed[ids]
    for L in layers:
        x = layer(x, L, cos, sin)
    return rmsnorm(x, final_norm) @ embed.T


# =====================================================================
# Phase 5: KV cache for one sequence
# =====================================================================

def new_cache():
    return [{"k": None, "v": None} for _ in range(N_LAYERS)]


def attention_cached(h, L, cos, sin, cache, start):
    T = h.shape[0]                                    # number of NEW tokens
    q = apply_rope((h @ L["Wq"].T).view(T, N_HEADS, HEAD_DIM), cos, sin)
    k = apply_rope((h @ L["Wk"].T).view(T, N_KV, HEAD_DIM), cos, sin)
    v = (h @ L["Wv"].T).view(T, N_KV, HEAD_DIM)

    if cache["k"] is not None:                        # append to what is stored
        k = torch.cat([cache["k"], k], dim=0)
        v = torch.cat([cache["v"], v], dim=0)
    cache["k"], cache["v"] = k, v                     # stored with 3 heads: [S, 3, 64]

    rep = N_HEADS // N_KV
    k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    scores = torch.einsum("thd,shd->hts", q, k) / math.sqrt(HEAD_DIM)   # [9, T, S]
    mask = torch.triu(torch.ones(T, k.shape[0], dtype=torch.bool), diagonal=start + 1)
    weights = scores.masked_fill(mask, float("-inf")).softmax(dim=-1)
    out = torch.einsum("hts,shd->thd", weights, v).reshape(T, N_HEADS * HEAD_DIM)
    return out @ L["Wo"].T


def layer_cached(x, L, cos, sin, cache, start):
    x = x + attention_cached(rmsnorm(x, L["ln1"]), L, cos, sin, cache, start)
    x = x + mlp(rmsnorm(x, L["ln2"]), L)
    return x


def forward_cached(ids, cache, start):
    """ids: only the NEW tokens. start: how many tokens are already in the cache."""
    cos, sin = rope_cos_sin(torch.arange(start, start + len(ids)))
    x = embed[ids]
    for L, c in zip(layers, cache):
        x = layer_cached(x, L, cos, sin, c, start)
    return rmsnorm(x, final_norm) @ embed.T


def generate_cached(prompt_ids, n_new):
    """Greedy decoding with the KV cache: prefill the prompt once, then one token per step."""
    cache = new_cache()
    seq = list(prompt_ids)
    logits = forward_cached(torch.tensor(seq), cache, 0)              # prefill: whole prompt
    for _ in range(n_new):
        nxt = logits[-1].argmax().item()
        seq.append(nxt)
        logits = forward_cached(torch.tensor([nxt]), cache, len(seq) - 1)   # decode: 1 token
    return seq


# =====================================================================
# Phase 6: sampling and stopping
# =====================================================================

def sample_next(logits, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, seen=()):
    logits = logits.clone()
    if repetition_penalty != 1.0 and len(seen) > 0:
        idx = torch.tensor(sorted(set(seen)))
        vals = logits[idx]
        logits[idx] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    if temperature == 0:                              # greedy
        return logits.argmax().item()
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
    probs = logits.softmax(dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = probs.sort(descending=True)
        cum = sorted_probs.cumsum(dim=-1)
        remove = (cum - sorted_probs) >= top_p        # mass BEFORE this token already reaches top_p
        sorted_probs[remove] = 0
        probs = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
        probs = probs / probs.sum()
    return torch.multinomial(probs, 1).item()


def generate(prompt_ids, max_new=50, eos_id=None, **sampling):
    """One request, one sequence: KV cache + sampling + stop on eos_id."""
    cache = new_cache()
    seq = list(prompt_ids)
    logits = forward_cached(torch.tensor(seq), cache, 0)
    for _ in range(max_new):
        nxt = sample_next(logits[-1], seen=seq, **sampling)
        seq.append(nxt)
        if nxt == eos_id:
            break
        logits = forward_cached(torch.tensor([nxt]), cache, len(seq) - 1)
    return seq


# =====================================================================
# Phase 7: a slot KV cache and continuous batching
# =====================================================================

MAX_LEN = 512        # most tokens (prompt + generated) one slot can hold


class SlotCache:
    """
    K and V for up to `n_slots` sequences, allocated once up front.

    Every running request borrows one slot. Because all slots live in one tensor per layer,
    a batch of sequences with different lengths can read its keys and values in one gather,
    and write the new ones in one scatter, with no per-sequence Python work inside the model.
    """

    def __init__(self, n_slots, max_len=MAX_LEN):
        shape = (N_LAYERS, n_slots, max_len, N_KV, HEAD_DIM)
        self.k = torch.zeros(shape)
        self.v = torch.zeros(shape)
        self.length = torch.zeros(n_slots, dtype=torch.long)   # tokens stored in each slot
        self.free = list(range(n_slots))
        self.max_len = max_len

    def take(self):
        """Borrow a free slot. Raises if every slot is in use."""
        if not self.free:
            raise RuntimeError("no free KV slot")
        return self.free.pop()

    def release(self, slot):
        """Give a slot back. Its old contents are simply overwritten by the next user."""
        self.length[slot] = 0
        self.free.append(slot)


def attention_slots(h, L, layer_index, cos, sin, cache, slots, positions):
    """
    Attention for a batch of rows that each continue their own sequence.

    h:         [B, T, D]  the new tokens of every row (all rows have the same T)
    slots:     [B]        which cache slot each row uses
    positions: [B, T]     the absolute position of every new token
    """
    B, T, _ = h.shape
    q = apply_rope((h @ L["Wq"].T).view(B, T, N_HEADS, HEAD_DIM), cos, sin)
    k = apply_rope((h @ L["Wk"].T).view(B, T, N_KV, HEAD_DIM), cos, sin)
    v = (h @ L["Wv"].T).view(B, T, N_KV, HEAD_DIM)

    # Write the new keys and values into each row's slot at its own positions (one scatter).
    cache.k[layer_index, slots[:, None], positions] = k
    cache.v[layer_index, slots[:, None], positions] = v

    # Read back everything each row has stored so far, up to the longest row in the batch.
    S = int(positions.max()) + 1
    keys = cache.k[layer_index, slots, :S].repeat_interleave(N_HEADS // N_KV, dim=2)   # [B, S, 9, 64]
    values = cache.v[layer_index, slots, :S].repeat_interleave(N_HEADS // N_KV, dim=2)

    scores = torch.einsum("bthd,bshd->bhts", q, keys) / math.sqrt(HEAD_DIM)          # [B, 9, T, S]

    # A token may look at key s only if s is at or before its own position. This one mask is
    # both the causal mask and the padding mask: shorter rows never see the unused tail.
    key_positions = torch.arange(S)
    hidden = key_positions[None, None, :] > positions[:, :, None]                      # [B, T, S]
    weights = scores.masked_fill(hidden[:, None], float("-inf")).softmax(dim=-1)

    out = torch.einsum("bhts,bshd->bthd", weights, values).reshape(B, T, N_HEADS * HEAD_DIM)
    return out @ L["Wo"].T


def forward_slots(ids, slots, cache):
    """
    ids:   [B, T] new tokens for B sequences (prefill: B=1 and T=prompt length; decode: T=1)
    slots: [B]    the slot of each sequence
    Returns logits [B, T, vocab] and advances each slot's stored length by T.
    """
    T = ids.shape[1]
    positions = cache.length[slots][:, None] + torch.arange(T)[None, :]               # [B, T]
    cos, sin = rope_cos_sin(positions)
    x = embed[ids]
    for layer_index, L in enumerate(layers):
        x = x + attention_slots(rmsnorm(x, L["ln1"]), L, layer_index, cos, sin, cache, slots, positions)
        x = x + mlp(rmsnorm(x, L["ln2"]), L)
    cache.length[slots] += T
    return rmsnorm(x, final_norm) @ embed.T


class Request:
    """One generation request and everything the scheduler tracks about it."""

    def __init__(self, prompt_ids, max_new=50, eos_id=None, on_token=None, on_finish=None, **sampling):
        self.prompt = list(prompt_ids)
        self.max_new = max_new
        self.eos_id = eos_id
        self.sampling = sampling
        self.on_token = on_token or (lambda token: None)      # called with every new token id
        self.on_finish = on_finish or (lambda request: None)  # called once when it stops
        self.generated = []
        self.slot = None
        self.next_logits = None          # logits for the token this request will pick next
        self.finish_reason = None

    def check_finished(self, max_len):
        """Record why the request stopped, if it has: end token, token budget, or full slot."""
        if self.generated and self.generated[-1] == self.eos_id:
            self.finish_reason = "stop"
        elif len(self.generated) >= self.max_new:
            self.finish_reason = "length"
        elif len(self.prompt) + len(self.generated) >= max_len:
            self.finish_reason = "length"
        return self.finish_reason is not None


class Scheduler:
    """
    Continuous (iteration-level) batching.

    Each call to step():
      1. admits waiting requests into free slots and prefills their prompts,
      2. picks one next token for every running request,
      3. retires finished requests and frees their slots,
      4. runs ONE batched forward pass that decodes all remaining requests together.
    A request that arrives while others are mid-generation joins at the next step instead of
    waiting for the whole batch to finish, which is what keeps throughput high under load.
    """

    def __init__(self, n_slots=8, max_len=MAX_LEN):
        self.cache = SlotCache(n_slots, max_len)
        self.waiting = collections.deque()
        self.running = []

    def submit(self, request):
        if len(request.prompt) >= self.cache.max_len:
            raise ValueError(f"prompt has {len(request.prompt)} tokens; the limit is {self.cache.max_len - 1}")
        self.waiting.append(request)

    def has_work(self):
        return bool(self.waiting or self.running)

    def step(self):
        """Advance every running request by one token. Returns False when there is nothing to do."""
        self._admit_waiting()
        if not self.running:
            return False
        self._pick_next_tokens()
        self._retire_finished()
        self._decode_running()
        return True

    def _admit_waiting(self):
        while self.waiting and self.cache.free:
            request = self.waiting.popleft()
            request.slot = self.cache.take()
            prompt = torch.tensor([request.prompt])
            logits = forward_slots(prompt, torch.tensor([request.slot]), self.cache)
            request.next_logits = logits[0, -1]
            self.running.append(request)

    def _pick_next_tokens(self):
        for request in self.running:
            seen = request.prompt + request.generated
            token = sample_next(request.next_logits, seen=seen, **request.sampling)
            request.generated.append(token)
            request.on_token(token)

    def _retire_finished(self):
        still_running = []
        for request in self.running:
            if request.check_finished(self.cache.max_len):
                self.cache.release(request.slot)
                request.on_finish(request)
            else:
                still_running.append(request)
        self.running = still_running

    def _decode_running(self):
        if not self.running:
            return
        last_tokens = torch.tensor([[request.generated[-1]] for request in self.running])   # [B, 1]
        slots = torch.tensor([request.slot for request in self.running])
        logits = forward_slots(last_tokens, slots, self.cache)
        for row, request in enumerate(self.running):
            request.next_logits = logits[row, -1]


def run_all(requests, n_slots=8):
    """Run a list of requests to completion with continuous batching; returns them."""
    scheduler = Scheduler(n_slots=n_slots)
    for request in requests:
        scheduler.submit(request)
    with torch.no_grad():
        while scheduler.step():
            pass
    return requests
