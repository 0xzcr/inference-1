"""Checks for every phase. Run: .venv/bin/python -m pytest -q"""

import torch

import engine

tokenizer = engine.load_tokenizer()
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village by the sea, there lived",
]


def ids(text):
    return tokenizer.encode(text).ids


def test_kv_cache_gives_the_same_logits_as_the_full_forward_pass():
    sequence = ids(PROMPTS[0]) + ids(" Paris, and the capital of Italy is")
    with torch.no_grad():
        cache = engine.new_cache()
        engine.forward_cached(torch.tensor(sequence[:-1]), cache, 0)
        cached_last = engine.forward_cached(torch.tensor(sequence[-1:]), cache, len(sequence) - 1)[-1]
        full_last = engine.forward(torch.tensor(sequence))[-1]
    assert (cached_last - full_last).abs().max().item() < 1e-3


def test_greedy_generation_with_the_cache_matches_recomputing_everything():
    prompt = ids(PROMPTS[0])
    with torch.no_grad():
        slow = list(prompt)
        for _ in range(12):
            slow.append(engine.forward(torch.tensor(slow))[-1].argmax().item())
        fast = engine.generate_cached(prompt, 12)
    assert fast == slow


def test_top_k_and_top_p_only_sample_allowed_tokens():
    logits = torch.tensor([0.5, 0.3, 0.1, 0.05, 0.05]).log()
    torch.manual_seed(0)
    top_k_draws = {engine.sample_next(logits, top_k=2) for _ in range(500)}
    top_p_draws = {engine.sample_next(logits, top_p=0.75) for _ in range(500)}
    assert top_k_draws == {0, 1}
    assert top_p_draws == {0, 1}       # 0.5 alone is short of 0.75; 0.5 + 0.3 reaches it


def test_generation_stops_at_the_end_token():
    prompt = ids(PROMPTS[0])
    period = ids(".")[0]
    with torch.no_grad():
        out = engine.generate(prompt, max_new=60, eos_id=period, temperature=0)
    assert out[-1] == period
    assert len(out) - len(prompt) < 60


def test_continuous_batching_matches_one_request_at_a_time():
    expected = []
    with torch.no_grad():
        for text in PROMPTS:
            prompt = ids(text)
            expected.append(engine.generate(prompt, max_new=16, temperature=0)[len(prompt):])
    requests = [engine.Request(ids(text), max_new=16, temperature=0) for text in PROMPTS]
    engine.run_all(requests, n_slots=8)
    assert [request.generated for request in requests] == expected


def test_more_requests_than_slots_all_finish_and_free_their_slots():
    requests = [engine.Request(ids(text), max_new=4, temperature=0) for text in PROMPTS * 3]
    scheduler = engine.Scheduler(n_slots=2)
    for request in requests:
        scheduler.submit(request)
    with torch.no_grad():
        while scheduler.step():
            pass
    assert all(request.finish_reason == "length" for request in requests)
    assert all(len(request.generated) == 4 for request in requests)
    assert sorted(scheduler.cache.free) == [0, 1]


def test_server_streams_the_same_text_it_returns_whole():
    from fastapi.testclient import TestClient
    import server

    client = TestClient(server.app)
    body = {"prompt": PROMPTS[0], "max_tokens": 10, "temperature": 0}
    whole = client.post("/v1/completions", json=body).json()

    pieces = []
    with client.stream("POST", "/v1/completions", json={**body, "stream": True}) as response:
        for line in response.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                import json
                pieces.append(json.loads(line[6:])["choices"][0]["text"])
    assert "".join(pieces) == whole["choices"][0]["text"]
    assert whole["usage"]["completion_tokens"] == 10
