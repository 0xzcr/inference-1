"""
Benchmarks for phases 5 and 7. Run: .venv/bin/python bench.py

1. KV cache: greedy decoding with and without the cache.
2. Continuous batching: N requests served one at a time vs together through the scheduler,
   reporting throughput, time to first token (TTFT) and inter-token latency (ITL).
"""

import statistics
import time

import torch

import engine

tokenizer = engine.load_tokenizer()
torch.set_grad_enabled(False)


def ids(text):
    return tokenizer.encode(text).ids


def bench_kv_cache(n_new=50):
    prompt = ids("The capital of France is")

    start = time.perf_counter()
    sequence = list(prompt)
    for _ in range(n_new):
        sequence.append(engine.forward(torch.tensor(sequence))[-1].argmax().item())
    no_cache = time.perf_counter() - start

    start = time.perf_counter()
    engine.generate_cached(prompt, n_new)
    with_cache = time.perf_counter() - start

    print(f"KV cache, {n_new} new tokens: no cache {n_new / no_cache:.1f} tok/s, "
          f"cache {n_new / with_cache:.1f} tok/s ({no_cache / with_cache:.1f}x)")


def timed_request(prompt, n_new, arrivals):
    """A Request that records when it was submitted and when each of its tokens appeared."""
    times = []
    request = engine.Request(prompt, max_new=n_new, temperature=0, on_token=lambda token: times.append(time.perf_counter()))
    request.token_times = times
    arrivals.append(request)
    return request


def latency_stats(requests, submitted):
    ttft = [request.token_times[0] - submitted[id(request)] for request in requests]
    gaps = []
    for request in requests:
        gaps.extend(later - earlier for earlier, later in zip(request.token_times, request.token_times[1:]))
    return statistics.mean(ttft), statistics.mean(gaps)


def bench_batching(n_requests=8, n_new=32):
    prompts = [ids(f"Write a short note about topic number {number}:") for number in range(n_requests)]
    total_tokens = n_requests * n_new

    # One at a time: each request waits for every request before it.
    created = []
    requests = [timed_request(prompt, n_new, created) for prompt in prompts]
    submitted = {}
    start = time.perf_counter()
    for request in requests:
        submitted[id(request)] = start          # all arrive at t=0, then queue
        engine.run_all([request], n_slots=1)
    sequential = time.perf_counter() - start
    sequential_ttft, sequential_itl = latency_stats(requests, submitted)

    # Continuous batching: all requests share every forward pass.
    created = []
    requests = [timed_request(prompt, n_new, created) for prompt in prompts]
    start = time.perf_counter()
    submitted = {id(request): start for request in requests}
    engine.run_all(requests, n_slots=n_requests)
    batched = time.perf_counter() - start
    batched_ttft, batched_itl = latency_stats(requests, submitted)

    print(f"\n{n_requests} requests x {n_new} tokens")
    print(f"{'mode':<22}{'throughput':>14}{'mean TTFT':>12}{'mean ITL':>11}")
    print(f"{'one at a time':<22}{total_tokens / sequential:>10.1f} tok/s{sequential_ttft:>10.2f} s{sequential_itl * 1000:>8.0f} ms")
    print(f"{'continuous batching':<22}{total_tokens / batched:>10.1f} tok/s{batched_ttft:>10.2f} s{batched_itl * 1000:>8.0f} ms")
    print(f"throughput gain: {sequential / batched:.1f}x")


if __name__ == "__main__":
    print(f"torch {torch.__version__}, {torch.get_num_threads()} CPU threads, float32")
    bench_kv_cache()
    bench_batching()
