"""
Phase 8: an OpenAI-compatible completions server with token streaming.

One background thread owns the model and the continuous-batching scheduler from engine.py.
HTTP handlers never touch the model: they hand a Request to that thread and read tokens back
from a per-request queue, so many clients share every batched forward pass.

Run:   .venv/bin/uvicorn server:app --port 8000
Try:   curl -N localhost:8000/v1/completions -H 'content-type: application/json' \
            -d '{"prompt": "The capital of France is", "max_tokens": 20, "stream": true}'
"""

import asyncio
import json
import queue
import threading
import time
import uuid

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import engine

tokenizer = engine.load_tokenizer()
EOS_ID = tokenizer.token_to_id("<|endoftext|>")
N_SLOTS = 8

incoming = queue.Queue()          # Requests waiting to be handed to the scheduler


def engine_loop():
    """The only code that runs the model. Pulls new requests in between decode steps."""
    scheduler = engine.Scheduler(n_slots=N_SLOTS)
    with torch.no_grad():
        while True:
            # When idle, block until a request arrives instead of spinning.
            if not scheduler.has_work():
                scheduler.submit(incoming.get())
            # Take every request that arrived during the last step: they join this batch.
            while not incoming.empty():
                scheduler.submit(incoming.get_nowait())
            scheduler.step()


threading.Thread(target=engine_loop, daemon=True).start()
app = FastAPI(title="inference-1")


class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    stream: bool = False


def start_request(body):
    """Tokenize, enqueue for the engine thread, and return the queue its tokens arrive on."""
    prompt_ids = tokenizer.encode(body.prompt).ids
    if not prompt_ids:
        raise HTTPException(400, "prompt is empty")
    if len(prompt_ids) >= engine.MAX_LEN:
        raise HTTPException(400, f"prompt is {len(prompt_ids)} tokens; the limit is {engine.MAX_LEN - 1}")
    events = queue.Queue()
    request = engine.Request(
        prompt_ids,
        max_new=body.max_tokens,
        eos_id=EOS_ID,
        on_token=events.put,
        on_finish=lambda finished: events.put(None),     # None marks the end of the stream
        temperature=body.temperature,
        top_p=body.top_p,
        top_k=body.top_k,
        repetition_penalty=body.repetition_penalty,
    )
    incoming.put(request)
    return request, events


async def token_stream(request, events):
    """Yield (text_delta, token_count) as tokens arrive. Decodes the whole output each time so
    characters that span several tokens come out whole."""
    shown = ""
    count = 0
    while True:
        token = await asyncio.to_thread(events.get)
        if token is None:
            return
        count += 1
        text = tokenizer.decode([t for t in request.generated[:count] if t != EOS_ID])
        delta, shown = text[len(shown):], text
        yield delta, count


def chunk(completion_id, created, text, finish_reason):
    return {
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": engine.NAME,
        "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": engine.NAME, "slots": N_SLOTS}


@app.post("/v1/completions")
async def completions(body: CompletionRequest):
    request, events = start_request(body)
    completion_id = f"cmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if body.stream:
        async def sse():
            async for delta, _ in token_stream(request, events):
                yield f"data: {json.dumps(chunk(completion_id, created, delta, None))}\n\n"
            yield f"data: {json.dumps(chunk(completion_id, created, '', request.finish_reason))}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    text = ""
    async for delta, _ in token_stream(request, events):
        text += delta
    response = chunk(completion_id, created, text, request.finish_reason)
    response["usage"] = {
        "prompt_tokens": len(request.prompt),
        "completion_tokens": len(request.generated),
        "total_tokens": len(request.prompt) + len(request.generated),
    }
    return response
