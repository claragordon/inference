# gateway.py
"""
Minimal distributed inference gateway.

Run locally:
  uvicorn gateway:app --reload --port 8000

Call:
  curl -s -X POST http://localhost:8000/infer -H 'content-type: application/json' -d '{"prompt":"hello"}'
"""

from __future__ import annotations

import asyncio
import time
from typing import Tuple
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

MAX_QUEUE_SIZE = 1000 
MAX_BATCH_SIZE = 16  
MAX_BATCH_WAIT_MS = 10  # max time to wait for batch to fill
INFLIGHT_BATCHES = 4  # concurrent calls to model backend 
DEFAULT_TIMEOUT_SEC = 2  # per-request overall timeout

app = FastAPI()

queue: asyncio.Queue[Tuple[InferInput, asyncio.Future]] = None
inflight_sem: asyncio.Semaphore = None


class InferInput(BaseModel):
    """
    The input to the model.

    Attributes:
        prompt: natural language prompt
    """

    prompt: str


@app.on_event("startup")
async def startup() -> None:
    global queue, inflight_sem
    queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
    inflight_sem = asyncio.Semaphore(INFLIGHT_BATCHES)
    asyncio.create_task(batcher_loop())


@app.post("/infer")
async def infer(request: Request, input: InferInput) -> dict:
    """
    Main implementation of inference endpoint. Routes a single batch and returns the response while respecting a timeout.
    
    Args:
        request: user HTTP request
        input: contains prompt
        
    Returns:
        dict: format "response": str
        
    Raises:
        HTTPException: for full queues or request timeout
    """
    future = asyncio.Future()
    try:
        await asyncio.wait_for(queue.put((input, future)), timeout=1.0)
    except asyncio.TimeoutError:
        raise HTTPException(429, "Queue full")

    try:
        return await asyncio.wait_for(future, timeout=DEFAULT_TIMEOUT_SEC)
    except asyncio.TimeoutError:
        raise HTTPException(504, "Timeout.")


async def batcher_loop():
    """
    Loop that runs in the background, attempting to assemble and dispatch requet batches.

    Returns:
        None
    """
    print("[batcher] started")
    while True:
        batch = []
        print("[batcher] waiting for first item...")
        first_item = await queue.get()
        print(f"[batcher] got first item: {first_item[0]}")
        batch.append(first_item)

        deadline = time.monotonic() + MAX_BATCH_WAIT_MS / 1000

        while len(batch) < MAX_BATCH_SIZE:
            remaining = deadline - time.monotonic()
            if remaining < 0:
                break
            try:
                result = await asyncio.wait_for(queue.get(), timeout=remaining)
                batch.append(result)
            except asyncio.TimeoutError:
                break

        print(f"[batcher] dispatching batch of {len(batch)} items")
        asyncio.create_task(dispatch_batch(batch))


async def dispatch_batch(batch: list):
    """
    Sends batch to the backend and updates corresponding futures.


    Args:
        batch: list[InferInput, asyncio.Future]

    Returns:
        None
    """
    print(f"[dispatch] entering with {len(batch)} items")
    async with inflight_sem:
        print("[dispatch] acquired semaphore")
        inputs = [i for i, _ in batch]
        futures = [f for _, f in batch]

        try:
            print(f"[dispatch] processing inputs: {[i.prompt for i in inputs]}")
            results = [{"response": f"echo: {i.prompt}"} for i in inputs]
            for future, result in zip(futures, results):
                if not future.done():
                    print(f"[dispatch] setting result: {result}")
                    future.set_result(result)
            print("[dispatch] done")
        except Exception as e:
            print(f"[dispatch] ERROR: {e}")
            for future in futures:
                if not future.done():
                    future.set_exception(e)
