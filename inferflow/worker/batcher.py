"""Dynamic batcher.

Requests are queued; a single loop drains the queue into batches. A batch is
dispatched as soon as it is full (max_batch_size) OR the oldest request has
waited max_wait_ms, trading a small, bounded latency for much higher throughput.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from .. import metrics
from .models import Model


class QueueFull(Exception):
    """Raised when the queue is at capacity (backpressure -> HTTP 503)."""


@dataclass
class _Item:
    payload: str
    future: asyncio.Future
    enqueued_at: float


class DynamicBatcher:
    def __init__(self, model: Model, max_batch_size: int = 16, max_wait_ms: float = 10.0, max_queue_size: int = 1000):
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_wait_s = max_wait_ms / 1000.0
        self._queue: asyncio.Queue[_Item] = asyncio.Queue(maxsize=max_queue_size)
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="batcher")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        # fail anything still waiting so callers don't hang
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if not item.future.done():
                item.future.set_exception(RuntimeError("worker shutting down"))

    async def submit(self, payload: str) -> dict:
        loop = asyncio.get_running_loop()
        item = _Item(payload, loop.create_future(), time.perf_counter())
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            raise QueueFull from exc
        metrics.WORKER_QUEUE_DEPTH.set(self._queue.qsize())
        return await item.future

    async def _collect(self) -> list[_Item]:
        first = await self._queue.get()
        batch = [first]
        # Drain items already queued while the previous batch ran before checking max_wait_ms
        while len(batch) < self.max_batch_size and not self._queue.empty():
            batch.append(self._queue.get_nowait())
        deadline = first.enqueued_at + self.max_wait_s
        while len(batch) < self.max_batch_size:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self._queue.get(), timeout=remaining))
            except asyncio.TimeoutError:
                break
        return batch

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = await self._collect()
            metrics.WORKER_QUEUE_DEPTH.set(self._queue.qsize())
            started = time.perf_counter()
            for item in batch:
                metrics.WORKER_QUEUE_WAIT.observe(started - item.enqueued_at)
            metrics.WORKER_BATCH_SIZE.observe(len(batch))
            metrics.WORKER_BATCH_FLUSHES.labels("full" if len(batch) >= self.max_batch_size else "deadline").inc()
            try:
                # model code is CPU-bound/blocking: keep the event loop free
                outputs = await loop.run_in_executor(None, self.model.predict, [i.payload for i in batch])
                if len(outputs) != len(batch):
                    raise RuntimeError(f"model returned {len(outputs)} outputs for {len(batch)} inputs")
                for item, out in zip(batch, outputs):
                    if not item.future.done():
                        item.future.set_result(out)
            except Exception as exc:  # one bad batch must not kill the loop
                metrics.WORKER_INFERENCE_ERRORS.inc()
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)
            finally:
                elapsed = time.perf_counter() - started
                metrics.WORKER_INFERENCE_LATENCY.observe(elapsed)
                metrics.WORKER_MODEL_BUSY_SECONDS.inc(elapsed)
