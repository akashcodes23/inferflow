import asyncio
import time

import pytest

from inferflow.worker.batcher import DynamicBatcher, QueueFull


class RecordingModel:
    name = "rec"

    def __init__(self, delay=0.0, fail=False):
        self.batches = []
        self.delay, self.fail = delay, fail

    def predict(self, inputs):
        self.batches.append(list(inputs))
        time.sleep(self.delay)
        if self.fail:
            raise ValueError("boom")
        return [{"echo": i} for i in inputs]


async def test_concurrent_requests_are_batched_together():
    model = RecordingModel()
    b = DynamicBatcher(model, max_batch_size=8, max_wait_ms=50)
    await b.start()
    results = await asyncio.gather(*(b.submit(f"x{i}") for i in range(8)))
    await b.stop()
    assert [r["echo"] for r in results] == [f"x{i}" for i in range(8)]  # order preserved
    assert len(model.batches) == 1 and len(model.batches[0]) == 8


async def test_batch_never_exceeds_max_size():
    model = RecordingModel()
    b = DynamicBatcher(model, max_batch_size=4, max_wait_ms=50)
    await b.start()
    await asyncio.gather(*(b.submit(f"x{i}") for i in range(10)))
    await b.stop()
    assert max(len(x) for x in model.batches) <= 4
    assert sum(len(x) for x in model.batches) == 10


async def test_lone_request_flushes_after_max_wait():
    b = DynamicBatcher(RecordingModel(), max_batch_size=32, max_wait_ms=20)
    await b.start()
    t0 = time.perf_counter()
    await b.submit("solo")
    elapsed = time.perf_counter() - t0
    await b.stop()
    assert 0.015 <= elapsed < 0.5  # waited for the window, but not forever


async def test_queue_full_applies_backpressure():
    b = DynamicBatcher(RecordingModel(delay=0.2), max_batch_size=1, max_wait_ms=1, max_queue_size=2)
    await b.start()
    tasks = [asyncio.create_task(b.submit(f"x{i}")) for i in range(2)]
    await asyncio.sleep(0.05)
    tasks += [asyncio.create_task(b.submit(f"y{i}")) for i in range(2)]
    await asyncio.sleep(0)
    with pytest.raises(QueueFull):
        await b.submit("overflow")
    await asyncio.gather(*tasks, return_exceptions=True)
    await b.stop()


async def test_model_error_fails_the_batch_but_not_the_loop():
    model = RecordingModel(fail=True)
    b = DynamicBatcher(model, max_batch_size=4, max_wait_ms=10)
    await b.start()
    with pytest.raises(ValueError):
        await b.submit("bad")
    model.fail = False
    assert (await b.submit("good"))["echo"] == "good"  # loop survived
    await b.stop()
