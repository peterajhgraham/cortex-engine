"""Scheduler unit tests with a fake worker (no torch model needed)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from cortex.serve.scheduler import (
    QueueFullError,
    RequestTimeoutError,
    Scheduler,
    SchedulerNotRunningError,
)


class FakeWorker:
    """Echo worker that records batch sizes and can be told to misbehave."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.batch_sizes: list[int] = []
        self.fail_next = False
        self.short_next = False
        self.hang = False

    async def run_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.batch_sizes.append(len(payloads))
        if self.hang:
            await asyncio.sleep(3600)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("boom")
        if self.short_next:
            self.short_next = False
            return [{"echo": p["x"]} for p in payloads[:-1]]
        return [{"echo": p["x"]} for p in payloads]


async def _start(worker: FakeWorker, **kw: Any) -> tuple[Scheduler, asyncio.Task[None]]:
    sched = Scheduler(worker, **kw)
    task = asyncio.create_task(sched.run())
    await asyncio.sleep(0)
    return sched, task


async def _stop(sched: Scheduler, task: asyncio.Task[None]) -> None:
    await sched.stop()
    await asyncio.wait_for(task, timeout=1.0)


async def test_results_route_to_the_right_caller() -> None:
    worker = FakeWorker(delay_s=0.002)
    sched, task = await _start(worker, batch_timeout_ms=5)
    results = await asyncio.gather(*[sched.submit({"x": i}) for i in range(50)])
    assert [r["echo"] for r in results] == list(range(50))
    await _stop(sched, task)


async def test_zero_timeout_still_batches_what_is_queued() -> None:
    """batch_timeout_ms=0 means "don't wait for more", not "batch size 1":
    requests that queued up while the worker was busy go out together."""
    worker = FakeWorker(delay_s=0.01)
    sched, task = await _start(worker, max_batch_size=8, batch_timeout_ms=0)
    first = asyncio.create_task(sched.submit({"x": -1}))
    await asyncio.sleep(0.002)  # the worker is now busy with the first request
    await asyncio.gather(first, *[sched.submit({"x": i}) for i in range(6)])
    assert worker.batch_sizes == [1, 6]
    await _stop(sched, task)


async def test_concurrent_requests_are_batched() -> None:
    worker = FakeWorker(delay_s=0.005)
    sched, task = await _start(worker, max_batch_size=8, batch_timeout_ms=10)
    await asyncio.gather(*[sched.submit({"x": i}) for i in range(32)])
    assert max(worker.batch_sizes) > 1, worker.batch_sizes
    assert max(worker.batch_sizes) <= 8
    assert sum(worker.batch_sizes) == 32
    await _stop(sched, task)


async def test_worker_error_fails_only_that_batch() -> None:
    worker = FakeWorker()
    sched, task = await _start(worker, batch_timeout_ms=1)
    worker.fail_next = True
    with pytest.raises(RuntimeError, match="boom"):
        await sched.submit({"x": 0})
    # Loop survived and serves the next request
    assert (await sched.submit({"x": 1}))["echo"] == 1
    await _stop(sched, task)


async def test_result_count_mismatch_does_not_kill_loop() -> None:
    worker = FakeWorker()
    sched, task = await _start(worker, batch_timeout_ms=1)
    worker.short_next = True
    with pytest.raises(RuntimeError, match="results for a batch"):
        await sched.submit({"x": 0})
    assert (await sched.submit({"x": 2}))["echo"] == 2
    await _stop(sched, task)


async def test_stalled_worker_times_out_instead_of_hanging() -> None:
    worker = FakeWorker()
    worker.hang = True
    sched, task = await _start(worker, batch_timeout_ms=1, request_timeout_ms=50)
    with pytest.raises(RequestTimeoutError):
        await sched.submit({"x": 0})
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_queue_full_is_rejected_immediately() -> None:
    worker = FakeWorker()
    sched = Scheduler(worker, max_queue_size=2)  # loop not started: queue only fills
    pending = [asyncio.create_task(sched.submit({"x": i})) for i in range(2)]
    await asyncio.sleep(0)
    with pytest.raises(QueueFullError):
        await sched.submit({"x": 99})
    for p in pending:
        p.cancel()


async def test_submit_after_loop_exit_is_rejected() -> None:
    worker = FakeWorker()
    sched, task = await _start(worker)
    await _stop(sched, task)
    with pytest.raises(SchedulerNotRunningError):
        await sched.submit({"x": 0})


async def test_earliest_deadline_dispatched_first() -> None:
    worker = FakeWorker()
    sched = Scheduler(worker, max_batch_size=1, batch_timeout_ms=0)
    late = asyncio.create_task(sched.submit({"x": "late"}, deadline_ms=1000))
    early = asyncio.create_task(sched.submit({"x": "early"}, deadline_ms=1))
    await asyncio.sleep(0)
    order: list[str] = []
    late.add_done_callback(lambda _: order.append("late"))
    early.add_done_callback(lambda _: order.append("early"))
    task = asyncio.create_task(sched.run())
    await asyncio.gather(late, early)
    assert order == ["early", "late"]
    await _stop(sched, task)


async def test_any_worker_exception_reaches_caller_as_worker_error() -> None:
    from cortex.serve.scheduler import WorkerError

    class KeyErrorWorker:
        async def run_batch(self, payloads: list[Any]) -> list[Any]:
            raise KeyError("missing field")

    sched, task = await _start(KeyErrorWorker(), batch_timeout_ms=1)  # type: ignore[arg-type]
    with pytest.raises(WorkerError) as info:
        await sched.submit({"x": 0})
    assert isinstance(info.value.__cause__, KeyError)
    await _stop(sched, task)


async def test_cancelled_caller_is_skipped_by_the_loop() -> None:
    worker = FakeWorker()
    sched = Scheduler(worker, batch_timeout_ms=1)
    caller = asyncio.create_task(sched.submit({"x": "gone"}))
    await asyncio.sleep(0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    task = asyncio.create_task(sched.run())
    assert (await sched.submit({"x": "live"}))["echo"] == "live"
    assert worker.batch_sizes == [1]  # the cancelled request never reached the worker
    await _stop(sched, task)
