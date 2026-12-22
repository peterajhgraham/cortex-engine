"""Continuous-batching scheduler (torch-free).

Requests wait in a priority queue ordered by deadline (earliest first). The
loop takes one request plus everything queued behind it (up to
`max_batch_size`), optionally waits up to `batch_timeout_ms` for more, runs
the batch on the worker, and resolves each caller's future with its result.

The default timeout is 0: batches form from what arrived while the previous
batch ran, and a lone request (one live stream) is never held back. On a
4-core CPU this was both faster for a single stream (about 7 ms per frame)
and higher-throughput at concurrency 8 than a 5 ms wait
(benchmarks/serving/results.md).

Spike decoding is a one-shot forward pass per window, not autoregressive, so
batching is purely for throughput: there are no per-request decode cursors as
in LLM continuous batching.

Failure model:
    - a full queue rejects at once (QueueFullError -> HTTP 429)
    - a worker failure fails only its batch; the loop keeps running
    - every request has a hard request_timeout_ms (RequestTimeoutError), so a
      stalled worker surfaces as an error, never as a hung caller
    - requests whose caller already gave up are skipped
    - once the loop exits, queued requests fail and new ones are rejected
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from opentelemetry import context as otel_context
from opentelemetry import trace

from cortex.serve.metrics import ERROR_COUNTER, QUEUE_DEPTH, QUEUE_WAIT
from cortex.utils.logging import get_logger

log = get_logger(__name__)
_tracer = trace.get_tracer("cortex.scheduler")


class QueueFullError(Exception):
    """The queue is at max_queue_size."""


class RequestTimeoutError(Exception):
    """No result within request_timeout_ms (a safety net, not the SLO)."""


class SchedulerNotRunningError(Exception):
    """The scheduler loop has exited."""


class WorkerError(RuntimeError):
    """The worker failed on this request's batch; the original error is __cause__."""


class BatchWorker(Protocol):
    async def run_batch(self, payloads: list[Any]) -> list[Any]: ...


@dataclass(order=True)
class Request:
    """Queue entry; ordered by deadline only."""

    deadline_at: float
    payload: Any = field(compare=False)
    future: asyncio.Future[Any] = field(compare=False)
    enqueued_at: float = field(default_factory=time.monotonic, compare=False)
    trace_ctx: Any = field(default=None, compare=False)


class Scheduler:
    """Usage: `task = create_task(s.run())`, `await s.submit(...)`, `await s.stop()`.

    Worker failures reach callers as WorkerError (the original is __cause__).
    """

    def __init__(
        self,
        worker: BatchWorker,
        max_batch_size: int = 32,
        max_queue_size: int = 256,
        batch_timeout_ms: float = 0.0,
        default_deadline_ms: float = 30.0,
        request_timeout_ms: float = 2000.0,
    ) -> None:
        self.worker = worker
        self.max_batch_size = max_batch_size
        self.batch_timeout_s = batch_timeout_ms / 1000
        self.default_deadline_ms = default_deadline_ms
        self.request_timeout_s = request_timeout_ms / 1000
        self.queue: asyncio.PriorityQueue[Request] = asyncio.PriorityQueue(maxsize=max_queue_size)
        self._stop = asyncio.Event()
        self._exited = False
        self._n_batches = 0

    @property
    def queue_depth(self) -> int:
        return self.queue.qsize()

    async def submit(
        self,
        payload: Any,
        deadline_ms: float | None = None,
        request_id: str | None = None,
    ) -> Any:
        """Enqueue a request and wait for the worker's result for it.

        Raises:
            QueueFullError, RequestTimeoutError, SchedulerNotRunningError,
            or whatever the worker raised for this batch.
        """
        if self._exited:
            ERROR_COUNTER.labels(error_type="scheduler_not_running").inc()
            raise SchedulerNotRunningError("scheduler loop has exited")
        if self.queue.full():
            ERROR_COUNTER.labels(error_type="queue_full").inc()
            raise QueueFullError(f"scheduler queue at capacity ({self.queue.maxsize}); try again")

        budget_ms = self.default_deadline_ms if deadline_ms is None else deadline_ms
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self.queue.put_nowait(
            Request(
                deadline_at=time.monotonic() + budget_ms / 1000,
                payload=payload,
                future=future,
                trace_ctx=otel_context.get_current(),
            )
        )
        QUEUE_DEPTH.set(self.queue.qsize())
        try:
            # shield: the timeout must not cancel the future under the scheduler;
            # we cancel it ourselves so the loop skips it.
            return await asyncio.wait_for(asyncio.shield(future), self.request_timeout_s)
        except asyncio.CancelledError:
            future.cancel()  # caller gave up: the loop will skip this request
            raise
        except TimeoutError as exc:
            future.cancel()
            ERROR_COUNTER.labels(error_type="request_timeout").inc()
            rid = request_id or str(uuid.uuid4())
            raise RequestTimeoutError(
                f"request {rid} not resolved within {self.request_timeout_s * 1000:.0f} ms"
            ) from exc

    async def run(self) -> None:
        """The batching loop. Run as a background task."""
        log.info("scheduler_started", max_batch_size=self.max_batch_size)
        try:
            while not self._stop.is_set():
                if batch := await self._collect_batch():
                    await self._dispatch(batch)
        finally:
            self._exited = True
            while not self.queue.empty():
                req = self.queue.get_nowait()
                if not req.future.done():
                    req.future.set_exception(SchedulerNotRunningError("scheduler stopped"))
            log.info("scheduler_stopped", total_batches=self._n_batches)

    async def stop(self) -> None:
        """Ask the loop to exit after the current batch."""
        self._stop.set()

    async def _collect_batch(self) -> list[Request]:
        """Wait (100 ms watchdog) for one request, take everything already
        queued, then keep collecting for up to batch_timeout.

        With batch_timeout_ms=0 nothing waits, but requests that queued while
        the previous batch ran still go out together.
        """
        try:
            batch = [await asyncio.wait_for(self.queue.get(), timeout=0.1)]
        except TimeoutError:
            return []
        while len(batch) < self.max_batch_size and not self.queue.empty():
            batch.append(self.queue.get_nowait())
        deadline = time.monotonic() + self.batch_timeout_s
        while len(batch) < self.max_batch_size and (remaining := deadline - time.monotonic()) > 0:
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), timeout=remaining))
            except TimeoutError:
                break

        QUEUE_DEPTH.set(self.queue.qsize())
        now = time.monotonic()
        for req in batch:
            QUEUE_WAIT.observe(now - req.enqueued_at)
        return [r for r in batch if not r.future.done()]

    async def _dispatch(self, batch: list[Request]) -> None:
        """Run one batch and resolve its futures; a failure fails only this batch.

        The dispatch span is a child of the first request's span and carries a
        link to every other request's, so each request's trace reaches its batch.
        """
        token = otel_context.attach(batch[0].trace_ctx) if batch[0].trace_ctx else None
        others = (
            trace.get_current_span(r.trace_ctx).get_span_context() for r in batch[1:] if r.trace_ctx
        )
        links = [trace.Link(span_ctx) for span_ctx in others if span_ctx.is_valid]
        try:
            with _tracer.start_as_current_span(
                "scheduler.dispatch", attributes={"batch_size": len(batch)}, links=links
            ):
                results = await self.worker.run_batch([r.payload for r in batch])
            if len(results) != len(batch):
                raise RuntimeError(
                    f"worker returned {len(results)} results for a batch of {len(batch)}"
                )
        # Deliberately broad (an exception to the "catch specific exceptions" rule):
        # this is the batch-isolation boundary. The worker can fail in ways we cannot
        # enumerate (CUDA errors, OOM, a malformed payload, a plain bug), and letting
        # any of them escape would kill run() and strand every queued request. So the
        # error is logged, counted, and handed to this batch's callers as WorkerError
        # (original on __cause__); the loop keeps serving. BaseException
        # (CancelledError, KeyboardInterrupt) is not caught, so shutdown still works.
        except Exception as exc:
            log.error("worker_error", error=repr(exc), batch_size=len(batch))
            ERROR_COUNTER.labels(error_type="worker_error").inc()
            for req in batch:
                if not req.future.done():
                    err = WorkerError(f"inference failed: {exc!r}")
                    err.__cause__ = exc
                    req.future.set_exception(err)
            return
        finally:
            if token is not None:
                otel_context.detach(token)

        for req, result in zip(batch, results, strict=True):
            if not req.future.done():
                req.future.set_result(result)
        self._n_batches += 1
