"""Continuous batching scheduler.

How it works
------------
Requests arrive via submit() and are placed in an asyncio.PriorityQueue ordered
by deadline (earliest deadline first).  The scheduler loop:

    1. Blocks until the first request arrives (with a 100 ms watchdog timeout).
    2. Drains additional requests for up to batch_timeout_ms, building the
       largest batch that fits within max_batch_size.
    3. Dispatches the batch to InferenceWorker.run_batch() — this awaits
       execution in the worker's ThreadPoolExecutor.
    4. Resolves each request's asyncio.Future with its result slice.

Failure handling
----------------
A worker exception fails only the batch that raised it; the loop keeps
running.  Every submit() also has a hard request_timeout_ms safety net, so a
stalled worker surfaces as RequestTimeoutError instead of a request that
never returns.  Requests whose caller already gave up are dropped before
dispatch.  If the loop exits, queued requests are failed and new submits are
rejected with SchedulerNotRunningError.

Deadline-aware batching
-----------------------
Requests are sorted by deadline in the priority queue.  When budget allows,
requests nearest their deadline are processed first.  This is soft real-time:
the scheduler never drops requests, but latency SLO compliance improves at low
load because the queue doesn't build up behind slower requests.

Admission control
-----------------
If the queue is full (max_queue_size), submit() raises QueueFullError
immediately rather than blocking indefinitely.  Callers should implement
backpressure (e.g., return HTTP 429) rather than letting the queue grow
without bound.

Differences from LLM batching
------------------------------
LLM continuous batching packs requests at different autoregressive positions,
so every request in a batch has a different KV-cache cursor.  Spike decoders
are non-autoregressive: every request is an independent one-shot forward pass.
Batching here is purely for throughput — we fan out to workers as wide as
their GPU can handle.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace

from cortex.serve.metrics import ERROR_COUNTER, QUEUE_DEPTH, QUEUE_WAIT
from cortex.utils.logging import get_logger

_tracer = trace.get_tracer("cortex.scheduler")

log = get_logger(__name__)


class QueueFullError(Exception):
    """Raised by submit() when the scheduler queue is at capacity."""


class RequestTimeoutError(Exception):
    """Raised by submit() when a request is not resolved within request_timeout_ms.

    This is a safety net, not the SLO: it exists so that a stalled worker or a
    dead scheduler loop surfaces as an error to the caller instead of an
    indefinitely pending future.
    """


class SchedulerNotRunningError(Exception):
    """Raised by submit() when the scheduler loop has exited or crashed."""


@dataclass(order=True)
class Request:
    """A pending request inside the scheduler's priority queue.

    Sorted by deadline_at so asyncio.PriorityQueue gives deadline-first order.
    Non-sort fields carry the actual payload and resolution future.
    """

    deadline_at: float
    request_id: str = field(compare=False)
    payload: Any = field(compare=False)
    future: asyncio.Future[Any] = field(compare=False)
    enqueued_at: float = field(default_factory=time.monotonic, compare=False)
    # Captured OTel context so inference spans are children of the caller's span
    trace_ctx: Any = field(default=None, compare=False)


class Scheduler:
    """Continuous batching scheduler.

    Lifecycle:
        scheduler = Scheduler(worker, ...)
        task = asyncio.create_task(scheduler.run())
        ...
        await scheduler.stop()
        task.cancel()
    """

    def __init__(
        self,
        worker: Any,
        max_batch_size: int = 32,
        max_queue_size: int = 256,
        batch_timeout_ms: float = 5.0,
        default_deadline_ms: float = 30.0,
        request_timeout_ms: float = 2000.0,
    ) -> None:
        self.worker = worker
        self.max_batch_size = max_batch_size
        self.max_queue_size = max_queue_size
        self.batch_timeout_s = batch_timeout_ms / 1000.0
        self.default_deadline_ms = default_deadline_ms
        self.request_timeout_s = request_timeout_ms / 1000.0

        self.queue: asyncio.PriorityQueue[Request] = asyncio.PriorityQueue(maxsize=max_queue_size)
        self._stop = asyncio.Event()
        self._n_batches_processed = 0
        self._running = False
        self._exited = False

    async def submit(
        self,
        payload: Any,
        deadline_ms: float | None = None,
        request_id: str | None = None,
    ) -> Any:
        """Enqueue a request and await its result.

        Args:
            payload:      Arbitrary dict passed through to the worker.
            deadline_ms:  Time budget from now in ms.  Default: 30 ms.
            request_id:   Caller-supplied ID for tracing; auto-generated if None.

        Returns:
            Whatever the worker returns for this request.

        Raises:
            QueueFullError:           if max_queue_size is reached.
            RequestTimeoutError:      if no result arrives within request_timeout_ms.
            SchedulerNotRunningError: if the run() loop has exited.
        """
        if self._exited:
            ERROR_COUNTER.labels(error_type="scheduler_not_running").inc()
            raise SchedulerNotRunningError("scheduler loop has exited")
        if request_id is None:
            request_id = str(uuid.uuid4())

        deadline_budget = deadline_ms if deadline_ms is not None else self.default_deadline_ms
        deadline_at = time.monotonic() + (deadline_budget / 1000.0)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()

        req = Request(
            deadline_at=deadline_at,
            request_id=request_id,
            payload=payload,
            future=future,
            trace_ctx=otel_context.get_current(),
        )

        # Admission control: fail fast rather than block on a full queue
        if self.queue.full():
            ERROR_COUNTER.labels(error_type="queue_full").inc()
            raise QueueFullError(f"scheduler queue at capacity ({self.max_queue_size}); try again")

        self.queue.put_nowait(req)
        QUEUE_DEPTH.set(self.queue.qsize())
        try:
            # shield() so a timeout here does not cancel the future out from
            # under the scheduler; we cancel it explicitly so run() skips it.
            return await asyncio.wait_for(asyncio.shield(future), timeout=self.request_timeout_s)
        except TimeoutError as exc:
            future.cancel()
            ERROR_COUNTER.labels(error_type="request_timeout").inc()
            raise RequestTimeoutError(
                f"request {request_id} not resolved within {self.request_timeout_s * 1000:.0f} ms"
            ) from exc

    async def run(self) -> None:
        """Main scheduler loop.  Run as an asyncio background task.

        Each batch is processed in isolation: a failure in one batch fails only
        that batch's futures, never the loop itself.  A crashed loop would leave
        every subsequent submit() pending forever, which is the worst possible
        failure mode for a latency-critical service.
        """
        log.info(
            "scheduler_started",
            max_batch_size=self.max_batch_size,
            batch_timeout_ms=self.batch_timeout_s * 1000,
            default_deadline_ms=self.default_deadline_ms,
        )
        self._running = True
        try:
            while not self._stop.is_set():
                batch = await self._collect_batch()
                if batch:
                    await self._dispatch(batch)
        finally:
            self._running = False
            self._exited = True
            self._fail_pending(SchedulerNotRunningError("scheduler stopped"))
            log.info("scheduler_stopped", total_batches=self._n_batches_processed)

    async def _collect_batch(self) -> list[Request]:
        """Block (with a 100 ms watchdog) for one request, then drain for batch_timeout."""
        try:
            first = await asyncio.wait_for(self.queue.get(), timeout=0.1)
        except TimeoutError:
            return []

        batch = [first]
        deadline = time.monotonic() + self.batch_timeout_s
        while len(batch) < self.max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), timeout=remaining))
            except TimeoutError:
                break

        QUEUE_DEPTH.set(self.queue.qsize())
        now = time.monotonic()
        for req in batch:
            QUEUE_WAIT.observe(now - req.enqueued_at)
        # Callers that already gave up (timeout / disconnect) are dropped here
        # so we never spend GPU time on a result nobody will read.
        return [r for r in batch if not r.future.done()]

    async def _dispatch(self, batch: list[Request]) -> None:
        """Run one batch on the worker and resolve its futures."""
        payloads = [r.payload for r in batch]
        # Attach the first request's trace context so the inference span is
        # a child of the caller's HTTP handler span.
        ctx_token = None
        if batch[0].trace_ctx is not None:
            ctx_token = otel_context.attach(batch[0].trace_ctx)
        try:
            with _tracer.start_as_current_span(
                "scheduler.dispatch",
                attributes={"batch_size": len(batch)},
            ):
                results = await self.worker.run_batch(payloads)
            if len(results) != len(batch):
                raise RuntimeError(
                    f"worker returned {len(results)} results for a batch of {len(batch)}"
                )
        # Batch-isolation boundary: any worker failure (CUDA error, bad payload,
        # shape bug) must be routed to this batch's callers rather than kill the
        # loop.  The exception object is forwarded unchanged so callers keep the
        # original type and context.
        except Exception as exc:
            log.error("worker_error", error=repr(exc), batch_size=len(batch))
            ERROR_COUNTER.labels(error_type="worker_error").inc()
            for req in batch:
                if not req.future.done():
                    req.future.set_exception(exc)
            return
        finally:
            if ctx_token is not None:
                otel_context.detach(ctx_token)

        for req, result in zip(batch, results, strict=True):
            if not req.future.done():
                req.future.set_result(result)

        self._n_batches_processed += 1
        log.debug("batch_dispatched", batch_size=len(batch), n_total=self._n_batches_processed)

    def _fail_pending(self, exc: Exception) -> None:
        """Fail every request still sitting in the queue (used on shutdown)."""
        while not self.queue.empty():
            req = self.queue.get_nowait()
            if not req.future.done():
                req.future.set_exception(exc)

    async def stop(self) -> None:
        """Signal the run() loop to exit after the current batch."""
        self._stop.set()

    @property
    def queue_depth(self) -> int:
        return self.queue.qsize()

    @property
    def running(self) -> bool:
        return self._running

    @property
    def batches_processed(self) -> int:
        return self._n_batches_processed
