"""FastAPI inference server.

Endpoints
---------
    POST /decode      Enqueue a spike-event window, await behavior prediction.
    WS   /stream      Streaming inference for live BCI sessions.
    GET  /health      Liveness probe — always 200 when the process is up.
    GET  /ready       Readiness probe — 200 only after model warmup completes.
    GET  /metrics     Prometheus metrics (mounted as ASGI sub-app).

Request lifecycle
-----------------
    1. /decode handler receives DecodeRequest, notes arrival time
    2. Converts events to worker payload dict
    3. Calls scheduler.submit() — this creates a Future and enqueues a Request
    4. The scheduler background task batches pending requests, calls
       worker.run_batch(), and resolves futures with results
    5. Handler awaits the Future, constructs DecodeResponse, returns

Configuration
-------------
    Controlled via environment variables (prefix CORTEX_):
        CORTEX_CHECKPOINT    path to model .pt file or checkpoint dir (optional;
                             if set it must exist, startup fails otherwise)
        CORTEX_MODEL         xs|s|m architecture to build (default s)
        CORTEX_MAX_BATCH     max batch size (default 32)
        CORTEX_DEADLINE_MS   default SLO budget in ms (default 30)
        CORTEX_DEVICE        cuda|mps|cpu|auto (default auto)
        CORTEX_WARMUP_ITERS  dummy batches at startup (default 3)
        CORTEX_REQUEST_TIMEOUT_MS  hard per-request safety timeout (default 2000)

Error mapping
-------------
    422  malformed request or event outside the model's embedding tables
    429  scheduler queue full (backpressure)
    503  scheduler not running
    504  request not resolved within CORTEX_REQUEST_TIMEOUT_MS
    500  inference failed inside the worker
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from prometheus_client import make_asgi_app
from pydantic import ValidationError

from cortex.models.config import CORTEX_M, CORTEX_S, CORTEX_XS, CortexConfig
from cortex.serve.metrics import ERROR_COUNTER, QUEUE_DEPTH, REQUEST_COUNTER, REQUEST_LATENCY
from cortex.serve.scheduler import (
    QueueFullError,
    RequestTimeoutError,
    Scheduler,
    SchedulerNotRunningError,
)
from cortex.serve.schemas import (
    DecodeRequest,
    DecodeResponse,
    HealthResponse,
    StreamError,
    StreamFrame,
    StreamResponse,
)
from cortex.serve.tracing import configure_tracing, get_tracer, instrument_fastapi
from cortex.serve.worker import InferenceWorker, _detect_device, load_model
from cortex.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


_MODEL_CONFIGS: dict[str, CortexConfig] = {"xs": CORTEX_XS, "s": CORTEX_S, "m": CORTEX_M}


def _env(key: str, default: str) -> str:
    return os.environ.get(f"CORTEX_{key}", default)


def _on_scheduler_exit(app: FastAPI, task: asyncio.Task[None]) -> None:
    """Flip readiness off if the scheduler loop ever dies, so k8s stops routing to us."""
    app.state.ready = False
    if not task.cancelled() and task.exception() is not None:
        log.error("scheduler_crashed", error=repr(task.exception()))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize worker + scheduler at startup; clean up on shutdown."""
    configure_logging(level=_env("LOG_LEVEL", "INFO"))
    log.info("server_startup")

    # ── Tracing ───────────────────────────────────────────────────────────────
    otel_endpoint = _env("OTEL_ENDPOINT", "") or None
    configure_tracing(endpoint=otel_endpoint)
    instrument_fastapi(app)

    # ── Device ───────────────────────────────────────────────────────────────
    device_str = _env("DEVICE", "auto")
    device = _detect_device() if device_str == "auto" else torch.device(device_str)

    # ── Model ─────────────────────────────────────────────────────────────────
    checkpoint = _env("CHECKPOINT", "") or None
    model_name = _env("MODEL", "s").lower()
    if model_name not in _MODEL_CONFIGS:
        raise ValueError(
            f"CORTEX_MODEL must be one of {sorted(_MODEL_CONFIGS)}, got {model_name!r}"
        )
    config = _MODEL_CONFIGS[model_name]

    # Raises if CORTEX_CHECKPOINT is set but missing: a typo must not silently
    # serve random weights behind a green readiness probe.
    model = load_model(config, checkpoint_path=checkpoint, device=device)

    # ── Worker ────────────────────────────────────────────────────────────────
    max_batch = int(_env("MAX_BATCH", "32"))
    worker = InferenceWorker(model=model, config=config, device=device, max_batch_size=max_batch)

    warmup_iters = int(_env("WARMUP_ITERS", "3"))
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, worker.warmup, warmup_iters)

    # ── Scheduler ─────────────────────────────────────────────────────────────
    deadline_ms = float(_env("DEADLINE_MS", "30"))
    scheduler = Scheduler(
        worker=worker,
        max_batch_size=max_batch,
        batch_timeout_ms=float(_env("BATCH_TIMEOUT_MS", "5")),
        default_deadline_ms=deadline_ms,
        request_timeout_ms=float(_env("REQUEST_TIMEOUT_MS", "2000")),
    )
    scheduler_task = asyncio.create_task(scheduler.run())
    scheduler_task.add_done_callback(lambda t: _on_scheduler_exit(app, t))

    # Attach to app state so handlers can reach them
    app.state.worker = worker
    app.state.scheduler = scheduler
    app.state.weights_source = "checkpoint" if checkpoint else "random"
    app.state.ready = True

    log.info(
        "server_ready",
        device=str(device),
        model=model_name,
        weights=app.state.weights_source,
        max_batch=max_batch,
        deadline_ms=deadline_ms,
    )

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    log.info("server_shutdown")
    app.state.ready = False
    await scheduler.stop()
    scheduler_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await scheduler_task
    worker.shutdown()


app = FastAPI(
    title="Cortex-Engine",
    description="Real-time inference for transformer neural decoders",
    version="0.1.0",
    lifespan=lifespan,
)
app.mount("/metrics", make_asgi_app())


# ── Endpoints ─────────────────────────────────────────────────────────────────


def _health(request: Request) -> HealthResponse:
    state = request.app.state
    scheduler: Scheduler | None = getattr(state, "scheduler", None)
    depth = scheduler.queue_depth if scheduler is not None else 0
    QUEUE_DEPTH.set(depth)
    weights = getattr(state, "weights_source", "none")
    return HealthResponse(
        model_loaded=weights == "checkpoint",
        weights_source=weights,
        queue_depth=depth,
    )


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Liveness probe — always 200 if the process is alive."""
    return _health(request)


@app.get("/ready", response_model=HealthResponse)
async def ready(request: Request) -> HealthResponse:
    """Readiness probe — 503 until warmup completes or if the scheduler dies.

    A server running random weights is still "ready" (useful for latency
    benchmarks) but reports model_loaded=false / weights_source="random".
    """
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="model not ready")
    return _health(request)


_tracer = get_tracer("cortex.serve")


async def _submit(
    request_app: FastAPI,
    events: list[dict[str, int]],
    request_id: str,
    deadline_ms: float | None,
) -> dict[str, Any]:
    """Validate events against the model and submit to the scheduler.

    Raises HTTPException with the status codes documented in the module docstring.
    """
    worker: InferenceWorker = request_app.state.worker
    scheduler: Scheduler = request_app.state.scheduler
    try:
        worker.validate_events(events)
    except ValueError as exc:
        ERROR_COUNTER.labels(error_type="invalid_event").inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        result: dict[str, Any] = await scheduler.submit(
            payload={"request_id": request_id, "events": events},
            deadline_ms=deadline_ms,
            request_id=request_id,
        )
    except QueueFullError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except SchedulerNotRunningError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RequestTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        # Worker-side failures (CUDA errors surface as RuntimeError).
        ERROR_COUNTER.labels(error_type="inference_error").inc()
        log.error("inference_error", request_id=request_id, error=repr(exc))
        raise HTTPException(status_code=500, detail="inference failed") from exc
    return result


@app.post("/decode", response_model=DecodeResponse)
async def decode(req: DecodeRequest, request: Request) -> DecodeResponse:
    """Submit a spike-event window and return behavioral predictions.

    The handler enqueues the request into the continuous-batching scheduler
    and awaits the result.  Multiple concurrent handlers share the same
    scheduler so their requests are batched together.
    """
    REQUEST_COUNTER.labels(endpoint="decode").inc()
    arrival_ms = time.perf_counter() * 1000
    deadline_ms = float(req.deadline_ms) if req.deadline_ms is not None else None

    with (
        REQUEST_LATENCY.labels(endpoint="decode").time(),
        _tracer.start_as_current_span("decode.schedule") as span,
    ):
        span.set_attribute("request_id", req.request_id)
        span.set_attribute("n_events", len(req.events))
        span.set_attribute("deadline_ms", deadline_ms or -1)
        result = await _submit(
            request.app,
            [e.model_dump() for e in req.events],
            req.request_id,
            deadline_ms,
        )

    total_ms = time.perf_counter() * 1000 - arrival_ms
    inference_ms = float(result.get("inference_ms", 0.0))
    queue_wait_ms = max(0.0, total_ms - inference_ms)

    return DecodeResponse(
        request_id=req.request_id,
        behavior=result["behavior"],
        latency_ms=round(total_ms, 3),
        queue_wait_ms=round(queue_wait_ms, 3),
        inference_ms=round(inference_ms, 3),
    )


@app.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    """Streaming inference for live BCI sessions.

    Protocol:
        Client → server: StreamFrame JSON  (sequence_number, events)
        Server → client: StreamResponse JSON (sequence_number, behavior, latency_ms)
                         or StreamError JSON (sequence_number, error, status)

    A bad frame (schema violation, out-of-range event, backpressure) produces a
    StreamError for that frame and the session continues: one malformed frame
    must not drop a live BCI session.  Only an internal inference failure closes
    the socket (code 1011).

    Note: WebSocket routes cannot take a starlette ``Request`` parameter;
    application state is reached through ``ws.app.state``.
    """
    await ws.accept()
    REQUEST_COUNTER.labels(endpoint="stream_connect").inc()

    try:
        while True:
            frame_data = await ws.receive_json()
            t0 = time.perf_counter()
            seq = frame_data.get("sequence_number") if isinstance(frame_data, dict) else None
            try:
                frame = StreamFrame.model_validate(frame_data)
            except ValidationError as exc:
                ERROR_COUNTER.labels(error_type="invalid_frame").inc()
                err = StreamError(sequence_number=seq, status=422, error=str(exc))
                await ws.send_json(err.model_dump())
                continue

            REQUEST_COUNTER.labels(endpoint="stream").inc()
            try:
                result = await _submit(
                    ws.app,
                    [e.model_dump() for e in frame.events],
                    str(uuid.uuid4()),
                    None,
                )
            except HTTPException as exc:
                if exc.status_code == 500:
                    log.error("stream_error", seq=frame.sequence_number, detail=exc.detail)
                    await ws.close(code=1011, reason="inference failed")
                    return
                err = StreamError(
                    sequence_number=frame.sequence_number,
                    status=exc.status_code,
                    error=str(exc.detail),
                )
                await ws.send_json(err.model_dump())
                continue

            latency_ms = (time.perf_counter() - t0) * 1000
            response = StreamResponse(
                sequence_number=frame.sequence_number,
                behavior=result["behavior"],
                latency_ms=round(latency_ms, 3),
            )
            await ws.send_json(response.model_dump())

    except WebSocketDisconnect:
        log.info("websocket_disconnect")
