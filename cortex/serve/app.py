"""FastAPI inference server.

    POST /decode   one spike window -> behavior prediction (batched by the scheduler)
    WS   /stream   the same, one frame per message, for live sessions
    GET  /health   liveness
    GET  /ready    readiness: 503 until warmup completes or if the scheduler dies
    GET  /metrics  Prometheus

Configured by CORTEX_* environment variables (see ServerSettings).

Errors: 422 malformed request or out-of-range event, 429 queue full,
503 scheduler not running, 504 request timeout, 500 inference failed.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from prometheus_client import make_asgi_app
from pydantic import ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from cortex.models.config import PRESETS
from cortex.serve.metrics import (
    ERROR_COUNTER,
    GPU_UTILIZATION,
    QUEUE_DEPTH,
    REQUEST_COUNTER,
    REQUEST_LATENCY,
)
from cortex.serve.scheduler import (
    QueueFullError,
    RequestTimeoutError,
    Scheduler,
    SchedulerNotRunningError,
    WorkerError,
)
from cortex.serve.schemas import (
    DecodeRequest,
    DecodeResponse,
    HealthResponse,
    SpikeEvent,
    StreamError,
    StreamFrame,
    StreamResponse,
)
from cortex.serve.tracing import configure_tracing, get_tracer, instrument_fastapi
from cortex.serve.worker import (
    CompileBuckets,
    InferenceWorker,
    load_model_with_protocol,
    rebin_factor,
)
from cortex.utils.device import select_device
from cortex.utils.logging import configure_logging, get_logger

log = get_logger(__name__)

_tracer = get_tracer("cortex.serve")


class ServerSettings(BaseSettings):
    """Server configuration, read from CORTEX_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="CORTEX_")

    model: Literal["xs", "s", "m"] = "s"
    checkpoint: str | None = None  # must exist if set; unset = random weights
    device: str = "auto"
    max_batch: int = 32
    max_queue: int = 256  # queued requests beyond this get 429
    batch_timeout_ms: float = 0.0  # wait for more requests after draining the queue; 0 = none
    deadline_ms: float = 10.0
    request_timeout_ms: float = 2000.0
    warmup_iters: int = 3
    log_level: str = "INFO"
    input_bin_ms: int = 5  # width of a request time_bin; coarser checkpoints are re-binned
    use_kernels: bool = False  # fused Triton tokenizer; takes effect on CUDA only
    # torch.compile(mode="reduce-overhead") over padded (batch, events) buckets, CUDA
    # graphs on CUDA; warmup compiles every bucket. Not combinable with use_kernels.
    compile: bool = False
    compile_max_events: int = 2048  # largest event bucket; longer windows run eager
    otel_endpoint: str | None = None


def _resolve_device(pref: str) -> torch.device:
    """'auto' | 'cpu' | 'cuda' | 'cuda:N' | 'mps' -> device.

    An explicitly requested accelerator that is unavailable fails startup: a
    GPU deployment silently serving on CPU would pass readiness and blow the SLO.
    """
    kind, _, index = pref.lower().partition(":")
    device = select_device(kind, local_rank=int(index or 0))
    if kind not in ("auto", "cpu") and device.type != kind:
        raise RuntimeError(f"CORTEX_DEVICE={pref!r} requested but {kind} is unavailable")
    return device


async def sample_gpu_utilization(device: torch.device, interval_s: float = 1.0) -> None:
    """Export NVML GPU utilisation every interval_s, off the request path.

    Each reading is a driver query (milliseconds), so it runs on a thread and
    never inside a batch. Logs one warning and stops if NVML (pynvml) is unavailable.
    """
    while True:
        try:
            util = await asyncio.to_thread(torch.cuda.utilization, device)
        except (ModuleNotFoundError, RuntimeError) as exc:
            log.warning("gpu_utilization_unavailable", error=repr(exc))
            return
        GPU_UTILIZATION.set(float(util))
        await asyncio.sleep(interval_s)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = ServerSettings()
    configure_logging(level=s.log_level)
    configure_tracing(endpoint=s.otel_endpoint or None)
    instrument_fastapi(app)

    config = PRESETS[s.model].model_copy(update={"use_kernels": s.use_kernels})
    device = _resolve_device(s.device)
    checkpoint = s.checkpoint or None
    model, config, protocol = load_model_with_protocol(config, checkpoint, device)
    time_rebin = rebin_factor(protocol, s.input_bin_ms)
    buckets = CompileBuckets.up_to(s.max_batch, s.compile_max_events) if s.compile else None
    worker = InferenceWorker(model, config, device, time_rebin=time_rebin, compile_buckets=buckets)
    await asyncio.to_thread(worker.warmup, s.warmup_iters)

    scheduler = Scheduler(
        worker,
        max_batch_size=s.max_batch,
        max_queue_size=s.max_queue,
        batch_timeout_ms=s.batch_timeout_ms,
        default_deadline_ms=s.deadline_ms,
        request_timeout_ms=s.request_timeout_ms,
    )
    task = asyncio.create_task(scheduler.run())
    gpu_sampler = (
        asyncio.create_task(sample_gpu_utilization(device)) if device.type == "cuda" else None
    )

    def on_exit(t: asyncio.Task[None]) -> None:  # stop routing traffic if the loop dies
        app.state.ready = False
        if not t.cancelled() and t.exception():
            log.error("scheduler_crashed", error=repr(t.exception()))

    task.add_done_callback(on_exit)
    # Everything loaded so far lives as long as the server. Left tracked, each full
    # collection rescans it and stops every request for ~24 ms, about 4 times a second
    # with 8 live sessions (benchmarks/serving/cpu/gc_pauses.json).
    gc.collect()
    gc.freeze()
    app.state.worker, app.state.scheduler = worker, scheduler
    app.state.weights_source = "checkpoint" if checkpoint else "random"
    app.state.input_bin_ms, app.state.token_bin_ms = s.input_bin_ms, s.input_bin_ms * time_rebin
    app.state.ready = True
    log.info(
        "server_ready",
        device=str(device),
        model=s.model,
        weights=app.state.weights_source,
        use_kernels=config.use_kernels,
        compile_buckets=buckets,
    )

    yield

    app.state.ready = False
    gc.unfreeze()
    if gpu_sampler is not None:
        gpu_sampler.cancel()
    await scheduler.stop()
    # Let the batch in flight finish (its callers get answers), then cancel.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(asyncio.shield(task), timeout=s.request_timeout_ms / 1000)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    worker.shutdown()


app = FastAPI(title="Cortex-Engine", version="0.1.0", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


def _health(app_: FastAPI) -> HealthResponse:
    scheduler: Scheduler | None = getattr(app_.state, "scheduler", None)
    depth = scheduler.queue_depth if scheduler else 0
    QUEUE_DEPTH.set(depth)
    weights = getattr(app_.state, "weights_source", "none")
    return HealthResponse(
        model_loaded=weights == "checkpoint",
        weights_source=weights,
        queue_depth=depth,
        input_bin_ms=getattr(app_.state, "input_bin_ms", None),
        token_bin_ms=getattr(app_.state, "token_bin_ms", None),
    )


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    return _health(request.app)


@app.get("/ready", response_model=HealthResponse)
async def ready(request: Request) -> HealthResponse:
    """Random weights still count as ready (useful for latency tests), but say so."""
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(status_code=503, detail="model not ready")
    return _health(request.app)


_STATUS = {QueueFullError: 429, SchedulerNotRunningError: 503, RequestTimeoutError: 504}


async def _infer(
    app_: FastAPI, events: list[SpikeEvent], request_id: str, deadline_ms: float | None = None
) -> dict[str, Any]:
    """Validate against the loaded model, then submit to the scheduler.

    Raises HTTPException with the codes in the module docstring.
    """
    worker: InferenceWorker = app_.state.worker
    scheduler: Scheduler = app_.state.scheduler
    try:
        worker.validate_events(events)
    except ValueError as exc:
        ERROR_COUNTER.labels(error_type="invalid_event").inc()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        result: dict[str, Any] = await scheduler.submit(
            {"request_id": request_id, "events": events}, deadline_ms, request_id
        )
    except (QueueFullError, SchedulerNotRunningError, RequestTimeoutError) as exc:
        raise HTTPException(status_code=_STATUS[type(exc)], detail=str(exc)) from exc
    except WorkerError as exc:
        ERROR_COUNTER.labels(error_type="inference_error").inc()
        log.error("inference_error", request_id=request_id, error=repr(exc))
        raise HTTPException(status_code=500, detail="inference failed") from exc
    return result


@app.post("/decode", response_model=DecodeResponse)
async def decode(req: DecodeRequest, request: Request) -> DecodeResponse:
    REQUEST_COUNTER.labels(endpoint="decode").inc()
    t0 = time.perf_counter()
    with (
        REQUEST_LATENCY.labels(endpoint="decode").time(),
        _tracer.start_as_current_span(
            "decode.schedule",
            attributes={"request_id": req.request_id, "n_events": len(req.events)},
        ),
    ):
        result = await _infer(request.app, req.events, req.request_id, req.deadline_ms)
    total_ms = (time.perf_counter() - t0) * 1000
    inference_ms = result["inference_ms"]
    return DecodeResponse(
        request_id=req.request_id,
        behavior=result["behavior"],
        latency_ms=round(total_ms, 3),
        queue_wait_ms=round(max(0.0, total_ms - inference_ms), 3),
        inference_ms=round(inference_ms, 3),
    )


def _sequence_number(text: str) -> int | None:
    """The sequence number of a frame that failed validation, if it has a usable one."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    seq = data.get("sequence_number") if isinstance(data, dict) else None
    return seq if isinstance(seq, int) and not isinstance(seq, bool) else None


@app.websocket("/stream")
async def stream(ws: WebSocket) -> None:
    """StreamFrame in, StreamResponse (or a per-frame StreamError) out.

    A bad frame never drops the session; only an inference failure closes it
    (1011). WebSocket routes can't take a starlette Request, so app state comes
    from ws.app.
    """
    await ws.accept()
    REQUEST_COUNTER.labels(endpoint="stream_connect").inc()
    try:
        while True:
            text = await ws.receive_text()
            t0 = time.perf_counter()
            try:
                frame = StreamFrame.model_validate_json(text)
                REQUEST_COUNTER.labels(endpoint="stream").inc()
                result = await _infer(ws.app, frame.events, str(uuid.uuid4()))
            except ValidationError as exc:
                ERROR_COUNTER.labels(error_type="invalid_frame").inc()
                await ws.send_json(
                    StreamError(
                        sequence_number=_sequence_number(text), status=422, error=str(exc)
                    ).model_dump()
                )
                continue
            except HTTPException as exc:
                if exc.status_code == 500:
                    await ws.close(code=1011, reason="inference failed")
                    return
                await ws.send_json(
                    StreamError(
                        sequence_number=frame.sequence_number,
                        status=exc.status_code,
                        error=str(exc.detail),
                    ).model_dump()
                )
                continue
            latency_s = time.perf_counter() - t0
            REQUEST_LATENCY.labels(endpoint="stream").observe(latency_s)
            response = StreamResponse(
                sequence_number=frame.sequence_number,
                behavior=result["behavior"],
                latency_ms=round(latency_s * 1000, 3),
            )
            await ws.send_json(response.model_dump())
    except WebSocketDisconnect:
        log.info("websocket_disconnect")
