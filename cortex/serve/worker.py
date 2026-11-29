"""Inference worker: owns the model and executes batched forward passes.

Design
------
The worker runs in the same process as the FastAPI app but PyTorch inference
is CPU-bound (even on GPU, .synchronize() blocks Python).  To keep the async
event loop responsive, every forward pass runs inside a ThreadPoolExecutor via
loop.run_in_executor().  The event loop submits batches and awaits results
without blocking other coroutines.

CUDA streams
------------
On CUDA the forward pass runs on a dedicated compute stream.  Host-side event
lists are packed into pinned CPU tensors and copied with non_blocking=True on
that same stream, so the H2D copy is ordered before the kernels that consume
it without a device-wide sync.

Honest scope note: this does NOT overlap the copy of batch N+1 with compute of
batch N.  The scheduler awaits each batch before forming the next one, and the
single-thread executor serialises forward passes, so there is no next batch in
flight to prefetch.  Real copy/compute overlap needs a pipelined scheduler
(form batch N+1 while N runs); at ~256 events/request the H2D payload is a few
KB, so the expected win is small relative to the forward pass.

On MPS the Metal command queue is managed by the driver; stream-level control
is not exposed.  We fall back to a simple synchronous path.

Input safety
------------
Out-of-range embedding indices are rejected with ValueError before any tensor
touches the GPU.  On CUDA an out-of-range nn.Embedding index is a device-side
assert, which poisons the CUDA context and fails every later request until the
process restarts, so this check is an availability guard, not just validation.
Spike values are clipped to the top bucket, matching data.nlb.bucket_values.

Requests with zero events are excluded from the forward pass and return a zero
vector (the z-scored mean, i.e. "no information").  Running them through the
encoder would produce a fully-masked cross-attention row whose output is
backend-dependent (garbage on CPU, NaN on some CUDA kernels).

Payload contract
----------------
Each payload passed into run_batch() is a dict with keys:
    request_id : str
    events     : list[dict]   each dict has neuron_id, time_bin, value

The worker returns a parallel list of result dicts:
    request_id  : str
    behavior    : list[float]  length == config.behavior_dim
    inference_ms: float        time the model forward pass took (batch-level)
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from cortex.models.config import CortexConfig
from cortex.serve.metrics import BATCH_SIZE, GPU_MEMORY_USED, GPU_UTILIZATION, INFERENCE_LATENCY
from cortex.utils.logging import get_logger

log = get_logger(__name__)


def _detect_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_checkpoint_file(checkpoint_path: str) -> Path:
    """Accept either a .pt file or a checkpoint directory from training.checkpoint."""
    path = Path(checkpoint_path)
    if path.is_dir():
        path = path / "checkpoint.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"checkpoint not found at {checkpoint_path!r}; refusing to serve random weights. "
            "Unset CORTEX_CHECKPOINT to run with random weights deliberately."
        )
    return path


def _extract_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    """Support both checkpoint layouts produced by this repo.

    scripts/train_benchmark.py  -> {"model_state_dict": ..., "config": ...}
    training/checkpoint.py      -> {"model": ..., "optim": ..., "state": ...}
    bare torch.save(state_dict) -> the state dict itself
    """
    if isinstance(payload, dict):
        for key in ("model_state_dict", "model"):
            if key in payload and isinstance(payload[key], dict):
                return cast(dict[str, torch.Tensor], payload[key])
    return cast(dict[str, torch.Tensor], payload)


def load_model(
    config: CortexConfig,
    checkpoint_path: str | None = None,
    device: torch.device | None = None,
) -> nn.Module:
    """Load a float32 CortexModel onto device in eval mode.

    Args:
        config:          Model architecture.
        checkpoint_path: Optional .pt file or checkpoint directory.  When given,
                         it must exist and match the architecture exactly
                         (strict load); otherwise this raises.  When None the
                         model keeps its random initialisation, which is only
                         meaningful for latency benchmarking.
        device:          Target device; auto-detected when None.

    Raises:
        FileNotFoundError: checkpoint_path is set but does not exist.
        RuntimeError:      checkpoint keys/shapes do not match config.
    """
    from cortex.models.cortex import CortexModel

    if device is None:
        device = _detect_device()

    model = CortexModel(config).to(device).eval()

    if checkpoint_path:
        ckpt_file = _resolve_checkpoint_file(checkpoint_path)
        payload = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(_extract_state_dict(payload), strict=True)
        log.info("checkpoint_loaded", path=str(ckpt_file), device=str(device))
    else:
        log.warning(
            "model_random_weights",
            device=str(device),
            detail="no checkpoint configured; predictions are meaningless",
        )

    return model


class InferenceWorker:
    """Batched inference worker.

    Thread-safe: a single instance is shared across async handler coroutines.
    All calls to run_batch() serialize through the ThreadPoolExecutor (one
    model, one GPU).
    """

    def __init__(
        self,
        model: nn.Module,
        config: CortexConfig,
        device: torch.device,
        max_batch_size: int = 32,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.max_batch_size = max_batch_size

        # Single-thread executor so forward passes never overlap
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")

        # Dedicated CUDA stream for H2D copy + compute (see module docstring)
        if device.type == "cuda":
            # torch.cuda.Stream is untyped in some torch stub versions; binding
            # the class through Any avoids no-untyped-call in strict CI stubs
            # while remaining correct at runtime.
            _stream_cls: Any = torch.cuda.Stream
            self._compute_stream: torch.cuda.Stream | None = _stream_cls(device=device)
        else:
            self._compute_stream = None

        self._loaded = False
        log.info(
            "worker_init",
            device=str(device),
            max_batch_size=max_batch_size,
            cuda_streams=self._compute_stream is not None,
        )

    def warmup(self, n_iters: int = 3) -> None:
        """Run dummy batches to warm the model and trigger Triton autotune."""
        dummy = [
            {
                "request_id": f"warmup_{i}",
                "events": [{"neuron_id": 0, "time_bin": 0, "value": 0} for _ in range(64)],
            }
            for i in range(min(n_iters, self.max_batch_size))
        ]
        for _ in range(n_iters):
            self._run_batch_sync(dummy)
        self._loaded = True
        log.info("worker_warmup_complete", n_iters=n_iters)

    @property
    def ready(self) -> bool:
        return self._loaded

    async def run_batch(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Async entry point: submit batch to executor, await result."""
        if not payloads:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self._run_batch_sync, payloads)

    def validate_events(self, events: list[dict[str, Any]]) -> None:
        """Raise ValueError if any event would index outside an embedding table.

        Args:
            events: list of {neuron_id, time_bin, value} dicts for one request.
        """
        max_n, max_t = self.config.max_neurons, self.config.max_time_bins
        for i, ev in enumerate(events):
            nid, tb, val = int(ev["neuron_id"]), int(ev["time_bin"]), int(ev["value"])
            if not 0 <= nid < max_n:
                raise ValueError(f"event {i}: neuron_id={nid} outside [0, {max_n})")
            if not 0 <= tb < max_t:
                raise ValueError(f"event {i}: time_bin={tb} outside [0, {max_t})")
            if val < 0:
                raise ValueError(f"event {i}: value={val} must be >= 0")

    def _run_batch_sync(self, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Synchronous forward pass.  Called inside the ThreadPoolExecutor.

        Raises:
            ValueError: if any payload contains an out-of-range event.  The whole
                batch fails; callers should validate at the API boundary first
                (the FastAPI handlers do) so this is a last line of defence.
        """
        t0 = time.perf_counter()
        BATCH_SIZE.observe(len(payloads))

        # ── Build flat event tensors (non-empty requests only) ────────────────
        all_nids: list[int] = []
        all_tbs: list[int] = []
        all_vals: list[int] = []
        all_bidx: list[int] = []
        # row_of[i] = row of request i in the model output, or None if empty
        row_of: list[int | None] = []
        top_bucket = self.config.spike_value_buckets - 1
        n_rows = 0

        for payload in payloads:
            events = payload.get("events", [])
            self.validate_events(events)
            if not events:
                row_of.append(None)
                continue
            row = n_rows
            n_rows += 1
            row_of.append(row)
            for ev in events:
                all_nids.append(int(ev["neuron_id"]))
                all_tbs.append(int(ev["time_bin"]))
                all_vals.append(min(int(ev["value"]), top_bucket))
                all_bidx.append(row)

        behavior_dim = self.config.behavior_dim
        zeros = [0.0] * behavior_dim
        behavior: list[list[float]] = []

        if all_nids:
            behavior = self._forward(all_nids, all_tbs, all_vals, all_bidx)

        inference_ms = (time.perf_counter() - t0) * 1000
        INFERENCE_LATENCY.observe(inference_ms / 1000.0)

        results = [
            {
                "request_id": payload["request_id"],
                "behavior": behavior[row] if row is not None else zeros,
                "inference_ms": inference_ms,
            }
            for payload, row in zip(payloads, row_of, strict=True)
        ]

        log.debug(
            "batch_complete",
            batch_size=len(payloads),
            inference_ms=round(inference_ms, 2),
            n_events=len(all_nids),
        )
        return results

    def _forward(
        self,
        nids_l: list[int],
        tbs_l: list[int],
        vals_l: list[int],
        bidx_l: list[int],
    ) -> list[list[float]]:
        """Run the model on flat event lists; returns (B_nonempty, behavior_dim) as lists."""
        pin = self.device.type == "cuda"
        host = torch.tensor([nids_l, tbs_l, vals_l, bidx_l], dtype=torch.int64)
        if pin:
            host = host.pin_memory()

        stream_ctx = (
            torch.cuda.stream(self._compute_stream)
            if self._compute_stream is not None
            else nullcontext()
        )
        with stream_ctx, torch.inference_mode():
            dev = host.to(self.device, non_blocking=pin)
            out = self.model(dev[0], dev[1], dev[2], dev[3])
            behavior = out["behavior"].float()

        if self._compute_stream is not None:
            self._compute_stream.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

        if self.device.type == "cuda":
            GPU_MEMORY_USED.set(torch.cuda.memory_allocated(self.device))
            # torch.cuda.utilization() needs NVML (pynvml); absent in slim images
            with contextlib.suppress(ModuleNotFoundError, RuntimeError):
                GPU_UTILIZATION.set(float(torch.cuda.utilization(self.device)))

        return cast(list[list[float]], behavior.cpu().tolist())

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
        log.info("worker_shutdown")
