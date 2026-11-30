"""Inference worker: owns the model and runs batched forward passes.

Forward passes run on a single-thread executor, so the event loop stays
responsive and at most one batch is on the device at a time. On CUDA they use
a dedicated stream fed by pinned, non-blocking host-to-device copies. There is
no copy/compute overlap yet: the scheduler waits for each batch before forming
the next.

Payload: {"request_id": str, "events": [{"neuron_id", "time_bin", "value"}, ...]}
Result:  {"request_id": str, "behavior": [float] * behavior_dim, "inference_ms": float}
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cortex.models import CortexModel
from cortex.models.config import CortexConfig
from cortex.models.cortex import load_weights, unwrap_state_dict
from cortex.serve.metrics import BATCH_SIZE, GPU_MEMORY_USED, GPU_UTILIZATION, INFERENCE_LATENCY
from cortex.utils.device import select_device
from cortex.utils.logging import get_logger

log = get_logger(__name__)

Payload = dict[str, Any]
_LFS_POINTER = b"version https://git-lfs"  # what a clone holds until `make checkpoints`


def load_model(
    config: CortexConfig,
    checkpoint_path: str | None = None,
    device: torch.device | None = None,
) -> nn.Module:
    """Build a CortexModel in eval mode, optionally loading weights strictly.

    `checkpoint_path` may be a .pt file or a training checkpoint directory.
    If it is given it must exist: a typo must never silently serve random
    weights. Without it the model keeps its random init (latency tests only).

    Raises:
        FileNotFoundError: checkpoint_path is set but missing, or is an unfetched
            git-lfs pointer.
        RuntimeError: checkpoint does not match the architecture.
    """
    device = device or select_device()
    model = CortexModel(config).to(device).eval()
    if checkpoint_path is None:
        log.warning("model_random_weights", detail="no checkpoint; predictions are meaningless")
        return model

    path = Path(checkpoint_path)
    if path.is_dir() and not (path / "checkpoint.pt").exists() and (path / "shards").exists():
        raise ValueError(
            f"{checkpoint_path!r} is a sharded (multi-GPU) checkpoint; load it under "
            "torch.distributed with training.checkpoint.load_checkpoint, or point "
            "CORTEX_CHECKPOINT at a single-file checkpoint"
        )
    if path.is_dir():
        path = path / "checkpoint.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"checkpoint not found at {checkpoint_path!r}; refusing to serve random weights. "
            "Unset CORTEX_CHECKPOINT to run with random weights deliberately."
        )
    with path.open("rb") as f:
        if f.read(len(_LFS_POINTER)) == _LFS_POINTER:
            raise FileNotFoundError(
                f"{checkpoint_path!r} is a git-lfs pointer, not weights; run `make checkpoints`"
            )
    payload = torch.load(path, map_location=device, weights_only=False)
    load_weights(model, unwrap_state_dict(payload))
    log.info("checkpoint_loaded", path=str(path), device=str(device))
    return model


class InferenceWorker:
    """Batched inference over one model on one device."""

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
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        # torch.cuda.Stream is untyped in some stub versions; bind through Any.
        stream_cls: Any = torch.cuda.Stream
        self._stream = stream_cls(device=device) if device.type == "cuda" else None
        if self._stream is not None:  # weights were copied on the default stream
            self._stream.wait_stream(torch.cuda.current_stream(device))

    def warmup(self, n_iters: int = 3) -> None:
        """Run dummy batches so allocator growth and autotuning happen before traffic."""
        events = [{"neuron_id": 0, "time_bin": 0, "value": 0}] * 64
        dummy = [{"request_id": f"warmup_{i}", "events": events} for i in range(n_iters)]
        for _ in range(n_iters):
            self.infer(dummy)
        log.info("worker_warmup_complete", n_iters=n_iters)

    def validate_events(self, events: list[dict[str, int]]) -> None:
        """Raise ValueError if an event would index outside an embedding table.

        This is an availability guard as much as validation: on CUDA an
        out-of-range embedding index is a device-side assert that poisons the
        context for every later request.
        """
        cfg = self.config
        for i, ev in enumerate(events):
            if not 0 <= ev["neuron_id"] < cfg.max_neurons:
                raise ValueError(
                    f"event {i}: neuron_id={ev['neuron_id']} outside [0, {cfg.max_neurons})"
                )
            if not 0 <= ev["time_bin"] < cfg.max_time_bins:
                raise ValueError(
                    f"event {i}: time_bin={ev['time_bin']} outside [0, {cfg.max_time_bins})"
                )
            if ev["value"] < 0:
                raise ValueError(f"event {i}: value={ev['value']} must be >= 0")

    async def run_batch(self, payloads: list[Payload]) -> list[Payload]:
        """Run `infer` on the worker thread."""
        return await asyncio.get_running_loop().run_in_executor(
            self._executor, self.infer, payloads
        )

    def infer(self, payloads: list[Payload]) -> list[Payload]:
        """Synchronous batched forward pass.

        Requests with no events skip the model and return zeros (the z-scored
        mean): a fully masked attention row is undefined and backend-dependent.

        Raises:
            ValueError: an event is out of range (fails the whole batch; the API
                validates first, so this is a last line of defence).
        """
        t0 = time.perf_counter()
        BATCH_SIZE.observe(len(payloads))
        for p in payloads:
            self.validate_events(p["events"])

        nonempty = [i for i, p in enumerate(payloads) if p["events"]]
        outputs = self._forward([payloads[i]["events"] for i in nonempty]) if nonempty else []
        behavior = dict(zip(nonempty, outputs, strict=True))

        inference_ms = (time.perf_counter() - t0) * 1000
        INFERENCE_LATENCY.observe(inference_ms / 1000)
        zeros = [0.0] * self.config.behavior_dim
        return [
            {
                "request_id": p["request_id"],
                "behavior": behavior.get(i, zeros),
                "inference_ms": inference_ms,
            }
            for i, p in enumerate(payloads)
        ]

    def _forward(self, windows: list[list[dict[str, int]]]) -> list[list[float]]:
        """Flatten windows into event tensors, run the model, return (B, behavior_dim)."""
        top_bucket = self.config.spike_value_buckets - 1
        host = torch.tensor(
            [
                (ev["neuron_id"], ev["time_bin"], min(ev["value"], top_bucket), b)
                for b, events in enumerate(windows)
                for ev in events
            ],
            dtype=torch.int64,
        ).T.contiguous()  # (4, E): neuron_ids, time_bins, values, batch_indices

        on_cuda = self._stream is not None
        if on_cuda:
            host = host.pin_memory()
        stream = torch.cuda.stream(self._stream) if on_cuda else contextlib.nullcontext()
        with stream, torch.inference_mode():
            behavior = self.model(*host.to(self.device, non_blocking=on_cuda))["behavior"]

        if self._stream is not None:
            self._stream.synchronize()
            GPU_MEMORY_USED.set(torch.cuda.memory_allocated(self.device))
            with contextlib.suppress(ModuleNotFoundError, RuntimeError):  # NVML may be absent
                GPU_UTILIZATION.set(float(torch.cuda.utilization(self.device)))
        elif self.device.type == "mps":
            torch.mps.synchronize()

        result: list[list[float]] = behavior.float().cpu().tolist()
        return result

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
