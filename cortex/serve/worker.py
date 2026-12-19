"""Inference worker: owns the model and runs batched forward passes.

Forward passes run on a single-thread executor, so the event loop stays
responsive and at most one batch is on the device at a time. On CUDA they use
a dedicated stream fed by pinned, non-blocking host-to-device copies. There is
no copy/compute overlap yet: the scheduler waits for each batch before forming
the next.

Payload: {"request_id": str, "events": [{"neuron_id", "time_bin", "value"}, ...]}
Requests always use the API's native time bins. A checkpoint trained on coarser
tokens (its protocol's token_bin_ms) gets each window re-binned the way training
did it: raw counts summed per (neuron, coarse bin), then clipped to the top value
bucket (cortex.data.nlb.rebin + events_from_bin_matrix).
Result:  {"request_id": str, "behavior": [float] * behavior_dim, "inference_ms": float}
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch import nn

from cortex.models import CortexModel
from cortex.models.config import CortexConfig, config_from_checkpoint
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

    See load_model_with_protocol, which also returns the checkpoint's training
    protocol; this drops it.
    """
    return load_model_with_protocol(config, checkpoint_path, device).model


class LoadedModel(NamedTuple):
    """A served model, the architecture it was built with, and its training protocol."""

    model: nn.Module
    config: CortexConfig
    protocol: dict[str, Any]


def load_model_with_protocol(
    config: CortexConfig,
    checkpoint_path: str | None = None,
    device: torch.device | None = None,
) -> LoadedModel:
    """Build a CortexModel in eval mode; return it with its config and training protocol.

    `config` is the size preset. A checkpoint that stores its own CortexConfig
    (train_benchmark does) is built from that instead, so a checkpoint trained
    with a non-preset architecture (e.g. --num-latents) serves as trained; the
    preset is the fallback for checkpoints without one. The protocol is the
    dict saved next to the weights (window, token_bin_ms, ...); it is empty for
    random weights and for checkpoints that carry none.

    `checkpoint_path` may be a .pt file or a training checkpoint directory.
    If it is given it must exist: a typo must never silently serve random
    weights. Without it the model keeps its random init (latency tests only).

    Raises:
        FileNotFoundError: checkpoint_path is set but missing, or is an unfetched
            git-lfs pointer.
        RuntimeError: checkpoint does not match the architecture.
    """
    device = device or select_device()
    if checkpoint_path is None:
        log.warning("model_random_weights", detail="no checkpoint; predictions are meaningless")
        return LoadedModel(CortexModel(config).to(device).eval(), config, {})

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
    meta = payload if isinstance(payload, dict) else {}
    stored = meta.get("config")
    if stored is not None:
        built = config_from_checkpoint(stored, default=config)
        preset, ckpt = config.model_dump(), built.model_dump()
        # Expected for recipes that resize the preset (e.g. `make train-xs`):
        # the checkpoint's architecture wins, so log what differs.
        changed = {
            k: {"preset": preset[k], "checkpoint": v}
            for k, v in ckpt.items()
            if k != "use_kernels" and preset[k] != v
        }
        if changed:
            log.info("checkpoint_config_differs_from_preset", changed=changed)
        config = built.model_copy(update={"use_kernels": config.use_kernels})
    model = CortexModel(config).to(device).eval()
    load_weights(model, unwrap_state_dict(payload))
    protocol = meta.get("protocol")
    log.info("checkpoint_loaded", path=str(path), device=str(device), protocol=protocol)
    return LoadedModel(model, config, dict(protocol or {}))


def rebin_factor(protocol: dict[str, Any], input_bin_ms: int) -> int:
    """Native API time bins per model token for a checkpoint's protocol.

    Raises:
        ValueError: the checkpoint's token width is not a multiple of the API bin.
    """
    token_bin_ms = int(protocol.get("token_bin_ms") or input_bin_ms)
    if token_bin_ms % input_bin_ms:
        raise ValueError(
            f"checkpoint token_bin_ms={token_bin_ms} is not a multiple of the "
            f"API's input bin ({input_bin_ms} ms)"
        )
    return token_bin_ms // input_bin_ms


def rebin_events(events: list[dict[str, int]], factor: int) -> list[dict[str, int]]:
    """Coarsen native-bin events by `factor`: sum raw values per (neuron, coarse bin).

    Values are summed before any clipping, matching nlb.rebin on the count
    matrix. Zero-valued events are dropped, as training only emits nonzero bins.
    Output is sorted by (time_bin, neuron_id).
    """
    if factor == 1:
        return events
    summed: defaultdict[tuple[int, int], int] = defaultdict(int)
    for ev in events:
        summed[(ev["time_bin"] // factor, ev["neuron_id"])] += ev["value"]
    return [
        {"neuron_id": n, "time_bin": t, "value": v} for (t, n), v in sorted(summed.items()) if v > 0
    ]


class InferenceWorker:
    """Batched inference over one model on one device."""

    def __init__(
        self,
        model: nn.Module,
        config: CortexConfig,
        device: torch.device,
        max_batch_size: int = 32,
        time_rebin: int = 1,
    ) -> None:
        if time_rebin < 1:
            raise ValueError(f"time_rebin must be >= 1, got {time_rebin}")
        self.model = model
        self.config = config
        self.device = device
        self.max_batch_size = max_batch_size
        self.time_rebin = time_rebin  # native API bins per model token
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
            limit = cfg.max_time_bins * self.time_rebin  # in native bins
            if not 0 <= ev["time_bin"] < limit:
                raise ValueError(f"event {i}: time_bin={ev['time_bin']} outside [0, {limit})")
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

        windows = [rebin_events(p["events"], self.time_rebin) for p in payloads]
        nonempty = [i for i, w in enumerate(windows) if w]
        outputs = self._forward([windows[i] for i in nonempty]) if nonempty else []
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
