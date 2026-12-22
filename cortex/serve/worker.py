"""Inference worker: owns the model and runs batched forward passes.

Forward passes run on a single-thread executor, so the event loop stays
responsive and at most one batch is on the device at a time. On CUDA they use
a dedicated stream fed by pinned, non-blocking host-to-device copies. There is
no copy/compute overlap yet: the scheduler waits for each batch before forming
the next.

Payload: {"request_id": str, "events": [{"neuron_id", "time_bin", "value"}, ...]}
Requests always use the API's native time bins. Every window is normalised the
way training builds tokens (cortex.data.nlb.rebin + events_from_bin_matrix):
raw values summed per (neuron, model-token bin), zero sums dropped, then
clipped to the top value bucket. That holds for every token width, including
checkpoints whose token is the API bin, so duplicate or zero-valued events never
reach the model as tokens training could not have produced.
Result:  {"request_id": str, "behavior": [float] * behavior_dim, "inference_ms": float}

Event ranges are validated by the API (validate_events) before a request is
queued; the worker trusts its payloads.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

from cortex.models import CortexModel
from cortex.models.config import CortexConfig, config_from_checkpoint
from cortex.models.cortex import load_weights, read_checkpoint, unwrap_state_dict
from cortex.serve.metrics import BATCH_SIZE, GPU_MEMORY_TOTAL, GPU_MEMORY_USED, INFERENCE_LATENCY
from cortex.utils.device import select_device
from cortex.utils.logging import get_logger

log = get_logger(__name__)

Payload = dict[str, Any]

# Warmup window: 600 ms of 5 ms API bins over MC_Maze's 137 units, every unit
# firing once per 35 ms. All values are 1, so no token width can sum a window
# to nothing and every warmup batch runs a full forward pass.
_WARMUP_BINS, _WARMUP_NEURONS, _WARMUP_STRIDE = 120, 137, 7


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

    `config` is the size preset; its use_kernels is kept whatever the checkpoint
    says (it is a serving choice, not part of the architecture). A checkpoint
    that stores its own CortexConfig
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
        ValueError: checkpoint_path is a sharded (multi-GPU) checkpoint directory.
        RuntimeError: checkpoint does not match the architecture.
    """
    device = device or select_device()
    if checkpoint_path is None:
        log.warning("model_random_weights", detail="no checkpoint; predictions are meaningless")
        return LoadedModel(CortexModel(config).to(device).eval(), config, {})

    try:
        payload = read_checkpoint(checkpoint_path, map_location=device)
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"{e}; refusing to serve random weights. "
            "Unset CORTEX_CHECKPOINT to run with random weights deliberately."
        ) from e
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
    log.info("checkpoint_loaded", path=str(checkpoint_path), device=str(device), protocol=protocol)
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


def normalize_events(events: list[dict[str, int]], factor: int) -> Tensor:
    """Native-bin events -> the window's tokens as int64 rows (neuron_ids, time_bins, values).

    Raw values are summed per (neuron, time_bin // factor) before any clipping,
    matching nlb.rebin on the count matrix; zero sums are dropped, as training
    only emits nonzero bins. Columns are sorted by (time_bin, neuron_id), the
    order events_from_bin_matrix produces. Values are not clipped here.
    """
    if not events:
        return torch.empty((3, 0), dtype=torch.int64)
    raw = torch.tensor(
        [(ev["neuron_id"], ev["time_bin"], ev["value"]) for ev in events], dtype=torch.int64
    )
    neuron, coarse = raw[:, 0], raw[:, 1] // factor
    stride = int(neuron.max()) + 1
    # unique() sorts the time-major key, which gives the (time_bin, neuron_id) order.
    keys, slot = torch.unique(coarse * stride + neuron, return_inverse=True)
    summed = torch.zeros(len(keys), dtype=torch.int64).index_add_(0, slot, raw[:, 2])
    keep = summed > 0
    keys = keys[keep]
    return torch.stack((keys % stride, keys // stride, summed[keep]))


class InferenceWorker:
    """Batched inference over one model on one device."""

    def __init__(
        self,
        model: nn.Module,
        config: CortexConfig,
        device: torch.device,
        time_rebin: int = 1,
    ) -> None:
        if time_rebin < 1:
            raise ValueError(f"time_rebin must be >= 1, got {time_rebin}")
        self.model = model
        self.config = config
        self.device = device
        self.time_rebin = time_rebin  # native API bins per model token
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        # torch.cuda.Stream is untyped in some stub versions; bind through Any.
        stream_cls: Any = torch.cuda.Stream
        self._stream = stream_cls(device=device) if device.type == "cuda" else None
        if self._stream is not None:  # weights were copied on the default stream
            self._stream.wait_stream(torch.cuda.current_stream(device))
            GPU_MEMORY_TOTAL.set(torch.cuda.get_device_properties(device).total_memory)

    def warmup(self, n_iters: int = 3) -> None:
        """Run full forward passes so CUDA init, allocator growth and autotuning
        happen before /ready turns true."""
        n_bins = min(_WARMUP_BINS, self.config.max_time_bins * self.time_rebin)
        n_neurons = min(_WARMUP_NEURONS, self.config.max_neurons)
        events = [
            {"neuron_id": n, "time_bin": t, "value": 1}
            for t in range(n_bins)
            for n in range(t % _WARMUP_STRIDE, n_neurons, _WARMUP_STRIDE)
        ]
        dummy = [{"request_id": f"warmup_{i}", "events": events} for i in range(n_iters)]
        for _ in range(n_iters):
            self.infer(dummy)
        log.info("worker_warmup_complete", n_iters=n_iters, events_per_request=len(events))

    def validate_events(self, events: list[dict[str, int]]) -> None:
        """Raise ValueError if an event would index outside an embedding table.

        The API calls this before queueing a request. It is an availability
        guard as much as validation: on CUDA an out-of-range embedding index is
        a device-side assert that poisons the context for every later request.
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

        Requests with no nonzero events skip the model and return zeros (the
        z-scored mean): a fully masked attention row is undefined and
        backend-dependent. Payloads must already be validated (validate_events).
        """
        t0 = time.perf_counter()
        BATCH_SIZE.observe(len(payloads))
        windows = [normalize_events(p["events"], self.time_rebin) for p in payloads]
        nonempty = [i for i, w in enumerate(windows) if w.shape[1]]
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

    def _forward(self, windows: list[Tensor]) -> list[list[float]]:
        """Run the model on non-empty normalised windows; return (B, behavior_dim)."""
        tokens = torch.cat(windows, dim=1)
        tokens[2].clamp_(max=self.config.spike_value_buckets - 1)
        batch_indices = torch.repeat_interleave(
            torch.arange(len(windows)), torch.tensor([w.shape[1] for w in windows])
        )
        # (4, E): neuron_ids, time_bins, values, batch_indices (batch-sorted)
        host = torch.cat((tokens, batch_indices[None]))

        on_cuda = self._stream is not None
        if on_cuda:
            host = host.pin_memory()
        stream = torch.cuda.stream(self._stream) if on_cuda else contextlib.nullcontext()
        with stream, torch.inference_mode():
            behavior = self.model(*host.to(self.device, non_blocking=on_cuda))["behavior"]

        if self._stream is not None:
            self._stream.synchronize()
            # Allocator bookkeeping, no driver call. Utilisation needs NVML and
            # is sampled off the request path (app.sample_gpu_utilization).
            GPU_MEMORY_USED.set(torch.cuda.memory_allocated(self.device))
        elif self.device.type == "mps":
            torch.mps.synchronize()

        result: list[list[float]] = behavior.float().cpu().tolist()
        return result

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
