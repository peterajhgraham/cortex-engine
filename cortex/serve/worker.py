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

Opt-in compiled path (compile_buckets, CORTEX_COMPILE): a batch is padded up to
the smallest (batch size, events per window) bucket that fits and run through
torch.compile(mode="reduce-overhead") of CortexModel.forward_padded, so on CUDA
each bucket replays one CUDA graph. Padded event slots are masked out of
cross-attention and padded rows are dropped, so no request's output depends on
the padding. Warmup compiles and records every bucket; a batch larger than every
bucket runs eager.
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn

from cortex.models import CortexModel
from cortex.models.config import CortexConfig, config_from_checkpoint
from cortex.models.cortex import load_weights, read_checkpoint, unwrap_state_dict
from cortex.serve.metrics import (
    BATCH_SIZE,
    FORWARD_PASSES,
    GPU_MEMORY_TOTAL,
    GPU_MEMORY_USED,
    INFERENCE_LATENCY,
)
from cortex.serve.schemas import SpikeEvent
from cortex.utils.device import select_device
from cortex.utils.logging import get_logger

log = get_logger(__name__)

Payload = dict[str, Any]

# Warmup window: 600 ms of 5 ms API bins over MC_Maze's 137 units, every unit
# firing once per 35 ms. All values are 1, so no token width can sum a window
# to nothing and every warmup batch runs a full forward pass.
_WARMUP_BINS, _WARMUP_NEURONS, _WARMUP_STRIDE = 120, 137, 7

# Tokens per batch the fused tokenizer kernel is tuned for at warmup: Triton times every
# configuration again (about a second) for each new power of two, so a size first met in
# live traffic would stall it. 2**14 covers 32 windows of up to 512 tokens.
_KERNEL_WARMUP_EVENTS = tuple(2**k for k in range(15))

# Smallest event bucket of the compiled path: shorter windows all pad to it.
_MIN_EVENT_BUCKET = 32


class CompileBuckets(NamedTuple):
    """Padded shapes the compiled forward is specialised to, each sorted ascending."""

    batch: tuple[int, ...]  # requests per batch
    events: tuple[int, ...]  # tokens per window, after normalize_events

    @classmethod
    def up_to(cls, max_batch: int, max_events: int) -> CompileBuckets:
        """Powers of two up to each limit, plus the limit itself."""
        return cls(
            _doubling(1, max_batch), _doubling(min(_MIN_EVENT_BUCKET, max_events), max_events)
        )


def _doubling(start: int, limit: int) -> tuple[int, ...]:
    """start, 2 * start, 4 * start, ... below limit, then limit."""
    if limit < 1:
        raise ValueError(f"bucket limits must be >= 1, got {limit}")
    out: list[int] = []
    while start < limit:
        out.append(start)
        start *= 2
    return (*out, limit)


def _fit(buckets: tuple[int, ...], n: int) -> int | None:
    """Smallest bucket >= n, or None if n exceeds them all."""
    i = bisect.bisect_left(buckets, n)
    return buckets[i] if i < len(buckets) else None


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


def normalize_events(events: list[SpikeEvent], factor: int) -> Tensor:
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
        compile_buckets: CompileBuckets | None = None,
    ) -> None:
        """compile_buckets turns on the compiled path (module docstring); None is eager.

        Raises:
            ValueError: time_rebin < 1, or compile_buckets with config.use_kernels
                (Inductor fuses the embedding lookups itself).
            TypeError: compile_buckets with a model that is not a CortexModel.
        """
        if time_rebin < 1:
            raise ValueError(f"time_rebin must be >= 1, got {time_rebin}")
        self.model = model
        self.config = config
        self.device = device
        self.time_rebin = time_rebin  # native API bins per model token
        self.compile_buckets = compile_buckets
        self._compiled: Callable[[Tensor], Tensor] | None = None
        if compile_buckets is not None:
            self._compiled = _compile_padded(model, config, compile_buckets)
        # Every forward pass runs here: CUDA graph trees are per thread, so the
        # graphs warmup records are only replayed on the thread that recorded them.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inference")
        # torch.cuda.Stream is untyped in some stub versions; bind through Any.
        stream_cls: Any = torch.cuda.Stream
        self._stream = stream_cls(device=device) if device.type == "cuda" else None
        if self._stream is not None:  # weights were copied on the default stream
            self._stream.wait_stream(torch.cuda.current_stream(device))
            GPU_MEMORY_TOTAL.set(torch.cuda.get_device_properties(device).total_memory)

    def warmup(self, n_iters: int = 3) -> None:
        """Run full forward passes so CUDA init, allocator growth and autotuning
        happen before /ready turns true. With compile_buckets, first compile and
        record every bucket (at least 3 passes each: CUDA graph trees warm up,
        record, then replay)."""
        self._executor.submit(self._warmup, n_iters).result()

    def _warmup(self, n_iters: int) -> None:
        if self.compile_buckets is not None:
            t0 = time.perf_counter()
            cfg = self.config
            for n_batch in self.compile_buckets.batch:
                for n_events in self.compile_buckets.events:
                    slots = torch.arange(n_events)
                    host = torch.stack(
                        (
                            slots % cfg.max_neurons,
                            slots % cfg.max_time_bins,
                            torch.ones_like(slots),
                            torch.ones_like(slots),
                        )
                    )[:, None].repeat(1, n_batch, 1)
                    for _ in range(max(n_iters, 3)):
                        self._run(host, compiled=True)
            log.info(
                "worker_compile_warmup_complete",
                batch_buckets=self.compile_buckets.batch,
                event_buckets=self.compile_buckets.events,
                seconds=round(time.perf_counter() - t0, 1),
            )
        n_bins = min(_WARMUP_BINS, self.config.max_time_bins * self.time_rebin)
        n_neurons = min(_WARMUP_NEURONS, self.config.max_neurons)
        events: list[SpikeEvent] = [
            {"neuron_id": n, "time_bin": t, "value": 1}
            for t in range(n_bins)
            for n in range(t % _WARMUP_STRIDE, n_neurons, _WARMUP_STRIDE)
        ]
        if self.config.use_kernels:
            for n_events in _KERNEL_WARMUP_EVENTS:
                slots = torch.arange(n_events)
                ones = torch.ones_like(slots)
                ids = (slots % self.config.max_neurons, slots % self.config.max_time_bins)
                self._run(torch.stack((*ids, ones, torch.zeros_like(slots))), compiled=False)
        dummy = [{"request_id": f"warmup_{i}", "events": events} for i in range(n_iters)]
        for _ in range(n_iters):
            self.infer(dummy)
        log.info("worker_warmup_complete", n_iters=n_iters, events_per_request=len(events))

    def validate_events(self, events: list[SpikeEvent]) -> None:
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
        sizes = [w.shape[1] for w in windows]
        counts = torch.tensor(sizes)
        batch_indices = torch.repeat_interleave(torch.arange(len(windows)), counts)

        shape = self._padded_shape(len(windows), max(sizes))
        if shape is None:
            # (4, E): neuron_ids, time_bins, values, batch_indices (batch-sorted)
            host = torch.cat((tokens, batch_indices[None]))
        else:
            # (4, B, E): neuron_ids, time_bins, values, mask. Padding is index 0,
            # masked out; each padded row gets one valid slot so it is not NaN.
            host = tokens.new_zeros(4, *shape)
            cols = torch.arange(tokens.shape[1]) - (torch.cumsum(counts, 0) - counts)[batch_indices]
            host[:3, batch_indices, cols] = tokens
            host[3, batch_indices, cols] = 1
            host[3, len(windows) :, 0] = 1
        behavior = self._run(host, compiled=shape is not None)
        result: list[list[float]] = behavior[: len(windows)].float().cpu().tolist()
        return result

    def _padded_shape(self, batch: int, events: int) -> tuple[int, int] | None:
        """The compile bucket for a batch, or None to run eager."""
        if self.compile_buckets is None:
            return None
        padded_batch = _fit(self.compile_buckets.batch, batch)
        padded_events = _fit(self.compile_buckets.events, events)
        if padded_batch is None or padded_events is None:
            return None
        return padded_batch, padded_events

    def _run(self, host: Tensor, compiled: bool) -> Tensor:
        """Packed host tensor -> (B, behavior_dim) behaviour, synchronised, on the device."""
        on_cuda = self._stream is not None
        if on_cuda:
            host = host.pin_memory()
        stream = torch.cuda.stream(self._stream) if on_cuda else contextlib.nullcontext()
        with stream, torch.inference_mode():
            dev = host.to(self.device, non_blocking=on_cuda)
            if compiled and self._compiled is not None:  # always set when compiled
                # One inference step per call: the previous step's graph outputs
                # were copied to the host already, so their memory can be reused.
                torch.compiler.cudagraph_mark_step_begin()  # type: ignore[no-untyped-call]
                behavior = self._compiled(dev)
            else:
                behavior = self.model(*dev)["behavior"]
        FORWARD_PASSES.labels(path="compiled" if compiled else "eager").inc()

        if self._stream is not None:
            self._stream.synchronize()
            # Allocator bookkeeping, no driver call. Utilisation needs NVML and
            # is sampled off the request path (app.sample_gpu_utilization).
            GPU_MEMORY_USED.set(torch.cuda.memory_allocated(self.device))
        elif self.device.type == "mps":
            torch.mps.synchronize()
        return behavior

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)


def _compile_padded(
    model: nn.Module, config: CortexConfig, buckets: CompileBuckets
) -> Callable[[Tensor], Tensor]:
    """torch.compile(mode="reduce-overhead") of forward_padded on a packed (4, B, E) tensor."""
    if config.use_kernels:
        raise ValueError("compile_buckets and use_kernels are exclusive")
    if not isinstance(model, CortexModel):
        raise TypeError(f"compile_buckets needs a CortexModel, got {type(model).__name__}")

    def padded(packed: Tensor) -> Tensor:
        return model.forward_padded(packed[0], packed[1], packed[2], packed[3].bool())

    from torch._inductor import config as inductor_config  # heavy: compiled path only

    # One CUDA graph per bucket is the intent; silence the "too many graphs" warning.
    n_graphs = len(buckets.batch) * len(buckets.events)
    triton_config: Any = inductor_config.triton
    limit = triton_config.cudagraph_dynamic_shape_warn_limit
    if limit is not None and limit < n_graphs:
        triton_config.cudagraph_dynamic_shape_warn_limit = n_graphs
    compiled: Callable[[Tensor], Tensor] = torch.compile(padded, mode="reduce-overhead")
    return compiled
