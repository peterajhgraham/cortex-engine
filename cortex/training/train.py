"""FSDP2 training loop for all Cortex sizes.

One code path: a single process trains the bare model; under torchrun each
self-attention block and the root are wrapped with `fully_shard`. Precision
(`training_precision`, recorded in every train JSON):

- "fsdp-bf16": under torchrun with world size > 1, FSDP's MixedPrecisionPolicy
  (bf16 params, fp32 reductions).
- "bf16-autocast": a single CUDA process; forward and loss run under bf16
  autocast, while backward, the optimizer and the master weights stay fp32
  (bf16 has fp32's exponent range, so there is no GradScaler). Eval is fp32.
- "fp32": everything else, including every CPU and MPS run, whatever
  `runtime.mixed_precision` says.

`run_training_loop` is the only supervised training loop: the Hydra entry point
below (sliding windows) and `scripts/train_benchmark.py` (trial-aligned windows,
`make train-xs`) both call it. Checkpoints are chosen on a holdout split; val is
scored at every eval for the log but never used to choose anything.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.optim.swa_utils import AveragedModel

from cortex.data.nlb import EVENT_KEYS, build_dataloaders
from cortex.models import CortexConfig, CortexModel
from cortex.training.checkpoint import save_checkpoint
from cortex.training.eval import evaluate
from cortex.utils.device import hardware_name, select_device
from cortex.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


@dataclass
class TrainState:
    """Mutable training state, saved in every checkpoint. `step` counts optimizer steps."""

    step: int
    epoch: int
    best_holdout_r2: float


@dataclass
class TrainResult:
    """What run_training_loop measured.

    `best_*` describe the step chosen on the holdout (without a holdout, the
    last eval). `best_state` is that step's full, unsharded state dict, kept
    only when asked for (on rank 0 under torch.distributed; empty elsewhere).
    A `loss_log` entry holds the last micro-batch's loss and components, not
    the mean over grad_accum_steps micro-batches. `step_ms` times each
    optimizer step from the moment its first micro-batch has been loaded, so it
    excludes that load and includes loading the others.
    """

    loss_log: list[dict[str, float]] = field(default_factory=list)
    eval_log: list[dict[str, float | None]] = field(default_factory=list)
    step_ms: list[float] = field(default_factory=list)
    best_step: int = 0
    best_holdout_r2: float | None = None
    best_val_r2: float = float("nan")
    best_state: dict[str, torch.Tensor] | None = None


def setup_distributed() -> tuple[int, int, int]:
    """Init torch.distributed under torchrun; returns (rank, local_rank, world_size)."""
    if "RANK" not in os.environ:
        return 0, 0, 1
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return dist.get_rank(), local_rank, dist.get_world_size()


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def build_model(model_cfg: DictConfig) -> CortexModel:
    """Build a CortexModel from a Hydra/Omega model config."""
    config = CortexConfig(**cast(dict[str, Any], OmegaConf.to_container(model_cfg, resolve=True)))
    return CortexModel(config)


def training_precision(*, mixed_precision: bool, device: torch.device, world_size: int) -> str:
    """Which precision a run trains in: "fsdp-bf16", "bf16-autocast" or "fp32".

    Autocast is never stacked on FSDP's MixedPrecisionPolicy: with world size
    > 1 the policy is the one bf16 mechanism.
    """
    if not mixed_precision:
        return "fp32"
    if world_size > 1:
        return "fsdp-bf16"
    return "bf16-autocast" if device.type == "cuda" else "fp32"


def maybe_wrap_fsdp(model: nn.Module, *, enable_mixed_precision: bool) -> nn.Module:
    """FSDP2-wrap each self-attention block, then the root; no-op without a process group.

    Blocks first so the root's forward all-gathers block by block rather than
    the whole model at once.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return model
    # An explicit mesh on the parameters' device: the default mesh guesses the
    # accelerator, which on macOS is MPS even for a CPU/gloo run.
    device_type = next(model.parameters()).device.type
    kwargs: dict[str, Any] = {
        "mesh": init_device_mesh(device_type, (dist.get_world_size(),)),
    }
    if enable_mixed_precision:
        kwargs["mp_policy"] = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        )
    if isinstance(model, CortexModel):
        for block in model.encoder.self_attn_blocks:
            fully_shard(block, **kwargs)
    fully_shard(model, **kwargs)
    return model


def build_optimizer(model: nn.Module, training_cfg: DictConfig) -> torch.optim.Optimizer:
    """AdamW with lr / weight_decay / betas from the training config."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=training_cfg.lr,
        weight_decay=training_cfg.weight_decay,
        betas=tuple(training_cfg.betas),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Linear warmup → cosine decay to 0 over [warmup_steps, max_steps]."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _rand(
    shape: torch.Size, generator: torch.Generator | None, device: torch.device
) -> torch.Tensor:
    """U[0, 1) draws on `device`, made on the generator's own device.

    PyTorch requires a generator to live on the device it draws on, and the
    callers seed CPU generators while their batches may already be on CUDA or
    MPS. On CPU this is the plain torch.rand draw.
    """
    on = device if generator is None else generator.device
    return torch.rand(shape, generator=generator, device=on).to(device)


def _randint(
    high: int, shape: torch.Size, generator: torch.Generator | None, device: torch.device
) -> torch.Tensor:
    """Integers in [0, high) on `device`, made on the generator's own device (see _rand)."""
    on = device if generator is None else generator.device
    return torch.randint(0, high, shape, generator=generator, device=on).to(device)


def _keep_one_per_row(keep: torch.Tensor, bidx: torch.Tensor) -> torch.Tensor:
    """Force-keep the first event of any batch element that would otherwise lose all of them."""
    first = torch.ones_like(keep)
    first[1:] = bidx[1:] != bidx[:-1]
    kept = torch.zeros(int(bidx.max()) + 1, dtype=torch.long, device=bidx.device)
    kept.index_add_(0, bidx, keep.long())
    return keep | (first & (kept[bidx] == 0))


def drop_events(
    batch: dict[str, torch.Tensor], p: float, generator: torch.Generator | None = None
) -> dict[str, torch.Tensor]:
    """Augmentation: drop each spike event with probability p (training only).

    Every batch element keeps at least one event, so the batch size the model
    infers from batch_indices never changes. Non-event keys pass through.

    Args:
        batch: collate_events output; event tensors are (E,), batch_indices sorted
        p:     drop probability in [0, 1)
    """
    if p <= 0:
        return batch
    bidx = batch["batch_indices"]
    keep = _rand(bidx.shape, generator, bidx.device) >= p
    keep = _keep_one_per_row(keep, bidx)
    return {k: (v[keep] if k in EVENT_KEYS else v) for k, v in batch.items()}


def mask_spikes(
    batch: dict[str, torch.Tensor], frac: float, generator: torch.Generator | None = None
) -> tuple[dict[str, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    """Masked-spike objective: hide `frac` of the events and ask for them back.

    Returns (visible batch, queries, targets). Queries are the hidden events
    (target: their value bucket) plus as many random empty (neuron, time)
    positions in the same windows (target: bucket 0), so the model must learn
    where spikes are absent as well as present. Queries are batch-sorted.

    With a `unit_range` (B, 2) entry (multi-session batches), empty queries are
    drawn from each window's own session's units, never from units another
    session recorded.
    """
    n, t, v, b = (batch[k] for k in EVENT_KEYS)
    hide = _rand(b.shape, generator, b.device) < frac
    visible = _keep_one_per_row(~hide, b)
    hide = ~visible

    # Empty positions: one per hidden event, in the same window, not on any event.
    n_max, t_max = int(n.max()) + 1, int(t.max()) + 1
    eb = b[hide]
    if "unit_range" in batch:
        lo, hi = batch["unit_range"][eb].unbind(-1)
        u = _rand(eb.shape, generator, b.device)
        en = lo + (u * (hi - lo)).long().clamp(max=(hi - lo - 1).clamp(min=0))
        n_max = max(n_max, int(batch["unit_range"][:, 1].max()))
    else:
        en = _randint(n_max, eb.shape, generator, b.device)
    et = _randint(t_max, eb.shape, generator, b.device)
    occupied = torch.isin((eb * n_max + en) * t_max + et, (b * n_max + n) * t_max + t)
    eb, en, et = eb[~occupied], en[~occupied], et[~occupied]

    qb = torch.cat([b[hide], eb])
    order = torch.argsort(qb, stable=True)
    queries = (torch.cat([n[hide], en])[order], torch.cat([t[hide], et])[order], qb[order])
    targets = torch.cat([v[hide], torch.zeros_like(eb)])[order]
    out = {k: (val[visible] if k in EVENT_KEYS else val) for k, val in batch.items()}
    return out, queries, targets


def compute_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    behavior_weight: float,
    masked_spike_weight: float,
    mask_frac: float = 0.15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """behavior_weight * velocity MSE + masked_spike_weight * masked-spike CE.

    The masked-spike term needs the model's masked_spike_head (config
    use_masked_spike_head) and a positive weight; otherwise only the behavior
    term runs. behavior_weight=0 with masked_spike_weight>0 is pure
    self-supervised pretraining. A batch with "step_behavior" (data.train_step_targets)
    trains the readout at every time bin instead of the last one only.
    Returns (loss, {component: detached scalar}); the components stay tensors so
    that only steps that log them pay the device sync of .item().
    """
    queries = targets = None
    if masked_spike_weight > 0 and getattr(model, "masked_spike_head", None) is not None:
        batch, queries, targets = mask_spikes(batch, mask_frac, generator)
    per_step = {"steps": True} if "step_behavior" in batch else {}
    out = model(*(batch[k] for k in EVENT_KEYS), queries=queries, **per_step)

    components: dict[str, torch.Tensor] = {}
    total = torch.zeros((), device=out["behavior"].device)
    if behavior_weight > 0 and "behavior_mask" in batch:
        # Multi-session windows without a velocity target contribute nothing.
        keep = batch["behavior_mask"]
        sq = (out["behavior"] - batch["behavior"]).pow(2).mean(-1)
        behavior_loss = (sq * keep).sum() / keep.sum().clamp(min=1)
        total = total + behavior_weight * behavior_loss
        components["behavior_loss"] = behavior_loss.detach()
    elif behavior_weight > 0 and per_step:
        # Dense targets: every labelled step of the window counts the same.
        keep = batch["step_mask"]
        sq = (out["behavior_steps"] - batch["step_behavior"]).pow(2).mean(-1)
        behavior_loss = (sq * keep).sum() / keep.sum()
        total = total + behavior_weight * behavior_loss
        components["behavior_loss"] = behavior_loss.detach()
    elif behavior_weight > 0:
        behavior_loss = nn.functional.mse_loss(out["behavior"], batch["behavior"])
        total = total + behavior_weight * behavior_loss
        components["behavior_loss"] = behavior_loss.detach()
    if targets is not None:
        spike_loss = nn.functional.cross_entropy(out["spike_logits"], targets)
        total = total + masked_spike_weight * spike_loss
        components["masked_spike_loss"] = spike_loss.detach()
    return total, components


@hydra.main(config_path="../../configs", config_name="cortex_s", version_base="1.3")
def main(cfg: DictConfig) -> None:
    rank, local_rank, world_size = setup_distributed()
    configure_logging(level=cfg.runtime.log_level, json=cfg.runtime.log_json)
    # Every rank builds the same initial weights: fully_shard keeps each rank's
    # slice of its own init and broadcasts nothing, so this makes the sharded
    # model the one a single process would build with this seed.
    torch.manual_seed(cfg.seed)

    device = select_device(preference=cfg.runtime.device, local_rank=local_rank)
    precision = training_precision(
        mixed_precision=cfg.runtime.mixed_precision, device=device, world_size=world_size
    )

    if is_main_process():
        log.info(
            "training_start",
            world_size=world_size,
            device=str(device),
            precision=precision,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # Model + FSDP
    model: nn.Module = build_model(cfg.model).to(device)
    model = maybe_wrap_fsdp(model, enable_mixed_precision=precision == "fsdp-bf16")
    if rank:
        # Dropout and masking draws differ per rank; rank 0 keeps the stream
        # of a single-process run.
        torch.manual_seed(cfg.seed + rank)
    if cfg.runtime.compile:
        model = cast(nn.Module, torch.compile(model))

    # Data
    train_loader, holdout_loader, val_loader = build_dataloaders(
        cfg.data, world_size=world_size, rank=rank, seed=cfg.seed
    )

    # Optim + schedule
    optimizer = build_optimizer(model, cfg.training)
    scheduler = build_scheduler(optimizer, cfg.training.warmup_steps, cfg.training.max_steps)

    # W&B
    wandb_run: Any = None
    if is_main_process() and cfg.runtime.wandb_enabled:
        wandb_run = _init_wandb(cfg)

    state = TrainState(step=0, epoch=0, best_holdout_r2=float("-inf"))
    checkpoint_dir = Path(cfg.runtime.checkpoint_dir) / cfg.experiment_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = run_training_loop(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=train_loader,
            # score_val=false keeps val unread (holdout screens); the eval
            # scripts then score the selected checkpoint on val once.
            val_loader=val_loader if cfg.training.get("score_val", True) else None,
            cfg=cfg,
            state=state,
            device=device,
            checkpoint_dir=checkpoint_dir,
            wandb_run=wandb_run,
            holdout_loader=holdout_loader,
            keep_best_state=True,
            bf16_autocast=precision == "bf16-autocast",
        )
        if is_main_process():
            _save_selected(checkpoint_dir, cfg, result, device, world_size, precision)
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


def run_training_loop(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    train_loader: Any,
    val_loader: Any,
    cfg: DictConfig,
    state: TrainState,
    device: torch.device,
    checkpoint_dir: Path | None,
    wandb_run: Any,
    holdout_loader: Any = None,
    generator: torch.Generator | None = None,
    ema: AveragedModel | None = None,
    keep_best_state: bool = False,
    bf16_autocast: bool = False,
) -> TrainResult:
    """Train for cfg.training.max_steps optimizer steps of grad_accum_steps micro-batches.

    Evaluates every `eval_every` steps and at the last step: holdout R² (used
    for selection) and val R² (logged only; skipped with val_loader=None,
    which main() passes for training.score_val=false). Without a holdout loader every
    eval counts as the selected one, so the last step wins. Optional keys in
    cfg.training: `log_every` (50), `event_dropout` (0), `masked_spike_fraction`
    (0.15). `checkpoint_dir=None` skips the sharded checkpoints. With `ema`,
    the averaged weights are the ones scored, kept and saved as "best".
    `bf16_autocast` runs forward and loss under CUDA bf16 autocast (single
    process only); backward, the optimizer step and eval stay fp32.

    Raises:
        ValueError: bf16_autocast on a non-CUDA device or under FSDP with world
            size > 1 (use MixedPrecisionPolicy there).
        RuntimeError: keep_best_state is set but no eval was selected (the
            holdout R² was NaN at every eval), so there are no weights to keep.
    """
    if bf16_autocast and device.type != "cuda":
        raise ValueError(f"bf16 autocast needs a CUDA device, got {device}")
    if bf16_autocast and dist.is_initialized() and dist.get_world_size() > 1:
        raise ValueError("bf16 autocast is single-process; FSDP uses MixedPrecisionPolicy")
    t = cfg.training
    log_every = t.get("log_every", 50)
    event_dropout = t.get("event_dropout", 0.0)
    scored = model if ema is None else ema.module
    result = TrainResult()
    micro_batches = 0
    t0 = time.time()
    while state.step < t.max_steps:
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(state.epoch)
        for batch in train_loader:
            if micro_batches % t.grad_accum_steps == 0:
                t0 = time.time()
            model.train()
            batch = {
                k: v.to(device) for k, v in drop_events(batch, event_dropout, generator).items()
            }
            with torch.autocast("cuda", dtype=torch.bfloat16) if bf16_autocast else nullcontext():
                loss, components = compute_loss(
                    model,
                    batch,
                    behavior_weight=t.behavior_loss_weight,
                    masked_spike_weight=t.masked_spike_loss_weight,
                    mask_frac=t.get("masked_spike_fraction", 0.15),
                    generator=generator,
                )
            (loss / t.grad_accum_steps).backward()
            micro_batches += 1
            if micro_batches % t.grad_accum_steps:
                continue

            if t.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if ema is not None:
                ema.update_parameters(model)
            state.step += 1
            result.step_ms.append((time.time() - t0) * 1000)

            if state.step % log_every == 0:
                parts = {k: v.item() for k, v in components.items()}
                entry = {"step": state.step, "loss": loss.item(), **parts}
                result.loss_log.append(entry)
                lr = scheduler.get_last_lr()[0]
                _log(wandb_run, "train", {"loss": entry["loss"], "lr": lr, **parts}, state)
            if state.step % t.eval_every == 0 or state.step == t.max_steps:
                save_best = (
                    None
                    if checkpoint_dir is None
                    else lambda d=checkpoint_dir: _checkpoint(
                        d, "best", scored, optimizer, state, wandb_run
                    )
                )
                _evaluate_and_select(
                    scored,
                    holdout_loader,
                    val_loader,
                    device,
                    state,
                    result,
                    keep_best_state=keep_best_state,
                    save_best=save_best,
                    wandb_run=wandb_run,
                )
            if (
                checkpoint_dir is not None
                and t.checkpoint_every
                and state.step % t.checkpoint_every == 0
            ):
                _checkpoint(
                    checkpoint_dir, f"step-{state.step}", model, optimizer, state, wandb_run
                )
            if state.step >= t.max_steps:
                break
        state.epoch += 1

    if checkpoint_dir is not None:
        _checkpoint(checkpoint_dir, "final", model, optimizer, state, wandb_run)
    if keep_best_state and is_main_process() and result.best_state is None:
        raise RuntimeError("no step was selected: the holdout R² was NaN at every eval")
    return result


def _evaluate_and_select(
    scored: nn.Module,
    holdout_loader: Any,
    val_loader: Any,
    device: torch.device,
    state: TrainState,
    result: TrainResult,
    *,
    keep_best_state: bool,
    save_best: Callable[[], None] | None,
    wandb_run: Any,
) -> None:
    """Score holdout (selection) then val (report only, skipped when val_loader
    is None); keep the step if the holdout improved.

    Every rank evaluates and takes the same branch: the forward all-gathers
    shards, and the state-dict gather and sharded save are collectives.
    """
    h_r2 = (
        evaluate(scored, holdout_loader, device).r2_velocity if holdout_loader is not None else None
    )
    r = evaluate(scored, val_loader, device) if val_loader is not None else None
    result.eval_log.append(
        {
            "step": state.step,
            "holdout_r2": h_r2,
            "r2_velocity": r.r2_velocity if r is not None else None,
            "mse_velocity": r.mse_velocity if r is not None else None,
        }
    )
    _log(wandb_run, "val", {"holdout_r2": h_r2, **(r.as_dict() if r is not None else {})}, state)
    if not _rank0_decides(h_r2 is None or h_r2 > state.best_holdout_r2):
        return
    if h_r2 is not None:
        state.best_holdout_r2 = h_r2
    result.best_step, result.best_holdout_r2 = state.step, h_r2
    result.best_val_r2 = r.r2_velocity if r is not None else float("nan")
    if keep_best_state:
        result.best_state = _full_state_dict(scored)
    if save_best is not None:
        save_best()


def _full_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """A detached copy of the full state dict; under FSDP, gathered onto rank 0's CPU."""
    if dist.is_initialized() and dist.get_world_size() > 1:
        full = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
        )
        return cast(dict[str, torch.Tensor], full)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _log(wandb_run: Any, prefix: str, metrics: dict[str, Any], state: TrainState) -> None:
    """Log to structlog and (if enabled) W&B, from rank 0 only."""
    if not is_main_process():
        return
    log.info(f"{prefix}_metrics", step=state.step, epoch=state.epoch, **metrics)
    if wandb_run is not None:
        wandb_run.log(
            {f"{prefix}/{k}": v for k, v in metrics.items() if v is not None}, step=state.step
        )


def _rank0_decides(flag: bool) -> bool:
    """Broadcast rank 0's boolean so all ranks take the same branch."""
    if not dist.is_initialized():
        return flag
    obj: list[bool] = [flag]
    dist.broadcast_object_list(obj, src=0)
    return bool(obj[0])


def _save_selected(
    root: Path,
    cfg: DictConfig,
    result: TrainResult,
    device: torch.device,
    world_size: int,
    precision: str,
) -> None:
    """Write the holdout-selected weights as one file (what the eval scripts load)
    and a train summary (loss / eval logs, selected step) next to the checkpoints."""
    config = CortexConfig(**cast(dict[str, Any], OmegaConf.to_container(cfg.model, resolve=True)))
    d = cfg.data
    protocol = {
        "protocol": "sliding_window",
        "window_ms": d.window_ms,
        "stride_ms": d.stride_ms,
        "bin_size_ms": d.bin_size_ms,
        "token_bin_ms": d.get("token_bin_ms") or d.bin_size_ms,
        "holdout_frac": d.get("holdout_frac", 0.0),
        "seed": cfg.seed,
    }
    if d.get("train_stride_ms"):  # recorded only when set, so default records stay unchanged
        protocol["train_stride_ms"] = d.train_stride_ms
    if d.get("train_step_targets"):
        protocol["train_step_targets"] = True
    torch.save(
        {"model_state_dict": result.best_state, "config": config, "protocol": protocol},
        root / "selected.pt",
    )
    step_ms = sorted(result.step_ms) or [0.0]
    summary = {
        "experiment_name": cfg.experiment_name,
        "hardware": hardware_name(device),
        "world_size": world_size,
        "precision": precision,
        "torch": torch.__version__,
        "protocol": protocol,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "selected_step": result.best_step,
        "selected_holdout_r2": result.best_holdout_r2,
        "selected_val_r2": None if math.isnan(result.best_val_r2) else result.best_val_r2,
        "avg_step_ms": round(sum(step_ms) / len(step_ms), 1),
        "loss_log": result.loss_log,
        "eval_log": result.eval_log,
    }
    (root / "train.json").write_text(json.dumps(summary, indent=2))
    log.info("selected_saved", path=str(root / "selected.pt"), step=result.best_step)


def _checkpoint(
    root: Path,
    name: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    state: TrainState,
    wandb_run: Any,
) -> None:
    """Save on ALL ranks (the sharded save is a collective; gating it on rank 0
    deadlocks), then upload the artifact from rank 0."""
    path = root / name
    save_checkpoint(path, model, optimizer, asdict(state))
    if dist.is_initialized():
        dist.barrier()
    if is_main_process():
        _log_checkpoint_artifact(wandb_run, path, name=name)


def _init_wandb(cfg: DictConfig) -> Any:
    """Lazy-import W&B and init a run on rank 0 only."""
    try:
        import wandb
    except ImportError as e:
        raise ImportError("wandb_enabled=true but wandb is not installed") from e
    return wandb.init(
        project=cfg.runtime.wandb_project,
        entity=cfg.runtime.wandb_entity,
        name=cfg.experiment_name,
        config=cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
    )


def _log_checkpoint_artifact(wandb_run: Any, ckpt_path: Path, name: str) -> None:
    """Upload a checkpoint directory as a W&B artifact; no-op when W&B is off."""
    if wandb_run is None:
        return
    import wandb

    artifact = wandb.Artifact(name=f"{wandb_run.name}-{name}", type="model")
    artifact.add_dir(str(ckpt_path))
    wandb_run.log_artifact(artifact)


if __name__ == "__main__":
    main()
