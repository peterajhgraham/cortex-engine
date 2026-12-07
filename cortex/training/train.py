"""FSDP2 training loop for all Cortex sizes.

One code path: a single process trains the bare model; under torchrun each
self-attention block and the root are wrapped with `fully_shard`. Mixed
precision (bf16 params, fp32 reductions) applies through FSDP's policy, so a
single-GPU run stays fp32.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from cortex.data.nlb import build_dataloaders
from cortex.models import CortexConfig, CortexModel
from cortex.training.checkpoint import save_checkpoint
from cortex.training.eval import evaluate
from cortex.utils.device import select_device
from cortex.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


@dataclass
class TrainState:
    """Mutable training state, saved in every checkpoint. `step` counts optimizer steps."""

    step: int
    epoch: int
    best_val_metric: float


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


def maybe_wrap_fsdp(model: nn.Module, *, enable_mixed_precision: bool) -> nn.Module:
    """FSDP2-wrap each self-attention block, then the root; no-op without a process group.

    Blocks first so the root's forward all-gathers block by block rather than
    the whole model at once.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return model
    kwargs: dict[str, Any] = {}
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


_EVENT_KEYS = ("neuron_ids", "time_bins", "values", "batch_indices")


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
    keep = torch.rand(bidx.shape, generator=generator, device=bidx.device) >= p
    keep = _keep_one_per_row(keep, bidx)
    return {k: (v[keep] if k in _EVENT_KEYS else v) for k, v in batch.items()}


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
    n, t, v, b = (batch[k] for k in _EVENT_KEYS)
    hide = torch.rand(b.shape, generator=generator, device=b.device) < frac
    visible = _keep_one_per_row(~hide, b)
    hide = ~visible

    # Empty positions: one per hidden event, in the same window, not on any event.
    n_max, t_max = int(n.max()) + 1, int(t.max()) + 1
    eb = b[hide]
    if "unit_range" in batch:
        lo, hi = batch["unit_range"][eb].unbind(-1)
        u = torch.rand(eb.shape, generator=generator, device=b.device)
        en = lo + (u * (hi - lo)).long().clamp(max=(hi - lo - 1).clamp(min=0))
        n_max = max(n_max, int(batch["unit_range"][:, 1].max()))
    else:
        en = torch.randint(0, n_max, eb.shape, generator=generator, device=b.device)
    et = torch.randint(0, t_max, eb.shape, generator=generator, device=b.device)
    occupied = torch.isin((eb * n_max + en) * t_max + et, (b * n_max + n) * t_max + t)
    eb, en, et = eb[~occupied], en[~occupied], et[~occupied]

    qb = torch.cat([b[hide], eb])
    order = torch.argsort(qb, stable=True)
    queries = (torch.cat([n[hide], en])[order], torch.cat([t[hide], et])[order], qb[order])
    targets = torch.cat([v[hide], torch.zeros_like(eb)])[order]
    out = {k: (val[visible] if k in _EVENT_KEYS else val) for k, val in batch.items()}
    return out, queries, targets


def compute_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    behavior_weight: float,
    masked_spike_weight: float,
    mask_frac: float = 0.15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """behavior_weight * velocity MSE + masked_spike_weight * masked-spike CE.

    The masked-spike term needs the model's masked_spike_head (config
    use_masked_spike_head) and a positive weight; otherwise only the behavior
    term runs. behavior_weight=0 with masked_spike_weight>0 is pure
    self-supervised pretraining. Returns (loss, {component: value}).
    """
    queries = targets = None
    if masked_spike_weight > 0 and getattr(model, "masked_spike_head", None) is not None:
        batch, queries, targets = mask_spikes(batch, mask_frac, generator)
    out = model(*(batch[k] for k in _EVENT_KEYS), queries=queries)

    components: dict[str, float] = {}
    total = torch.zeros((), device=out["behavior"].device)
    if behavior_weight > 0 and "behavior_mask" in batch:
        # Multi-session windows without a velocity target contribute nothing.
        keep = batch["behavior_mask"]
        sq = (out["behavior"] - batch["behavior"]).pow(2).mean(-1)
        behavior_loss = (sq * keep).sum() / keep.sum().clamp(min=1)
        total = total + behavior_weight * behavior_loss
        components["behavior_loss"] = behavior_loss.item()
    elif behavior_weight > 0:
        behavior_loss = nn.functional.mse_loss(out["behavior"], batch["behavior"])
        total = total + behavior_weight * behavior_loss
        components["behavior_loss"] = behavior_loss.item()
    if targets is not None:
        spike_loss = nn.functional.cross_entropy(out["spike_logits"], targets)
        total = total + masked_spike_weight * spike_loss
        components["masked_spike_loss"] = spike_loss.item()
    return total, components


@hydra.main(config_path="../../configs", config_name="cortex_s", version_base="1.3")
def main(cfg: DictConfig) -> None:
    rank, local_rank, world_size = setup_distributed()
    configure_logging(level=cfg.runtime.log_level, json=cfg.runtime.log_json)
    torch.manual_seed(cfg.seed + rank)

    device = select_device(preference=cfg.runtime.device, local_rank=local_rank)

    if is_main_process():
        log.info(
            "training_start",
            world_size=world_size,
            device=str(device),
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # Model + FSDP
    model: nn.Module = build_model(cfg.model).to(device)
    model = maybe_wrap_fsdp(model, enable_mixed_precision=cfg.runtime.mixed_precision)
    if cfg.runtime.compile:
        model = cast(nn.Module, torch.compile(model))

    # Data
    train_loader, val_loader = build_dataloaders(cfg.data, world_size=world_size, rank=rank)

    # Optim + schedule
    optimizer = build_optimizer(model, cfg.training)
    scheduler = build_scheduler(optimizer, cfg.training.warmup_steps, cfg.training.max_steps)

    # W&B
    wandb_run: Any = None
    if is_main_process() and cfg.runtime.wandb_enabled:
        wandb_run = _init_wandb(cfg)

    state = TrainState(step=0, epoch=0, best_val_metric=float("-inf"))
    checkpoint_dir = Path(cfg.runtime.checkpoint_dir) / cfg.experiment_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    try:
        run_training_loop(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=cfg,
            state=state,
            device=device,
            checkpoint_dir=checkpoint_dir,
            wandb_run=wandb_run,
        )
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
    checkpoint_dir: Path,
    wandb_run: Any,
) -> None:
    """Train for cfg.training.max_steps optimizer steps of grad_accum_steps micro-batches."""
    t = cfg.training
    micro_batches = 0
    while state.step < t.max_steps:
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(state.epoch)
        for batch in train_loader:
            model.train()
            loss, components = compute_loss(
                model,
                {k: v.to(device) for k, v in batch.items()},
                behavior_weight=t.behavior_loss_weight,
                masked_spike_weight=t.masked_spike_loss_weight,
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
            state.step += 1

            if state.step % 50 == 0:
                lr = scheduler.get_last_lr()[0]
                _log(wandb_run, "train", {"loss": loss.item(), "lr": lr, **components}, state)
            if state.step % t.eval_every == 0:
                results = evaluate(model, val_loader, device)
                _log(wandb_run, "val", results.as_dict(), state)
                # Every rank must take the same branch: the sharded save is a collective.
                if _rank0_decides(results.r2_velocity > state.best_val_metric):
                    state.best_val_metric = results.r2_velocity
                    _checkpoint(checkpoint_dir, "best", model, optimizer, state, wandb_run)
            if state.step % t.checkpoint_every == 0:
                _checkpoint(
                    checkpoint_dir, f"step-{state.step}", model, optimizer, state, wandb_run
                )
            if state.step >= t.max_steps:
                break
        state.epoch += 1

    _checkpoint(checkpoint_dir, "final", model, optimizer, state, wandb_run)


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
