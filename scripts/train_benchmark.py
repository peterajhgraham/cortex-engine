"""Train a Cortex model on MC_Maze trial-aligned windows (no Hydra).

This is what `make train-xs / train-s / train-m` run. Training goes through
the FSDP loop (`cortex.training.train.run_training_loop`): one process trains
the bare model; under torchrun the model is sharded with FSDP2 and the fit
trials are split across ranks. fp32 unless --bf16 (one CUDA process): forward
and loss under bf16 autocast, eval in fp32. Writes
<out-dir>/cortex_<model>[_<tag>]_train.json (loss/eval curves, step timing,
protocol, hardware, precision) and
cortex_<model>[_<tag>]_final.pt (the holdout-selected weights, config and
protocol). Causal protocol by default.
Weights & Biases logging is off unless --wandb or CORTEX_WANDB=1
(`make train-xs WANDB=1`); it never changes training.

    python scripts/train_benchmark.py --model s [--max-steps 2000] [--legacy-acausal]
    torchrun --nproc_per_node=2 scripts/train_benchmark.py --model xs ...
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from cortex.data.multisession import MC_MAZE, UnitRegistry
from cortex.data.nlb import (
    MC_MAZE_NWB,
    SpikeWindowDataset,
    build_trial_aligned_datasets,
    collate_events,
    holdout_trials,
    unlabeled_windows,
)
from cortex.models import CortexModel
from cortex.models.config import PRESETS, config_from_checkpoint
from cortex.models.cortex import grow_embeddings, load_weights, read_checkpoint, unwrap_state_dict
from cortex.training.eval import evaluate
from cortex.training.train import (
    TrainState,
    build_optimizer,
    build_scheduler,
    compute_loss,
    maybe_wrap_fsdp,
    run_training_loop,
    setup_distributed,
    training_precision,
)
from cortex.utils.device import select_device
from cortex.utils.logging import configure_logging, get_logger

log = get_logger(__name__)


def pretrain(
    model: CortexModel,
    train_ds: Any,
    args: argparse.Namespace,
    device: torch.device,
    gen: torch.Generator,
) -> list[dict[str, float]]:
    """Masked-spike pretraining on unlabelled windows that avoid every val/test trial."""
    windows = unlabeled_windows(train_ds.source, train_ds.window_bins, stride_bins=10)
    ds: Any = SpikeWindowDataset(
        train_ds.source,
        windows,
        model.config.max_neurons,
        rebin_factor=train_ds.token_bin_ms // train_ds.bin_size_ms,
    )
    loader = DataLoader(ds, args.batch_size, shuffle=True, collate_fn=collate_events)
    optim_cfg = OmegaConf.create(
        {"lr": args.lr, "weight_decay": args.weight_decay, "betas": [0.9, 0.95]}
    )
    optimizer = build_optimizer(model, optim_cfg)
    scheduler = build_scheduler(optimizer, args.warmup_steps, args.pretrain_steps)
    log.info("pretrain_start", windows=len(ds), steps=args.pretrain_steps)
    history, step = [], 0
    while step < args.pretrain_steps:
        for batch in loader:
            model.train()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, parts = compute_loss(
                model, batch, behavior_weight=0.0, masked_spike_weight=1.0, generator=gen
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            step += 1
            if step % 100 == 0:
                values = {k: v.item() for k, v in parts.items()}
                history.append({"step": step, **values})
                log.info("pretrain_step", step=step, **{k: round(v, 4) for k, v in values.items()})
            if step >= args.pretrain_steps:
                break
    return history


def unit_identification(
    model: CortexModel,
    train_ds: Any,
    exclude: set[int],
    first_row: int,
    session: int,
    args: argparse.Namespace,
    device: torch.device,
    gen: torch.Generator,
    labelled: DataLoader[Any] | None = None,
    holdout: DataLoader[Any] | None = None,
) -> list[dict[str, float]]:
    """Learn only the new session's neuron rows and session vector (doc §2).

    Everything else is frozen. Objective `ssl`: masked-spike prediction on
    MC_Maze train windows that avoid val, test and the holdout trials. It fits
    the spikes (loss falls to the level of rows learned in pretraining within
    ~100 steps) but the identities it finds do not help decoding; see
    benchmarks/training/experiments/README.md. Objective `sup`: velocity loss
    on `labelled`, the same fit-trial windows the fine-tune then uses.

    With `args.unit_id_eval_every` > 0 and a `holdout` loader, the stage scores
    holdout R² every that many steps (and at step 0), stops after
    `args.unit_id_patience` scores without improvement, and restores the best
    rows. Run unsupervised to the full step count, the supervised stage memorises
    the fit trials (README follow-up), hence the early stop.
    """
    eval_every = getattr(args, "unit_id_eval_every", 0)
    patience = getattr(args, "unit_id_patience", 4)
    if args.unit_id_objective == "sup":
        if labelled is None:
            raise ValueError("unit_id_objective 'sup' needs the labelled loader")
        loader = labelled
        weights = {"behavior_weight": 1.0, "masked_spike_weight": 0.0}
    else:
        windows = unlabeled_windows(
            train_ds.source, train_ds.window_bins, stride_bins=10, exclude_trials=exclude
        )
        ds = _OffsetWindows(train_ds, windows, model.config.max_neurons)
        loader = DataLoader(ds, args.batch_size, shuffle=True, collate_fn=collate_events)
        weights = {"behavior_weight": 0.0, "masked_spike_weight": 1.0}
    tok = model.tokenizer
    assert tok.session_emb is not None
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = [tok.neuron_emb.weight, tok.session_emb.weight]
    for p in trainable:
        p.requires_grad_(True)
    row_mask = torch.zeros_like(tok.neuron_emb.weight[:, :1])
    row_mask[first_row:] = 1
    sess_mask = torch.zeros_like(tok.session_emb.weight[:, :1])
    sess_mask[session] = 1
    hooks = [
        tok.neuron_emb.weight.register_hook(lambda g: g * row_mask),
        tok.session_emb.weight.register_hook(lambda g: g * sess_mask),
    ]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr * 3, weight_decay=0.0)
    history: list[dict[str, float]] = []
    step, stale, stop = 0, 0, False
    best_r2, best_rows = float("-inf"), [p.detach().clone() for p in trainable]

    def score() -> None:
        nonlocal best_r2, best_rows, stale, stop
        assert holdout is not None
        r2 = evaluate(model, holdout, device).r2_velocity
        model.train()
        history.append({"step": float(step), "holdout_r2": r2})
        log.info("unit_id_eval", step=step, holdout_r2=round(r2, 4))
        if r2 > best_r2:
            best_r2, best_rows, stale = r2, [p.detach().clone() for p in trainable], 0
        else:
            stale += 1
            stop = stale >= patience

    early = eval_every > 0 and holdout is not None
    log.info("unit_id_start", objective=args.unit_id_objective, steps=args.unit_id_steps)
    if early:
        score()
    while step < args.unit_id_steps and not stop:
        model.train()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, parts = compute_loss(model, batch, generator=gen, **weights)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % 100 == 0:
                values = {k: v.item() for k, v in parts.items()}
                history.append({"step": step, **values})
                log.info("unit_id_step", step=step, **{k: round(v, 4) for k, v in values.items()})
            if early and step % eval_every == 0:
                score()
            if step >= args.unit_id_steps or stop:
                break
    if early:
        with torch.no_grad():
            for w, b in zip(trainable, best_rows, strict=True):
                w.copy_(b)
        log.info("unit_id_done", steps=step, best_holdout_r2=round(best_r2, 4))
    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.requires_grad_(True)
    return history


class _OffsetWindows(SpikeWindowDataset):
    """Unlabelled MC_Maze windows with the session's registry offset and unit range."""

    def __init__(self, train_ds: Any, windows: list[tuple[int, int]], max_neurons: int) -> None:
        super().__init__(
            train_ds.source,
            windows,
            max_neurons,
            rebin_factor=train_ds.token_bin_ms // train_ds.bin_size_ms,
        )
        self.offset = train_ds.neuron_id_offset
        self.n_units = train_ds.source.bin_counts.shape[1]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        out = super().__getitem__(idx)
        out["neuron_ids"] = out["neuron_ids"] + self.offset
        out["unit_range"] = torch.tensor([self.offset, self.offset + self.n_units])
        return out


def load_pretrained(path: Path) -> tuple[CortexModel, UnitRegistry, dict[str, Any]]:
    """A multi-session checkpoint, grown to hold MC_Maze if it was not in the mix."""
    payload = read_checkpoint(path)
    config = config_from_checkpoint(payload["config"], heads=True)
    registry = UnitRegistry.from_json(payload["registry"])
    model = CortexModel(config)
    load_weights(model, unwrap_state_dict(payload))
    info = {"init_checkpoint": str(path), "mc_maze_in_pretraining": MC_MAZE in registry.names}
    if MC_MAZE not in registry.names:
        registry.append(MC_MAZE, payload["mc_maze_units"])
        model = grow_embeddings(model, registry.n_units, len(registry.sessions))
        model.tokenizer.unit_session.copy_(registry.unit_session(registry.n_units))
    return model, registry, info


WANDB_ENV = "CORTEX_WANDB"


def wandb_requested(env: Mapping[str, str] | None = None) -> bool:
    """Default for --wandb: true only when CORTEX_WANDB is set to 1/true/yes/on."""
    value = (os.environ if env is None else env).get(WANDB_ENV, "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def init_wandb(args: argparse.Namespace) -> Any:
    """Start a W&B run with every CLI argument as its config, or return None.

    Off unless --wandb is passed or CORTEX_WANDB=1. Imported lazily so the default
    path needs neither the package nor a login. It runs before the seed is set and
    only reads values the loop already computes, so a logged run reproduces an
    unlogged one step for step.
    """
    if not args.wandb:
        return None
    try:
        import wandb
    except ImportError as e:
        raise ImportError(
            "--wandb (or CORTEX_WANDB=1) needs the wandb package: pip install wandb"
        ) from e

    name = f"cortex_{args.model}{'_' + args.tag if args.tag else ''}"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    return wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=name,
        config=config,
    )


def finish_wandb(run: Any, summary: dict[str, Any], ckpt: Path) -> None:
    """Record the scalar summary, upload the selected checkpoint, log the run URL."""
    import wandb

    run.summary.update({k: v for k, v in summary.items() if not isinstance(v, list | dict)})
    artifact = wandb.Artifact(ckpt.stem, type="model")
    artifact.add_file(str(ckpt))
    run.log_artifact(artifact)
    log.info("wandb_run", url=run.url)
    run.finish()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=PRESETS, default="s")
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--nwb-path", default=f"./data/{MC_MAZE_NWB}")
    p.add_argument("--out-dir", type=Path, default=Path("benchmarks/training"))
    p.add_argument("--window-ms", type=int, default=600)
    p.add_argument("--target-offset-ms", type=int, default=0)
    p.add_argument(
        "--legacy-acausal", action="store_true", help="window -100..+500 ms (sees the future)"
    )
    # Regularisation and extra supervision (defaults reproduce the plain run)
    p.add_argument(
        "--train-offsets",
        default=None,
        help="start:stop:step ms around onset; one causal training window per offset "
        "per trial (val always uses the single eval offset)",
    )
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--token-bin-ms", type=int, default=5, help="time resolution of model tokens")
    p.add_argument("--event-dropout", type=float, default=0.0, help="drop each spike event w.p.")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument(
        "--holdout-frac",
        type=float,
        default=0.1,
        help="train trials held out for selection (0 = refit on all, keep the last step)",
    )
    p.add_argument("--eval-every", type=int, default=500)
    # Architecture / averaging overrides (unset = the size preset; ema 0 = off)
    p.add_argument("--num-latents", type=int, default=None, help="override the preset")
    p.add_argument("--num-layers", type=int, default=None, help="self-attention layers")
    p.add_argument(
        "--per-dim-readout",
        action="store_true",
        help="one readout per behaviour dim (avoids the early training plateau)",
    )
    p.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="evaluate and save an exponential moving average of the weights (0 = off)",
    )
    p.add_argument("--tag", default="", help="suffix for output file names")
    p.add_argument(
        "--pretrain-steps",
        type=int,
        default=0,
        help="masked-spike self-supervised steps on unlabelled windows (val/test spans excluded) "
        "before supervised training",
    )
    p.add_argument(
        "--spike-loss-weight", type=float, default=0.0, help="masked-spike aux loss in fine-tuning"
    )
    # Multi-session pretraining (docs/multi_session_pretraining.md)
    p.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="start from a scripts/pretrain_multisession.py checkpoint",
    )
    p.add_argument(
        "--unit-id-steps",
        type=int,
        default=0,
        help="with --init-checkpoint: first train only MC_Maze's neuron rows and session "
        "vector (everything else frozen)",
    )
    p.add_argument(
        "--unit-id-objective",
        choices=("ssl", "sup"),
        default="ssl",
        help="loss for --unit-id-steps: masked spikes on unlabelled windows, or velocity "
        "on the fit trials",
    )
    p.add_argument(
        "--unit-id-eval-every",
        type=int,
        default=0,
        help="score holdout R² this often during --unit-id-steps; stop early, keep the best",
    )
    p.add_argument(
        "--unit-id-patience", type=int, default=4, help="scores without improvement to stop"
    )
    p.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="use this fraction of train trials (drawn by trial; holdout taken from them)",
    )
    p.add_argument(
        "--wandb",
        action=argparse.BooleanOptionalAction,
        default=wandb_requested(),
        help=f"also log the run to Weights & Biases (needs `wandb login`; default off, "
        f"or on when {WANDB_ENV}=1); logging only, training is unchanged",
    )
    p.add_argument(
        "--bf16",
        action="store_true",
        help="bf16 autocast training in one CUDA process; masked-spike pretraining "
        "(--pretrain-steps) and eval stay fp32. An error on any other device or "
        "under torchrun (multi-GPU bf16 is `make train-fsdp`)",
    )
    p.add_argument("--wandb-project", default="cortex-engine")
    p.add_argument("--wandb-entity", default=None, help="W&B user or team; default: yours")
    args = p.parse_args()
    configure_logging(level="INFO")
    rank, local_rank, world_size = setup_distributed()
    if world_size > 1 and (
        args.pretrain_steps or args.init_checkpoint or args.ema_decay or args.bf16
    ):
        raise ValueError(
            "--pretrain-steps, --init-checkpoint, --ema-decay and --bf16 are single-process"
        )
    device = select_device(args.device, local_rank=local_rank)
    if args.bf16 and device.type != "cuda":
        # select_device falls back to CPU when CUDA is missing: never let that
        # pass for a bf16 run.
        p.error(f"--bf16 needs a CUDA device, got {device}")
    precision = training_precision(mixed_precision=args.bf16, device=device, world_size=world_size)
    wandb_run = init_wandb(args) if rank == 0 else None
    torch.manual_seed(args.seed)
    use_head = args.pretrain_steps > 0 or args.spike_loss_weight > 0
    overrides = {"num_latents": args.num_latents, "num_layers": args.num_layers}
    config = PRESETS[args.model].model_copy(
        update={
            "dropout": args.dropout,
            "use_masked_spike_head": use_head,
            "per_dim_readout": args.per_dim_readout,
            **{k: v for k, v in overrides.items() if v is not None},
        }
    )
    pretrained: CortexModel | None = None
    registry: UnitRegistry | None = None
    init_info: dict[str, Any] = {}
    if args.init_checkpoint is not None:
        pretrained, registry, init_info = load_pretrained(args.init_checkpoint)
        config = pretrained.config.model_copy(update={"dropout": args.dropout})
        if args.pretrain_steps:
            raise ValueError("--pretrain-steps and --init-checkpoint are exclusive")
    offset = registry.offset(MC_MAZE) if registry is not None else 0
    train_offsets = None
    if args.train_offsets:
        lo, hi, step_ms_ = (int(x) for x in args.train_offsets.split(":"))
        train_offsets = list(range(lo, hi + 1, step_ms_))

    protocol: dict[str, Any] = {
        "window_ms": 600 if args.legacy_acausal else args.window_ms,
        "target_offset_ms": args.target_offset_ms,
        "post_target_ms": 500 if args.legacy_acausal else 0,
        "token_bin_ms": args.token_bin_ms,
    }
    protocol["causal"] = protocol["post_target_ms"] == 0

    train_ds, val_ds = build_trial_aligned_datasets(
        Path(args.nwb_path),
        train_target_offsets_ms=train_offsets,
        window_ms=protocol["window_ms"],
        target_offset_ms=protocol["target_offset_ms"],
        post_target_ms=protocol["post_target_ms"],
        token_bin_ms=args.token_bin_ms,
        max_neurons=config.max_neurons,
        spike_value_buckets=config.spike_value_buckets,
        neuron_id_offset=offset,
    )
    # Model selection uses held-out TRAIN trials (split by trial, so overlapping
    # windows of one trial never straddle the split), scored like val: one
    # window per trial at the eval offset. Val is never used to choose anything.
    used_trials: set[int] | None = None
    if args.train_fraction < 1.0:
        # Label-scarce runs: a seeded subset of trials, holdout drawn from it.
        pool = sorted(set(train_ds.trial_ids))
        sub_rng = np.random.default_rng(10_000 + args.seed)
        used_trials = set(
            sub_rng.choice(
                pool, size=max(2, int(len(pool) * args.train_fraction)), replace=False
            ).tolist()
        )
    trial_ids = [t for t in train_ds.trial_ids if used_trials is None or t in used_trials]
    holdout = holdout_trials(trial_ids, args.seed, args.holdout_frac)
    fit_idx = [
        i
        for i, t in enumerate(train_ds.trial_ids)
        if t not in holdout and (used_trials is None or t in used_trials)
    ]
    hold_idx = [
        i
        for i, (t, o) in enumerate(zip(train_ds.trial_ids, train_ds.offsets_ms, strict=True))
        if t in holdout and o == protocol["target_offset_ms"]
    ]
    fit_ds = Subset(train_ds, fit_idx)
    sampler = (
        DistributedSampler(fit_ds, num_replicas=world_size, rank=rank, seed=args.seed)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        fit_ds,
        args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        collate_fn=collate_events,
    )
    hold_loader = DataLoader(
        Subset(train_ds, hold_idx), args.batch_size, shuffle=False, collate_fn=collate_events
    )
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, collate_fn=collate_events)
    gen = torch.Generator().manual_seed(args.seed)

    unit_id_log: list[dict[str, float]] = []
    if pretrained is not None and registry is not None:
        model = pretrained.to(device)
        if args.unit_id_steps:
            unit_id_log = unit_identification(
                model,
                train_ds,
                holdout,
                offset,
                registry.index(MC_MAZE),
                args,
                device,
                gen,
                labelled=train_loader,
                holdout=hold_loader,
            )
    else:
        model = CortexModel(config).to(device)
    pretrain_log = pretrain(model, train_ds, args, device, gen) if args.pretrain_steps else []
    # A no-op in one process; under torchrun, FSDP2 shards in fp32, like every
    # committed run (--bf16 is refused there above).
    model = maybe_wrap_fsdp(model, enable_mixed_precision=False)
    optim_cfg = OmegaConf.create(
        {"lr": args.lr, "weight_decay": args.weight_decay, "betas": [0.9, 0.95]}
    )
    if pretrained is not None:
        # No weight decay on embedding tables: rows absent from a batch would
        # still shrink every step (doc §2).
        emb = {id(p) for n, p in model.named_parameters() if "_emb." in n}
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in model.parameters() if id(p) not in emb]},
                {
                    "params": [p for p in model.parameters() if id(p) in emb],
                    "weight_decay": 0.0,
                },
            ],
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
    else:
        optimizer = build_optimizer(model, optim_cfg)
    scheduler = build_scheduler(optimizer, args.warmup_steps, args.max_steps)
    n_params = sum(p.numel() for p in model.parameters())
    ema = (
        AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay), use_buffers=True)
        if args.ema_decay > 0
        else None
    )
    log.info(
        "train_start",
        device=str(device),
        world_size=world_size,
        precision=precision,
        params_m=round(n_params / 1e6, 2),
        **protocol,
    )

    train_cfg = OmegaConf.create(
        {
            "training": {
                "max_steps": args.max_steps,
                "grad_accum_steps": 1,
                "grad_clip": 1.0,
                "eval_every": args.eval_every,
                "checkpoint_every": 0,
                "log_every": 100,
                "behavior_loss_weight": 1.0,
                "masked_spike_loss_weight": args.spike_loss_weight,
                "event_dropout": args.event_dropout,
            }
        }
    )
    t_start = time.time()
    # With no holdout (--holdout-frac 0, a refit at a step count chosen earlier
    # on the holdout) every eval is the selected one: the last step wins.
    res = run_training_loop(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=train_cfg,
        state=TrainState(step=0, epoch=0, best_holdout_r2=float("-inf")),
        device=device,
        checkpoint_dir=None,
        wandb_run=wandb_run,
        holdout_loader=hold_loader if hold_idx else None,
        generator=gen,
        ema=ema,
        keep_best_state=True,
        bf16_autocast=precision == "bf16-autocast",
    )
    if dist.is_initialized():
        dist.destroy_process_group()
    if rank != 0:
        return

    step_ms = sorted(res.step_ms)
    summary = {
        "model": f"Cortex-{args.model.upper()}",
        "params_M": round(n_params / 1e6, 2),
        "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "world_size": world_size,
        "precision": precision,
        "protocol": protocol,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "train_samples": len(fit_idx),
        "holdout_trials": len(hold_idx),
        "val_trials": len(val_ds),
        "train_offsets_ms": train_offsets,
        "dropout": args.dropout,
        "event_dropout": args.event_dropout,
        "weight_decay": args.weight_decay,
        "lr": args.lr,
        "num_latents": config.num_latents,
        "num_layers": config.num_layers,
        "ema_decay": args.ema_decay,
        "per_dim_readout": config.per_dim_readout,
        "final_r2_velocity": res.eval_log[-1]["r2_velocity"],
        "selected_step": res.best_step,
        "selected_holdout_r2": res.best_holdout_r2,
        "selected_val_r2": res.best_val_r2,
        "total_elapsed_s": round(time.time() - t_start, 1),
        "avg_step_ms": round(sum(step_ms) / len(step_ms), 1),
        "p99_step_ms": round(step_ms[int(0.99 * len(step_ms))], 1),
        "pretrain_steps": args.pretrain_steps,
        "spike_loss_weight": args.spike_loss_weight,
        "pretrain_log": pretrain_log,
        "train_fraction": args.train_fraction,
        "unit_id_steps": args.unit_id_steps,
        "unit_id_objective": args.unit_id_objective,
        "unit_id_eval_every": args.unit_id_eval_every,
        "unit_id_patience": args.unit_id_patience,
        "unit_id_log": unit_id_log,
        **init_info,
        "loss_log": res.loss_log,
        "eval_log": res.eval_log,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = f"cortex_{args.model}{'_' + args.tag if args.tag else ''}"
    (args.out_dir / f"{name}_train.json").write_text(json.dumps(summary, indent=2))
    # The saved checkpoint is the step chosen on held-out train trials.
    ckpt = args.out_dir / f"{name}_final.pt"
    payload: dict[str, Any] = {
        "model_state_dict": res.best_state,
        "config": config,
        "protocol": protocol,
    }
    if registry is not None:
        payload["registry"] = registry.to_json()
    torch.save(payload, ckpt)
    if wandb_run is not None:
        finish_wandb(wandb_run, summary, ckpt)
    log.info(
        "train_done",
        selected_step=res.best_step,
        holdout_r2=None if res.best_holdout_r2 is None else round(res.best_holdout_r2, 4),
        val_r2_at_selected=round(res.best_val_r2, 4),
        checkpoint=str(ckpt),
    )


if __name__ == "__main__":
    main()
