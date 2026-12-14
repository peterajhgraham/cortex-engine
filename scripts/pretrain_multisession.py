"""Pretrain Cortex on several sessions (docs/multi_session_pretraining.md, Tier A).

Objectives: masked-spike prediction only (`ssl`), or masked-spike plus causal
velocity regression on every labelled window (`ssl_sup`). MC_Maze val and test
trials are never read; MC_Maze's fine-tuning holdout (drawn with --seed, exactly
as scripts/train_benchmark.py draws it) is excluded too, so the checkpoint is
paired with that seed. The run writes a manifest of every span it may read and
refuses to start if it overlaps an MC_Maze val/test trial.

    python scripts/pretrain_multisession.py --objective ssl_sup --seed 0
    python scripts/train_benchmark.py --model xs --token-bin-ms 50 --seed 0 \\
        --init-checkpoint benchmarks/training/multisession/<run>_pretrain.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from cortex.data.multisession import (
    MC_MAZE,
    SESSIONS,
    TIER_A,
    LoadedSession,
    MultiSessionDataset,
    UnitRegistry,
    assert_manifest_clean,
    build_manifest,
    holdout_trials,
    load_session,
    pretrain_windows,
    velocity_stats,
)
from cortex.data.nlb import TrialAlignedDataset, collate_events
from cortex.models import CortexModel
from cortex.models.config import CORTEX_M, CORTEX_S, CORTEX_XS
from cortex.training.train import build_scheduler, compute_loss
from cortex.utils.device import select_device
from cortex.utils.logging import configure_logging, get_logger

MODELS = {"xs": CORTEX_XS, "s": CORTEX_S, "m": CORTEX_M}
BIN_MS = 5
log = get_logger(__name__)


def mc_maze_holdout(session: LoadedSession, args: argparse.Namespace) -> set[int]:
    """The fine-tuning holdout train_benchmark will draw for this seed."""
    train_ds = TrialAlignedDataset(
        session.source,
        "train",
        BIN_MS,
        window_ms=args.window_ms,
        token_bin_ms=args.token_bin_ms,
        max_neurons=10**6,
    )
    return holdout_trials(train_ds.trial_ids, args.seed, args.holdout_frac)


def eval_trials(session: LoadedSession, frac: float) -> set[int]:
    """A fixed 10% of a non-MC_Maze session's trials, for the held-out pretraining loss."""
    n = len(session.source.trial_onsets_s)
    rng = np.random.default_rng(0)
    return set(rng.choice(n, size=max(1, int(n * frac)), replace=False).tolist())


def evaluate_pretrain(
    model: CortexModel, loader: DataLoader[Any], device: torch.device, behavior_weight: float
) -> dict[str, float]:
    """Mean held-out losses with a fixed masking seed."""
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    totals: dict[str, float] = {}
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            _, parts = compute_loss(
                model,
                batch,
                behavior_weight=behavior_weight,
                masked_spike_weight=1.0,
                generator=gen,
            )
            for k, v in parts.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1
    return {f"eval_{k}": v / max(n, 1) for k, v in totals.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="xs")
    p.add_argument("--sessions", default=",".join(TIER_A), help="comma list from SESSIONS")
    p.add_argument("--exclude-mc-maze", action="store_true", help="arm A2': MC_Maze not in mix")
    p.add_argument("--objective", choices=("ssl", "ssl_sup"), default="ssl_sup")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holdout-frac", type=float, default=0.1)
    p.add_argument("--window-ms", type=int, default=600)
    p.add_argument("--stride-ms", type=int, default=50)
    p.add_argument("--token-bin-ms", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--data-root", type=Path, default=Path("./data"))
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", type=Path, default=Path("benchmarks/training/multisession"))
    p.add_argument("--tag", default="")
    args = p.parse_args()
    configure_logging(level="INFO")
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    t_start = time.time()

    names = [n for n in args.sessions.split(",") if n]
    if MC_MAZE not in names:
        raise ValueError("MC_Maze must be listed (it is loaded for the leakage audit)")
    loaded = {n: load_session(SESSIONS[n], args.data_root, BIN_MS) for n in names}
    mc = loaded[MC_MAZE]
    holdout = mc_maze_holdout(mc, args)
    mix = [n for n in names if not (args.exclude_mc_maze and n == MC_MAZE)]

    window_bins, stride_bins = args.window_ms // BIN_MS, args.stride_ms // BIN_MS
    registry = UnitRegistry()
    sessions: list[LoadedSession] = []
    train_w: list[tuple[int, int, int]] = []
    eval_w: list[tuple[int, int, int]] = []
    stats: list[np.ndarray] = []
    for i, name in enumerate(mix):
        s = loaded[name]
        registry.append(name, s.n_units)
        sessions.append(s)
        if name == MC_MAZE:
            w = pretrain_windows(s, window_bins, stride_bins, exclude_trials=holdout)
            ev: list[tuple[int, int]] = []
        else:
            held = eval_trials(s, 0.1)
            w = pretrain_windows(s, window_bins, stride_bins, exclude_trials=held)
            everything = pretrain_windows(s, window_bins, stride_bins)
            assert s.source.trial_spans_s is not None
            b = BIN_MS / 1000
            spans = s.source.trial_spans_s[sorted(held)]
            ends = s.source.t0_s + np.asarray([e for _, e in everything]) * b
            in_held = ((ends[:, None] > spans[:, 0]) & (ends[:, None] <= spans[:, 1])).any(1)
            train_set = set(w)
            ev = [x for x, h in zip(everything, in_held, strict=True) if h and x not in train_set]
        train_w += [(i, a, e) for a, e in w]
        eval_w += [(i, a, e) for a, e in ev[::5]]
        stats.append(velocity_stats(s, w))
        log.info("session_windows", session=name, train=len(w), eval=len(ev[::5]))

    manifest = build_manifest(sessions, train_w + eval_w)
    assert_manifest_clean(manifest, mc.source)  # refuses to run on any val/test overlap

    config = MODELS[args.model].model_copy(
        update={
            "max_neurons": registry.n_units,
            "num_sessions": len(registry.sessions),
            "use_masked_spike_head": True,
        }
    )
    model = CortexModel(config)
    model.tokenizer.unit_session.copy_(registry.unit_session(config.max_neurons))
    model = model.to(device)

    rebin = args.token_bin_ms // BIN_MS
    make = lambda w: MultiSessionDataset(  # noqa: E731
        sessions, registry, w, stats, rebin, config.max_neurons, config.spike_value_buckets
    )
    train_ds, eval_ds = make(train_w), make(eval_w)
    gen = torch.Generator().manual_seed(args.seed)
    sampler = WeightedRandomSampler(
        train_ds.session_weights(),
        num_samples=args.steps * args.batch_size,
        replacement=True,
        generator=gen,
    )
    loader = DataLoader(
        train_ds, args.batch_size, sampler=sampler, collate_fn=collate_events, drop_last=True
    )
    eval_loader = DataLoader(eval_ds, args.batch_size, collate_fn=collate_events)

    emb = {id(q) for n, q in model.named_parameters() if "_emb." in n}
    optimizer = torch.optim.AdamW(
        [
            {"params": [q for q in model.parameters() if id(q) not in emb]},
            {"params": [q for q in model.parameters() if id(q) in emb], "weight_decay": 0.0},
        ],
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
    )
    scheduler = build_scheduler(optimizer, args.warmup_steps, args.steps)
    behavior_weight = 1.0 if args.objective == "ssl_sup" else 0.0
    n_params = sum(q.numel() for q in model.parameters())
    log.info(
        "pretrain_start",
        sessions=registry.names,
        units=registry.n_units,
        train_windows=len(train_ds),
        eval_windows=len(eval_ds),
        params_m=round(n_params / 1e6, 2),
        objective=args.objective,
    )

    loss_log: list[dict[str, float]] = []
    eval_log: list[dict[str, float]] = []
    step_ms: list[float] = []
    for step, batch in enumerate(loader, start=1):
        model.train()
        t0 = time.time()
        batch = {k: v.to(device) for k, v in batch.items()}
        loss, parts = compute_loss(
            model, batch, behavior_weight=behavior_weight, masked_spike_weight=1.0, generator=gen
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step_ms.append((time.time() - t0) * 1000)
        if step % 100 == 0:
            loss_log.append({"step": step, "loss": loss.item(), **parts})
            log.info("pretrain_step", step=step, **{k: round(v, 4) for k, v in parts.items()})
        if step % args.eval_every == 0 or step == args.steps:
            ev_parts = evaluate_pretrain(model, eval_loader, device, behavior_weight)
            eval_log.append({"step": step, **ev_parts})
            log.info("pretrain_eval", step=step, **{k: round(v, 4) for k, v in ev_parts.items()})

    arm = f"{args.objective}{'_nomaze' if args.exclude_mc_maze else ''}"
    name = f"cortex_{args.model}_{arm}_seed{args.seed}{'_' + args.tag if args.tag else ''}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "model": f"Cortex-{args.model.upper()}",
        "params_M": round(n_params / 1e6, 2),
        "objective": args.objective,
        "sessions": registry.names,
        "units": registry.sessions,
        "exclude_mc_maze": args.exclude_mc_maze,
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "token_bin_ms": args.token_bin_ms,
        "window_ms": args.window_ms,
        "stride_ms": args.stride_ms,
        "train_windows": len(train_ds),
        "eval_windows": len(eval_ds),
        "mc_maze_holdout_trials": len(holdout),
        "total_elapsed_s": round(time.time() - t_start, 1),
        "avg_step_ms": round(sum(step_ms) / max(len(step_ms), 1), 1),
        "loss_log": loss_log,
        "eval_log": eval_log,
        "manifest": manifest,
    }
    (args.out_dir / f"{name}_pretrain.json").write_text(json.dumps(summary, indent=2))
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "registry": registry.to_json(),
            "mc_maze_units": mc.n_units,
            "manifest": manifest,
            "seed": args.seed,
        },
        args.out_dir / f"{name}_pretrain.pt",
    )
    log.info("pretrain_done", out=str(args.out_dir / f"{name}_pretrain.pt"))


if __name__ == "__main__":
    main()
