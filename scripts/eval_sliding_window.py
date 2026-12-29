"""Sliding-window evaluation on MC_Maze: continuous decoding, every model on the same windows.

Each window is 600 ms of spikes ending at the target bin (causal); the target is
hand velocity in that bin; windows step by 50 ms through every trial. Windows
are split by the NWB trials `split` column (val = the 574 val trials, the same
ones the trial-aligned protocol scores), and training windows never contain a
bin of a val or holdout trial (see cortex.data.nlb.sliding_windows).

Selection on the holdout, val scored once per model:
- Cortex: checkpoints trained by the FSDP loop (`python -m cortex.training.train`,
  which picks its step on the holdout); pass each with --checkpoint.
- GRU / Transformer: seed s holds out the same trials as Cortex seed s; the
  epoch is chosen on that holdout.
- Wiener: ridge alpha by 5-fold CV grouped by trial, on all train trials.

Comparisons are paired bootstrap intervals over val trials (each resample draws
whole trials, so the ~60 overlapping windows of a trial move together).

Optional extra rows (off by default; the committed rows do not change with
them): --gru-variant adds one dense-training GRU (see GRU_VARIANTS, trained
and selected like the GRU), --extra-checkpoint a second Cortex model (e.g. a
5 ms train-stride recipe), --cortex-row a further one under its own label
(repeatable), --transformer-checkpoint the tuned Transformer
(scripts/tune_baseline.py transformer export). Each extra row also gets its paired difference
against every other row ("this_minus"), including the committed row it would
replace ("baseline").

    python scripts/eval_sliding_window.py --checkpoint a.pt --checkpoint b.pt ...
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from cortex.data.nlb import (
    EVENT_KEYS,
    NLBDataset,
    Sample,
    SessionData,
    collate_events,
    load_sessions,
)
from cortex.models.config import CORTEX_S
from cortex.models.cortex import load_checkpoint_model
from cortex.training.baselines import (
    CausalGRU,
    GRUDecoder,
    LastStep,
    StreamingSegments,
    VanillaTransformer,
    WienerFilter,
    WindowDataset,
    cycle,
    dense_loader,
    dense_windows,
    fit_on_holdout,
    fit_steps_on_holdout,
    history_features,
    lazy_dense_loader,
    predict,
    ridge_cv,
)
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name, select_device
from cortex.utils.logging import configure_logging, get_logger

configure_logging(level="INFO", json=False)
log = get_logger(__name__)

BIN_MS = 5
ALPHAS = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4]
OUT = Path("benchmarks/training/sliding_window.md")

# Dense-training GRUs (benchmarks/training/dense_training.md). Each is trained
# with the GRU's optimiser (AdamW, lr 1e-3, batch 32) and selected on the same
# whole-trial holdout at 10 evenly spaced evals (the GRU's 10 epochs):
# - uni: unidirectional GRU on the sliding train windows, epochs as the GRU;
# - stream: unidirectional GRU on 3.2 s streaming segments with a loss at every
#   50 ms step, for the GRU's training compute in GRU cell evaluations; scored
#   on the 600 ms windows (its last step), like every other model;
# - stride5: the GRU itself on 5 ms-stride train windows (10x as many,
#   phase-shifted), for the GRU's number of training samples.
GRU_VARIANTS = {
    "uni": "GRU, unidirectional",
    "stream": "GRU, streaming per-step loss",
    "stride5": "GRU, 5 ms train stride",
}
DENSE_STRIDE_MS = 5
SEGMENT_STEPS = 64  # 3.2 s of 50 ms steps, the history probe's segments
GRU_LAYERS = 2


def gru_cell_evals(samples: int, steps: int, directions: int) -> int:
    """GRU cell evaluations of a training budget: one per sample, 50 ms step,
    layer and direction (forward pass; the backward pass scales with it)."""
    return samples * steps * GRU_LAYERS * directions


def datasets(
    sessions: list[SessionData], args: argparse.Namespace, holdout_seed: int
) -> dict[str, NLBDataset]:
    return {
        split: NLBDataset(
            sessions,
            split,
            BIN_MS,
            args.window_ms,
            args.stride_ms,
            CORTEX_S.max_neurons,
            holdout_frac=args.holdout_frac,
            holdout_seed=holdout_seed,
        )
        for split in ("train", "holdout", "val")
    }


def run_wiener(
    sessions: list[SessionData],
    args: argparse.Namespace,
    n_hist: int,
    extra: dict[str, WindowDataset] | None = None,
) -> dict[str, Any]:
    """Ridge on (n_hist chunks x neurons) mean rates; alpha by trial-grouped CV on train.

    `extra` are more evaluation sets (e.g. per-bin windows), predicted by the
    same fit into "extra_preds"; they do not change the val predictions.
    """
    train, val = (
        NLBDataset(sessions, s, BIN_MS, args.window_ms, args.stride_ms, CORTEX_S.max_neurons)
        for s in ("train", "val")
    )

    def feats(ds: WindowDataset) -> Tensor:
        return torch.from_numpy(
            np.stack([history_features(ds.window_counts(i), n_hist) for i in range(len(ds))])
        )

    X_tr, Y_tr = feats(train), torch.from_numpy(train.targets_normalized)
    groups = np.array([t for _, t in train.trial_ids])
    alpha, cv = ridge_cv(X_tr, Y_tr, ALPHAS, groups=groups)
    model = WienerFilter(X_tr.shape[1], 2, alpha=alpha)
    model.fit_closed_form(X_tr, Y_tr)
    with torch.no_grad():
        pred = model(feats(val))
        extra_preds = {name: [model(feats(ds))] for name, ds in (extra or {}).items()}
    log.info("wiener_done", n_hist=n_hist, alpha=alpha)
    return {
        "preds": [pred],
        "extra_preds": extra_preds,
        "alpha": alpha,
        "cv_r2": cv,
        "n_train_windows": len(train),
        "n_features": int(X_tr.shape[1]),
    }


def run_neural(
    kind: str,
    sessions: list[SessionData],
    args: argparse.Namespace,
    device: torch.device,
    extra: Callable[[int], dict[str, WindowDataset]] | None = None,
) -> dict[str, Any]:
    """GRU, Transformer or a GRU_VARIANTS row per seed, epoch (or step) chosen
    on that seed's holdout (see fit_neural).

    `extra(seed)` gives more evaluation sets for that seed's model (e.g. its
    per-bin holdout), predicted after val into "extra_preds" {name: [per seed]}.
    Each seed reseeds torch before building its loader, so they cannot change
    the val predictions of this seed or the next.
    """
    preds, epochs, holdout_r2, n_params = [], [], [], 0
    extra_preds: dict[str, list[Tensor]] = {}
    budgets: list[dict[str, Any]] = []
    for seed in range(args.seeds):
        ds = datasets(sessions, args, holdout_seed=seed)
        (X_tr, Y_tr), (X_ho, Y_ho), (X_va, Y_va) = (
            dense_windows(ds[s], args.baseline_bin_ms // BIN_MS)
            for s in ("train", "holdout", "val")
        )
        model, epoch, h_r2, budget = fit_neural(
            kind, sessions, args, ds, (X_tr, Y_tr), (X_ho, Y_ho), seed, seed, device
        )
        budgets.append(budget)
        _, pred = predict(model, dense_loader(X_va, Y_va, 256, shuffle=False), device)
        preds.append(pred)
        for name, extra_ds in (extra(seed) if extra else {}).items():
            X_ex, Y_ex = dense_windows(extra_ds, args.baseline_bin_ms // BIN_MS)
            _, p_ex = predict(model, dense_loader(X_ex, Y_ex, 256, shuffle=False), device)
            extra_preds.setdefault(name, []).append(p_ex)
        epochs.append(epoch)
        holdout_r2.append(h_r2)
        n_params = sum(p.numel() for p in model.parameters())
        log.info("neural_seed_done", kind=kind, seed=seed, epoch=epoch, holdout_r2=round(h_r2, 4))
    out = {
        "preds": preds,
        "extra_preds": extra_preds,
        "selected_epoch": epochs,
        "holdout_r2": holdout_r2,
        "max_epochs": args.max_epochs,
        "bin_ms": args.baseline_bin_ms,
        "n_params": n_params,
    }
    if kind in GRU_VARIANTS:  # extra rows only: the committed entries keep their keys
        out["budget"] = budgets
    return out


def run_tuned_transformer(
    sessions: list[SessionData],
    val: NLBDataset,
    args: argparse.Namespace,
    device: torch.device,
    extra: Callable[[int], dict[str, WindowDataset]] | None = None,
) -> dict[str, Any]:
    """The tuned Transformer's row, in run_neural's format, from the checkpoints
    `scripts/tune_baseline.py transformer export` writes (args.transformer_checkpoint,
    seeds 0, 1, ... in order). Nothing is trained; each checkpoint must
    reproduce the holdout R² it was selected with (to 1e-5: the thread count
    may differ from the sweep's)."""
    factor = args.baseline_bin_ms // BIN_MS
    row: dict[str, Any] = {"preds": [], "extra_preds": {}, "selected_step": [], "holdout_r2": []}

    def run(model: torch.nn.Module, ds: WindowDataset) -> tuple[Tensor, Tensor]:
        return predict(model, dense_loader(*dense_windows(ds, factor), 256, shuffle=False), device)

    for seed, path in enumerate(args.transformer_checkpoint):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["seed"] != seed:
            raise ValueError(f"{path} is seed {ckpt['seed']}, expected {seed}: pass seeds in order")
        model = VanillaTransformer(**ckpt["model"]).to(device)
        model.load_state_dict(ckpt["state"])
        h_r2 = r2_score(*run(model, datasets(sessions, args, holdout_seed=seed)["holdout"]))
        if abs(h_r2 - ckpt["holdout_r2"]) > 1e-5:
            raise ValueError(f"{path}: holdout R² {h_r2}, selected with {ckpt['holdout_r2']}")
        row["preds"].append(run(model, val)[1])
        for name, ds in (extra(seed) if extra else {}).items():
            row["extra_preds"].setdefault(name, []).append(run(model, ds)[1])
        row["selected_step"].append(ckpt["selected_step"])
        row["holdout_r2"].append(ckpt["holdout_r2"])
        row |= {"arm": ckpt["arm"], "recipe": ckpt["recipe"], "steps": ckpt["steps"]}
        row["n_params"] = sum(p.numel() for p in model.parameters())
    return {
        **row,
        "bin_ms": args.baseline_bin_ms,
        "transformer_checkpoints": args.transformer_checkpoint,
    }


def fit_neural(
    kind: str,
    sessions: list[SessionData],
    args: argparse.Namespace,
    ds: dict[str, NLBDataset],
    train_xy: tuple[Tensor, Tensor],
    holdout_xy: tuple[Tensor, Tensor],
    seed: int,
    holdout_seed: int,
    device: torch.device,
) -> tuple[torch.nn.Module, int, float, dict[str, Any]]:
    """One seed of a windowed decoder ("gru", "transformer" or a GRU_VARIANTS
    key), selected on the whole-trial holdout of `ds` (built with
    `holdout_seed`): (model mapping (B, T, N) windows to (B, 2), selected epoch
    or step, its holdout R², the training budget and fit time). `train_xy` /
    `holdout_xy` are ds' 50 ms dense windows.

    "gru" and "transformer" are the committed baselines, unchanged. A variant's
    budget is set from the GRU's on the same train windows: max_epochs passes
    over them, i.e. max_epochs * len(train) samples.
    """
    (X_tr, Y_tr), (X_ho, Y_ho) = train_xy, holdout_xy
    factor = args.baseline_bin_ms // BIN_MS
    n_steps = X_tr.shape[1]  # 50 ms steps per window
    samples = args.max_epochs * len(X_tr)
    t0 = time.process_time(), time.time()
    torch.manual_seed(seed)
    model: torch.nn.Module
    if kind not in GRU_VARIANTS:
        train = dense_loader(X_tr, Y_tr, batch_size=32, shuffle=True)
        held = dense_loader(X_ho, Y_ho, batch_size=256, shuffle=False)
        if kind == "gru":
            model, lr = GRUDecoder(X_tr.shape[2], 128, 2, 2), 1e-3
        else:
            model = VanillaTransformer(X_tr.shape[2], 256, 4, 4, X_tr.shape[1], 2)
            lr = 3e-4  # as in the trial-aligned eval; 1e-3 diverges for this size
        model, epoch, h_r2 = fit_on_holdout(model, train, held, lr, args.max_epochs, device)
        budget: dict[str, Any] = {"samples": samples}
        if kind == "gru":
            budget["cell_evals"] = gru_cell_evals(samples, n_steps, 2)
        return model, epoch, h_r2, _timed(budget, t0)

    if device.type != "cpu":
        raise ValueError("the GRU variants train on CPU only")
    held = dense_loader(X_ho, Y_ho, batch_size=256, shuffle=False)
    batches_per_epoch = math.ceil(len(X_tr) / 32)

    def score(m: torch.nn.Module) -> float:
        return r2_score(*predict(m, held, device))

    if kind == "uni":
        model = LastStep(CausalGRU(X_tr.shape[2]))
        train = dense_loader(X_tr, Y_tr, batch_size=32, shuffle=True)
        model, step, h_r2 = fit_on_holdout(model, train, held, 1e-3, args.max_epochs, device)
        budget = {"samples": samples, "cell_evals": gru_cell_evals(samples, n_steps, 1)}
    elif kind == "stride5":
        model = GRUDecoder(X_tr.shape[2], 128, 2, 2)
        dense = NLBDataset(
            sessions,
            "train",
            BIN_MS,
            args.window_ms,
            DENSE_STRIDE_MS,
            CORTEX_S.max_neurons,
            holdout_frac=args.holdout_frac,
            holdout_seed=holdout_seed,
        )
        np.testing.assert_array_equal(dense.behavior_std, ds["train"].behavior_std)
        batches = cycle(lazy_dense_loader(dense, factor, batch_size=32, shuffle=True))
        steps = args.max_epochs * batches_per_epoch  # the GRU's optimizer steps and samples
        model, step, h_r2, _ = fit_steps_on_holdout(
            model, batches.__next__, score, 1e-3, steps, batches_per_epoch
        )
        budget = {
            "samples": steps * 32,  # the GRU's samples, up to its last partial batch per epoch
            "cell_evals": gru_cell_evals(steps * 32, n_steps, 2),
            "train_windows": len(dense),
            "optimizer_steps": steps,
        }
    else:  # stream
        if len(sessions) != 1:
            raise ValueError("streaming segments are built from a single session")
        segments = StreamingSegments.from_session(
            sessions[0],
            ds["train"].behavior_mean,
            ds["train"].behavior_std,
            SEGMENT_STEPS,
            factor,
            args.holdout_frac,
            holdout_seed,
        )
        rng = np.random.default_rng(seed)
        inner = CausalGRU(X_tr.shape[2])
        cells = gru_cell_evals(samples, n_steps, 2)  # the GRU's budget
        steps = round(cells / gru_cell_evals(32, SEGMENT_STEPS, 1))
        inner, step, h_r2, _ = fit_steps_on_holdout(
            inner,
            lambda: segments.sample(rng, 32),
            lambda m: score(LastStep(m)),
            1e-3,
            steps,
            math.ceil(steps / args.max_epochs),
        )
        model = LastStep(inner)
        budget = {
            "samples": steps * 32,
            "targets": steps * 32 * SEGMENT_STEPS,
            "cell_evals": gru_cell_evals(steps * 32, SEGMENT_STEPS, 1),
            "optimizer_steps": steps,
            "segment_steps": SEGMENT_STEPS,
            "n_segment_starts": len(segments.starts),
        }
    return model, step, h_r2, _timed(budget, t0)


def _timed(budget: dict[str, Any], t0: tuple[float, float]) -> dict[str, Any]:
    """`budget` plus the CPU and wall seconds since t0 = (process_time, time) and the threads."""
    budget["fit_cpu_s"] = round(time.process_time() - t0[0], 1)
    budget["fit_wall_s"] = round(time.time() - t0[1], 1)
    budget["threads"] = torch.get_num_threads()
    return budget


CortexExtra = Callable[[dict[str, Any]], Sequence[Dataset[Sample]]]


@torch.no_grad()
def cortex_predictions(
    val: NLBDataset, checkpoint: Path, device: torch.device, extra: CortexExtra | None = None
) -> tuple[Tensor, list[Tensor], int, dict[str, Any]]:
    """(N_val, 2) predictions of one checkpoint at the token width it was trained
    with, its predictions on `extra(protocol)` (more datasets with a
    `token_bin_ms` attribute, e.g. the per-bin holdout of the checkpoint's
    seed), its parameter count and its training protocol."""
    model, _, protocol = load_checkpoint_model(checkpoint, device)
    if protocol.get("protocol") != "sliding_window":
        raise ValueError(f"{checkpoint} was not trained on sliding windows: {protocol}")

    def run(ds: Dataset[Sample]) -> Tensor:
        view = copy.copy(ds)
        view.token_bin_ms = int(protocol.get("token_bin_ms", BIN_MS))  # type: ignore[attr-defined]
        loader = DataLoader(view, batch_size=256, shuffle=False, collate_fn=collate_events)
        return torch.cat(
            [
                model(*(b[k].to(device) for k in EVENT_KEYS))["behavior"].float().cpu()
                for b in loader
            ]
        )

    preds = run(val)
    extra_preds = [run(ds) for ds in extra(protocol)] if extra else []
    return preds, extra_preds, sum(p.numel() for p in model.parameters()), protocol


def trial_bootstrap(
    y: np.ndarray, preds: dict[str, list[Tensor]], trials: np.ndarray, n_boot: int, seed: int = 0
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Mean single-seed val R² of each model, on the full val set and on n_boot
    resamples of whole val trials (the same resamples for every model)."""
    uniq, k = np.unique(trials, return_inverse=True)
    K = len(uniq)
    onehot = np.zeros((len(y), K))
    onehot[np.arange(len(y)), k] = 1.0
    n, sy, syy = onehot.sum(0), onehot.T @ y, onehot.T @ (y**2)  # per trial
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot + 1, K))
    counts[0] = 1.0  # row 0: the full val set
    draws = rng.integers(0, K, size=(n_boot, K))
    np.add.at(counts, (np.repeat(np.arange(1, n_boot + 1), K), draws.ravel()), 1.0)
    ss_tot = counts @ syy - (counts @ sy) ** 2 / (counts @ n)[:, None]

    def r2(pred: np.ndarray) -> np.ndarray:
        ss_res = counts @ (onehot.T @ (y - pred) ** 2)
        out: np.ndarray = (1 - ss_res / ss_tot).mean(-1)
        return out

    per_model = {name: np.mean([r2(p.numpy()) for p in ps], axis=0) for name, ps in preds.items()}
    return {name: float(v[0]) for name, v in per_model.items()}, {
        name: v[1:] for name, v in per_model.items()
    }


def score_models(
    y: np.ndarray,
    trials: np.ndarray,
    runs: dict[str, dict[str, Any]],
    notes: dict[str, str],
    reference: str,
    n_boot: int,
) -> dict[str, Any]:
    """The report's model entries: each run's metadata, its val R² (mean of
    seeds), per-seed R² and, against `reference`, the paired bootstrap difference.
    A run with a "baseline" key (an extra row) also gets this − every other run."""
    preds = {name: r["preds"] for name, r in runs.items()}
    point, boot = trial_bootstrap(y, preds, trials, n_boot)
    models: dict[str, Any] = {}
    for name, r in runs.items():
        entry = {k: v for k, v in r.items() if k not in ("preds", "extra_preds")}
        if "baseline" in r:
            entry["this_minus"] = {
                other: {
                    "point": point[name] - point[other],
                    "lo": float(np.percentile(boot[name] - boot[other], 2.5)),
                    "hi": float(np.percentile(boot[name] - boot[other], 97.5)),
                    "p_positive": float((boot[name] > boot[other]).mean()),
                }
                for other in runs
                if other != name
            }
        entry["r2"] = point[name]
        entry["r2_seeds"] = [r2_score(torch.from_numpy(y), q) for q in r["preds"]]
        entry["notes"] = notes[name]
        if reference and name != reference:
            d = boot[reference] - boot[name]
            entry["cortex_minus_this"] = {
                "point": point[reference] - point[name],
                "lo": float(np.percentile(d, 2.5)),
                "hi": float(np.percentile(d, 97.5)),
                "p_cortex_better": float((d > 0).mean()),
            }
        models[name] = entry
    return models


def add_protocol_args(p: argparse.ArgumentParser) -> None:
    """The sliding protocol's options (windows, holdout, baseline training)."""
    p.add_argument("--data-root", default="./data")
    p.add_argument("--checkpoint", action="append", default=[], help="Cortex seed; repeat")
    p.add_argument("--device", default="cpu")
    p.add_argument("--window-ms", type=int, default=600)
    p.add_argument("--stride-ms", type=int, default=50)
    p.add_argument("--holdout-frac", type=float, default=0.1)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-epochs", type=int, default=10)
    p.add_argument("--baseline-bin-ms", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument(
        "--gru-variant",
        choices=sorted(GRU_VARIANTS),
        help="add one dense-training GRU row (GRU_VARIANTS), compared with the GRU",
    )
    p.add_argument(
        "--extra-checkpoint",
        action="append",
        default=[],
        help="seed of a second Cortex row, compared with the --checkpoint row; repeat",
    )
    p.add_argument("--extra-label", default="Cortex, 5 ms train stride", help="its row name")
    p.add_argument(
        "--cortex-row",
        nargs="+",
        action="append",
        default=[],
        metavar=("LABEL", "CHECKPOINT"),
        help="label and every seed of a further Cortex row, compared with the Cortex row "
        "before it; repeat",
    )
    p.add_argument(
        "--transformer-checkpoint",
        action="append",
        default=[],
        help="seed of the tuned Transformer row, compared with the Transformer; repeat",
    )


def sliding_runs(
    sessions: list[SessionData],
    val: NLBDataset,
    args: argparse.Namespace,
    device: torch.device,
    cortex_extra: CortexExtra | None = None,
    wiener_extra: dict[str, WindowDataset] | None = None,
    neural_extra: Callable[[int], dict[str, WindowDataset]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Every model of the sliding report (Cortex checkpoints, two Wiener filters,
    GRU, Transformer) with its val predictions, and the report notes.

    The *_extra arguments add evaluation sets (see run_wiener / run_neural and
    cortex_predictions); the Cortex row's "extra_preds" is one list per
    checkpoint, in `cortex_extra`'s order.
    """
    runs: dict[str, dict[str, Any]] = {}
    notes: dict[str, str] = {}
    cortex_rows = [("", args.checkpoint)]
    if args.extra_checkpoint:
        if not args.checkpoint:
            raise ValueError("--extra-checkpoint is compared with the --checkpoint row")
        if args.extra_label in ("", "Cortex"):
            raise ValueError("--extra-label must differ from the reference row's label (Cortex)")
        cortex_rows.append((args.extra_label, args.extra_checkpoint))
    for label, *checkpoints in args.cortex_row:
        if not args.checkpoint or not checkpoints or label in ("Cortex", *dict(cortex_rows)):
            raise ValueError(
                f"--cortex-row {label!r}: needs its own label, checkpoints and a "
                "--checkpoint row to compare with"
            )
        cortex_rows.append((label, checkpoints))
    for label, checkpoints in cortex_rows:
        if not checkpoints:
            continue
        # The checkpoints are seeds of one model: one row, so they must agree.
        scored = [cortex_predictions(val, Path(c), device, cortex_extra) for c in checkpoints]
        kinds = {(n_params, protocol.get("token_bin_ms")) for *_, n_params, protocol in scored}
        if len(kinds) > 1:
            raise ValueError(f"checkpoints differ in size or token width: {sorted(kinds)}")
        ((n_params, token_bin_ms),) = kinds
        name = f"{label or 'Cortex'} ({n_params / 1e6:.2f} M)"
        replaces = next(reversed(runs), None)  # the Cortex row before this one
        runs[name] = {
            "preds": [p for p, *_ in scored],
            "extra_preds": [e for _, e, *_ in scored],
            "checkpoints": checkpoints,
        }
        notes[name] = f"{token_bin_ms} ms tokens, step chosen on holdout"
        if label:
            runs[name]["baseline"] = replaces
            strides = {p.get("train_stride_ms", p["stride_ms"]) for *_, p in scored}
            notes[name] += f", train stride {'/'.join(map(str, sorted(strides)))} ms"
    for n_hist, label in ((1, "Wiener, mean rate"), (12, "Wiener, 12×50 ms history")):
        runs[label] = run_wiener(sessions, args, n_hist, wiener_extra)
        notes[label] = f"CV alpha = {runs[label]['alpha']:g}"
    for kind, label in (("gru", "GRU"), ("transformer", "Transformer")):
        r = run_neural(kind, sessions, args, device, neural_extra)
        runs[label] = r
        notes[label] = (
            f"{r['bin_ms']} ms bins, {r['n_params'] / 1e3:.0f} K params, "
            f"epoch chosen on holdout ({', '.join(map(str, r['selected_epoch']))} of {r['max_epochs']})"
        )
    if args.gru_variant:
        label = GRU_VARIANTS[args.gru_variant]
        r = run_neural(args.gru_variant, sessions, args, device, neural_extra)
        r["baseline"] = "GRU"
        runs[label] = r
        unit = "epoch" if args.gru_variant == "uni" else "step"
        last = r["max_epochs"] if unit == "epoch" else r["budget"][0]["optimizer_steps"]
        notes[label] = (
            f"{r['bin_ms']} ms bins, {r['n_params'] / 1e3:.0f} K params, {unit} chosen on "
            f"holdout ({', '.join(map(str, r['selected_epoch']))} of {last})"
        )
    if args.transformer_checkpoint:
        label = "Transformer, tuned"
        r = run_tuned_transformer(sessions, val, args, device, neural_extra)
        r["baseline"] = "Transformer"
        runs[label] = r
        notes[label] = (
            f"{r['bin_ms']} ms bins, {r['n_params'] / 1e3:.0f} K params, sweep arm {r['arm']}, "
            f"step chosen on holdout ({', '.join(map(str, r['selected_step']))} of {r['steps']})"
        )
    return runs, notes


def write_md(res: dict[str, Any], out: Path) -> None:
    p = res["protocol"]
    rows = []
    for name, m in res["models"].items():
        seeds = ", ".join(f"{r:.3f}" for r in m["r2_seeds"])
        diff = m.get("cortex_minus_this")
        vs = (
            "reference"
            if name == res["reference"]
            else f"{diff['point']:+.3f} [{diff['lo']:+.3f}, {diff['hi']:+.3f}]" if diff else "—"
        )
        notes = m["notes"]
        if "baseline" in m:  # extra rows only
            d = m["this_minus"][m["baseline"]]
            notes += f"; − {m['baseline']}: {d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
        rows.append(f"| {name} | {m['r2']:.3f} | {seeds} | {vs} | {notes} |")
    md = f"""# Sliding-window evaluation (MC_Maze)

Measured {res['date']} on **{res['hardware']}** (torch {res['torch']}).
Script: `scripts/eval_sliding_window.py`; raw numbers: `{out.with_suffix('.json').name}`.

## Protocol

| Field | Value |
|---|---|
| Data | MC_Maze (DANDI 000128), train+behavior file |
| Window | {p['window_ms']} ms of spikes ending at the target bin (causal), {BIN_MS} ms bins |
| Target | z-scored hand velocity in the window's last bin |
| Stride | {p['stride_ms']} ms through every trial |
| Splits | NWB trials `split` column, by the trial the target falls in |
| Train / holdout / val windows | {p['n_train']} / {p['n_holdout']} / {p['n_val']} (seed 0) |
| Val trials | {p['n_val_trials']} |
| Selection | holdout ({p['holdout_frac']:.0%} of train trials, drawn per seed); val scored once |

Training windows never contain a 5 ms bin of a holdout or val trial.

## Results (val R², mean over x/y velocity)

R² is the mean of the single-seed scores. "Cortex − model" is the paired
difference with a 95% bootstrap interval over val trials ({res['n_boot']}
resamples of whole trials); an interval that contains 0 is not resolvable. The
interval covers which trials are in val, not which seeds were trained; the
seed-to-seed spread is in the Seeds column.

| Model | R² | Seeds | Cortex − model [95% CI] | Notes |
|---|---|---|---|---|
{chr(10).join(rows)}
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    log.info("results_written", path=str(out))


def sliding_protocol(args: argparse.Namespace, ds: dict[str, NLBDataset]) -> dict[str, Any]:
    """The report's protocol block: window, stride, holdout and set sizes (seed 0)."""
    return {
        "window_ms": args.window_ms,
        "stride_ms": args.stride_ms,
        "holdout_frac": args.holdout_frac,
        "n_train": len(ds["train"]),
        "n_holdout": len(ds["holdout"]),
        "n_val": len(ds["val"]),
        "n_val_trials": len({t for _, t in ds["val"].trial_ids}),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_protocol_args(p)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    device = select_device(preference=args.device)
    sessions = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    ds = datasets(sessions, args, holdout_seed=0)
    val = ds["val"]
    y = val.targets_normalized
    trials = np.array([t for _, t in val.trial_ids])

    runs, notes = sliding_runs(sessions, val, args, device)
    reference = next(iter(runs)) if args.checkpoint else ""
    models = score_models(y, trials, runs, notes, reference, args.n_boot)

    res = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": hardware_name(device),
        "torch": torch.__version__,
        "protocol": sliding_protocol(args, ds),
        "n_boot": args.n_boot,
        "reference": reference,
        "models": models,
    }
    write_md(res, args.out)
    print("  ".join(f"{k}={v['r2']:.4f}" for k, v in models.items()))


if __name__ == "__main__":
    main()
