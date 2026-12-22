"""Sliding-window evaluation on MC_Maze: continuous decoding, every model on the same windows.

Each window is 600 ms of spikes ending at the target bin (causal); the target is
hand velocity in that bin; windows step by 50 ms through every trial. Windows
are split by the NWB trials `split` column (val = the 574 val trials, the same
ones the trial-aligned protocol scores), and training windows never contain a
spike from a val or holdout trial (see cortex.data.nlb.sliding_windows).

Selection on the holdout, val scored once per model:
- Cortex: checkpoints trained by the FSDP loop (`python -m cortex.training.train`,
  which picks its step on the holdout); pass each with --checkpoint.
- GRU / Transformer: seed s holds out the same trials as Cortex seed s; the
  epoch is chosen on that holdout.
- Wiener: ridge alpha by 5-fold CV grouped by trial, on all train trials.

Comparisons are paired bootstrap intervals over val trials (each resample draws
whole trials, so the ~60 overlapping windows of a trial move together).

    python scripts/eval_sliding_window.py --checkpoint a.pt --checkpoint b.pt ...
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from cortex.data.nlb import EVENT_KEYS, NLBDataset, SessionData, collate_events, load_sessions
from cortex.models.config import CORTEX_S
from cortex.models.cortex import load_checkpoint_model
from cortex.training.baselines import (
    GRUDecoder,
    VanillaTransformer,
    WienerFilter,
    dense_loader,
    dense_windows,
    fit_on_holdout,
    history_features,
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
    sessions: list[SessionData], args: argparse.Namespace, n_hist: int
) -> dict[str, Any]:
    """Ridge on (n_hist chunks x neurons) mean rates; alpha by trial-grouped CV on train."""
    train, val = (
        NLBDataset(sessions, s, BIN_MS, args.window_ms, args.stride_ms, CORTEX_S.max_neurons)
        for s in ("train", "val")
    )

    def feats(ds: NLBDataset) -> Tensor:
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
    log.info("wiener_done", n_hist=n_hist, alpha=alpha)
    return {
        "preds": [pred],
        "alpha": alpha,
        "cv_r2": cv,
        "n_train_windows": len(train),
        "n_features": int(X_tr.shape[1]),
    }


def run_neural(
    kind: str, sessions: list[SessionData], args: argparse.Namespace, device: torch.device
) -> dict[str, Any]:
    preds, epochs, holdout_r2, n_params = [], [], [], 0
    for seed in range(args.seeds):
        ds = datasets(sessions, args, holdout_seed=seed)
        (X_tr, Y_tr), (X_ho, Y_ho), (X_va, Y_va) = (
            dense_windows(ds[s], args.baseline_bin_ms // BIN_MS)
            for s in ("train", "holdout", "val")
        )
        torch.manual_seed(seed)
        train = dense_loader(X_tr, Y_tr, batch_size=32, shuffle=True)
        held = dense_loader(X_ho, Y_ho, batch_size=256, shuffle=False)
        model: torch.nn.Module
        if kind == "gru":
            model, lr = GRUDecoder(X_tr.shape[2], 128, 2, 2), 1e-3
        else:
            model = VanillaTransformer(X_tr.shape[2], 256, 4, 4, X_tr.shape[1], 2)
            lr = 3e-4  # as in the trial-aligned eval; 1e-3 diverges for this size
        model, epoch, h_r2 = fit_on_holdout(model, train, held, lr, args.max_epochs, device)
        _, pred = predict(model, dense_loader(X_va, Y_va, 256, shuffle=False), device)
        preds.append(pred)
        epochs.append(epoch)
        holdout_r2.append(h_r2)
        n_params = sum(p.numel() for p in model.parameters())
        log.info("neural_seed_done", kind=kind, seed=seed, epoch=epoch, holdout_r2=round(h_r2, 4))
    return {
        "preds": preds,
        "selected_epoch": epochs,
        "holdout_r2": holdout_r2,
        "max_epochs": args.max_epochs,
        "bin_ms": args.baseline_bin_ms,
        "n_params": n_params,
    }


@torch.no_grad()
def cortex_predictions(
    val: NLBDataset, checkpoint: Path, device: torch.device
) -> tuple[Tensor, int, dict[str, Any]]:
    """(N_val, 2) predictions of one checkpoint at the token width it was trained
    with, its parameter count and its training protocol."""
    model, _, protocol = load_checkpoint_model(checkpoint, device)
    if protocol.get("protocol") != "sliding_window":
        raise ValueError(f"{checkpoint} was not trained on sliding windows: {protocol}")
    view = copy.copy(val)
    view.token_bin_ms = int(protocol.get("token_bin_ms", BIN_MS))
    loader = DataLoader(view, batch_size=256, shuffle=False, collate_fn=collate_events)
    preds = torch.cat(
        [model(*(b[k].to(device) for k in EVENT_KEYS))["behavior"].float().cpu() for b in loader]
    )
    return preds, sum(p.numel() for p in model.parameters()), protocol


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
        rows.append(f"| {name} | {m['r2']:.3f} | {seeds} | {vs} | {m['notes']} |")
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

Training windows never contain a spike from a holdout or val trial.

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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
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

    runs: dict[str, dict[str, Any]] = {}
    notes: dict[str, str] = {}
    if args.checkpoint:
        # The checkpoints are seeds of one model: one row, so they must agree.
        scored = [cortex_predictions(val, Path(c), device) for c in args.checkpoint]
        kinds = {(n_params, protocol.get("token_bin_ms")) for _, n_params, protocol in scored}
        if len(kinds) > 1:
            raise ValueError(f"checkpoints differ in size or token width: {sorted(kinds)}")
        ((n_params, token_bin_ms),) = kinds
        name = f"Cortex ({n_params / 1e6:.2f} M)"
        runs[name] = {"preds": [p for p, _, _ in scored], "checkpoints": args.checkpoint}
        notes[name] = f"{token_bin_ms} ms tokens, step chosen on holdout"
    for n_hist, label in ((1, "Wiener, mean rate"), (12, "Wiener, 12×50 ms history")):
        runs[label] = run_wiener(sessions, args, n_hist)
        notes[label] = f"CV alpha = {runs[label]['alpha']:g}"
    for kind, label in (("gru", "GRU"), ("transformer", "Transformer")):
        r = run_neural(kind, sessions, args, device)
        runs[label] = r
        notes[label] = (
            f"{r['bin_ms']} ms bins, {r['n_params'] / 1e3:.0f} K params, "
            f"epoch chosen on holdout ({', '.join(map(str, r['selected_epoch']))} of {r['max_epochs']})"
        )

    preds = {name: r["preds"] for name, r in runs.items()}
    point, boot = trial_bootstrap(y, preds, trials, args.n_boot)
    reference = next(iter(runs)) if args.checkpoint else ""
    models: dict[str, Any] = {}
    for name, r in runs.items():
        entry = {k: v for k, v in r.items() if k != "preds"}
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

    res = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": hardware_name(device),
        "torch": torch.__version__,
        "protocol": {
            "window_ms": args.window_ms,
            "stride_ms": args.stride_ms,
            "holdout_frac": args.holdout_frac,
            "n_train": len(ds["train"]),
            "n_holdout": len(ds["holdout"]),
            "n_val": len(val),
            "n_val_trials": len(np.unique(trials)),
        },
        "n_boot": args.n_boot,
        "reference": reference,
        "models": models,
    }
    write_md(res, args.out)
    print("  ".join(f"{k}={v['r2']:.4f}" for k, v in models.items()))


if __name__ == "__main__":
    main()
