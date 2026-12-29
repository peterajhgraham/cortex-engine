"""Why does POYO report a transformer ahead of a GRU on MC_Maze? Two tests on the holdout.

POYO's transformer sees spikes from after the time it predicts and its GRU does not, and its GRU
reads 5 ms bins. Both are tried on this repo's GRU and Transformer, recipes frozen. The
comparison and the rules, fixed before the first fit, are in
benchmarks/training/experiments/README.md, "Why POYO finds the opposite order".
No val target is read.

    python scripts/screen_poyo_order.py fit G0-5ms --seed 0 --threads 2   # every arm, seeds 0-2
    python scripts/screen_poyo_order.py report
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tune_baseline as tune
from eval_sliding_window import BIN_MS, add_protocol_args, trial_bootstrap
from screen_dense_training import OUT_DIR, ci, split
from torch import Tensor

from cortex.data.nlb import NLBDataset, SessionData, load_sessions, training_segments
from cortex.models.config import CORTEX_S
from cortex.training.baselines import GRUDecoder, dense_loader, dense_windows, predict
from cortex.utils.logging import get_logger

log = get_logger(__name__)

OUT = OUT_DIR / "poyo_order_holdout.json"
FUTURE_MS = 400  # 1 s windows in total, POYO's length
WINDOW_MS, TOKEN_MS = 600, 50


class TargetStepGRU(GRUDecoder):
    """The GRU baseline read at the target's bin instead of the window's last one."""

    def forward(self, x: Tensor) -> Tensor:
        """(B, T, n_neurons) -> (B, behavior_dim)"""
        out: Tensor = self.head(self.gru(x)[0][:, WINDOW_MS // TOKEN_MS - 1])
        return out


tune.MODELS["gru_target_step"] = TargetStepGRU

K = replace(tune.G0, cortex_samples=True)
T1 = tune.TRANSFORMER.amendment["sched+long"]


@dataclass(frozen=True)
class Arm:
    kind: str
    recipe: tune.Recipe
    bin_ms: int = TOKEN_MS
    future_ms: int = 0


ARMS = {
    "G0-5ms": Arm("gru", tune.G0, bin_ms=BIN_MS),
    "G0-future": Arm("gru", tune.G0, future_ms=FUTURE_MS),
    "K-future": Arm("gru", K, future_ms=FUTURE_MS),
    "K-future-target-step": Arm("gru_target_step", K, future_ms=FUTURE_MS),
    "T1-future": Arm("transformer", T1, future_ms=FUTURE_MS),
}
# Fits of the same recipes without the change: (a - b) pairs for the report.
BASES = ("G0", "K", "T1")
PAIRS = (
    ("G0-5ms", "G0"),
    ("T1", "G0-5ms"),
    ("G0-future", "G0"),
    ("K-future", "K"),
    ("K-future-target-step", "K"),
    ("T1-future", "T1"),
    ("T1", "K"),
    ("T1-future", "G0-future"),
    ("T1-future", "K-future"),
    ("T1-future", "K-future-target-step"),
)


def with_future(ds: NLBDataset, future_ms: int, clean_starts: np.ndarray | None) -> NLBDataset:
    """The same targets, each window extended by the spikes of the next `future_ms`.

    Drops windows that would run past the recording and, given `clean_starts` (the starts
    of the extended spans that touch only train trials), every other window.
    """
    extra = future_ms // ds.bin_size_ms
    start, end = (np.array([w[i] for w in ds.windows]) for i in (1, 2))
    keep = end + extra <= len(ds.sessions[0].bin_counts)
    if clean_starts is not None:
        keep &= np.isin(start, clean_starts)
    idx = np.flatnonzero(keep)
    out = copy.copy(ds)
    out.window_bins = ds.window_bins + extra
    out.windows = [(0, int(start[i]), int(end[i]) + extra) for i in idx]
    out.trial_ids = [ds.trial_ids[i] for i in idx]
    out.offsets_ms = [ds.offsets_ms[i] for i in idx] if ds.offsets_ms else []
    out.targets_normalized = ds.targets_normalized[idx]
    return out


def fit_paths(args: argparse.Namespace, arm: str, seed: int) -> tuple[Path, Path]:
    stem = args.cache / f"{arm}_seed{seed}"
    return Path(f"{stem}.json"), Path(f"{stem}.pt")


def sessions_of(args: argparse.Namespace) -> list[SessionData]:
    return load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )


def run_fit(args: argparse.Namespace) -> None:
    path, tensor_path = fit_paths(args, args.arm, args.seed)
    if path.exists():
        return
    arm, sessions = ARMS[args.arm], sessions_of(args)
    args.baseline_bin_ms = arm.bin_ms

    def view(ds: NLBDataset) -> NLBDataset:
        if not arm.future_ms:
            return ds
        length = (args.window_ms + arm.future_ms) // BIN_MS
        clean, _ = training_segments(
            sessions[0], length, holdout_frac=args.holdout_frac, holdout_seed=args.seed
        )
        # Only train windows must stay clear of other trials.
        is_train = holdout_ids.isdisjoint(ds.trial_ids)
        return with_future(ds, arm.future_ms, clean if is_train else None)

    holdout_ids = set(split(sessions, args, "holdout", args.seed).trial_ids)
    summary, tensors = tune.fit(arm.kind, arm.recipe, sessions, args, args.seed, view)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, tensor_path)
    path.write_text(json.dumps(summary | {"bin_ms": arm.bin_ms, "future_ms": arm.future_ms}))
    log.info("fit_done", arm=args.arm, seed=args.seed, r2=summary["whole_trial_r2"])


def base_predictions(
    args: argparse.Namespace, name: str, seed: int, held: NLBDataset, key: str
) -> Tensor:
    """Holdout predictions of a committed recipe: cached fits of the GRU search, T1's checkpoint."""
    if name != "T1":
        out: Tensor = torch.load(args.gru_cache / f"{name}_seed{seed}.pt")[key]
        return out
    ckpt = torch.load(args.transformer_dir / f"transformer_tuned_sliding_seed{seed}_final.pt")
    net = tune.MODELS["transformer"](**ckpt["model"])
    net.load_state_dict(ckpt["state"])
    x, y = dense_windows(held, TOKEN_MS // BIN_MS)
    return predict(net, dense_loader(x, y, 256, False), torch.device("cpu"))[1]


def report(args: argparse.Namespace) -> None:
    missing = [
        str(p) for a in ARMS for s in range(3) if not (p := fit_paths(args, a, s)[0]).exists()
    ]
    if missing:
        raise SystemExit(f"not fitted yet: {missing}")
    sessions = sessions_of(args)
    names = [*BASES, *ARMS]
    scores: dict[str, dict[str, list[float]]] = {n: {s: [] for s in tune.SETS} for n in names}
    points: dict[tuple[str, str, str], list[float]] = {}
    boots: dict[tuple[str, str, str], list[np.ndarray]] = {}
    for seed in range(3):
        for key in tune.SETS:
            held = split(sessions, args, "holdout", seed, key == "per_bin")
            preds = {n: [base_predictions(args, n, seed, held, key)] for n in BASES}
            preds |= {n: [torch.load(fit_paths(args, n, seed)[1])[key]] for n in ARMS}
            sizes = {n: len(p[0]) for n, p in preds.items()}
            if set(sizes.values()) != {len(held)}:
                raise SystemExit(f"arms were not scored on the same targets: {sizes}")
            trials = np.array([t for _, t in held.trial_ids])
            point, boot = trial_bootstrap(
                held.targets_normalized, preds, trials, args.n_boot, seed=seed
            )
            for n in names:
                scores[n][key].append(point[n])
            for a, b in PAIRS:
                points.setdefault((key, a, b), []).append(point[a] - point[b])
                boots.setdefault((key, a, b), []).append(boot[a] - boot[b])
    fits = {n: [json.loads(fit_paths(args, n, s)[0].read_text()) for s in range(3)] for n in ARMS}
    res: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": sorted({f["hardware"] for fs in fits.values() for f in fs}),
        "torch": torch.__version__,
        "no_val_read": True,
        "n_boot": args.n_boot,
        "holdout_r2": {n: s | {"mean": float(np.mean(s[tune.SETS[0]]))} for n, s in scores.items()},
        "differences": {
            key: {
                f"{a} - {b}": ci(
                    np.mean(boots[key, a, b], axis=0), float(np.mean(points[key, a, b]))
                )
                | {"seeds": points[key, a, b]}
                for a, b in PAIRS
            }
            for key in tune.SETS
        },
        "fits": fits,
    }
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    log.info("written", path=str(args.out))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    fit_p = sub.add_parser("fit", help="train one arm and seed")
    fit_p.add_argument("arm", choices=list(ARMS))
    fit_p.add_argument("--seed", type=int, default=0)
    report_p = sub.add_parser("report", help="score every arm and write the JSON")
    report_p.add_argument("--out", type=Path, default=OUT)
    report_p.add_argument(
        "--gru-cache", type=Path, default=Path("checkpoints/tune_gru"), help="make tune-gru's fits"
    )
    report_p.add_argument(
        "--transformer-dir", type=Path, default=Path("benchmarks/training/sliding")
    )
    for q in (fit_p, report_p):
        add_protocol_args(q)
        q.add_argument("--threads", type=int, default=2)
        q.add_argument("--cache", type=Path, default=Path("checkpoints/poyo_order"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    {"fit": run_fit, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
