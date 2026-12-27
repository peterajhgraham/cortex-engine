"""Every sliding recipe, frozen, trained from scratch on a second recording: MC_Maze_Large.

MC_Maze_Large (DANDI 000138; the same monkey and task on another day) chose none of the
sliding recipes, so it shows whether a ranking found on MC_Maze belongs to the
models or to that recording. Each model keeps its MC_Maze hyperparameters and picks
its step or epoch on this recording's own holdout (seed s, draw s). Val is scored once,
after every fit is done, in both protocols. Registered before it ran in
benchmarks/training/experiments/README.md, "A second recording".

    python scripts/eval_second_session.py fit C2 --seed 0   # every key of MODELS, seeds 0, 1, 2
    python scripts/eval_second_session.py score             # reads val, writes the report
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import screen_rate_path as rate
import torch
import tune_baseline as tune
from eval_sliding_window import BIN_MS, add_protocol_args, cortex_predictions, trial_bootstrap
from screen_dense_training import ci, split
from torch import Tensor

from cortex.data.nlb import NLBDataset, ensure_dandiset
from cortex.training.baselines import dense_loader, dense_windows, predict
from cortex.training.eval import r2_score
from cortex.utils.logging import get_logger

log = get_logger(__name__)

DANDISET = "000138"
OUT = Path("benchmarks/training/second_session_val.json")
LABELS = {
    "C1": "Cortex, 5 ms train stride (C1)",
    "C2": "Cortex, rate path (C2)",
    "GRU": "GRU",
    "GRU-long": "GRU, 1.536 M samples",
    "T1": "Transformer, tuned (T1)",
}
# The GRU's recipe counts passes over the data, so a shorter recording gives it fewer
# samples than the others' fixed 1.536 M; GRU-long is the same recipe with their samples.
BASELINES: dict[str, tuple[str, tune.Recipe]] = {
    "GRU": ("gru", tune.G0),
    "GRU-long": ("gru", tune.Recipe(**{**vars(tune.G0), "cortex_samples": True})),
    "T1": ("transformer", tune.TRANSFORMER.amendment["sched+long"]),
}


def cortex_arm(model: str) -> str:
    """The screen's arm behind C1 or C2."""
    return "C1" if model == "C1" else str(json.loads(rate.OUT.read_text())["C2"])


def fit_dir(args: argparse.Namespace, model: str, seed: int) -> Path:
    """Holds fit.json, written last by every fit."""
    if model in BASELINES:
        out: Path = args.cache / f"{model}_cpu_seed{seed}"
        return out
    return rate.run_dir(args, cortex_arm(model), seed, "cpu")


def run_fit(args: argparse.Namespace) -> None:
    if args.model not in BASELINES:
        args.arm = cortex_arm(args.model)
        rate.run_fit(args)
        return
    out = fit_dir(args, args.model, args.seed)
    if (out / "fit.json").exists():
        return
    kind, recipe = BASELINES[args.model]
    summary, tensors = tune.fit(kind, recipe, rate.sessions_of(args), args, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(tensors["state"], out / "state.pt")
    (out / "fit.json").write_text(json.dumps(summary, indent=2))
    log.info("fit_done", model=args.model, seed=args.seed, r2=summary["whole_trial_r2"])


def predictions(
    args: argparse.Namespace, model: str, seed: int, sets: dict[str, NLBDataset]
) -> dict[str, Tensor]:
    """One fitted model's predictions on every set."""
    path = fit_dir(args, model, seed)
    if model not in BASELINES:
        return {
            s: cortex_predictions(ds, path / "selected.pt", rate.CPU)[0] for s, ds in sets.items()
        }
    kind, recipe = BASELINES[model]
    factor = args.baseline_bin_ms // BIN_MS
    n_neurons = next(iter(sets.values())).sessions[0].bin_counts.shape[1]
    net = tune.MODELS[kind](
        **tune.model_kwargs(kind, recipe, n_neurons, args.window_ms // args.baseline_bin_ms)
    )
    net.load_state_dict(torch.load(path / "state.pt"))
    return {
        s: predict(net, dense_loader(*dense_windows(ds, factor), 256, False), rate.CPU)[1]
        for s, ds in sets.items()
    }


def run_score(args: argparse.Namespace) -> None:
    fits: dict[str, list[dict[str, Any]]] = {}
    for m in LABELS:
        paths = [fit_dir(args, m, seed) / "fit.json" for seed in range(3)]
        if missing := [str(p) for p in paths if not p.exists()]:
            raise SystemExit(f"val stays unread until every fit is done; missing: {missing}")
        fits[m] = [json.loads(p.read_text()) for p in paths]
    sessions = rate.sessions_of(args)
    # The holdout draw does not touch val, so one val set serves every seed.
    sets = {s: split(sessions, args, "val", 0, s == "per_bin") for s in rate.SETS}
    preds = {m: [predictions(args, m, seed, sets) for seed in range(3)] for m in LABELS}
    res: dict[str, Any] = {
        **{k: v for k, v in rate.stamp(args.threads).items() if k != "no_val_read"},
        "dandiset": DANDISET,
        "n_units": int(sessions[0].bin_counts.shape[1]),
        "n_val_windows": {s: len(ds) for s, ds in sets.items()},
        "n_val_trials": len(set(sets["whole_trial"].trial_ids)),
        "n_boot": args.n_boot,
        "models": {
            m: {
                "label": LABELS[m],
                "arm": m if m in BASELINES else cortex_arm(m),
                "n_params": fits[m][0]["n_params"],
                "holdout_r2": [f["whole_trial_r2"] for f in fits[m]],
                "holdout_per_bin_r2": [f["per_bin_r2"] for f in fits[m]],
                "selected_step": [f["selected_step"] for f in fits[m]],
                "steps": [f["steps"] for f in fits[m]],
                "fit_hardware": sorted({f["hardware"] for f in fits[m]}),
            }
            for m in LABELS
        },
        "differences": {},
    }
    for s, ds in sets.items():
        y, trials = ds.targets_normalized, np.array([t for _, t in ds.trial_ids])
        point, boot = trial_bootstrap(
            y, {m: [p[s] for p in ps] for m, ps in preds.items()}, trials, args.n_boot
        )
        for m, ps in preds.items():
            seeds = [r2_score(torch.from_numpy(y), p[s]) for p in ps]
            res["models"][m][s] = {"r2": point[m], "r2_seeds": seeds}
        res["differences"][s] = {
            f"{a} - {b}": ci(boot[a] - boot[b], point[a] - point[b])
            for a, b in combinations(("C2", "C1", "GRU", "GRU-long", "T1"), 2)
        }
    args.out.write_text(json.dumps(res, indent=2))
    log.info("written", path=str(args.out))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    fit_p = sub.add_parser("fit", help="train one model and seed on the second recording")
    fit_p.add_argument("model", choices=list(LABELS))
    fit_p.add_argument("--seed", type=int, default=0)
    score_p = sub.add_parser("score", help="score val once, after every fit")
    score_p.add_argument("--out", type=Path, default=OUT)
    for q in (fit_p, score_p):
        add_protocol_args(q)
        q.add_argument("--threads", type=int, default=3)
        q.add_argument("--cache", type=Path, default=Path("checkpoints/second_session"))
    args = p.parse_args()
    args.dandiset = DANDISET
    torch.set_num_threads(args.threads)
    ensure_dandiset(Path(args.data_root), DANDISET)
    {"fit": run_fit, "score": run_score}[args.command](args)


if __name__ == "__main__":
    main()
