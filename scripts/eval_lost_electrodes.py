"""How far each trained decoder falls on MC_Maze when electrodes go silent, with no retraining.

Every unit of a silenced electrode stops firing: Cortex gets no events from it, the other
models zero counts. Shares of 0 to 50% of the electrodes, 20 random orders of the
electrodes, the same for every model and seed; within an order the losses add up. Scored
on the sliding val windows. Nothing is trained or chosen. With nothing silent every model
must reproduce its committed val R² exactly, or the script stops. Registered in
benchmarks/training/experiments/README.md, "Lost electrodes".

    python scripts/eval_lost_electrodes.py --jobs 4   # one CPU thread per job

Predictions are kept under --cache, so an interrupted run resumes and the report can be
rebuilt without running a model.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import eval_kalman as ek
import numpy as np
import torch
from eval_sliding_window import BIN_MS, add_protocol_args, run_wiener, trial_bootstrap
from screen_dense_training import ci, split
from torch import Tensor

from cortex.data.nlb import MC_MAZE_NWB, NLBDataset, load_sessions
from cortex.models.config import CORTEX_S
from cortex.training.eval import r2_score
from cortex.utils.logging import get_logger

log = get_logger(__name__)

OUT = Path("benchmarks/training/lost_electrodes.md")
KALMAN_JSON = ek.OUT.with_suffix(".json")
SHARES = (0.05, 0.10, 0.20, 0.30, 0.50)
LABELS = {
    ek.CORTEX: "Cortex C2",
    ek.GRU: "GRU",
    ek.TRANSFORMER: "Transformer, tuned",
    ek.CORTEX_C1: "Cortex C1",
    ek.WIENER: "Wiener filter",
    ek.KALMAN: "Kalman filter",
}
SEEDS = {row: 3 if row in ek.CHECKPOINTS else 1 for row in LABELS}


# ── Which electrodes ──────────────────────────────────────────────────────────


def unit_electrodes(nwb_path: Path) -> np.ndarray:
    """(N,) row in the electrodes table of each held-in unit, in bin_counts' column order."""
    from pynwb import NWBHDF5IO

    with NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True) as io:
        units = io.read().units
        index = units["electrodes"]
        if (np.diff(index.data[:], prepend=0) != 1).any():
            raise ValueError(f"{nwb_path}: a unit without exactly one electrode")
        held_out = np.asarray(units["heldout"].data[:], dtype=bool)
        return np.asarray(index.target.data[:])[~held_out]


def draw_losses(
    electrodes: np.ndarray, shares: Sequence[float], n_draws: int, seed: int
) -> list[list[list[int]]]:
    """[draw][share] -> the silent electrodes: the first round(share * E) of the draw's
    random order of the E distinct `electrodes`."""
    distinct, rng = np.unique(electrodes), np.random.default_rng(seed)
    orders = [rng.permutation(distinct).tolist() for _ in range(n_draws)]
    return [[order[: round(share * len(distinct))] for share in shares] for order in orders]


class SilencedCounts:
    """A recording's (T, N) counts with some units' columns zero, applied slice by slice
    (one full copy of the recording is 0.8 GB)."""

    def __init__(self, counts: np.ndarray, units: np.ndarray) -> None:
        self.counts, self.units = counts, units

    def __getitem__(self, bins: slice) -> np.ndarray:
        out = self.counts[bins].copy()
        out[:, self.units] = 0
        return out


def silence(ds: NLBDataset, units: np.ndarray) -> NLBDataset:
    """The same windows and targets without a spike from `units` (indices or a mask)."""
    view = copy.copy(ds)
    (session,) = ds.sessions
    view.sessions = [replace(session, bin_counts=SilencedCounts(session.bin_counts, units))]
    return view


# ── Predictions ───────────────────────────────────────────────────────────────


def cache_path(args: argparse.Namespace, row: str, seed: int, part: str) -> Path:
    slug = "".join(c if c.isalnum() else "_" for c in LABELS[row].lower())
    out: Path = args.cache / f"{slug}_seed{seed}_{part}.pt"
    return out


def run_model(args: argparse.Namespace, row: str, seed: int, silent: list[list[int]]) -> None:
    """Cache one model's (len(silent), windows, 2) val predictions, one per list of silent units."""
    path = cache_path(args, row, seed, "intact" if silent == [[]] else "silenced")
    if path.exists():
        if torch.load(path)["silent"] != silent:
            raise SystemExit(f"{path} holds other losses; use a new --cache")
        return
    torch.set_num_threads(1)
    (session,) = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    val = split([session], args, "val", 0)
    views = [silence(val, np.array(units, dtype=np.int64)) for units in silent]
    preds: list[Tensor]
    if row == ek.WIENER:
        extra = {str(i): view for i, view in enumerate(views)}
        fitted = run_wiener([session], args, 12, extra)["extra_preds"]
        preds = [fitted[i][0] for i in extra]
    elif row == ek.KALMAN:
        setting = ek.Setting(**json.loads(KALMAN_JSON.read_text())["chosen"])
        position = ek.hand_position(Path(args.data_root))
        model = ek.fit(session, position, setting, val, holdout_frac=0.0)
        preds = [ek.predict_windows(model, view, setting) for view in views]
    else:
        preds = [ek.checkpoint_predictions(row, seed, view) for view in views]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"silent": silent, "preds": torch.stack(preds)}, path)
    log.info("model_done", row=LABELS[row], seed=seed, n=len(preds))


def run_all(args: argparse.Namespace, silent: list[list[int]]) -> None:
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(run_model, args, row, seed, silent)
            for row in LABELS
            for seed in range(SEEDS[row])
        ]
        for job in jobs:
            job.result()


def cached(args: argparse.Namespace, part: str) -> dict[str, list[Tensor]]:
    """{row: per seed (n_losses, windows, 2)}"""
    return {
        row: [torch.load(cache_path(args, row, s, part))["preds"] for s in range(SEEDS[row])]
        for row in LABELS
    }


def check_intact(y: np.ndarray, trials: np.ndarray, preds: dict[str, list[Tensor]]) -> None:
    """Stop unless every model scores its committed val R² with nothing silent."""
    got = trial_bootstrap(y, preds, trials, 1)[0]
    kalman = json.loads(KALMAN_JSON.read_text())["models"][ek.KALMAN]["sliding"]["point"]
    if got.pop(ek.KALMAN) != kalman:
        raise SystemExit(f"the Kalman filter does not reproduce {KALMAN_JSON}")
    ek.check_committed(got, "sliding")
    log.info("intact_scores_reproduced")


# ── Report ────────────────────────────────────────────────────────────────────


def analyse(
    y: np.ndarray,
    trials: np.ndarray,
    intact: dict[str, list[Tensor]],
    silenced: dict[str, list[Tensor]],
    n_draws: int,
    n_boot: int,
) -> list[dict[str, Any]]:
    """One entry per share, 0 first. Intervals resample whole trials and, independently,
    the draws; every model and share gets the same resamples."""
    n_shares = len(next(iter(silenced.values()))[0]) // n_draws
    pick = np.random.default_rng(1).integers(0, n_draws, size=(n_boot, n_draws))
    point0, boot0 = trial_bootstrap(y, intact, trials, n_boot)
    target = torch.from_numpy(y)
    out = []
    for share in range(-1, n_shares):
        entry: dict[str, Any] = {"models": {}}
        mean, boot = point0, boot0
        per_draw = {row: np.array([point0[row]]) for row in intact}
        at = {row: [p[None] for p in ps] for row, ps in intact.items()}  # (draws, windows, 2)
        if share >= 0:
            at = {row: [p[share::n_shares] for p in ps] for row, ps in silenced.items()}
            runs = [
                trial_bootstrap(
                    y,
                    {row: [p[d] for p in ps] for row, ps in at.items()},
                    trials,
                    n_boot,
                )
                for d in range(n_draws)
            ]
            per_draw = {row: np.array([point[row] for point, _ in runs]) for row in silenced}
            mean = {row: float(v.mean()) for row, v in per_draw.items()}
            boot = {
                row: np.stack([b[row] for _, b in runs])[pick, np.arange(n_boot)[:, None]].mean(1)
                for row in silenced
            }
        for row in intact:
            m: dict[str, Any] = {
                **ci(boot[row], mean[row]),
                "seeds": [float(np.mean([r2_score(target, q) for q in p])) for p in at[row]],
                "draws": per_draw[row].tolist(),
                "draw_sd": float(per_draw[row].std(ddof=1)) if share >= 0 else 0.0,
                "fall": ci(boot0[row] - boot[row], point0[row] - mean[row]),
                "kept": mean[row] / point0[row],
            }
            if row != ek.CORTEX:
                lead, lead0 = boot[ek.CORTEX] - boot[row], boot0[ek.CORTEX] - boot0[row]
                gap, gap0 = mean[ek.CORTEX] - mean[row], point0[ek.CORTEX] - point0[row]
                m["cortex_minus_this"] = ci(lead, gap)
                m["change_of_lead"] = ci(lead - lead0, gap - gap0)
            entry["models"][row] = m
        out.append(entry)
    return out


def write_md(res: dict[str, Any], out: Path) -> None:
    every = res["shares"]

    def table(cell: Any, rows: Sequence[str], shares: list[dict[str, Any]] = every[1:]) -> str:
        head = " | ".join(f"{s['share']:.0%}" for s in shares)
        body = [
            f"| {LABELS[r]} | " + " | ".join(cell(s["models"][r]) for s in shares) + " |"
            for r in rows
        ]
        return "\n".join([f"| Model | {head} |", "|---" * (len(shares) + 1) + "|", *body])

    others = [r for r in LABELS if r != ek.CORTEX]
    silent = "\n".join(
        f"| {s['share']:.0%} | {s['n_electrodes']} | {s['mean_units']:.1f} ({s['mean_units'] / res['n_units']:.0%}) |"
        for s in every
    )
    out.write_text(f"""# Lost electrodes (MC_Maze val)

Measured {res['date']} on **{res['hardware']}** (torch {res['torch']}, {res['threads_per_model']} thread per model).
Script: `scripts/eval_lost_electrodes.py`; raw numbers and every list of silent electrodes:
`{out.with_suffix('.json').name}`. Rules, registered before the first run:
[experiments/README.md](experiments/README.md#lost-electrodes-2026-12-28-cpu).

Whole electrodes go silent and no model is retrained or told. The {res['n_units']} units sit on {res['n_electrodes']} electrodes.
Cortex gets no events from a silent electrode, the other models zero counts. {res['n_draws']} random
orders of the electrodes, the same for every model and seed; within an order the losses add up.
Sliding windows: {res['n_windows']:,} val windows of {res['n_trials']} trials. With nothing silent every model reproduces
its committed val R² exactly (checked by the script).

| Electrodes silent | Number | Units silent, mean |
|---|---|---|
{silent}

## Val R² (mean of draws and seeds, ± SD over draws)

{table(lambda m: f"{m['point']:.3f}" + (f" ± {m['draw_sd']:.3f}" if len(m['draws']) > 1 else ""), list(LABELS), every)}

Each training seed, mean of draws:

{table(lambda m: ", ".join(f"{r:.3f}" for r in m['seeds']), list(ek.CHECKPOINTS), every)}

Lowest of the {res['n_draws']} draws:

{table(lambda m: f"{min(m['draws']):.3f}", list(LABELS))}

## Cortex C2 − model

95% intervals from {res['n_boot']:,} resamples that draw whole trials and, independently, the {res['n_draws']} orders. They do not
cover the training seeds.

{table(lambda m: ek.interval(m['cortex_minus_this']), others, every)}

## Change of that lead from nothing silent

Below 0: Cortex C2 falls faster than the model. Above 0: it falls slower.

{table(lambda m: ek.interval(m['change_of_lead']), others)}

## Share of its own R² each model keeps

{table(lambda m: f"{m['kept']:.0%}", list(LABELS))}
""")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_protocol_args(p)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--draw-seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=4, help="models run at once, one thread each")
    p.add_argument("--cache", type=Path, default=Path("checkpoints/lost_electrodes"))
    p.add_argument("--out", type=Path, default=OUT, help="report; the JSON goes beside it")
    args = p.parse_args()
    torch.set_num_threads(args.jobs)

    electrode_of = unit_electrodes(Path(args.data_root) / MC_MAZE_NWB)
    losses = draw_losses(electrode_of, SHARES, args.draws, args.draw_seed)
    silent = [np.flatnonzero(np.isin(electrode_of, e)).tolist() for draw in losses for e in draw]

    (session,) = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    if session.bin_counts.shape[1] != len(electrode_of):
        raise SystemExit("the units table and the binned counts disagree on the units")
    val = split([session], args, "val", 0)
    y, trials = val.targets_normalized, np.array([t for _, t in val.trial_ids])
    del session, val  # 0.8 GB the workers need more

    run_all(args, [[]])
    intact = {row: [p[0] for p in ps] for row, ps in cached(args, "intact").items()}
    check_intact(y, trials, intact)
    run_all(args, silent)
    entries = analyse(y, trials, intact, cached(args, "silenced"), args.draws, args.n_boot)

    for i, entry in enumerate(entries):
        lists = [draw[i - 1] for draw in losses] if i else [[] for _ in losses]
        units = [int(np.isin(electrode_of, e).sum()) for e in lists]
        entry |= {
            "share": SHARES[i - 1] if i else 0.0,
            "n_electrodes": len(lists[0]),
            "mean_units": float(np.mean(units)),
            "silent_electrodes": lists,
            "n_silent_units": units,
        }
    y_t = torch.from_numpy(y)
    res = {
        **{k: v for k, v in ek.stamp().items() if k != "threads"},
        "threads_per_model": 1,
        "protocol": "sliding",
        "n_windows": len(y),
        "n_trials": len(np.unique(trials)),
        "n_boot": args.n_boot,
        "n_draws": args.draws,
        "draw_seed": args.draw_seed,
        "n_units": len(electrode_of),
        "n_electrodes": len(np.unique(electrode_of)),
        "electrode_of_unit": electrode_of.tolist(),
        "labels": LABELS,
        "intact_r2_seeds": {row: [r2_score(y_t, q) for q in ps] for row, ps in intact.items()},
        "shares": entries,
    }
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    write_md(res, args.out)
    log.info("written", path=str(args.out))


if __name__ == "__main__":
    main()
