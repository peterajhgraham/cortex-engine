"""A Kalman filter on MC_Maze, on the windows and targets of every other sliding-window model.

The model is cortex.training.baselines.KalmanFilter (Wu et al. 2006), fitted in closed
form on the train trials. Two rows share one fit:
- 600 ms: starts from the training prior at the start of each 600 ms window and is read
  at its last step, so it sees exactly what the other models see;
- from the trial's start: one run per trial, started 600 ms before the trial begins, the
  way such a filter is normally used. It has more history than the others.

`screen` compares the registered settings on the holdout and never reads val; `score`
refits the chosen one on all train trials and scores val once, beside the committed
Wiener, GRU and Cortex rows, which must reproduce exactly. Settings and rules were
registered in benchmarks/training/experiments/README.md, "A Kalman filter".

    python scripts/eval_kalman.py screen
    python scripts/eval_kalman.py score
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_sliding_window import (
    BIN_MS,
    add_protocol_args,
    cortex_predictions,
    run_wiener,
    trial_bootstrap,
)
from screen_dense_training import ci, split
from torch import Tensor

from cortex.data.nlb import (
    MC_MAZE_NWB,
    NLBDataset,
    SessionData,
    load_sessions,
    load_trial_aligned_source,
    rebin,
    training_segments,
    velocity_on_bin_grid,
)
from cortex.models.config import CORTEX_S
from cortex.training.baselines import (
    GRUDecoder,
    KalmanFilter,
    VanillaTransformer,
    lazy_dense_loader,
    predict,
)
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name
from cortex.utils.logging import get_logger

log = get_logger(__name__)

CPU = torch.device("cpu")
OUT = Path("benchmarks/training/kalman_val.md")
COMMITTED = Path("benchmarks/training/rate_path_val.json")
SLIDING = Path("benchmarks/training/sliding")
PROTOCOLS = ("sliding", "per_bin")

CORTEX, CORTEX_C1 = "Cortex, rate path (2.90 M)", "Cortex, 5 ms train stride (2.44 M)"
GRU, TRANSFORMER = "GRU", "Transformer, tuned"
WIENER = "Wiener, 12×50 ms history"
KALMAN, KALMAN_TRIAL = "Kalman filter, 600 ms", "Kalman filter, from the trial's start"
CHECKPOINTS = {  # row of COMMITTED -> its checkpoints, one per seed
    CORTEX: "cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed{}_final.pt",
    GRU: "gru_sliding_seed{}_final.pt",
    TRANSFORMER: "transformer_tuned_sliding_seed{}_final.pt",
    CORTEX_C1: "cortex_xs_l32l2_tok50_stride5_sliding_seed{}_final.pt",
}


# ── The filter on this data ───────────────────────────────────────────────────


@dataclass(frozen=True)
class Setting:
    bin_ms: int = 50  # step of the filter
    state: str = "v"  # v velocity, p position, a acceleration
    lag_ms: int = 0  # counts lead the kinematics by this much
    sqrt_counts: bool = False
    shrinkage: float = 0.0  # of the observation noise covariance towards its diagonal

    @property
    def factor(self) -> int:
        return self.bin_ms // BIN_MS

    @property
    def name(self) -> str:
        return (
            f"{self.state}, {self.bin_ms} ms, lag {self.lag_ms}, "
            f"{'sqrt' if self.sqrt_counts else 'raw'}, shrink {self.shrinkage:g}"
        )


STATES, BINS_MS = ("v", "vp", "vpa"), (20, 50, 100)
LAGS_MS = {20: (40, 100, 160), 50: (50, 100, 150), 100: (100, 200)}
SHRINKAGE = (0.0, 0.5, 1.0)
# Added after the choice, which fell on the longest step tried: how longer ones would have
# done. Logged only, they cannot be chosen.
LONGER_STEPS_MS = (150, 200)


def hand_position(data_root: Path) -> np.ndarray:
    """(T, 2) hand position on the spike grid, in its own units, NaN between trials."""
    src = load_trial_aligned_source(data_root / MC_MAZE_NWB, BIN_MS, velocity_key="hand_pos")
    return velocity_on_bin_grid(
        src.vel_data, src.vel_timestamps, src.t0_s, len(src.bin_counts), BIN_MS / 1000
    )


def training_sequences(
    session: SessionData, kinematics: np.ndarray, setting: Setting, train_bin: np.ndarray
) -> Iterator[tuple[Tensor, Tensor]]:
    """(K, state_dim) states and (K, N) counts of consecutive steps, for every train trial
    and every 5 ms phase. `kinematics` is (T, 4): velocity, position. No step
    uses a bin outside its own trial."""
    assert session.trial_spans is not None
    f = setting.factor
    for a, b in session.trial_spans:
        a, b = max(int(a), 0), min(int(b), len(session.bin_counts))
        if not train_bin[a:b].all():
            continue
        cum = np.cumsum(session.bin_counts[a:b], axis=0, dtype=np.float32)
        counts = cum[f:] - cum[:-f]  # row j: the f bins ending with bin a + f + j
        end = kinematics[a + f : b]
        parts = {"v": end[:, :2], "p": end[:, 2:], "a": end[:, :2] - kinematics[a : b - f, :2]}
        states = np.hstack([parts[s] for s in setting.state])
        for phase in range(f):
            yield torch.from_numpy(states[phase::f]), torch.from_numpy(counts[phase::f])


def fit(
    session: SessionData,
    position: np.ndarray,
    setting: Setting,
    ds: NLBDataset,
    holdout_frac: float,
    holdout_seed: int = 0,
) -> KalmanFilter:
    """The filter of one setting, fitted on the train trials outside the holdout draw.
    Velocity has the z-scale of the targets of `ds`; position is z-scored on the same trials."""
    _, train_bin = training_segments(
        session, 1, holdout_frac=holdout_frac, holdout_seed=holdout_seed
    )
    velocity = (session.behavior - ds.behavior_mean) / ds.behavior_std
    at = position[train_bin]
    kinematics = np.hstack([velocity, (position - at.mean(axis=0)) / at.std(axis=0)])
    model = KalmanFilter(
        2 * len(setting.state),
        session.bin_counts.shape[1],
        lag=setting.lag_ms // setting.bin_ms,
        shrinkage=setting.shrinkage,
        sqrt_counts=setting.sqrt_counts,
    )
    model.fit_closed_form(training_sequences(session, kinematics, setting, train_bin))
    return model


def predict_windows(model: KalmanFilter, ds: NLBDataset, setting: Setting) -> Tensor:
    """(len(ds), 2) estimates at each window's last step, starting from the prior."""
    return predict(model, lazy_dense_loader(ds, setting.factor, 1024, shuffle=False), CPU)[1]


def predict_from_trial_start(model: KalmanFilter, ds: NLBDataset, setting: Setting) -> Tensor:
    """(len(ds), 2) estimates at the same targets from one run per trial and step phase,
    started one window before the trial, so never on less history than a window."""
    f, session = setting.factor, ds.sessions[0]
    assert session.trial_spans is not None
    ends = np.array([end for _, _, end in ds.windows])
    rows_of: dict[tuple[int, int], list[int]] = {}
    for i, (_, trial) in enumerate(ds.trial_ids):
        rows_of.setdefault((trial, int(ends[i]) % f), []).append(i)
    runs = []
    for (trial, phase), rows in rows_of.items():
        first = int(session.trial_spans[trial, 0]) - ds.window_bins
        start = first - (first - phase) % f
        runs.append((start if start >= 0 else phase, np.array(rows)))
    out = torch.empty(len(ds), 2)
    for i in range(0, len(runs), 256):
        chunk = runs[i : i + 256]
        steps = [(ends[rows] - start) // f for start, rows in chunk]
        x = np.zeros((len(chunk), max(s.max() for s in steps), session.bin_counts.shape[1]))
        for b, ((start, _), s) in enumerate(zip(chunk, steps, strict=True)):
            # Zeros after a run's last target cannot reach its earlier steps.
            x[b, : s.max()] = rebin(session.bin_counts[start : start + s.max() * f], f)
        y = model.filter(torch.from_numpy(x)).float()
        for b, ((_, rows), s) in enumerate(zip(chunk, steps, strict=True)):
            out[rows] = y[b, s - 1]
    return out


# ── The committed rows ────────────────────────────────────────────────────────


def checkpoint_predictions(row: str, seed: int, ds: NLBDataset) -> Tensor:
    """Predictions on `ds` of one seed of a committed CHECKPOINTS row."""
    path = SLIDING / CHECKPOINTS[row].format(seed)
    if row in (CORTEX, CORTEX_C1):
        return cortex_predictions(ds, path, CPU)[0]
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = {GRU: GRUDecoder, TRANSFORMER: VanillaTransformer}[row](**ckpt["model"])
    model.load_state_dict(ckpt["state"])
    return predict(model, lazy_dense_loader(ds, 50 // BIN_MS, 256, shuffle=False), CPU)[1]


def check_committed(r2: dict[str, float], protocol: str) -> None:
    """Stop unless each row's val R² (mean of seeds) equals the committed one exactly."""
    models = json.loads(COMMITTED.read_text())["models"]
    want = {
        n: models[n]["sliding_r2"] if protocol == "sliding" else models[n]["per_bin"]["r2"]
        for n in r2
    }
    if bad := {n: (r2[n], want[n]) for n in r2 if r2[n] != want[n]}:
        raise SystemExit(f"{protocol} R² (got, committed) differ from {COMMITTED}: {bad}")


# ── Commands ──────────────────────────────────────────────────────────────────


def load(args: argparse.Namespace) -> tuple[SessionData, np.ndarray]:
    root = Path(args.data_root)
    (session,) = load_sessions(root, "000128", BIN_MS, CORTEX_S.max_neurons, download=False)
    return session, hand_position(root)


def stamp() -> dict[str, Any]:
    return {
        "date": time.strftime("%Y-%m-%d %H:%M %Z"),
        "hardware": hardware_name(CPU),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }


def screen(args: argparse.Namespace) -> None:
    """Every registered setting on holdout draws 0, 1, 2; the best mean is chosen."""
    session, position = load(args)
    held = [
        {p: split([session], args, "holdout", s, p == "per_bin") for p in PROTOCOLS}
        for s in range(args.seeds)
    ]
    done: dict[Setting, dict[str, Any]] = {}

    def run(stage: str, settings: list[Setting]) -> Setting:
        for setting in settings:
            if setting in done:
                continue
            r: dict[str, Any] = {"stage": stage, "name": setting.name, **asdict(setting)}
            scores: dict[str, list[float]] = {}
            for seed, sets in enumerate(held):
                model = fit(session, position, setting, sets["sliding"], args.holdout_frac, seed)
                for p, ds in sets.items():
                    y = torch.from_numpy(ds.targets_normalized)
                    for how, f in (("", predict_windows), ("trial_", predict_from_trial_start)):
                        scores.setdefault(how + p, []).append(r2_score(y, f(model, ds, setting)))
            done[setting] = r | {
                k: {"r2": float(np.mean(v)), "draws": v} for k, v in scores.items()
            }
            log.info("setting_done", name=setting.name, r2=round(done[setting]["sliding"]["r2"], 4))
        return max(done, key=lambda s: done[s]["sliding"]["r2"])

    best = run("1", [Setting(bin_ms=b, state=s) for b in BINS_MS for s in STATES])
    best = run("2", [replace(best, lag_ms=lag) for lag in LAGS_MS[best.bin_ms]])
    grid = [(q, s) for q in (False, True) for s in SHRINKAGE]
    best = run("3", [replace(best, sqrt_counts=q, shrinkage=s) for q, s in grid])
    run("logged", [replace(best, bin_ms=b, lag_ms=b) for b in LONGER_STEPS_MS])
    res = {
        "screen": {
            **stamp(),
            "no_val_read": True,
            "selection": "highest mean whole-trial (sliding) holdout R² of draws 0, 1, 2, 600 ms",
            "n_settings": len(done),
            "settings": list(done.values()),
        },
        "chosen": asdict(best),
    }
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    log.info("chosen", name=best.name, n_settings=len(done))


def score(args: argparse.Namespace) -> None:
    path = args.out.with_suffix(".json")
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `screen` first, val stays unread until then")
    res = {k: v for k, v in json.loads(path.read_text()).items() if k in ("screen", "chosen")}
    setting = Setting(**res["chosen"])
    session, position = load(args)
    val = {p: split([session], args, "val", 0, p == "per_bin") for p in PROTOCOLS}
    wiener = run_wiener([session], args, 12, {"per_bin": val["per_bin"]})
    model = fit(session, position, setting, val["sliding"], holdout_frac=0.0)
    res |= {"val": {**stamp(), "n_boot": args.n_boot}, "models": {}}
    for p, ds in val.items():
        y, trials = ds.targets_normalized, np.array([t for _, t in ds.trial_ids])
        committed = {
            WIENER: wiener["preds"] if p == "sliding" else wiener["extra_preds"][p],
            **{r: [checkpoint_predictions(r, s, ds) for s in range(3)] for r in (GRU, CORTEX)},
        }
        check_committed(trial_bootstrap(y, committed, trials, 1)[0], p)
        preds = {
            KALMAN: [predict_windows(model, ds, setting)],
            KALMAN_TRIAL: [predict_from_trial_start(model, ds, setting)],
            **committed,
        }
        point, boot = trial_bootstrap(y, preds, trials, args.n_boot)
        for name in preds:
            entry: dict[str, Any] = {
                **ci(boot[name], point[name]),
                "seeds": [r2_score(torch.from_numpy(y), q) for q in preds[name]],
            }
            if name != KALMAN:
                entry["kalman_minus_this"] = ci(
                    boot[KALMAN] - boot[name], point[KALMAN] - point[name]
                )
            if name not in (KALMAN, KALMAN_TRIAL):
                entry["kalman_from_trial_start_minus_this"] = ci(
                    boot[KALMAN_TRIAL] - boot[name], point[KALMAN_TRIAL] - point[name]
                )
            res["models"].setdefault(name, {})[p] = entry
        res["val"][f"n_{p}"] = {"windows": len(ds), "trials": len(np.unique(trials))}
    path.write_text(json.dumps(res, indent=2))
    write_md(res, args.out)
    log.info("written", path=str(args.out))


def interval(d: dict[str, float] | None) -> str:
    return "—" if d is None else f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def write_md(res: dict[str, Any], out: Path) -> None:
    v, scr, setting = res["val"], res["screen"], Setting(**res["chosen"])
    rows = [
        f"| {name} | {m['sliding']['point']:.3f} | {m['per_bin']['point']:.3f} | "
        + " | ".join(interval(m[p].get("kalman_minus_this")) for p in PROTOCOLS)
        + " |"
        for name, m in res["models"].items()
    ]
    trial_rows = [
        f"| {name} | "
        + " | ".join(interval(m[p]["kalman_from_trial_start_minus_this"]) for p in PROTOCOLS)
        + " |"
        for name, m in res["models"].items()
        if name not in (KALMAN, KALMAN_TRIAL)
    ]
    settings = [
        f"| {s['stage']} | {'**' + s['name'] + '**' if s['name'] == setting.name else s['name']} | "
        + " | ".join(f"{s[k]['r2']:.4f}" for k in ("sliding", "per_bin", "trial_sliding"))
        + f" | {s['trial_per_bin']['r2']:.4f} |"
        for s in scr["settings"]
    ]
    out.write_text(f"""# Kalman filter (MC_Maze val)

Measured {v['date']} on **{v['hardware']}** (torch {v['torch']}, {v['threads']} threads).
Script: `scripts/eval_kalman.py`; raw numbers: `{out.with_suffix('.json').name}`. Rules, registered before
the first fit: [experiments/README.md](experiments/README.md#a-kalman-filter-2026-12-28-cpu).

The linear-Gaussian decoder of Wu et al. (2006), fitted in closed form on all train trials. The state is the
hand's kinematics (v velocity, p position, a acceleration), the observation the spike counts of one step.

- **{KALMAN}** starts from the training prior at the start of each 600 ms window and is read at its last step. It
  sees exactly the spikes the other models see, for the same targets.
- **{KALMAN_TRIAL}** is the same fit run once per trial from 600 ms before the trial begins. **It has more
  history than every other row**, so it is not a like-for-like comparison.

## Val, scored once

{v['n_sliding']['trials']} trials, {v['n_sliding']['windows']:,} sliding windows, {v['n_per_bin']['windows']:,} per-bin windows. Differences are paired, with 95% intervals over
{v['n_boot']:,} resamples of whole trials. The Kalman and Wiener rows are single closed-form fits, the others means of 3 seeds.
The committed rows reproduce `{COMMITTED.name}` exactly (checked by the script).

| Model | Sliding R² | Per-bin R² | {KALMAN} − model, sliding | {KALMAN} − model, per-bin |
|---|---|---|---|---|
{chr(10).join(rows)}

| Model | {KALMAN_TRIAL} − model, sliding | {KALMAN_TRIAL} − model, per-bin |
|---|---|---|
{chr(10).join(trial_rows)}

## Choice of the setting, on the holdout

Mean R² of holdout draws 0, 1 and 2 (10% of the train trials each). The first score column decides, the others are
logged. {scr['n_settings']} settings; the chosen one is bold. The last two were added after the choice, because it fell on the
longest step tried. They could not be chosen.

| Stage | Setting | 600 ms, sliding | 600 ms, per-bin | From the trial's start, sliding | From the trial's start, per-bin |
|---|---|---|---|---|---|
{chr(10).join(settings)}
""")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (
        ("screen", "choose the setting on the holdout"),
        ("score", "score the chosen setting on val"),
    ):
        q = sub.add_parser(name, help=text)
        add_protocol_args(q)
        q.add_argument("--threads", type=int, default=4)
        q.add_argument("--out", type=Path, default=OUT, help="report; the JSON goes beside it")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    {"screen": screen, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
