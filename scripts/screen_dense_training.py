"""Holdout screens for dense training (benchmarks/training/dense_training.md) and
longer Cortex history (experiments/README.md). No val target is read.

Arms (eval_sliding_window.GRU_VARIANTS / fit_neural):
- gru (G0): the committed windowed BiGRU;
- uni (G1): windowed unidirectional GRU;
- stream (G2): streaming unidirectional GRU, a loss at every 50 ms step, for
  G0's training compute in GRU cell evaluations;
- stride5 (G3): G0 on 5 ms-stride train windows, for G0's number of samples.
Each arm trains seeds 0..n-1 on the seed-0 holdout draw (the same 172 trials
for every seed, so seed noise is visible on one set) and picks its epoch or
step there. Cortex arms are checkpoints trained by the FSDP loop; seed s is
scored on its own holdout draw s, which is the one it was selected on.

Logged per seed: the whole-trial (sliding) holdout R², which is the selection
metric of every committed model, and the per-bin holdout R² (every 5 ms bin of
[onset - 250, onset + 450) ms), logged only.

Rules, fixed before any arm ran:
- GRU: an arm replaces G0 iff every arm seed beats every G0 seed on the
  whole-trial holdout and the paired 95% trial-bootstrap interval of the
  difference of seed means excludes 0. Among passing arms the highest mean wins.
- Cortex: C1 seeds 1 and 2 are trained only if C1 seed 0 beats C0 seed 0 on its
  whole-trial holdout (a necessary condition of the rule). C1 replaces C0 iff
  C1 seed s beats C0 seed s for every s and the paired interval excludes 0:
  each seed's holdout trials are resampled independently, and the difference
  is the mean over seeds of the per-seed differences.
- H1 (C1 with 1,200 ms of history) against C1: the same rule. All three seeds
  are trained without a seed-0 screen.

    python scripts/screen_dense_training.py gru --arms gru uni stream stride5
    python scripts/screen_dense_training.py cortex --baseline c0_s0.pt --arm c1_s0.pt

Each Cortex checkpoint reads the window length it was trained with. Two lengths
are compared on the target bins both can reach, which is every whole-trial
target; the per-bin windows must fit inside their trial, so a longer window
drops some of those. --names labels the two rows (default C0 C1).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_per_bin import OFFSETS_MS
from eval_sliding_window import (
    BIN_MS,
    GRU_VARIANTS,
    add_protocol_args,
    cortex_predictions,
    fit_neural,
    trial_bootstrap,
)
from torch import Tensor

from cortex.data.nlb import NLBDataset, SessionData, load_sessions
from cortex.models.config import CORTEX_S
from cortex.training.baselines import dense_loader, dense_windows, predict
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name, select_device
from cortex.utils.logging import get_logger

log = get_logger(__name__)

OUT_DIR = Path("benchmarks/training/experiments")
ARMS = {"gru": "G0", "uni": "G1", "stream": "G2", "stride5": "G3"}


def split(
    sessions: list[SessionData],
    args: argparse.Namespace,
    name: str,
    holdout_seed: int,
    per_bin: bool = False,
    window_ms: int | None = None,
) -> NLBDataset:
    """One split of the sliding protocol (eval_sliding_window.datasets builds val
    too, which the screens never touch), or its per-bin windows."""
    return NLBDataset(
        sessions,
        name,
        BIN_MS,
        window_ms or args.window_ms,
        args.stride_ms,
        CORTEX_S.max_neurons,
        holdout_frac=args.holdout_frac,
        holdout_seed=holdout_seed,
        target_offsets_ms=OFFSETS_MS if per_bin else None,
    )


def common_targets(a: NLBDataset, b: NLBDataset) -> tuple[np.ndarray, np.ndarray]:
    """Indices into two datasets of one session whose windows end at the same bins."""
    ends = [np.array([end for _, _, end in d.windows]) for d in (a, b)]
    ia, ib = (np.flatnonzero(np.isin(e, other)) for e, other in (ends, ends[::-1]))
    if not len(ia):
        raise ValueError("no common targets: the window lengths must differ by whole strides")
    np.testing.assert_array_equal(ends[0][ia], ends[1][ib])
    np.testing.assert_array_equal(a.targets_normalized[ia], b.targets_normalized[ib])
    return ia, ib


def ci(d: np.ndarray, point: float) -> dict[str, float]:
    return {
        "point": point,
        "lo": float(np.percentile(d, 2.5)),
        "hi": float(np.percentile(d, 97.5)),
    }


def screen_gru(sessions: list[SessionData], args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cpu")
    ds = {s: split(sessions, args, s, 0) for s in ("train", "holdout")}
    factor = args.baseline_bin_ms // BIN_MS
    (X_tr, Y_tr), (X_ho, Y_ho) = (dense_windows(ds[s], factor) for s in ("train", "holdout"))
    pb = split(sessions, args, "holdout", 0, per_bin=True)
    X_pb, Y_pb = dense_windows(pb, factor)
    sets = {"whole_trial": (X_ho, Y_ho, ds["holdout"]), "per_bin": (X_pb, Y_pb, pb)}
    preds: dict[str, dict[str, list[Tensor]]] = {s: {} for s in sets}
    arms: dict[str, Any] = {}
    for kind in args.arms:
        entry: dict[str, Any] = {"label": ARMS[kind], "selected": [], "budget": []}
        for seed in range(args.seeds):
            cache = args.cache / f"{kind}_seed{seed}.pt" if args.cache else None
            # Everything that shapes a fit; a cached fit is reused only for the same settings.
            settings = {
                k: str(v)
                for k, v in sorted(vars(args).items())
                if k not in ("cache", "out", "seeds")
            }
            if cache is not None and cache.exists():  # resumable: never retrain an arm-seed
                saved = torch.load(cache)
                if saved.get("settings") != settings:
                    raise ValueError(f"{cache} was fitted with other settings; use a new --cache")
            else:
                model, sel, _, budget = fit_neural(
                    kind, sessions, args, ds, (X_tr, Y_tr), (X_ho, Y_ho), seed, 0, device
                )
                saved = {
                    "settings": settings,
                    "selected": sel,
                    "budget": budget,
                    **{
                        s: predict(model, dense_loader(X, Y, 256, shuffle=False), device)[1]
                        for s, (X, Y, _) in sets.items()
                    },
                }
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(saved, cache)
            for s in sets:
                preds[s].setdefault(kind, []).append(saved[s])
            entry["selected"].append(saved["selected"])
            entry["budget"].append(saved["budget"])
            log.info("arm_seed_done", arm=kind, seed=seed, selected=saved["selected"])
        arms[kind] = entry

    for s, (_, _, d) in sets.items():
        y = d.targets_normalized
        trials = np.array([t for _, t in d.trial_ids])
        point, boot = trial_bootstrap(y, preds[s], trials, args.n_boot)
        for kind, entry in arms.items():
            entry[s] = {
                "mean": point[kind],
                "seeds": [r2_score(torch.from_numpy(y), q) for q in preds[s][kind]],
            }
            if kind != "gru" and "gru" in arms:
                entry[s]["minus_G0"] = ci(boot[kind] - boot["gru"], point[kind] - point["gru"])
            if kind == "stream" and "uni" in arms:  # the history probe's pair, for reference
                entry[s]["minus_G1"] = ci(boot[kind] - boot["uni"], point[kind] - point["uni"])
    for kind, entry in arms.items():
        if kind == "gru" or "gru" not in arms:
            continue
        w = entry["whole_trial"]
        entry["passes_rule"] = bool(
            min(w["seeds"]) > max(arms["gru"]["whole_trial"]["seeds"]) and w["minus_G0"]["lo"] > 0
        )
    passing = [k for k, e in arms.items() if e.get("passes_rule")]
    best = max(passing, key=lambda k: arms[k]["whole_trial"]["mean"]) if passing else None
    return {
        "holdout": "seed-0 draw for every training seed",
        "n_holdout_windows": {"whole_trial": len(ds["holdout"]), "per_bin": len(pb)},
        "n_train_windows_50ms": len(X_tr),
        "arms": arms,
        "selected_arm": best,
    }


def screen_cortex(sessions: list[SessionData], args: argparse.Namespace) -> dict[str, Any]:
    device = select_device(preference=args.device)
    if len(args.baseline) != len(args.arm):
        raise ValueError("one baseline checkpoint per arm checkpoint (the same seeds, in order)")
    base, arm = args.names
    if base == arm:
        raise ValueError(f"--names must be two different labels, got {base!r} twice")
    rows: dict[str, dict[str, list[Any]]] = {base: {}, arm: {}}
    diffs: dict[str, list[np.ndarray]] = {"whole_trial": [], "per_bin": []}
    points: dict[str, list[float]] = {"whole_trial": [], "per_bin": []}
    n_targets: dict[str, list[int]] = {"whole_trial": [], "per_bin": []}
    seeds: list[int] = []
    for c0, c1 in zip(args.baseline, args.arm, strict=True):
        protocols = {
            name: torch.load(c, map_location="cpu", weights_only=False)["protocol"]
            for name, c in ((base, c0), (arm, c1))
        }
        seed = int(protocols[base]["seed"])
        if int(protocols[arm]["seed"]) != seed:
            raise ValueError(f"{c1} is not seed {seed}, the seed of its baseline {c0}")
        for name, p in protocols.items():
            # The holdout rebuilt below must be the one this checkpoint selected on.
            if p.get("holdout_frac") != args.holdout_frac:
                raise ValueError(
                    f"{name} was selected on holdout_frac={p.get('holdout_frac')}, "
                    f"not --holdout-frac {args.holdout_frac}"
                )
        seeds.append(seed)
        sets = {
            s: {
                name: split(sessions, args, "holdout", seed, s == "per_bin", int(p["window_ms"]))
                for name, p in protocols.items()
            }
            for s in diffs
        }
        preds: dict[str, dict[str, Tensor]] = {"whole_trial": {}, "per_bin": {}}
        for name, ckpt in ((base, c0), (arm, c1)):
            pb = sets["per_bin"][name]
            # The lambda runs inside this call, so it always sees this row's pb.
            extra = lambda _: [pb]  # noqa: B023, E731
            whole, (per_bin,), *_ = cortex_predictions(
                sets["whole_trial"][name], Path(ckpt), device, extra
            )
            preds["whole_trial"][name], preds["per_bin"][name] = whole, per_bin
            r = rows[name]
            r.setdefault("checkpoints", []).append(ckpt)
            p = protocols[name]
            r.setdefault("window_ms", []).append(p["window_ms"])
            r.setdefault("train_stride_ms", []).append(p.get("train_stride_ms", p["stride_ms"]))
        for s, by_name in sets.items():
            i0, i1 = common_targets(by_name[base], by_name[arm])
            y = by_name[base].targets_normalized[i0]
            trials = np.array([t for _, t in by_name[base].trial_ids])[i0]
            paired = {base: [preds[s][base][i0]], arm: [preds[s][arm][i1]]}
            point, boot = trial_bootstrap(y, paired, trials, args.n_boot, seed=seed)
            for name in rows:
                rows[name].setdefault(s, []).append(point[name])
            diffs[s].append(boot[arm] - boot[base])
            points[s].append(point[arm] - point[base])
            n_targets[s].append(len(y))
        log.info(
            "cortex_seed_done", seed=seed, **{n: r["whole_trial"][-1] for n, r in rows.items()}
        )
    out: dict[str, Any] = {
        "holdout": "seed s scored on its own draw s",
        "seeds": seeds,
        "n_targets": n_targets,
        "rows": rows,
    }
    for s in diffs:
        out[f"{s}_{arm}_minus_{base}"] = {
            **ci(np.mean(diffs[s], axis=0), float(np.mean(points[s]))),
            "seeds": points[s],
        }
    w = out[f"whole_trial_{arm}_minus_{base}"]
    if 0 in seeds:
        out["seed0_screen_passes"] = bool(w["seeds"][seeds.index(0)] > 0)
    out["passes_rule"] = bool(sorted(seeds) == [0, 1, 2] and min(w["seeds"]) > 0 and w["lo"] > 0)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_protocol_args(p)
    p.add_argument("what", choices=["gru", "cortex"])
    p.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    p.add_argument("--baseline", action="append", default=[], help="C0 checkpoint per seed")
    p.add_argument("--arm", action="append", default=[], help="C1 checkpoint per seed")
    p.add_argument("--names", nargs=2, default=["C0", "C1"], metavar=("BASELINE", "ARM"))
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--cache", type=Path, help="keep each arm-seed's predictions here (resumable)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    sessions = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    res = screen_gru(sessions, args) if args.what == "gru" else screen_cortex(sessions, args)
    out = args.out or OUT_DIR / f"dense_training_{args.what}_holdout.json"
    res = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": hardware_name(torch.device("cpu")),
        "torch": torch.__version__,
        "threads": args.threads,
        "n_boot": args.n_boot,
        "no_val_read": True,
        "gru_variants": GRU_VARIANTS,
        "compute": (
            "matched quantity: GRU cell evaluations in training (one per sample, 50 ms step, "
            "layer and direction); G0 = 10 epochs x train windows x 12 steps x 2 layers x 2 "
            "directions; G2 gets round(G0 / (32 segments x 64 steps x 2 layers)) steps; G3 "
            "G0's optimizer steps and samples; measured CPU and wall seconds of each fit "
            "(training plus its 10 holdout evals) reported alongside"
        ),
        "rules": __doc__.split("Rules, fixed before any arm ran:")[1].split("    python")[0],
        **res,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    log.info("written", path=str(out))


if __name__ == "__main__":
    main()
