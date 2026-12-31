"""Is Cortex's lead over the GRU its design, or its size and training recipe?

Three GRUs on binned counts, trained with Cortex's (C2's) recipe: `big`, a plain one-way
stack with C2's parameter count (searched over SCREENS on seed 0); `small`, a one-way
stack with the committed GRU's parameter count (G0's); `blocks`, C2's three residual
GRU+MLP blocks behind a linear input layer. The rules were written before the first fit:
benchmarks/training/experiments/README.md, "A GRU of Cortex's size".

    python scripts/size_matched_gru.py stage round1              # 12 seed-0 screens (MPS)
    python scripts/size_matched_gru.py stage round2              # the 4 best at dropout 0.3
    python scripts/size_matched_gru.py stage fixed --jobs 1      # small and blocks, 3 seeds, CPU
    python scripts/size_matched_gru.py stage finalists --jobs 2  # the 2 best screens, 3 seeds, CPU
    python scripts/size_matched_gru.py report                    # holdout scores and the choice
    python scripts/size_matched_gru.py stage large --jobs 2      # the choice on MC_Maze_Large
    python scripts/size_matched_gru.py score                     # reads val, once, after every fit

Selection uses the whole-trial holdout R² only; seed s trains and is scored on holdout
draw s. `score` needs the fits cached by `tune_baseline.py gru` (G0) and
`eval_second_session.py` (Cortex and both GRU rows on MC_Maze_Large).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import eval_second_session as second
import numpy as np
import screen_rate_path as rate
import torch
import tune_baseline as tune
from eval_per_bin import SLIDING_JSON
from eval_sliding_window import BIN_MS, add_protocol_args, cortex_predictions, trial_bootstrap
from screen_dense_training import OUT_DIR, ci, split
from torch import Tensor, nn

from cortex.data.nlb import NLBDataset
from cortex.models.config import CORTEX_S
from cortex.training.baselines import (
    Batch,
    BlockGRU,
    CausalGRU,
    LastStep,
    dense_loader,
    dense_windows,
    fit_steps_on_holdout,
    predict,
)
from cortex.training.eval import r2_score
from cortex.training.train import build_scheduler
from cortex.utils.device import hardware_name
from cortex.utils.logging import get_logger

log = get_logger(__name__)

MAZE, LARGE = "000128", second.DANDISET
C2 = "cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed{}_final.pt"
RATE_PATH_VAL = Path("benchmarks/training/rate_path_val.json")
HOLDOUT_JSON = OUT_DIR / "size_matched_gru_holdout.json"
VAL_JSON = Path("benchmarks/training/size_matched_gru_val.json")

# C2's recipe (make train-rate-path), the same for every arm.
BATCH, STEPS, EVAL_EVERY, TRAIN_STRIDE_MS = 128, 12_000, 500, 5
WEIGHT_DECAY, BETAS = 0.01, (0.9, 0.95)


@dataclass(frozen=True)
class Arm:
    """One setting. `every_step`: a loss at all 12 steps of a window, else at the last."""

    hidden: int
    layers: int
    lr: float = 3e-4
    dropout: float = 0.1
    every_step: bool = True
    blocks: bool = False


FIXED = {
    "small": Arm(hidden=214, layers=2),  # 0.50 M parameters, G0's size
    "blocks": Arm(hidden=256, layers=3, blocks=True),
}
HIDDEN = {2: 544, 3: 425, 4: 361}  # by depth: C2's 2.90 M parameters


def big_name(arm: Arm) -> str:
    loss = "every" if arm.every_step else "last"
    return f"big-l{arm.layers}-lr{arm.lr * 1e4:.0f}-{loss}-drop{arm.dropout * 10:.0f}"


ROUND1 = {
    big_name(a): a
    for a in (
        Arm(hidden=hidden, layers=layers, lr=lr, every_step=every_step)
        for layers, hidden in HIDDEN.items()
        for lr in (3e-4, 1e-3)
        for every_step in (True, False)
    )
}
ROUND2 = {big_name(a): a for a in (replace(a, dropout=0.3) for a in ROUND1.values())}
ARMS = {**FIXED, **ROUND1, **ROUND2}
N_ROUND2, N_FINALISTS = 4, 2


def best(scores: dict[str, float], n: int) -> list[str]:
    return sorted(scores, key=lambda a: -scores[a])[:n]


# ── One fit ───────────────────────────────────────────────────────────────────


def build(arm: Arm, n_neurons: int) -> nn.Module:
    """The arm's model, (B, T, N) counts -> (B, T, 2)."""
    cls = BlockGRU if arm.blocks else CausalGRU
    return cls(n_neurons, arm.hidden, arm.layers, arm.dropout)


def step_batches(
    ds: NLBDataset, batch_size: int, every_step: bool, device: torch.device
) -> Iterator[Batch]:
    """Endless shuffled (counts, per-step targets, mask) batches of a single-session train
    split with step_targets, built a batch at a time. The targets are the dataset's
    "step_behavior"; without `every_step` the mask keeps the last step only."""
    (session,) = ds.sessions
    assert ds.step_ok is not None
    (step_ok,) = ds.step_ok
    factor = ds.token_bin_ms // ds.bin_size_ms
    n_steps = ds.window_bins // factor
    starts = np.array([a for _, a, _ in ds.windows])
    bins, ends = np.arange(ds.window_bins), np.arange(n_steps) * factor + factor - 1
    while True:
        for idx in torch.randperm(len(ds)).split(batch_size):
            s = starts[idx.numpy()][:, None]
            x = session.bin_counts[s + bins].reshape(len(s), n_steps, factor, -1).sum(2)
            at = s + ends
            ok = step_ok[at]
            if not every_step:
                ok[:, :-1] = False
            y = (session.behavior[at] - ds.behavior_mean) / ds.behavior_std
            y = np.where(ok[..., None], y, 0.0)
            yield (
                torch.from_numpy(x.astype(np.float32)).to(device),
                torch.from_numpy(y.astype(np.float32)).to(device),
                torch.from_numpy(ok).to(device)[..., None].expand(-1, -1, y.shape[-1]),
            )


def fit_dir(args: argparse.Namespace, arm: str, seed: int, device: str, dandiset: str) -> Path:
    """Holds fit.json, written last by every fit."""
    out: Path = args.cache / dandiset / f"{arm}_{device}_seed{seed}"
    return out


def load_fit(
    args: argparse.Namespace, arm: str, seed: int, device: str, dandiset: str = MAZE
) -> dict[str, Any]:
    path = fit_dir(args, arm, seed, device, dandiset) / "fit.json"
    if not path.exists():
        raise SystemExit(f"not fitted yet: {path}")
    out: dict[str, Any] = json.loads(path.read_text())
    if out["recipe"] != asdict(ARMS[arm]):
        raise ValueError(f"{path} was fitted with {out['recipe']}, not {asdict(ARMS[arm])}")
    return out


def run_fit(args: argparse.Namespace) -> None:
    """Train one arm and seed; keep its weights and its holdout predictions (made on CPU)."""
    out = fit_dir(args, args.arm, args.seed, args.device, args.dandiset)
    if (out / "fit.json").exists():
        return
    arm, device = ARMS[args.arm], torch.device(args.device)
    sessions = rate.sessions_of(args)
    held = {s: split(sessions, args, "holdout", args.seed, s == "per_bin") for s in rate.SETS}
    loaders = {s: windows_loader(ds, args) for s, ds in held.items()}
    train = NLBDataset(
        sessions,
        "train",
        BIN_MS,
        args.window_ms,
        TRAIN_STRIDE_MS,
        CORTEX_S.max_neurons,
        holdout_frac=args.holdout_frac,
        holdout_seed=args.seed,
        token_bin_ms=args.baseline_bin_ms,
        step_targets=True,
    )
    t0 = time.process_time()
    torch.manual_seed(args.seed)
    model = build(arm, sessions[0].bin_counts.shape[1]).to(device)
    model, step, _, curve = fit_steps_on_holdout(
        model,
        step_batches(train, BATCH, arm.every_step, device).__next__,
        lambda m: r2_score(*predict(LastStep(m), loaders["whole_trial"], device)),
        arm.lr,
        STEPS,
        EVAL_EVERY,
        weight_decay=WEIGHT_DECAY,
        grad_clip=tune.GRAD_CLIP,
        make_scheduler=lambda opt: build_scheduler(opt, tune.WARMUP_STEPS, STEPS),
        betas=BETAS,
    )
    cpu_s = time.process_time() - t0
    model.cpu()
    pred = {s: predict(LastStep(model), loader, rate.CPU) for s, loader in loaders.items()}
    summary = {
        "arm": args.arm,
        "recipe": asdict(arm),
        "seed": args.seed,
        "dandiset": args.dandiset,
        **{f"{s}_r2": r2_score(*p) for s, p in pred.items()},
        "selected_step": step,
        "steps": STEPS,
        "samples": STEPS * BATCH,
        "holdout_curve": curve,
        "train_windows": len(train),
        "n_params": sum(p.numel() for p in model.parameters()),
        "fit_cpu_s": round(cpu_s, 1),
        "threads": args.threads,
        "hardware": hardware_name(device),
        "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d"),
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": model.state_dict(), **{s: p for s, (_, p) in pred.items()}}, out / "fit.pt"
    )
    (out / "fit.json").write_text(json.dumps(summary, indent=2))
    log.info("fit_done", arm=args.arm, seed=args.seed, step=step, r2=summary["whole_trial_r2"])


def windows_loader(ds: NLBDataset, args: argparse.Namespace) -> Any:
    return dense_loader(*dense_windows(ds, args.baseline_bin_ms // BIN_MS), 256, False)


# ── Stages ────────────────────────────────────────────────────────────────────


def screen_scores(args: argparse.Namespace, arms: list[str]) -> dict[str, float]:
    return {a: load_fit(args, a, 0, "mps")["whole_trial_r2"] for a in arms}


def round2(args: argparse.Namespace) -> list[str]:
    """The best round-1 settings, at dropout 0.3."""
    top = best(screen_scores(args, list(ROUND1)), N_ROUND2)
    return [big_name(replace(ROUND1[a], dropout=0.3)) for a in top]


def finalists(args: argparse.Namespace) -> list[str]:
    return best(screen_scores(args, [*ROUND1, *round2(args)]), N_FINALISTS)


def chosen_big() -> str:
    return str(json.loads(HOLDOUT_JSON.read_text())["chosen_big"])


def run_stage(args: argparse.Namespace) -> None:
    """Train a stage's missing fits, `--jobs` processes at a time."""
    seeds = range(3)
    if args.stage in ("round1", "round2"):
        arms = list(ROUND1) if args.stage == "round1" else round2(args)
        todo, device, dandiset = [(a, 0) for a in arms], "mps", MAZE
    elif args.stage == "large":
        todo, device, dandiset = [(chosen_big(), s) for s in seeds], "cpu", LARGE
    else:
        arms = list(FIXED) if args.stage == "fixed" else finalists(args)
        todo, device, dandiset = [(a, s) for s in seeds for a in arms], "cpu", MAZE
    threads = args.threads if device == "cpu" else 1
    env = dict.fromkeys(("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), str(threads))

    def one(job: tuple[str, int]) -> int:
        arm, seed = job
        flags = {
            "--seed": seed,
            "--device": device,
            "--dandiset": dandiset,
            "--threads": threads,
            "--cache": args.cache,
            "--data-root": args.data_root,
        }
        out = fit_dir(args, arm, seed, device, dandiset)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "fit.log").open("a") as f:
            return subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "fit",
                    arm,
                    *(str(v) for kv in flags.items() for v in kv),
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                env={**os.environ, **env},
            ).returncode

    with ThreadPoolExecutor(args.jobs) as pool:
        codes = dict(zip(todo, pool.map(one, todo), strict=True))
    if failed := [job for job, code in codes.items() if code]:
        raise SystemExit(f"failed fits (see fit.log under {args.cache}): {failed}")


# ── Report and score ──────────────────────────────────────────────────────────


def g0_model(args: argparse.Namespace, seed: int, n_neurons: int) -> tuple[nn.Module, Any]:
    """The committed GRU of one seed, from the tuning sweep's cache, and its fit summary."""
    path, tensors = tune.paths(argparse.Namespace(cache=args.g0_cache), "G0", seed)
    model = tune.MODELS["gru"](**tune.model_kwargs("gru", tune.G0, n_neurons, 12))
    model.load_state_dict(torch.load(tensors)["state"])
    return model, json.loads(path.read_text())


def differences(
    point: dict[str, Any], boot: dict[str, Any], pairs: list[tuple[str, str]]
) -> dict[str, dict[str, float]]:
    return {f"{a} - {b}": ci(boot[a] - boot[b], point[a] - point[b]) for a, b in pairs}


def run_report(args: argparse.Namespace) -> None:
    """Every setting's holdout scores and the plain stack that is scored on val."""
    final = finalists(args)
    fits = {a: [load_fit(args, a, s, "cpu") for s in range(3)] for a in (*final, *FIXED)}
    chosen = max(final, key=lambda a: np.mean([f["whole_trial_r2"] for f in fits[a]]))
    sessions = rate.sessions_of(args)
    names = ("C2", "G0", *final, *FIXED)
    pairs = [("C2", a) for a in names[1:]] + [(a, "G0") for a in names[2:]]
    scores: dict[str, Any] = {}
    diffs: dict[str, Any] = {}
    for s in rate.SETS:
        points, boots = [], []
        for seed in range(3):
            ds = split(sessions, args, "holdout", seed, s == "per_bin")
            g0, g0_fit = g0_model(args, seed, sessions[0].bin_counts.shape[1])
            preds = {
                "C2": cortex_predictions(ds, rate.SLIDING / C2.format(seed), rate.CPU)[0],
                "G0": predict(g0, windows_loader(ds, args), rate.CPU)[1],
            } | {
                a: torch.load(fit_dir(args, a, seed, "cpu", MAZE) / "fit.pt")[s] for a in names[2:]
            }
            y = torch.from_numpy(ds.targets_normalized)
            check(f"G0 seed {seed} {s} holdout", r2_score(y, preds["G0"]), g0_fit[f"{s}_r2"])
            trials = np.array([t for _, t in ds.trial_ids])
            point, boot = trial_bootstrap(
                ds.targets_normalized, {n: [p] for n, p in preds.items()}, trials, args.n_boot, seed
            )
            points.append(point)
            boots.append(boot)
        mean = {n: float(np.mean([p[n] for p in points])) for n in names}
        mean_boot = {n: np.mean([b[n] for b in boots], axis=0) for n in names}
        scores[s] = {n: {"mean": mean[n], "seeds": [p[n] for p in points]} for n in names}
        diffs[s] = differences(mean, mean_boot, pairs)
    res = {
        **rate.stamp(args.threads),
        "rules": 'README.md, "A GRU of Cortex\'s size"',
        "holdout": "seed s trained and scored on its own draw s",
        "n_boot": args.n_boot,
        "n_settings_big": len(ROUND1) + N_ROUND2,
        "screens": [load_fit(args, a, 0, "mps") for a in (*ROUND1, *round2(args))],
        "finalists": final,
        "chosen_big": chosen,
        "cpu_fits": fits,
        "holdout_r2": scores,
        "differences": diffs,
    }
    HOLDOUT_JSON.write_text(json.dumps(res, indent=2))
    log.info("written", path=str(HOLDOUT_JSON), chosen=chosen)


def check(what: str, got: float, want: float) -> None:
    """A reloaded model must reproduce its recorded score (1e-5: thread counts differ)."""
    if abs(got - want) > 1e-5:
        raise SystemExit(f"{what}: R² {got}, recorded {want}")


def score_recording(
    args: argparse.Namespace,
    models: dict[str, Any],
    recorded: dict[str, dict[str, list[float]]],
    pairs: list[tuple[str, str]],
    dandiset: str,
) -> dict[str, Any]:
    """Val R² of every model, `models` {name: predict(seed, sets)}, on one recording.
    `recorded` holds the committed val scores {name: {set: seeds}} to reproduce."""
    args = argparse.Namespace(**{**vars(args), "dandiset": dandiset})
    sessions = rate.sessions_of(args)
    # The holdout draw does not touch val, so one val set serves every seed.
    sets = {s: split(sessions, args, "val", 0, s == "per_bin") for s in rate.SETS}
    preds = {m: [run(seed, sets) for seed in range(3)] for m, run in models.items()}
    res: dict[str, Any] = {
        "n_val_windows": {s: len(ds) for s, ds in sets.items()},
        "n_val_trials": len(set(sets["whole_trial"].trial_ids)),
        "models": {m: {} for m in models},
        "differences": {},
    }
    for s, ds in sets.items():
        y = ds.targets_normalized
        point, boot = trial_bootstrap(
            y,
            {m: [p[s] for p in ps] for m, ps in preds.items()},
            np.array([t for _, t in ds.trial_ids]),
            args.n_boot,
        )
        for m, ps in preds.items():
            seeds = [r2_score(torch.from_numpy(y), p[s]) for p in ps]
            for seed, want in enumerate(recorded.get(m, {}).get(s, [])):
                check(f"{dandiset} {m} seed {seed} {s} val", seeds[seed], want)
            res["models"][m][s] = {"r2": point[m], "r2_seeds": seeds}
        res["differences"][s] = differences(point, boot, pairs)
    return res


def run_score(args: argparse.Namespace) -> None:
    """Val on both recordings, only after every fit and the choice of the plain stack."""
    big = chosen_big()
    rows = {"big": big, "small": "small", "blocks": "blocks"}
    fits = {m: [load_fit(args, a, s, "cpu") for s in range(3)] for m, a in rows.items()}
    large_fits = [load_fit(args, big, s, "cpu", LARGE) for s in range(3)]
    if args.out.exists():
        raise SystemExit(f"val was already scored: {args.out}")

    Sets = dict[str, NLBDataset]

    def arm(name: str, dandiset: str) -> Any:
        def run(seed: int, sets: Sets) -> dict[str, Tensor]:
            model = build(ARMS[name], next(iter(sets.values())).sessions[0].bin_counts.shape[1])
            saved = torch.load(fit_dir(args, name, seed, "cpu", dandiset) / "fit.pt")
            model.load_state_dict(saved["state"])
            return {
                s: predict(LastStep(model), windows_loader(ds, args), rate.CPU)[1]
                for s, ds in sets.items()
            }

        return run

    def cortex(seed: int, sets: Sets) -> dict[str, Tensor]:
        path = rate.SLIDING / C2.format(seed)
        return {s: cortex_predictions(ds, path, rate.CPU)[0] for s, ds in sets.items()}

    def g0(seed: int, sets: Sets) -> dict[str, Tensor]:
        n_neurons = next(iter(sets.values())).sessions[0].bin_counts.shape[1]
        model, _ = g0_model(args, seed, n_neurons)
        return {s: predict(model, windows_loader(ds, args), rate.CPU)[1] for s, ds in sets.items()}

    def cached_large(name: str) -> Any:
        cache = argparse.Namespace(**{**vars(args), "cache": args.second_cache})
        return lambda seed, sets: second.predictions(cache, name, seed, sets)

    committed = json.loads(RATE_PATH_VAL.read_text())["models"]
    large = json.loads(second.OUT.read_text())["models"]
    maze = score_recording(
        args,
        {"C2": cortex, "G0": g0, **{m: arm(a, MAZE) for m, a in rows.items()}},
        {
            "C2": {"per_bin": committed["Cortex, rate path (2.90 M)"]["per_bin"]["r2_seeds"]},
            "G0": {
                "whole_trial": json.loads(SLIDING_JSON.read_text())["models"]["GRU"]["r2_seeds"]
            },
        },
        [("C2", m) for m in ("big", "small", "blocks", "G0")] + [(m, "G0") for m in rows],
        MAZE,
    )
    others = ("C2", "GRU", "GRU-long")
    second_rec = score_recording(
        args,
        {**{m: cached_large(m) for m in others}, "big": arm(big, LARGE)},
        {m: {s: large[m][s]["r2_seeds"] for s in rate.SETS} for m in others},
        [("C2", m) for m in ("big", "GRU-long", "GRU")] + [("big", m) for m in ("GRU-long", "GRU")],
        LARGE,
    )
    res = {
        **{k: v for k, v in rate.stamp(args.threads).items() if k != "no_val_read"},
        "rules": 'experiments/README.md, "A GRU of Cortex\'s size"',
        "n_boot": args.n_boot,
        "arms": rows,
        "recipes": {m: asdict(ARMS[a]) for m, a in rows.items()},
        "n_params": {m: f[0]["n_params"] for m, f in fits.items()},
        "MC_Maze": maze,
        "MC_Maze_Large": {
            **second_rec,
            "big_holdout_r2": [f["whole_trial_r2"] for f in large_fits],
            "big_n_params": large_fits[0]["n_params"],
        },
    }
    args.out.write_text(json.dumps(res, indent=2))
    log.info("written", path=str(args.out))


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="command", required=True)
    fit_p = sub.add_parser("fit", help="train one arm and seed")
    fit_p.add_argument("arm", choices=list(ARMS))
    fit_p.add_argument("--seed", type=int, default=0)
    stage_p = sub.add_parser("stage", help="train every missing fit of a stage")
    stage_p.add_argument("stage", choices=["round1", "round2", "fixed", "finalists", "large"])
    stage_p.add_argument("--jobs", type=int, default=1)
    report_p = sub.add_parser("report", help="write the holdout JSON and choose the plain stack")
    score_p = sub.add_parser("score", help="score val once, after every fit")
    score_p.add_argument("--out", type=Path, default=VAL_JSON)
    for q in (fit_p, stage_p, report_p, score_p):
        add_protocol_args(q)
        q.add_argument("--dandiset", default=MAZE)
        q.add_argument("--threads", type=int, default=3)
        q.add_argument("--cache", type=Path, default=Path("checkpoints/size_matched_gru"))
        q.add_argument("--g0-cache", type=Path, default=Path("checkpoints/tune_gru"))
        q.add_argument("--second-cache", type=Path, default=Path("checkpoints/second_session"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run = {"fit": run_fit, "stage": run_stage, "report": run_report, "score": run_score}
    run[args.command](args)


if __name__ == "__main__":
    main()
