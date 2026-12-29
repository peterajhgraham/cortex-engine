"""Tune a baseline (Transformer or GRU) on the sliding-window holdout. No val target is read.

Gives each baseline a search comparable to Cortex's, in three stages from its
committed recipe (T0 or G0). The arms and rules of each search were fixed before
its first fit: see Baseline.rules and benchmarks/training/experiments/README.md,
"Tuning the Transformer" and "Tuning the GRU".

    python scripts/tune_baseline.py gru fit G0 --seed 0 --threads 10   # and seeds 1, 2
    python scripts/tune_baseline.py gru stage 1 --jobs 8   # then 2, 3; finished fits are skipped
    python scripts/tune_baseline.py gru report
    python scripts/tune_baseline.py transformer export   # checkpoints of its row in the results
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_per_bin import SLIDING_JSON
from eval_sliding_window import BIN_MS, add_protocol_args, trial_bootstrap
from screen_dense_training import OUT_DIR, ci, split

from cortex.data.nlb import NLBDataset, SessionData, load_sessions
from cortex.models.config import CORTEX_S
from cortex.training.baselines import (
    GRUDecoder,
    VanillaTransformer,
    cycle,
    dense_loader,
    dense_windows,
    fit_steps_on_holdout,
    lazy_dense_loader,
    predict,
)
from cortex.training.eval import r2_score
from cortex.training.train import build_scheduler
from cortex.utils.device import hardware_name
from cortex.utils.logging import get_logger

log = get_logger(__name__)

CPU = torch.device("cpu")
CORTEX_SAMPLES = 12_000 * 128  # make train-sliding
CORTEX_EVAL_SAMPLES = 500 * 128  # its holdout eval cadence
WARMUP_STEPS, GRAD_CLIP = 100, 1.0  # its schedule, used by Recipe.cortex_schedule


@dataclass(frozen=True)
class Recipe:
    """A baseline's training recipe; the defaults are the committed Transformer's."""

    lr: float = 3e-4
    batch_size: int = 32
    hidden_dim: int = 256
    num_layers: int = 4
    dropout: float = 0.1
    weight_decay: float = 0.01
    train_stride_ms: int = 50
    cortex_schedule: bool = False  # warmup, cosine to 0 and gradient clipping
    cortex_samples: bool = False  # 1.536 M samples instead of the committed 10 passes


@dataclass(frozen=True)
class Covered:
    """A one-factor arm fitted before the sweep on the seed-0 holdout; not repeated in stage 1."""

    recipe: Recipe
    seed0_holdout_r2: float
    source: str
    exact: bool = True  # False if the earlier run only approximates `recipe`: stage 2 may fit it


@dataclass(frozen=True)
class Baseline:
    """One baseline's search."""

    kind: str
    row: str  # its name in the committed sliding report
    base: str  # name of the committed recipe's fits
    recipe: Recipe  # the committed recipe
    stage1: dict[str, Recipe]
    n_finalists: int  # best seed-0 arms of stages 1 and 2 that get seeds 1 and 2
    rules: str  # as registered before the first fit
    finalists_beat_base: bool = False  # drop arms that do not beat the base on seed 0
    covered: dict[str, Covered] = field(default_factory=dict)
    amendment: dict[str, Recipe] = field(default_factory=dict)  # further finalists, all seeds

    @property
    def one_thread(self) -> str:
        """The committed recipe at the sweep's thread count (logged only)."""
        return f"{self.base}-1thread"

    def committed(self) -> dict[str, Any]:
        """Its row in the committed sliding report."""
        models = json.loads(SLIDING_JSON.read_text())["models"]
        out: dict[str, Any] = models[self.row]
        return out


SIZES = ("hidden_dim", "num_layers")
TRANSFORMER = Baseline(
    kind="transformer",
    row="Transformer",
    base="T0",
    recipe=Recipe(),
    stage1={
        "lr1e-4": Recipe(lr=1e-4),
        "lr1e-3": Recipe(lr=1e-3),
        "bs128": Recipe(batch_size=128),
        "long": Recipe(cortex_samples=True),
        "d128l2": Recipe(hidden_dim=128, num_layers=2),
        "d128l4": Recipe(hidden_dim=128),
        "d256l2": Recipe(num_layers=2),
        "dropout0.3": Recipe(dropout=0.3),
        "wd0.1": Recipe(weight_decay=0.1),
        "stride5": Recipe(train_stride_ms=5),
        "sched": Recipe(cortex_schedule=True),
    },
    n_finalists=2,
    # Added after stages 1 and 2, before any stage-3 result was seen (dated in the
    # log): the two best single changes together, a third finalist on all seeds.
    amendment={"sched+long": Recipe(cortex_schedule=True, cortex_samples=True)},
    rules="""Tune the vanilla Transformer baseline on the sliding-window holdout. No val target is read.

The committed Transformer (T0) is one fixed recipe; Cortex got about 17 settings
and a 5 ms train stride. This sweep gives the Transformer a comparable search.
The arms and rules below were fixed before any arm ran
(benchmarks/training/experiments/README.md, "Tuning the Transformer"):

- stage 1, seed 0: one change from T0 at a time (STAGE1);
- stage 2, seed 0: the stage-1 values that beat T0, combined at Cortex's
  training samples, plus variations of that combination (stage2_arms);
- stage 3, seeds 1 and 2: the two best seed-0 settings of stages 1 and 2, plus
  one arm added by a dated amendment (AMENDMENT). The one with the highest
  three-seed mean is the tuned Transformer;
- it replaces T0 iff every seed beats the T0 seed with the same holdout and the
  paired 95% trial-bootstrap interval of the mean difference excludes 0.

Everything is chosen on the whole-trial holdout R²; the per-bin one is only
logged. Seed s trains and is scored on holdout draw s. T0's scores are the
committed ones, which the T0 fits here must reproduce exactly (same thread count
as benchmarks/training/sliding_window.json).

""",
)

G0 = Recipe(lr=1e-3, hidden_dim=128, num_layers=2)
SWEEP_1221 = "experiments/README.md, Closing the gap with the GRU (2026-12-21)"
GRU = Baseline(
    kind="gru",
    row="GRU",
    base="G0",
    recipe=G0,
    stage1={
        "lr3e-3": replace(G0, lr=3e-3),
        "h64l2": replace(G0, hidden_dim=64),
        "h128l3": replace(G0, num_layers=3),
        "dropout0.3": replace(G0, dropout=0.3),
        "wd0.1": replace(G0, weight_decay=0.1),
        "sched": replace(G0, cortex_schedule=True),
        "sched+long": replace(G0, cortex_schedule=True, cortex_samples=True),
    },
    n_finalists=3,
    finalists_beat_base=True,
    covered={
        "lr3e-4": Covered(replace(G0, lr=3e-4), 0.897, f"{SWEEP_1221}; up to 20 epochs"),
        "bs128": Covered(replace(G0, batch_size=128), 0.899, f"{SWEEP_1221}; up to 20 epochs"),
        "long": Covered(
            replace(G0, cortex_samples=True),
            0.901,
            f"{SWEEP_1221}; 20 epochs, 1.72 M samples",
            exact=False,
        ),
        "h256l2": Covered(replace(G0, hidden_dim=256), 0.894, SWEEP_1221),
        "stride5": Covered(
            replace(G0, train_stride_ms=5),
            0.8933761715888977,
            "dense_training_gru_holdout.json, G3 seed 0",
        ),
    },
    rules="""Tune the GRU baseline on the sliding-window holdout. No val target is read.

The arms and rules below were fixed before the first fit
(benchmarks/training/experiments/README.md, "Tuning the GRU"):

- covered: one-factor arms fitted earlier on the seed-0 holdout, not repeated;
- stage 1, seed 0: the other changes from the committed GRU (G0), and Cortex's
  schedule together with its training samples;
- stage 2, seed 0: the values that beat G0, combined at Cortex's training
  samples, plus variations of that combination (stage2_arms);
- stage 3, seeds 1 and 2: the three best seed-0 settings of stages 1 and 2 that
  beat G0 seed 0. The one with the highest three-seed mean is the tuned GRU;
- it replaces G0 iff every seed beats the G0 seed with the same holdout and the
  paired 95% trial-bootstrap interval of the mean difference excludes 0.

Everything is chosen on the whole-trial holdout R²; the per-bin one is only
logged. Seed s trains and is scored on holdout draw s. G0's scores are the
committed ones, which the G0 fits here must reproduce exactly (same thread count
as benchmarks/training/sliding_window.json).
""",
)
BASELINES = {b.kind: b for b in (TRANSFORMER, GRU)}


def changes(recipe: Recipe, base: Recipe) -> dict[str, Any]:
    """The fields of `recipe` that differ from `base`."""
    ref = asdict(base)
    return {k: v for k, v in asdict(recipe).items() if v != ref[k]}


def stage2_arms(b: Baseline, scores: dict[str, float], base_r2: float) -> dict[str, Recipe]:
    """Stage 2 from the seed-0 whole-trial holdout R² of every stage-1 and covered
    arm and of the committed recipe: K (each factor's best value, if it beats the
    committed one) and its variations."""
    done = b.stage1 | {n: c.recipe for n, c in b.covered.items()}
    adopted: dict[str, Any] = {}
    for name in sorted(done, key=scores.__getitem__):  # the best arm of a factor is applied last
        if scores[name] > base_r2:
            r = done[name]
            size = {f: getattr(r, f) for f in SIZES}
            resized = size != {f: getattr(b.recipe, f) for f in SIZES}
            adopted |= size if resized else changes(r, b.recipe)
    k = replace(b.recipe, **{**adopted, "cortex_samples": True})
    size_score = {tuple(getattr(b.recipe, f) for f in SIZES): base_r2}
    for name, r in done.items():
        if any(f in changes(r, b.recipe) for f in SIZES):
            size_score[tuple(getattr(r, f) for f in SIZES)] = scores[name]
    del size_score[tuple(getattr(k, f) for f in SIZES)]
    d, layers = max(size_score, key=size_score.__getitem__)
    arms = {
        "K": k,
        "K-lr2": replace(k, lr=2 * k.lr),
        "K-lr0.5": replace(k, lr=k.lr / 2),
        "K-stride": replace(k, train_stride_ms=50 if k.train_stride_ms == 5 else 5),
        "K-size": replace(k, hidden_dim=d, num_layers=layers),
        "K-sched": replace(k, cortex_schedule=not k.cortex_schedule),
    }
    repeats = [*b.stage1.values(), *(c.recipe for c in b.covered.values() if c.exact)]
    return {n: r for n, r in arms.items() if r not in repeats}


# ── One fit ───────────────────────────────────────────────────────────────────


MODELS: dict[str, type[torch.nn.Module]] = {"transformer": VanillaTransformer, "gru": GRUDecoder}


def model_kwargs(kind: str, recipe: Recipe, n_neurons: int, n_bins: int) -> dict[str, Any]:
    """The arguments of the baseline's model class for a recipe (Transformer: 4 heads)."""
    kwargs = {
        "n_neurons": n_neurons,
        "hidden_dim": recipe.hidden_dim,
        "num_layers": recipe.num_layers,
        "behavior_dim": 2,
        "dropout": recipe.dropout,
    }
    return kwargs | ({"num_heads": 4, "max_time_bins": n_bins} if kind == "transformer" else {})


def fit(
    kind: str,
    recipe: Recipe,
    sessions: list[SessionData],
    args: argparse.Namespace,
    seed: int,
    view: Callable[[NLBDataset], NLBDataset] = lambda ds: ds,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train one seed on its holdout draw: (JSON summary, weights and holdout predictions).

    `view` changes the windows of every split (scripts/screen_poyo_order.py).
    """
    factor = args.baseline_bin_ms // BIN_MS
    train = view(split(sessions, args, "train", seed))
    held = {s: view(split(sessions, args, "holdout", seed, s == "per_bin")) for s in SETS}
    loaders = {s: dense_loader(*dense_windows(d, factor), 256, False) for s, d in held.items()}
    if recipe.cortex_samples:
        steps = CORTEX_SAMPLES // recipe.batch_size
        eval_every = CORTEX_EVAL_SAMPLES // recipe.batch_size
    else:
        eval_every = math.ceil(len(train) / recipe.batch_size)
        steps = args.max_epochs * eval_every
    if recipe.train_stride_ms != args.stride_ms:
        dense_args = argparse.Namespace(**{**vars(args), "stride_ms": recipe.train_stride_ms})
        dense = view(split(sessions, dense_args, "train", seed))
        np.testing.assert_array_equal(dense.behavior_std, train.behavior_std)
        train = dense
    t_cpu, t_wall = time.process_time(), time.time()
    torch.manual_seed(seed)
    n_bins = len(train.window_counts(0)) // factor
    n_neurons = train.sessions[0].bin_counts.shape[1]
    model = MODELS[kind](**model_kwargs(kind, recipe, n_neurons, n_bins))
    batches = cycle(lazy_dense_loader(train, factor, recipe.batch_size))
    model, step, _, curve = fit_steps_on_holdout(
        model,
        batches.__next__,
        lambda m: r2_score(*predict(m, loaders["whole_trial"], CPU)),
        recipe.lr,
        steps,
        eval_every,
        weight_decay=recipe.weight_decay,
        grad_clip=GRAD_CLIP if recipe.cortex_schedule else None,
        make_scheduler=(
            (lambda opt: build_scheduler(opt, WARMUP_STEPS, steps))
            if recipe.cortex_schedule
            else None
        ),
    )
    cpu_s, wall_s = time.process_time() - t_cpu, time.time() - t_wall
    pred = {s: predict(model, loader, CPU) for s, loader in loaders.items()}
    summary = {
        "recipe": asdict(recipe),
        "seed": seed,
        "whole_trial_r2": r2_score(*pred["whole_trial"]),
        "per_bin_r2": r2_score(*pred["per_bin"]),
        "selected_step": step,
        "selected_eval": math.ceil(step / eval_every),
        "steps": steps,
        "eval_every": eval_every,
        "holdout_curve": curve,
        # Without Cortex's budget: whole passes over the 50 ms windows, as committed.
        "samples": (
            CORTEX_SAMPLES
            if recipe.cortex_samples
            else (
                args.max_epochs * len(train)
                if recipe.train_stride_ms == args.stride_ms
                else steps * recipe.batch_size
            )
        ),
        "train_windows": len(train),
        "n_params": sum(p.numel() for p in model.parameters()),
        "fit_cpu_s": round(cpu_s, 1),
        "fit_wall_s": round(wall_s, 1),
        "threads": torch.get_num_threads(),
        "hardware": hardware_name(CPU),
        "torch": torch.__version__,
    }
    return summary, {"state": model.state_dict(), **{s: p for s, (_, p) in pred.items()}}


SETS = ("whole_trial", "per_bin")


def paths(args: argparse.Namespace, arm: str, seed: int) -> tuple[Path, Path]:
    stem = args.cache / f"{arm}_seed{seed}"
    return Path(f"{stem}.json"), Path(f"{stem}.pt")


def load(args: argparse.Namespace, arm: str, seed: int, recipe: Recipe) -> dict[str, Any] | None:
    """A finished fit's summary, or None; a fit of another recipe under this name is an error."""
    path, _ = paths(args, arm, seed)
    if not path.exists():
        return None
    out: dict[str, Any] = json.loads(path.read_text())
    if out["recipe"] != asdict(recipe):
        raise ValueError(f"{path} was fitted with {out['recipe']}, not {asdict(recipe)}")
    return out


# ── The plan ──────────────────────────────────────────────────────────────────


def seed0_scores(args: argparse.Namespace, arms: dict[str, Recipe]) -> dict[str, float]:
    done = {n: load(args, n, 0, r) for n, r in arms.items()}
    missing = [n for n, d in done.items() if d is None]
    if missing:
        raise SystemExit(f"not fitted yet: {missing}")
    return {n: d["whole_trial_r2"] for n, d in done.items() if d is not None}


def plan(b: Baseline, args: argparse.Namespace, stage: int) -> dict[str, Recipe]:
    """Every arm to fit up to `stage` (1 or 2), in order; stage 2 needs stage 1's fits."""
    if stage == 1:
        return b.stage1
    scores = seed0_scores(args, b.stage1)
    scores |= {n: c.seed0_holdout_r2 for n, c in b.covered.items()}
    return b.stage1 | stage2_arms(b, scores, b.committed()["holdout_r2"][0])


def finalists(b: Baseline, args: argparse.Namespace) -> dict[str, Recipe]:
    """The best seed-0 settings of stages 1 and 2, and the amendment's arm."""
    arms = plan(b, args, 2)
    scores = seed0_scores(args, arms)
    ranked = sorted(arms, key=lambda n: -scores[n])
    if b.finalists_beat_base:
        ranked = [n for n in ranked if scores[n] > b.committed()["holdout_r2"][0]]
    return {n: arms[n] for n in ranked[: b.n_finalists]} | b.amendment


def run_stage(b: Baseline, args: argparse.Namespace) -> None:
    """Fit a stage's missing arms, `--jobs` processes of `--threads` threads at a time."""
    if args.stage == 3:
        todo = [(n, s) for s in (1, 2) for n in finalists(b, args)]
        todo += [(n, 0) for n in b.amendment]
    else:
        todo = [(n, 0) for n in plan(b, args, args.stage)]
    if args.stage == 1:
        todo += [(b.one_thread, s) for s in range(3)]
    env = dict.fromkeys(("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), str(args.threads))

    def one(job: tuple[str, int]) -> int:
        arm, seed = job
        if paths(args, arm, seed)[0].exists():
            return 0
        flags = ["--seed", str(seed), "--threads", str(args.threads), "--cache", str(args.cache)]
        flags += ["--data-root", args.data_root]
        args.cache.mkdir(parents=True, exist_ok=True)
        with (args.cache / f"{arm}_seed{seed}.log").open("w") as f:
            return subprocess.run(
                [sys.executable, __file__, b.kind, "fit", arm, *flags],
                stdout=f,
                stderr=subprocess.STDOUT,
                env={**os.environ, **env},
            ).returncode

    with ThreadPoolExecutor(args.jobs) as pool:
        codes = dict(zip(todo, pool.map(one, todo), strict=True))
    failed = [job for job, code in codes.items() if code]
    if failed:
        raise SystemExit(f"failed fits (see the logs in {args.cache}): {failed}")


def run_fit(b: Baseline, args: argparse.Namespace) -> None:
    arms = {b.base: b.recipe, b.one_thread: b.recipe, **b.amendment}
    arms |= plan(b, args, 2 if args.arm.startswith("K") else 1)
    recipe = arms[args.arm]
    if load(args, args.arm, args.seed, recipe) is not None:
        return
    torch.set_num_threads(args.threads)
    sessions = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    summary, tensors = fit(b.kind, recipe, sessions, args, args.seed)
    path, tensor_path = paths(args, args.arm, args.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensors, tensor_path)
    path.write_text(json.dumps(summary, indent=2))  # last: its presence marks the fit as done
    log.info("fit_done", arm=args.arm, seed=args.seed, r2=summary["whole_trial_r2"])


# ── Report ────────────────────────────────────────────────────────────────────


def compare(
    args: argparse.Namespace, sessions: list[SessionData], base: str, arm: str
) -> dict[str, Any]:
    """arm − base on holdout draws 0-2, as screen_dense_training.screen_cortex:
    each seed's trials resampled independently, differences averaged over seeds."""
    out: dict[str, Any] = {}
    for s in SETS:
        points, boots = [], []
        for seed in range(3):
            held: NLBDataset = split(sessions, args, "holdout", seed, s == "per_bin")
            preds = {n: [torch.load(paths(args, n, seed)[1])[s]] for n in (base, arm)}
            trials = np.array([t for _, t in held.trial_ids])
            point, boot = trial_bootstrap(
                held.targets_normalized, preds, trials, args.n_boot, seed=seed
            )
            points.append(point[arm] - point[base])
            boots.append(boot[arm] - boot[base])
        out[s] = {**ci(np.mean(boots, axis=0), float(np.mean(points))), "seeds": points}
    w = out["whole_trial"]
    out["passes_rule"] = bool(min(w["seeds"]) > 0 and w["lo"] > 0)
    return out


def report(b: Baseline, args: argparse.Namespace) -> None:
    arms = plan(b, args, 2) | b.amendment
    final = finalists(b, args)
    everything = {b.base: b.recipe, b.one_thread: b.recipe, **arms}
    entries: dict[str, Any] = {}
    for name, recipe in everything.items():
        seeds = range(3) if name in final or recipe == b.recipe else (0,)
        fits = []
        for s in seeds:
            f = load(args, name, s, recipe)
            if f is None:
                raise SystemExit(f"not fitted yet: {name} seed {s}")
            fits.append({k: v for k, v in f.items() if k != "recipe"})
        stage = (
            "baseline"
            if recipe == b.recipe
            else "1" if name in b.stage1 else "amendment" if name in b.amendment else "2"
        )
        entries[name] = {
            "stage": stage,
            f"changes_from_{b.base}": changes(recipe, b.recipe),
            "recipe": asdict(recipe),
            "finalist": name in final,
            "mean_whole_trial_r2": float(np.mean([f["whole_trial_r2"] for f in fits])),
            "mean_per_bin_r2": float(np.mean([f["per_bin_r2"] for f in fits])),
            "fits": fits,
        }
    committed = b.committed()
    for key, ours in (
        ("holdout_r2", [f["whole_trial_r2"] for f in entries[b.base]["fits"]]),
        ("selected_epoch", [f["selected_eval"] for f in entries[b.base]["fits"]]),
    ):
        if ours != committed[key]:
            raise SystemExit(f"{b.base} does not reproduce {SLIDING_JSON} {key}: {ours}")
    tuned = max(final, key=lambda n: entries[n]["mean_whole_trial_r2"], default=None)
    sessions = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    minus = {n: compare(args, sessions, b.base, n) for n in final}  # decides
    minus_1thread = {n: compare(args, sessions, b.one_thread, n) for n in final}  # logged
    passes = tuned is not None and minus[tuned]["passes_rule"]
    res = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": sorted({f["hardware"] for e in entries.values() for f in e["fits"]}),
        "torch": torch.__version__,
        "no_val_read": True,
        "rules": b.rules,
        "holdout": "seed s trained and scored on its own draw s",
        "cortex_samples": CORTEX_SAMPLES,
        "n_boot": args.n_boot,
        f"{b.base.lower()}_reproduces_sliding_window_json": True,
        "n_settings": len(arms) + len(b.covered),
        "total_cpu_s": round(sum(f["fit_cpu_s"] for e in entries.values() for f in e["fits"]), 1),
        "arms": entries,
        **({"covered": {n: asdict(c) for n, c in b.covered.items()}} if b.covered else {}),
        "finalists": list(final),
        f"finalist_minus_{b.base}": minus,
        f"finalist_minus_{b.base}_1thread": minus_1thread,
        "tuned": tuned,
        f"tuned_replaces_{b.base}": passes,
    }
    out = args.out or report_path(b)
    out.write_text(json.dumps(res, indent=2))
    log.info("written", path=str(out), tuned=tuned, passes=passes)


def report_path(b: Baseline) -> Path:
    return OUT_DIR / f"tune_{b.kind}_holdout.json"


def export(b: Baseline, args: argparse.Namespace) -> None:
    """Write the checkpoints behind this baseline's row in the results: the tuned arm if it
    passed the rule (the Transformer's did: eval_sliding_window's --transformer-checkpoint),
    otherwise the committed recipe (the GRU: scripts/serve_gru.py)."""
    res = json.loads((args.report or report_path(b)).read_text())
    passed = res[f"tuned_replaces_{b.base}"]
    arm = res["tuned"] if passed else b.base
    recipe = Recipe(**res["arms"][arm]["recipe"])
    for f in res["arms"][arm]["fits"]:
        state = torch.load(paths(args, arm, f["seed"])[1])["state"]
        first = {"transformer": "input_proj.weight", "gru": "gru.weight_ih_l0"}[b.kind]
        n_neurons, n_bins = state[first].shape[1], args.window_ms // args.baseline_bin_ms
        ckpt = {
            "arm": arm,
            "seed": f["seed"],
            "recipe": asdict(recipe),
            "model": model_kwargs(b.kind, recipe, n_neurons, n_bins),
            "state": state,
            "holdout_r2": f["whole_trial_r2"],
            "selected_step": f["selected_step"],
            "steps": f["steps"],
        }
        name = f"{b.kind}_tuned" if passed else b.kind
        out = args.out_dir / f"{name}_sliding_seed{f['seed']}_final.pt"
        torch.save(ckpt, out)
        log.info("exported", path=str(out))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", choices=sorted(BASELINES))
    sub = p.add_subparsers(dest="command", required=True)
    fit_p = sub.add_parser("fit", help="train one arm and seed")
    fit_p.add_argument("arm", help="T0 / G0, its -1thread run, or a stage-1 or stage-2 arm")
    fit_p.add_argument("--seed", type=int, default=0)
    stage_p = sub.add_parser("stage", help="train every missing fit of a stage")
    stage_p.add_argument("stage", type=int, choices=[1, 2, 3])
    stage_p.add_argument("--jobs", type=int, default=8)
    report_p = sub.add_parser("report", help="write the summary JSON")
    report_p.add_argument(
        "--out", type=Path, help="default: experiments/tune_<baseline>_holdout.json"
    )
    export_p = sub.add_parser("export", help="write the checkpoints of its row in the results")
    export_p.add_argument("--report", type=Path, help="default: the report's default output")
    export_p.add_argument("--out-dir", type=Path, default=Path("benchmarks/training/sliding"))
    for q in (fit_p, stage_p, report_p, export_p):
        add_protocol_args(q)
        q.add_argument("--threads", type=int, default=1)
        q.add_argument("--cache", type=Path, help="default: checkpoints/tune_<baseline>")
    args = p.parse_args()
    args.cache = args.cache or Path(f"checkpoints/tune_{args.baseline}")
    command = {"fit": run_fit, "stage": run_stage, "report": report, "export": export}
    command[args.command](BASELINES[args.baseline], args)


if __name__ == "__main__":
    main()
