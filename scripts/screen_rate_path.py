"""Diagnose, screen and select a rate path for Cortex on the sliding-window holdout.

No val target is read. The rules, and every round of arms with the time and the
results that prompted it, are in benchmarks/training/experiments/README.md,
"A rate path for Cortex". Everything is chosen on the whole-trial holdout R²; the
per-bin one is only logged. Seed s trains and is scored on holdout draw s.

    python scripts/screen_rate_path.py gru --threads 10   # the committed GRU's holdout predictions
    python scripts/screen_rate_path.py diagnose           # what the committed Cortex loses
    python scripts/screen_rate_path.py fit rate --seed 0 --device mps   # one arm of ARMS
    python scripts/screen_rate_path.py fit gru4-lr3-mlp2 --seed 1 --threads 3   # a finalist, CPU
    python scripts/screen_rate_path.py report             # every score, and the decision
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_per_bin import SLIDING_JSON
from eval_sliding_window import (
    BIN_MS,
    add_protocol_args,
    cortex_predictions,
    datasets,
    fit_neural,
    trial_bootstrap,
)
from screen_dense_training import OUT_DIR, ci, split
from torch import Tensor
from torch.utils.data import DataLoader

from cortex.data.nlb import EVENT_KEYS, NLBDataset, SessionData, collate_events, load_sessions
from cortex.models.config import CORTEX_S
from cortex.models.cortex import CortexModel, load_checkpoint_model, pack_events
from cortex.training.baselines import VanillaTransformer, dense_loader, dense_windows, predict
from cortex.training.eval import r2_score, r2_score_per_dim
from cortex.utils.device import hardware_name
from cortex.utils.logging import get_logger

log = get_logger(__name__)

CPU = torch.device("cpu")
SLIDING = Path("benchmarks/training/sliding")
C1 = "cortex_xs_l32l2_tok50_stride5_sliding_seed{}_final.pt"
T1 = "transformer_tuned_sliding_seed{}_final.pt"
SETS = ("whole_trial", "per_bin")
OUT = OUT_DIR / "rate_path_holdout.json"


# C1, `make train-sliding`, as Hydra overrides.
RECIPE = {
    "model.num_latents": 32,
    "model.num_layers": 2,
    "model.per_dim_readout": "true",
    "data.token_bin_ms": 50,
    "data.train_stride_ms": 5,
    "data.batch_size": 128,
    "training.lr": 1e-4,
    "training.max_steps": 12000,
    "training.warmup_steps": 100,
    "training.eval_every": 500,
    "training.score_val": "false",
    "training.checkpoint_every": 0,
    "training.masked_spike_loss_weight": 0,
    "runtime.mixed_precision": "false",
}
ONLY = {"model.rate_path": "only", "model.max_time_bins": 12}
STEPS = {
    "model.causal": "true",
    "model.last_step_readout": "true",
    "data.train_step_targets": "true",
}
GRU1_LR3 = {
    **ONLY,
    "model.causal": "true",
    "model.last_step_readout": "true",
    "model.recurrent_layers": 1,
    "training.lr": 3e-4,
}
GRU2_LR3 = {**GRU1_LR3, "model.recurrent_layers": 2}
GRU3_LR3 = {**GRU2_LR3, "model.recurrent_layers": 3, "model.num_layers": 3}
LATENTS_LR3 = {**ONLY, "model.rate_path": "latents", "training.lr": 3e-4}
BATCH32 = {  # C1's 1.536 M samples and eval cadence
    "data.batch_size": 32,
    "training.max_steps": 48000,
    "training.eval_every": 2000,
}
# Every arm: its round, and what it changes from C1. In the order they were registered.
ARMS: dict[str, tuple[int, dict[str, Any]]] = {
    "C1": (0, {}),
    "rate": (1, ONLY),
    "rate-tokens": (1, {**ONLY, "model.rate_path": "tokens"}),
    "rate-latents": (1, {**ONLY, "model.rate_path": "latents"}),
    "rate-lr3": (1, {**ONLY, "training.lr": 3e-4}),
    "dense-lr3": (1, {**ONLY, **STEPS, "training.lr": 3e-4}),
    "gru1-lr3": (1, GRU1_LR3),
    "gru1-dense-lr3": (2, {**GRU1_LR3, **STEPS}),
    "gru2-lr3": (2, GRU2_LR3),
    "gru1-lr10": (2, {**GRU1_LR3, "training.lr": 1e-3}),
    "gru1-lr3-drop1": (2, {**GRU1_LR3, "model.dropout": 0.1}),
    "dense-lr3-drop1": (2, {**ONLY, **STEPS, "training.lr": 3e-4, "model.dropout": 0.1}),
    "rate-lr3-bs32": (2, {**ONLY, **BATCH32, "training.lr": 3e-4}),
    "gru3-lr3": (3, GRU3_LR3),
    "gru2-dense-lr3": (3, {**GRU2_LR3, **STEPS}),
    "gru2-dense-lr3-drop1": (3, {**GRU2_LR3, **STEPS, "model.dropout": 0.1}),
    "gru2-lr3-sqrt": (3, {**GRU2_LR3, "model.rate_scale": "sqrt"}),
    "latents-lr3": (3, LATENTS_LR3),
    "latents3-lr3": (3, {**LATENTS_LR3, "model.num_layers": 3}),
    "gru3-lr3-drop1": (4, {**GRU3_LR3, "model.dropout": 0.1}),
    "gru3-dense-lr3-drop1": (4, {**GRU3_LR3, **STEPS, "model.dropout": 0.1}),
    "gru3-lr3-bs32": (4, {**GRU3_LR3, **BATCH32}),
    "gru4-lr3-mlp2": (
        4,
        {
            **GRU3_LR3,
            "model.recurrent_layers": 4,
            "model.num_layers": 4,
            "model.mlp_ratio": 2.0,
        },
    ),
    "gru2-att1-lr3": (4, {**GRU3_LR3, "model.recurrent_layers": 2}),
    "rate3-lr3-bs32-drop1": (
        4,
        {
            **ONLY,
            **BATCH32,
            "training.lr": 3e-4,
            "model.num_layers": 3,
            "model.dropout": 0.1,
        },
    ),
}


def sessions_of(args: argparse.Namespace) -> list[SessionData]:
    return load_sessions(
        Path(args.data_root), args.dandiset, BIN_MS, CORTEX_S.max_neurons, download=False
    )


def stamp(threads: int) -> dict[str, Any]:
    return {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": hardware_name(CPU),
        "torch": torch.__version__,
        "threads": threads,
        "no_val_read": True,
    }


# ── The committed GRU's holdout predictions ───────────────────────────────────


def run_gru(args: argparse.Namespace) -> None:
    """Fit the committed GRU as eval_sliding_window does and keep its holdout predictions.

    It must reproduce the committed holdout R² exactly (10 threads, M4 Pro)."""
    committed = json.loads(SLIDING_JSON.read_text())["models"]["GRU"]["holdout_r2"]
    sessions = sessions_of(args)
    factor = args.baseline_bin_ms // BIN_MS
    args.cache.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seeds):
        out = args.cache / f"GRU_seed{seed}.pt"
        if out.exists():
            continue
        ds = datasets(sessions, args, holdout_seed=seed)
        train, held = (dense_windows(ds[s], factor) for s in ("train", "holdout"))
        model, _, r2, _ = fit_neural("gru", sessions, args, ds, train, held, seed, seed, CPU)
        if r2 != committed[seed]:
            raise SystemExit(f"GRU seed {seed}: holdout R² {r2}, committed {committed[seed]}")
        per_bin = dense_windows(split(sessions, args, "holdout", seed, True), factor)
        pred = {
            s: predict(model, dense_loader(*xy, 256, shuffle=False), CPU)[1]
            for s, xy in zip(SETS, (held, per_bin), strict=True)
        }
        torch.save(pred, out)


# ── Diagnosis: what do the committed latents keep? ────────────────────────────


@torch.no_grad()
def cortex_features(
    model: CortexModel, ds: NLBDataset, idx: np.ndarray
) -> tuple[Tensor, Tensor, Tensor]:
    """Flattened latents after the cross-attention and after the encoder, and the predictions."""
    view = copy.copy(ds)
    view.token_bin_ms = 50
    enc, first, last, preds = model.encoder, [], [], []
    for b in DataLoader(
        torch.utils.data.Subset(view, idx.tolist()), batch_size=256, collate_fn=collate_events
    ):
        n, t, v, row = (b[k] for k in EVENT_KEYS)
        tokens, mask = pack_events(model.tokenizer(n, t, v), row)
        x = enc.cross_attn(enc.latents.expand(len(tokens), -1, -1), tokens, mask)
        first.append(x.flatten(1))
        for block in enc.self_attn_blocks:
            x = block(x)
        x = enc.final_norm(x)
        last.append(x.flatten(1))
        preds.append(model.behavior_head(x))
    return torch.cat(first), torch.cat(last), torch.cat(preds)


def ridge_probe(x: Tensor, y: Tensor, x_ho: Tensor, y_ho: Tensor, fit: Tensor) -> dict[str, Any]:
    """Holdout R² per output of a ridge readout. Features are z-scored; the penalty is the
    best of a grid on the training rows where `fit` is False (whole trials)."""
    mu, sd = x.mean(0), x.std(0).clamp(min=1e-6)
    x, x_ho = ((a - mu) / sd for a in (x, x_ho))
    y_mean = y.mean(0)

    def solve(a: Tensor, b: Tensor, alphas: list[float]) -> list[Tensor]:
        evals, q = torch.linalg.eigh((a.T @ a).double())
        qb = q.T @ (a.T @ (b - y_mean)).double()
        return [(q @ (qb / (evals.clamp(min=0) + al)[:, None])).float() for al in alphas]

    alphas = [10.0**k for k in range(0, 7)]
    scores = [r2_score(y[~fit], x[~fit] @ w + y_mean) for w in solve(x[fit], y[fit], alphas)]
    best = alphas[int(np.argmax(scores))]
    (w,) = solve(x, y, [best])
    r2 = r2_score_per_dim(y_ho, x_ho @ w + y_mean)
    return {"r2": float(r2.mean()), "r2_per_output": r2.tolist(), "alpha": best}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = (np.argsort(np.argsort(v)).astype(float) for v in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


def deciles(key: np.ndarray, err: dict[str, np.ndarray]) -> list[dict[str, float]]:
    order = np.argsort(key, kind="stable")
    return [
        {"mean_key": float(key[i].mean()), **{n: float(e[i].mean()) for n, e in err.items()}}
        for i in np.array_split(order, 10)
    ]


def run_diagnose(args: argparse.Namespace) -> None:
    """Seed 0: ridge probes of the latents, and where Cortex's extra error sits."""
    torch.set_num_threads(args.threads)
    sessions = sessions_of(args)
    train, held = (split(sessions, args, s, 0) for s in ("train", "holdout"))
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(train), args.probe_windows, replace=False))
    all_ho = np.arange(len(held))
    x_tr, y_tr = (a[torch.from_numpy(idx)] for a in dense_windows(train, 10))
    x_ho, y_ho = dense_windows(held, 10)
    trial = np.array([t for _, t in train.trial_ids])[idx]
    tune = rng.choice(np.unique(trial), len(np.unique(trial)) // 5, replace=False)
    fit = torch.from_numpy(~np.isin(trial, tune))

    trained = load_checkpoint_model(SLIDING / C1.format(0))
    torch.manual_seed(0)
    fresh = CortexModel(trained.config).eval()
    ckpt = torch.load(SLIDING / T1.format(0), weights_only=True)
    t1 = VanillaTransformer(**ckpt["model"]).eval()
    t1.load_state_dict(ckpt["state"])

    feats: dict[str, tuple[Tensor, Tensor]] = {}
    preds: dict[str, Tensor] = {}
    for name, model in (("C1", trained.model), ("C1 untrained", fresh)):
        tr, ho = cortex_features(model, train, idx), cortex_features(model, held, all_ho)
        feats[f"{name}, latents after cross-attention"] = tr[0], ho[0]
        if name == "C1":
            feats["C1, final latents"] = tr[1], ho[1]
            preds["C1"] = ho[2]
    with torch.no_grad():
        feats["T1, input projection"] = tuple(  # type: ignore[assignment]
            t1.input_proj(x).flatten(1) for x in (x_tr, x_ho)
        )
        feats["Raw counts (neuron x bin)"] = x_tr.flatten(1), x_ho.flatten(1)
        preds["T1"] = torch.cat([t1(x) for x in x_ho.split(256)])
    preds["GRU"] = torch.load(args.cache / "GRU_seed0.pt")["whole_trial"]

    def targets(x: Tensor, y: Tensor) -> dict[str, Tensor]:
        rate = x.sum(2)
        return {"population count per bin": rate, "velocity": y}

    want_tr, want_ho = targets(x_tr, y_tr), targets(x_ho, y_ho)
    probes: dict[str, Any] = {}
    for name, (a, b) in feats.items():
        probes[name] = {"dim": a.shape[1]}
        for what in want_tr:
            probes[name][what] = ridge_probe(a, want_tr[what], b, want_ho[what], fit)
            log.info("probe", features=name, target=what, r2=probes[name][what]["r2"])

    mu, sd = held.behavior_mean, held.behavior_std
    speed = np.linalg.norm(y_ho.numpy() * sd + mu, axis=1)
    count = x_ho.sum((1, 2)).numpy()
    last_bin = x_ho[:, -1].sum(1).numpy()
    err = {n: ((p - y_ho) ** 2).mean(1).numpy() for n, p in preds.items()}
    keys = {"total spike count": count, "count in the last 50 ms": last_bin, "speed (mm/s)": speed}
    errors = {
        k: {
            "spearman_with_squared_error": {n: spearman(v, e) for n, e in err.items()},
            "spearman_with_C1_minus_GRU": spearman(v, err["C1"] - err["GRU"]),
            "deciles": deciles(v, err),
        }
        for k, v in keys.items()
    }
    res = {
        **stamp(args.threads),
        "holdout": "seed-0 draw, whole-trial windows",
        "n_probe_windows": len(idx),
        "n_holdout_windows": len(held),
        "holdout_r2": {n: r2_score(y_ho, p) for n, p in preds.items()},
        "probes": probes,
        "errors": errors,
    }
    args.out.write_text(json.dumps(res, indent=2))
    log.info("written", path=str(args.out))


# ── One arm ───────────────────────────────────────────────────────────────────


def run_dir(args: argparse.Namespace, arm: str, seed: int, device: str) -> Path:
    out: Path = args.cache / f"{arm}_{device}_seed{seed}"
    return out


def run_fit(args: argparse.Namespace) -> None:
    """Train one arm and seed with the sliding training loop, then keep its holdout predictions."""
    out = run_dir(args, args.arm, args.seed, args.device)
    if (out / "fit.json").exists():
        return
    round_, changes = ARMS[args.arm]
    overrides = {
        **RECIPE,
        **changes,
        "seed": args.seed,
        "data.data_root": args.data_root,
        "data.dandiset_id": f"'{args.dandiset}'",  # quoted: it must stay a string
        "data.window_ms": args.window_ms,
        "data.stride_ms": args.stride_ms,
        "data.holdout_frac": args.holdout_frac,
        "experiment_name": out.name,
        "runtime.device": args.device,
        "runtime.checkpoint_dir": args.cache,
    }
    cmd = [sys.executable, "-m", "cortex.training.train", "--config-name=cortex_xs"]
    env = dict.fromkeys(("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), str(args.threads))
    t0 = time.time()
    subprocess.run(
        [*cmd, f"hydra.run.dir={out}", "hydra.output_subdir=null"]
        + [f"{k}={v}" for k, v in overrides.items()],
        check=True,
        env={**os.environ, **env, "PYTORCH_ENABLE_MPS_FALLBACK": "1"},
    )
    wall = time.time() - t0
    train = json.loads((out / "train.json").read_text())
    sessions = sessions_of(args)
    preds, scores = {}, {}
    for s in SETS:
        ds = split(sessions, args, "holdout", args.seed, s == "per_bin")
        preds[s], _, n_params, _ = cortex_predictions(ds, out / "selected.pt", CPU)
        scores[f"{s}_r2"] = r2_score(torch.from_numpy(ds.targets_normalized), preds[s])
    torch.save(preds, out / "preds.pt")
    summary = {
        "arm": args.arm,
        "round": round_,
        "changes_from_C1": changes,
        "seed": args.seed,
        **scores,
        "selected_step": train["selected_step"],
        "steps": train["config"]["training"]["max_steps"],
        "holdout_curve": [e["holdout_r2"] for e in train["eval_log"]],
        "n_params": n_params,
        "wall_s": round(wall, 1),
        "hardware": train["hardware"],
        "torch": train["torch"],
        "date": time.strftime("%Y-%m-%d"),
    }
    (out / "fit.json").write_text(json.dumps(summary, indent=2))
    log.info("fit_done", arm=args.arm, seed=args.seed, **scores, step=train["selected_step"])


# ── Report ────────────────────────────────────────────────────────────────────


def export_name(arm: str, seed: int) -> str:
    """Where the chosen arm's checkpoints go, under SLIDING (as `make train-sliding`)."""
    return f"cortex_xs_{arm.replace('-', '_')}_tok50_stride5_sliding_seed{seed}"


def reference_predictions(
    sessions: list[SessionData], args: argparse.Namespace, seed: int
) -> dict[str, dict[str, Tensor]]:
    """{set: {model: predictions}} of the committed C1, GRU and T1 on holdout draw `seed`."""
    ckpt = torch.load(SLIDING / T1.format(seed), weights_only=True)
    t1 = VanillaTransformer(**ckpt["model"])
    t1.load_state_dict(ckpt["state"])
    gru = torch.load(args.cache / f"GRU_seed{seed}.pt")
    c1_json = SLIDING / C1.format(seed).replace("_final.pt", "_train.json")
    out = {}
    for s in SETS:
        ds = split(sessions, args, "holdout", seed, s == "per_bin")
        loader = dense_loader(*dense_windows(ds, args.baseline_bin_ms // BIN_MS), 256, False)
        out[s] = {
            "C1": cortex_predictions(ds, SLIDING / C1.format(seed), CPU)[0],
            "GRU": gru[s],
            "T1": predict(t1, loader, CPU)[1],
        }
        if s == "whole_trial":  # each must reproduce the score it was selected with
            y = torch.from_numpy(ds.targets_normalized)
            want = {
                "C1": json.loads(c1_json.read_text())["selected_holdout_r2"],
                "T1": ckpt["holdout_r2"],
            }
            for name, r2 in want.items():
                if abs(r2_score(y, out[s][name]) - r2) > 1e-5:
                    raise SystemExit(f"{name} seed {seed} does not reproduce its holdout R² {r2}")
    return out


def run_report(args: argparse.Namespace) -> None:
    """Every setting's scores, the finalists' paired differences, and the decision."""
    fits = [json.loads(f.read_text()) for f in sorted(args.cache.glob("*/fit.json"))]
    screens = {f["arm"]: f for f in fits if f["hardware"].startswith("mps") and f["seed"] == 0}
    if missing := [a for a in ARMS if a not in screens]:
        raise SystemExit(f"not screened yet: {missing}")
    ranked = sorted((a for a in ARMS if a != "C1"), key=lambda a: -screens[a]["whole_trial_r2"])
    plain = next(a for a in ranked if not ARMS[a][1].get("model.recurrent_layers"))
    trained = [*ranked[:2], *([plain] if plain not in ranked[:2] else [])]

    sessions = sessions_of(args)
    against = ("C1", "GRU", "T1", plain)
    points: dict[str, dict[str, list[float]]] = {s: {} for s in SETS}
    boots: dict[str, dict[str, list[np.ndarray]]] = {s: {} for s in SETS}
    for seed in range(3):
        preds = reference_predictions(sessions, args, seed)
        for arm in trained:
            saved = torch.load(run_dir(args, arm, seed, "cpu") / "preds.pt")
            for s in SETS:
                preds[s][arm] = saved[s]
        for s in SETS:
            ds = split(sessions, args, "holdout", seed, s == "per_bin")
            trials = np.array([t for _, t in ds.trial_ids])
            point, boot = trial_bootstrap(
                ds.targets_normalized,
                {n: [p] for n, p in preds[s].items()},
                trials,
                args.n_boot,
                seed=seed,
            )
            for n in point:
                points[s].setdefault(n, []).append(point[n])
                boots[s].setdefault(n, []).append(boot[n])

    def minus(s: str, a: str, b: str) -> dict[str, Any]:
        d = [x - y for x, y in zip(points[s][a], points[s][b], strict=True)]
        boot = np.mean([x - y for x, y in zip(boots[s][a], boots[s][b], strict=True)], axis=0)
        return {**ci(boot, float(np.mean(d))), "seeds": d}

    c2 = max(ranked[:2], key=lambda a: float(np.mean(points["whole_trial"][a])))
    rule = minus("whole_trial", c2, "C1")
    cpu = {(f["arm"], f["seed"]): f for f in fits if f["hardware"].startswith("cpu")}
    res = {
        **stamp(args.threads),
        "rules": 'README.md, "A rate path for Cortex"',
        "holdout": "seed s trained and scored on its own draw s",
        "n_boot": args.n_boot,
        "n_settings": len(ARMS) - 1,
        "recipe_C1": RECIPE,
        "screens": [screens[a] for a in ARMS],
        "finalists": ranked[:2],
        "best_without_recurrence": plain,
        "cpu_fits": {a: [cpu[a, seed] for seed in range(3)] for a in trained},
        "holdout_r2": {
            s: {n: {"seeds": r, "mean": float(np.mean(r))} for n, r in points[s].items()}
            for s in SETS
        },
        "differences": {
            s: {f"{a} - {b}": minus(s, a, b) for a in trained for b in against if a != b}
            for s in SETS
        },
        "C2": c2,
        "C2_replaces_C1": bool(min(rule["seeds"]) > 0 and rule["lo"] > 0),
    }
    args.out.write_text(json.dumps(res, indent=2))
    log.info("written", path=str(args.out), C2=c2, passes=res["C2_replaces_C1"])


def run_export(args: argparse.Namespace) -> None:
    """Copy C2's checkpoints and train summaries next to the committed ones, if it passed."""
    res = json.loads(args.report.read_text())
    if not res["C2_replaces_C1"]:
        raise SystemExit(f"{res['C2']} did not pass the rule; nothing to export")
    for seed in range(3):
        src = run_dir(args, res["C2"], seed, "cpu")
        name = export_name(res["C2"], seed)
        shutil.copyfile(src / "selected.pt", SLIDING / f"{name}_final.pt")
        shutil.copyfile(src / "train.json", SLIDING / f"{name}_train.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    gru_p = sub.add_parser("gru", help="refit the committed GRU, keep its holdout predictions")
    diag_p = sub.add_parser("diagnose", help="probe the committed Cortex's latents and errors")
    diag_p.add_argument("--probe-windows", type=int, default=30_000)
    diag_p.add_argument("--out", type=Path, default=OUT_DIR / "rate_path_diagnosis.json")
    fit_p = sub.add_parser("fit", help="train one arm and seed")
    fit_p.add_argument("arm", choices=list(ARMS))
    fit_p.add_argument("--seed", type=int, default=0)
    report_p = sub.add_parser("report", help="write the summary JSON")
    report_p.add_argument("--out", type=Path, default=OUT)
    export_p = sub.add_parser("export", help="copy C2's checkpoints, only if the rule passed")
    export_p.add_argument("--report", type=Path, default=OUT)
    for q in (gru_p, diag_p, fit_p, report_p, export_p):
        add_protocol_args(q)
        q.add_argument("--dandiset", default="000128")
        q.add_argument("--threads", type=int, default=4)
        q.add_argument("--cache", type=Path, default=Path("checkpoints/rate_path"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    run = {
        "gru": run_gru,
        "diagnose": run_diagnose,
        "fit": run_fit,
        "report": run_report,
        "export": run_export,
    }
    run[args.command](args)


if __name__ == "__main__":
    main()
