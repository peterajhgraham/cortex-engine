"""Score the arms of scripts/beat_gru.py: the 50-reach repeat, then val, once.

The rules were written before the fits: benchmarks/training/experiments/README.md,
"Beating a GRU of Cortex's size".

    python scripts/eval_beat_gru.py fifty   # 20 draws of 50 reaches, on their holdouts
    python scripts/eval_beat_gru.py val     # MC_Maze and MC_Maze_Medium, once
    python scripts/eval_beat_gru.py large   # both finalists on MC_Maze_Large, a report
    python scripts/eval_beat_gru.py export  # both finalists as checkpoints the server loads

An interval over draws resamples the draws, and whole trials with them.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import screen_rate_path as rate
import size_matched_gru as sized
import torch
from beat_gru import (
    ARMS,
    FIFTY_ARMS,
    FIFTY_SEEDS,
    MAZE,
    Decoder,
    Windows,
    fit_path,
    keep_devices_apart,
    predict,
)
from eval_sliding_window import add_protocol_args, trial_bootstrap
from screen_dense_training import OUT_DIR, ci, split
from torch import Tensor

from cortex.data.nlb import NLBDataset, SessionData
from cortex.models.config import CORTEX_XS
from cortex.models.cortex import CortexModel
from cortex.training.baselines import CausalGRU
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name

MEDIUM = "000139"
FIFTY_JSON = OUT_DIR / "beat_gru_fifty_holdout.json"
VAL_JSON = OUT_DIR.parent / "beat_gru_val.json"
# Fixed on the holdout before val was read: the best Cortex and the best plain GRU.
C3, GRU_PLUS = "cortex-units3-long-days", "gru-units3-long-days-every"
FINALISTS = (C3, GRU_PLUS, "gru")
EXPORTED = "cortex_xs_gru3_units3_days_tok50_stride5_sliding_seed{}"
EXPORTED_GRU = "gru_large_units3_days_sliding_seed{}"
LARGE_JSON = OUT_DIR.parent / "beat_gru_large.json"
# What C3 is to the server: the network of `make train-rate-path` and its input windows.
SERVED = CORTEX_XS.model_copy(
    update={
        "rate_path": "only",
        "max_time_bins": 12,
        "causal": True,
        "last_step_readout": True,
        "num_layers": 3,
        "recurrent_layers": 3,
        "dropout": 0.1,
        "num_latents": 32,
        "per_dim_readout": True,
        "use_masked_spike_head": False,
    }
)
PROTOCOL = {
    "protocol": "sliding_window",
    "window_ms": 600,
    "stride_ms": 50,
    "bin_size_ms": 5,
    "token_bin_ms": 50,
    "holdout_frac": 0.1,
    "train_stride_ms": 5,
    "train_step_targets": True,
}

Sets = dict[str, NLBDataset]


def stamp(args: argparse.Namespace) -> dict[str, Any]:
    """When and where: the networks ran on `args.device`, the resampling on the CPU."""
    kept = {k: v for k, v in rate.stamp(1).items() if k != "no_val_read"}
    return {**kept, "predicted_on": hardware_name(torch.device(args.device))}


def draw_interval(
    a: list[float], b: list[float], boot_a: np.ndarray, boot_b: np.ndarray, seed: int = 0
) -> dict[str, Any]:
    """Mean of a − b over draws with a 95% interval. The arrays are (draws, resamples); each
    resample picks the draws anew and reads their R² on one resample of whole trials."""
    diff = np.subtract(a, b)
    n, n_boot = boot_a.shape
    picks = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    boot = (boot_a - boot_b)[picks, np.arange(n_boot)[:, None]].mean(1)
    return {
        **ci(boot, float(diff.mean())),
        "wins": int((diff > 0).sum()),
        "draws": n,
        "per_draw": diff.tolist(),
    }


def at_fifty(args: argparse.Namespace, dandiset: str = MAZE) -> argparse.Namespace:
    return argparse.Namespace(**{**vars(args), "trials": 50, "dandiset": dandiset})


def fifty_scores(
    datasets: Callable[[int], NLBDataset],
    preds: Callable[[str, int, NLBDataset], Tensor],
    n_boot: int,
    same_trials: bool,
) -> dict[str, Any]:
    """R² of both arms on every draw, and the interval of their difference."""
    point: dict[str, list[float]] = {a: [] for a in FIFTY_ARMS}
    boot: dict[str, list[np.ndarray]] = {a: [] for a in FIFTY_ARMS}
    for seed in FIFTY_SEEDS:
        ds = datasets(seed)
        r2, draws = trial_bootstrap(
            ds.targets_normalized,
            {a: [preds(a, seed, ds)] for a in FIFTY_ARMS},
            np.array([t for _, t in ds.trial_ids]),
            n_boot,
            0 if same_trials else seed,
        )
        for a in FIFTY_ARMS:
            point[a].append(r2[a])
            boot[a].append(draws[a])
    cortex, gru = FIFTY_ARMS
    return {
        **{a: {"r2": float(np.mean(point[a])), "r2_draws": point[a]} for a in FIFTY_ARMS},
        "cortex_minus_gru": draw_interval(
            point[cortex], point[gru], np.array(boot[cortex]), np.array(boot[gru])
        ),
    }


def show(what: str, d: dict[str, Any]) -> None:
    wins = f"  {d['wins']} of {d['draws']} draws" if "wins" in d else ""
    print(f"{what:44s} {d['point']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]{wins}")


def run_fifty(args: argparse.Namespace) -> None:
    few = at_fifty(args)
    sessions = rate.sessions_of(few)
    res = fifty_scores(
        lambda seed: split(sessions, few, "holdout", seed),
        lambda arm, seed, ds: torch.load(fit_path(few, arm, seed) / "fit.pt")["whole_trial"],
        args.n_boot,
        same_trials=False,
    )
    record = {**stamp(args), "no_val_read": True, "n_boot": args.n_boot, **res}
    FIFTY_JSON.write_text(json.dumps(record, indent=2))
    print({a: round(res[a]["r2"], 4) for a in FIFTY_ARMS})
    show("50 reaches, holdout: Cortex - GRU", res["cortex_minus_gru"])


def bench_model(args: argparse.Namespace, arm: str, seed: int, session: SessionData) -> Decoder:
    model = Decoder(ARMS[arm], session.bin_counts.shape[1]).to(args.device)
    model.load_state_dict(torch.load(fit_path(args, arm, seed) / "fit.pt")["state"])
    return model


def committed_gru(args: argparse.Namespace, seed: int, sets: Sets) -> dict[str, Tensor]:
    """The plain GRU of Cortex's size that the README reports, from its own fits."""
    old = argparse.Namespace(**{**vars(args), "cache": args.sized_cache})
    name = sized.chosen_big()
    session = next(iter(sets.values())).sessions[0]
    model = sized.build(sized.ARMS[name], session.bin_counts.shape[1])
    saved = torch.load(sized.fit_dir(old, name, seed, "cpu", MAZE) / "fit.pt")
    model.load_state_dict(saved["state"])
    return {
        s: sized.predict(sized.LastStep(model), sized.windows_loader(ds, old), rate.CPU)[1]
        for s, ds in sets.items()
    }


def score_recording(args: argparse.Namespace, dandiset: str, fifty: bool) -> dict[str, Any]:
    args = argparse.Namespace(**{**vars(args), "dandiset": dandiset, "trials": 0})
    sessions = rate.sessions_of(args)
    (session,) = sessions
    device = torch.device(args.device)
    windows = Windows(session.bin_counts, device)
    # The holdout draw does not touch val, so one val set serves every seed.
    sets = {s: split(sessions, args, "val", 0, s == "per_bin") for s in rate.SETS}
    starts = {
        s: torch.tensor([a for _, a, _ in ds.windows], device=device) for s, ds in sets.items()
    }

    preds = {}
    for arm in FINALISTS:
        models = [bench_model(args, arm, seed, session) for seed in range(3)]
        preds[arm] = [{s: predict(m, windows, at) for s, at in starts.items()} for m in models]
    if dandiset == MAZE:
        preds["committed"] = [committed_gru(args, seed, sets) for seed in range(3)]
    res: dict[str, Any] = {"n_val_trials": len(set(sets["whole_trial"].trial_ids))}
    reference = "committed" if dandiset == MAZE else "gru"
    for s, ds in sets.items():
        point, boot = trial_bootstrap(
            ds.targets_normalized,
            {m: [p[s] for p in ps] for m, ps in preds.items()},
            np.array([t for _, t in ds.trial_ids]),
            args.n_boot,
        )
        y = torch.from_numpy(ds.targets_normalized)
        res[s] = {
            "r2": point,
            "r2_seeds": {m: [r2_score(y, p[s]) for p in ps] for m, ps in preds.items()},
            "differences": {
                f"{a} - {b}": ci(boot[a] - boot[b], point[a] - point[b])
                for a, b in ((C3, reference), (C3, GRU_PLUS), (GRU_PLUS, reference))
            },
        }
    if fifty:
        few = at_fifty(args, dandiset)
        res["fifty"] = fifty_scores(
            lambda seed: sets["whole_trial"],
            lambda arm, seed, ds: predict(
                bench_model(few, arm, seed, session), windows, starts["whole_trial"]
            ),
            args.n_boot,
            same_trials=True,
        )
    return res


def run_val(args: argparse.Namespace) -> None:
    if VAL_JSON.exists():
        raise SystemExit(f"val was already scored: {VAL_JSON}")
    fifty = json.loads(FIFTY_JSON.read_text())["cortex_minus_gru"]["lo"] > 0
    recordings = {"MC_Maze": MAZE, "MC_Maze_Medium": MEDIUM}
    missing = [
        str(path)
        for d in recordings.values()
        for few, arms, seeds in (
            (0, FINALISTS, range(3)),
            (50, FIFTY_ARMS if fifty else (), FIFTY_SEEDS),
        )
        for a in arms
        for s in seeds
        if not (
            path := fit_path(
                argparse.Namespace(**{**vars(args), "dandiset": d, "trials": few}), a, s
            )
            / "fit.json"
        ).exists()
    ]
    if missing:
        raise SystemExit(f"val waits for every fit; missing {missing}")
    res = {name: score_recording(args, d, fifty) for name, d in recordings.items()}
    record = {**stamp(args), "C3": C3, "GRU_PLUS": GRU_PLUS, "n_boot": args.n_boot, **res}
    VAL_JSON.write_text(json.dumps(record, indent=2))
    for name, r in res.items():
        for s in rate.SETS:
            print(f"{name} {s}", {m: round(v, 4) for m, v in r[s]["r2"].items()})
            for pair, d in r[s]["differences"].items():
                show(f"  {pair}", d)
        if fifty:
            show("  50 reaches: Cortex - GRU", r["fifty"]["cortex_minus_gru"])


def run_large(args: argparse.Namespace) -> None:
    """MC_Maze_Large: both finalists beside C2 and the committed plain GRU, whose recorded
    val scores must reproduce."""
    args.trials = 0
    (session,) = rate.sessions_of(argparse.Namespace(**{**vars(args), "dandiset": sized.LARGE}))
    windows = Windows(session.bin_counts, torch.device(args.device))
    big, n = sized.chosen_big(), session.bin_counts.shape[1]

    def bench_arm(name: str) -> Any:
        few = argparse.Namespace(**{**vars(args), "dandiset": sized.LARGE})

        def run(seed: int, sets: Sets) -> dict[str, Tensor]:
            model = bench_model(few, name, seed, session)
            at = {s: torch.tensor([a for _, a, _ in ds.windows]) for s, ds in sets.items()}
            return {s: predict(model, windows, a.to(args.device)) for s, a in at.items()}

        return run

    def committed(seed: int, sets: Sets) -> dict[str, Tensor]:
        model = sized.build(sized.ARMS[big], n)
        old = argparse.Namespace(**{**vars(args), "cache": args.sized_cache})
        fit = sized.fit_dir(old, big, seed, "cpu", sized.LARGE)
        model.load_state_dict(torch.load(fit / "fit.pt")["state"])
        last = sized.LastStep(model)
        return {
            s: sized.predict(last, sized.windows_loader(ds, args), rate.CPU)[1]
            for s, ds in sets.items()
        }

    def older(seed: int, sets: Sets) -> dict[str, Tensor]:
        cache = argparse.Namespace(**{**vars(args), "cache": args.second_cache})
        return sized.second.predictions(cache, "C2", seed, sets)

    recorded = json.loads(sized.VAL_JSON.read_text())["MC_Maze_Large"]["models"]
    res = sized.score_recording(
        args,
        {"C3": bench_arm(C3), "GRU+": bench_arm(GRU_PLUS), "C2": older, "committed": committed},
        {
            m: {s: recorded[old][s]["r2_seeds"] for s in rate.SETS}
            for m, old in (("C2", "C2"), ("committed", "big"))
        },
        [("C3", "GRU+"), ("C3", "C2"), ("C3", "committed"), ("GRU+", "committed")],
        sized.LARGE,
    )
    record = {**stamp(args), "C3": C3, "GRU_PLUS": GRU_PLUS, "n_boot": args.n_boot, **res}
    LARGE_JSON.write_text(json.dumps(record, indent=2))
    for s in rate.SETS:
        print(s, {m: round(v[s]["r2"], 4) for m, v in res["models"].items()})
        for pair, d in res["differences"][s].items():
            show(f"  {pair}", d)


def cortex_state(model: CortexModel, bench: dict[str, Tensor]) -> dict[str, Tensor]:
    """A bench Cortex's weights under the served model's names. Neurons that the recording
    does not have get a vector of zeros, so their spikes add nothing."""
    names = {
        "blocks.": "encoder.self_attn_blocks.",
        "norm.": "encoder.final_norm.",
        "head.": "behavior_head.proj.",
        "time": "rates.time_emb",
    }
    state = {}
    for key, value in bench.items():
        name = key.removeprefix("stacks.0.")
        old = next((n for n in names if name.startswith(n)), None)
        if old:
            state[names[old] + name.removeprefix(old)] = value
    vectors = torch.zeros_like(model.state_dict()["rates.neuron_emb.weight"])
    vectors[: len(bench["stacks.0.neurons"])] = bench["stacks.0.neurons"]
    return {**state, "rates.neuron_emb.weight": vectors}


def put(payload: dict[str, Any], path: Path, check: Callable[[Path], None]) -> None:
    """Save a checkpoint at `path` only once `check` has passed on the file itself."""
    path.parent.mkdir(parents=True, exist_ok=True)
    trial = path.with_suffix(".unchecked")
    torch.save(payload, trial)
    try:
        check(trial)
        os.replace(trial, path)
    finally:
        trial.unlink(missing_ok=True)


def run_export(args: argparse.Namespace) -> None:
    """Write both finalists next to the other checkpoints, each only if the file gives the
    bench's holdout predictions. The served Cortex reads at most 7 spikes of a neuron per
    50 ms where the bench reads all, so the few windows with more may differ."""
    args.dandiset, args.trials = MAZE, 0
    sessions = rate.sessions_of(args)
    for seed in range(3) if args.seed is None else [args.seed]:
        ds = split(sessions, args, "holdout", seed)
        windows = Windows(sessions[0].bin_counts, rate.CPU)
        starts = torch.tensor([a for _, a, _ in ds.windows])
        counts = torch.cat([windows(s).sum(2) for s in starts.split(256)])  # (windows, 12, N)

        def same(served: Tensor, bench: Tensor, where: Tensor, name: str) -> None:
            gap = float((served - bench)[where].abs().max())
            if gap > 1e-3 or where.float().mean() < 0.99:
                raise SystemExit(f"{name}: predictions differ from the bench by up to {gap}")
            print(f"{name}: largest gap to the bench {gap:.1e}")

        fit = fit_path(args, C3, seed)
        saved = torch.load(fit / "fit.pt")
        name, protocol = EXPORTED.format(seed), {**PROTOCOL, "seed": seed}

        within = counts.amax((1, 2)) < SERVED.spike_value_buckets

        def check_cortex(
            path: Path, bench: Tensor = saved["whole_trial"], ds: Any = ds, within: Tensor = within
        ) -> None:
            same(sized.cortex_predictions(ds, path, rate.CPU)[0], bench, within, path.stem)

        model = CortexModel(SERVED)
        state = cortex_state(model, saved["state"])
        model.load_state_dict(state)  # stops on a missing or extra weight
        payload = {"model_state_dict": state, "config": SERVED, "protocol": protocol}
        put(payload, args.export_dir / f"{name}_final.pt", check_cortex)
        summary = json.loads((fit / "fit.json").read_text())
        record = args.export_dir / f"{name}_train.json"
        record.write_text(json.dumps({**summary, "protocol": protocol}, indent=2) + "\n")

        # The plain GRU: scripts/serve_gru.py and scripts/eval_cortex.py read this form.
        fit = fit_path(args, GRU_PLUS, seed)
        if not (fit / "fit.json").exists():
            continue
        saved = torch.load(fit / "fit.pt")
        state = {k.removeprefix("stacks.0."): v for k, v in saved["state"].items()}
        arm, name = ARMS[GRU_PLUS], EXPORTED_GRU.format(seed)
        kwargs = {"n_neurons": counts.shape[-1], "hidden": arm.width, "layers": arm.layers}

        def check_gru(path: Path, bench: Tensor = saved["whole_trial"]) -> None:
            ckpt = torch.load(path)
            gru = CausalGRU(**ckpt["model"]).eval()
            gru.load_state_dict(ckpt["state"])
            with torch.no_grad():
                served = torch.cat([gru(c)[:, -1] for c in counts.split(256)])  # noqa: B023
            same(served, bench, torch.ones(len(served), dtype=torch.bool), path.stem)

        put({"model": kwargs, "state": state}, args.export_dir / f"{name}_final.pt", check_gru)
        summary = json.loads((fit / "fit.json").read_text())
        record = args.export_dir / f"{name}_train.json"
        record.write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    commands = {"fifty": run_fifty, "val": run_val, "large": run_large, "export": run_export}
    for name in commands:
        c = sub.add_parser(name)
        add_protocol_args(c)
        c.add_argument("--cache", type=Path, default=Path("checkpoints/beat_gru"))
        c.add_argument("--sized-cache", type=Path, default=Path("checkpoints/size_matched_gru"))
        c.add_argument("--second-cache", type=Path, default=Path("checkpoints/second_session"))
        c.add_argument("--threads", type=int, default=2)
        c.add_argument("--seed", type=int, default=None, help="export only this seed")
        c.add_argument("--export-dir", type=Path, default=rate.SLIDING)
        c.set_defaults(device="mps")
    args = p.parse_args()
    keep_devices_apart(args)
    commands[args.command](args)


if __name__ == "__main__":
    main()
