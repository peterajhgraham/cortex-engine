"""Per-bin evaluation on MC_Maze: every 5 ms bin around movement onset, causal decoding.

Scores the sliding-window models (Cortex checkpoints, Wiener, GRU, Transformer,
trained exactly as scripts/eval_sliding_window.py trains them) at every 5 ms
bin t of [onset - 250, onset + 450) ms on the 574 val trials, from the 600 ms of
spikes ending with t's bin (target: mean velocity in that bin, the sliding
convention). Movement onset only chooses which bins are scored; the inputs
are the same windows a sliding decoder would see (cortex.data.nlb.onset_windows).

Three R² columns per model, all on the same 574 val trials:
- sliding: the sliding report, recomputed; it must equal
  benchmarks/training/sliding_window.json exactly or the script stops before
  writing (run at the thread count that report records: 10 on the M4 Pro);
- per-bin: pooled over all (trial, bin) samples, mean of vx and vy (the NLB
  convention), plus the per-offset R² curve (across trials at each offset);
- onset: the trial-aligned val set (target at onset, spikes ending before its
  bin), next to the trial-aligned models (e20 Cortex checkpoints, which must
  reproduce trial_aligned_causal.json, and the GRU / Transformer trained as
  scripts/eval_ensemble.py trains them). Sliding-trained predictions are mapped
  to the trial-aligned z-scale (an affine map per dimension) before scoring.

Selection is unchanged: Cortex step and GRU / Transformer epoch on whole-trial
(sliding) holdout R²; per-bin holdout R² is logged, not used. Intervals are
paired bootstraps over whole val trials, the same resamples for every model and
column. Behaviour lag 0 and causal inputs: not comparable to the NLB
leaderboard (acausal rates, ridge, +100 ms lag).

Shares its helpers with eval_sliding_window / eval_ensemble (imported from
this directory, which Python puts on sys.path when the script is run):

    python scripts/eval_per_bin.py --checkpoint a.pt ... --e20-checkpoint b.pt ...

eval_sliding_window's --gru-variant / --extra-checkpoint add rows here too,
with their sliding and per-bin differences against the committed row they
would replace; the committed sliding rows must still reproduce exactly (pass
--out elsewhere so the committed report is not overwritten).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_ensemble import baseline_predictions
from eval_ensemble import cortex_predictions as trial_aligned_predictions
from eval_sliding_window import (
    BIN_MS,
    add_protocol_args,
    datasets,
    score_models,
    sliding_protocol,
    sliding_runs,
    trial_bootstrap,
)
from torch import Tensor
from torch.utils.data import Dataset

from cortex.data.nlb import (
    MC_MAZE_NWB,
    NLBDataset,
    Sample,
    SessionData,
    build_trial_aligned_datasets,
    load_sessions,
)
from cortex.models.config import CORTEX_S
from cortex.training.baselines import WindowDataset
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name, select_device
from cortex.utils.logging import get_logger

log = get_logger(__name__)

OFFSETS_MS = list(range(-250, 450, BIN_MS))  # the NLB MC_Maze scoring region
BAND_MS = 50  # width of the per-offset bands in the markdown table
OUT = Path("benchmarks/training/per_bin.md")
SLIDING_JSON = Path("benchmarks/training/sliding_window.json")
TRIAL_ALIGNED_JSON = Path("benchmarks/training/trial_aligned_causal.json")


def ci(d: np.ndarray, point: float) -> dict[str, float]:
    return {
        "point": point,
        "lo": float(np.percentile(d, 2.5)),
        "hi": float(np.percentile(d, 97.5)),
        "p_positive": float((d > 0).mean()),
    }


def check_sliding(models: dict[str, Any], protocol: dict[str, Any], hardware: str) -> None:
    """Stop unless the recomputed sliding rows equal the committed report exactly
    (extra rows, the ones with a "baseline", are not in it)."""
    committed = json.loads(SLIDING_JSON.read_text())
    models = {n: m for n, m in models.items() if "baseline" not in m}
    ours = json.loads(json.dumps({"models": models, "protocol": protocol}))
    bad = [
        f"{name}.{k}"
        for name in sorted(set(ours["models"]) | set(committed["models"]))
        for k in sorted(set(ours["models"].get(name, {})) | set(committed["models"].get(name, {})))
        if ours["models"].get(name, {}).get(k) != committed["models"].get(name, {}).get(k)
    ]
    if ours["protocol"] != committed["protocol"]:
        bad.append("protocol")
    if bad:
        raise SystemExit(
            f"sliding rows do not reproduce {SLIDING_JSON} (committed on "
            f"{committed['hardware']}, this run {hardware}): {bad}; nothing written"
        )
    log.info("sliding_reproduced", path=str(SLIDING_JSON))


def per_offset(
    y: np.ndarray,
    preds: dict[str, list[Tensor]],
    trials: np.ndarray,
    offsets: np.ndarray,
    n_boot: int,
) -> tuple[dict[str, list[float]], dict[str, np.ndarray]]:
    """Per-offset R² (across trials, mean of seeds) of each model, and the
    bootstrap distribution of its mean over offsets (same resamples as pooled)."""
    curve: dict[str, list[float]] = {name: [] for name in preds}
    boot_mean = {name: np.zeros(n_boot) for name in preds}
    for off in OFFSETS_MS:
        m = offsets == off
        point, boot = trial_bootstrap(
            y[m],
            {n: [p[torch.from_numpy(m)] for p in ps] for n, ps in preds.items()},
            trials[m],
            n_boot,
        )
        for name in preds:
            curve[name].append(point[name])
            boot_mean[name] += boot[name] / len(OFFSETS_MS)
    return curve, boot_mean


def write_md(res: dict[str, Any], out: Path) -> None:
    p, models = res["protocol"], res["models"]

    def interval(iv: dict[str, float] | None) -> str:
        if iv is None:
            return "reference"
        return f"{iv['point']:+.3f} [{iv['lo']:+.3f}, {iv['hi']:+.3f}]"

    def num(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}"

    main_rows = []
    for name, m in models.items():
        if "per_bin" not in m:
            continue
        pb = m["per_bin"]
        seeds = ", ".join(f"{r:.3f}" for r in pb["r2_seeds"])
        hold = (
            "—"
            if "holdout_per_bin_r2" not in m
            else " / ".join(
                f"{a:.3f}/{b:.3f}"
                for a, b in zip(m["holdout_whole_trial_r2"], m["holdout_per_bin_r2"], strict=True)
            )
        )
        main_rows.append(
            f"| {name} | {m['sliding_r2']:.3f} | **{pb['r2']:.3f}** | {seeds} | "
            f"{interval(pb.get('cortex_minus_this'))} | {pb['offset_mean_r2']:.3f} | "
            f"{interval(pb.get('offset_mean_cortex_minus_this'))} | {hold} |"
        )
    onset_rows = []
    for name, m in models.items():
        o = m["onset"]
        seeds = ", ".join(f"{r:.3f}" for r in o["r2_seeds"])
        onset_rows.append(
            f"| {name} | {o['trained_on']} | {o['r2']:.3f} | {seeds} | "
            f"{interval(o.get('cortex_minus_this'))} |"
        )
    pair_rows = [
        f"| {d['a']} − {d['b']} | {interval(d)} |" for d in res["onset_sliding_minus_trial_aligned"]
    ]
    extra_rows = [
        f"| {name} − {other} | {interval(m['sliding_this_minus'][other])} | "
        f"{interval(m['per_bin']['this_minus'][other])} |"
        for name, m in models.items()
        if "baseline" in m
        for other in [m["baseline"]] + [o for o in m["per_bin"]["this_minus"] if o != m["baseline"]]
    ]
    recipes = "\n".join(f"- {name}: {m['notes']}" for name, m in models.items() if "baseline" in m)
    extra_md = (  # empty without extra rows, so the committed report is unchanged
        ""
        if not extra_rows
        else f"""

## Extra rows against the committed row they would replace, then every other row (val, mean of seeds)

The Models and Selection lines above describe the committed rows. The extra rows:

{recipes}

| Pair | Sliding [95% CI] | Per-bin pooled [95% CI] |
|---|---|---|
{chr(10).join(extra_rows)}"""
    )
    curve_names = [n for n, m in models.items() if "per_bin" in m]
    bands = res["per_offset_bands"]
    band_rows = [
        f"| {b['lo_ms']:+d} to {b['hi_ms']:+d} | "
        + " | ".join(num(b["r2"][n]) for n in curve_names)
        + " |"
        for b in bands
    ]
    md = f"""# Per-bin evaluation (MC_Maze, causal)

Measured {res['date']} on **{res['hardware']}** (torch {res['torch']}).
Script: `scripts/eval_per_bin.py` (`make eval-per-bin`); raw numbers, including
the full per-offset curves: `{out.with_suffix('.json').name}`.

## Protocol

| Field | Value |
|---|---|
| Data | MC_Maze (DANDI 000128), train+behavior file; val = the {p['n_val_trials']} NWB val trials |
| Scored bins | every {BIN_MS} ms bin t of [onset {OFFSETS_MS[0]}, onset +{OFFSETS_MS[-1] + BIN_MS}) ms: {p['n_offsets']} per trial, {p['n_per_bin_val']} on val |
| Input | the {p['window_ms']} ms of spikes ending with t's bin (causal; the sliding window ending at t) |
| Target | hand velocity in t's bin, behaviour lag 0, z-scored with all train-trial bins (one scale for every offset) |
| Onset | `move_onset_time`; it only picks the scored bins, never enters the inputs |
| Models | trained on sliding windows exactly as `sliding_window.md` ({p['stride_ms']} ms stride, same seeds and holdout) |
| Selection | unchanged: Cortex step and GRU / Transformer epoch on whole-trial holdout R²; per-bin holdout R² logged only |
| R² | pooled over all (trial, bin) samples per dimension, mean of vx and vy (NLB convention); per-offset R² across trials at each offset |
| Intervals | paired bootstrap, {res['n_boot']} resamples of whole val trials, the same resamples for every model and column |

**Not comparable to the NLB leaderboard**, which scores acausal rates through a
ridge decoder with a +100 ms behaviour lag. Here every output sees only past
spikes and the lag is 0, as in both existing protocols.

## Results (val R², mean of 3 seeds)

"Sliding" reproduces `sliding_window.json` exactly (checked by the script).
"Cortex − model" is the paired difference with its 95% bootstrap interval; an
interval containing 0 is not resolvable. It covers which trials are in val,
not which seeds were trained (the seed spread is in the Seeds column).
"Offset mean" averages the per-offset R² curve, which removes the credit for
predicting the mean time course; before onset the hand is nearly still, the
across-trial variance at each offset is tiny and every model's per-offset R²
there is far below 0, so those bins dominate the mean (see the last table).
Holdout: whole-trial / per-bin R² per seed.

| Model | Sliding | Per-bin pooled | Seeds (per-bin) | Cortex − model | Offset mean | Cortex − model | Holdout (whole / per-bin) |
|---|---|---|---|---|---|---|---|
{chr(10).join(main_rows)}{extra_md}

## At movement onset (trial-aligned targets, {p['n_val_trials']} trials)

The trial-aligned convention: target = the velocity sample nearest onset,
spikes ending before onset's bin. Sliding-trained models were trained with
targets inside their last bin, so this ≤5 ms offset works against them.
R² at one offset is relative to the across-trial variance at that offset,
which is small at onset; the trial-aligned models are trained on onset alone,
z-scored at onset, while the sliding-trained ones weight onset like any bin.
The e20 rows reproduce `trial_aligned_causal.json` per seed (checked by the
script); trial-aligned GRU / Transformer per-seed match: {res['trial_aligned_baselines_match']}.

| Model | Trained on | Onset R² | Seeds | Cortex (sliding) − model |
|---|---|---|---|---|
{chr(10).join(onset_rows)}

Does training on every bin help at onset? Same architecture, sliding-trained
minus trial-aligned:

| Pair | Difference [95% CI] |
|---|---|
{chr(10).join(pair_rows)}

## Per-offset R² ({BAND_MS} ms bands, mean of the per-offset R² in each band)

| Offset from onset (ms) | {' | '.join(curve_names)} |
|---|{'---|' * len(curve_names)}
{chr(10).join(band_rows)}
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    log.info("results_written", path=str(out))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    add_protocol_args(p)
    p.add_argument("--e20-checkpoint", action="append", default=[], help="trial-aligned Cortex")
    p.add_argument("--trial-aligned-epochs", type=int, default=20)
    p.add_argument("--threads", type=int, default=10, help="torch.set_num_threads")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    device = select_device(preference=args.device)
    hardware = hardware_name(device)
    sessions: list[SessionData] = load_sessions(
        Path(args.data_root), "000128", BIN_MS, CORTEX_S.max_neurons, download=False
    )
    ds = datasets(sessions, args, holdout_seed=0)
    val = ds["val"]
    y, trials = val.targets_normalized, np.array([t for _, t in val.trial_ids])

    def per_bin(split: str, seed: int) -> NLBDataset:
        return NLBDataset(
            sessions,
            split,
            BIN_MS,
            args.window_ms,
            args.stride_ms,
            CORTEX_S.max_neurons,
            holdout_frac=args.holdout_frac,
            holdout_seed=seed,
            target_offsets_ms=OFFSETS_MS,
        )

    pb_val = per_bin("val", 0)
    pb_holdout = {s: per_bin("holdout", s) for s in range(args.seeds)}
    n_val_trials = len(np.unique(trials))
    if len(pb_val) != n_val_trials * len(OFFSETS_MS):
        raise RuntimeError(
            f"{len(pb_val)} per-bin val windows, expected every offset of every trial"
        )
    np.testing.assert_array_equal(pb_val.behavior_std, val.behavior_std)  # one z-scale
    ta_train, ta_val = build_trial_aligned_datasets(
        nwb_path=Path(args.data_root) / MC_MAZE_NWB,
        bin_size_ms=BIN_MS,
        window_ms=args.window_ms,
        target_offset_ms=0,
        post_target_ms=0,
        max_neurons=CORTEX_S.max_neurons,
        spike_value_buckets=CORTEX_S.spike_value_buckets,
    )

    def cortex_extra(protocol: dict[str, Any]) -> list[Dataset[Sample]]:
        return [pb_val, pb_holdout[int(protocol["seed"])], ta_val]

    def neural_extra(seed: int) -> dict[str, WindowDataset]:
        return {"per_bin": pb_val, "per_bin_holdout": pb_holdout[seed], "onset": ta_val}

    runs, notes = sliding_runs(
        sessions,
        val,
        args,
        device,
        cortex_extra=cortex_extra,
        wiener_extra={"per_bin": pb_val, "onset": ta_val},
        neural_extra=neural_extra,
    )
    reference = next(iter(runs))
    sliding_models = score_models(y, trials, runs, notes, reference, args.n_boot)
    check_sliding(sliding_models, sliding_protocol(args, ds), hardware)

    # Per-run predictions on each extra set, as {set: [per seed]}.
    extra: dict[str, dict[str, list[Tensor]]] = {}
    for name, r in runs.items():
        if isinstance(r["extra_preds"], list):  # Cortex: one list per checkpoint
            keys = ("per_bin", "per_bin_holdout", "onset")
            extra[name] = {k: [e[i] for e in r["extra_preds"]] for i, k in enumerate(keys)}
        else:
            extra[name] = r["extra_preds"]

    # Per-bin: pooled R², per-offset curve, paired intervals against Cortex.
    y_pb = pb_val.targets_normalized
    trials_pb = np.array([t for _, t in pb_val.trial_ids])
    offsets = np.asarray(pb_val.offsets_ms)
    pb_preds = {name: e["per_bin"] for name, e in extra.items()}
    pb_point, pb_boot = trial_bootstrap(y_pb, pb_preds, trials_pb, args.n_boot)
    curve, curve_boot = per_offset(y_pb, pb_preds, trials_pb, offsets, args.n_boot)

    # Onset: sliding-trained predictions mapped to the trial-aligned z-scale.
    mu, sd = (torch.from_numpy(a) for a in (val.behavior_mean, val.behavior_std))
    mu_ta, sd_ta = (torch.from_numpy(a) for a in (ta_val.behavior_mean, ta_val.behavior_std))
    onset_preds = {
        name: [(q * sd + mu - mu_ta) / sd_ta for q in e["onset"]] for name, e in extra.items()
    }
    trained_on = {name: "sliding windows" for name in onset_preds}
    committed = json.loads(TRIAL_ALIGNED_JSON.read_text())
    y_ta = torch.from_numpy(ta_val.targets_normalized)
    e20_name = "Cortex e20 (2.44 M)"
    if args.e20_checkpoint:
        by_ckpt = {c["checkpoint"]: c["r2"] for c in committed["cortex"]}
        e20 = [trial_aligned_predictions(ta_val, Path(c), device) for c in args.e20_checkpoint]
        got = [r2_score(y_ta, q) for q in e20]
        want = [by_ckpt[c] for c in args.e20_checkpoint]
        if not np.allclose(got, want, rtol=0, atol=1e-6):
            raise SystemExit(f"e20 per-seed R² {got} do not reproduce {want}; nothing written")
        onset_preds[e20_name] = e20
        trained_on[e20_name] = "onset only (trial-aligned)"
    ta_match: dict[str, Any] = {}
    for kind, label in (("gru", "GRU"), ("transformer", "Transformer")):
        preds = baseline_predictions(
            kind,
            ta_train,
            ta_val,
            args.seeds,
            args.trial_aligned_epochs,
            args.baseline_bin_ms,
            device,
        )
        got = [r2_score(y_ta, q) for q in preds]
        want = committed[f"{kind}_{args.baseline_bin_ms}ms"]["r2_seeds"]
        ta_match[label] = float(np.max(np.abs(np.subtract(got, want))))
        onset_preds[f"{label} (trial-aligned)"] = preds
        trained_on[f"{label} (trial-aligned)"] = "onset only (trial-aligned)"
    trials_ta = np.array(ta_val.trial_ids)
    on_point, on_boot = trial_bootstrap(
        ta_val.targets_normalized, onset_preds, trials_ta, args.n_boot
    )

    models: dict[str, Any] = {}
    for name in onset_preds:
        entry: dict[str, Any] = {}
        if name in runs:
            r, sl = runs[name], sliding_models[name]
            entry["sliding_r2"] = sl["r2"]
            entry["notes"] = sl["notes"]
            if "baseline" in r:
                entry["baseline"] = r["baseline"]
                entry["sliding_this_minus"] = sl["this_minus"]
            pb = {
                "r2": pb_point[name],
                "r2_seeds": [r2_score(torch.from_numpy(y_pb), q) for q in pb_preds[name]],
                "offset_mean_r2": float(np.mean(curve[name])),
                "per_offset_r2": curve[name],
            }
            if name != reference:
                pb["cortex_minus_this"] = ci(
                    pb_boot[reference] - pb_boot[name], pb_point[reference] - pb_point[name]
                )
                pb["offset_mean_cortex_minus_this"] = ci(
                    curve_boot[reference] - curve_boot[name],
                    float(np.mean(curve[reference])) - pb["offset_mean_r2"],
                )
            if "baseline" in r:
                pb["this_minus"] = {
                    o: ci(pb_boot[name] - pb_boot[o], pb_point[name] - pb_point[o])
                    for o in pb_point
                    if o != name
                }
            entry["per_bin"] = pb
            if "per_bin_holdout" in extra[name]:
                is_cortex = "checkpoints" in r
                seeds = (
                    range(args.seeds)
                    if not is_cortex
                    else [
                        int(json.loads(_train_json(c).read_text())["protocol"]["seed"])
                        for c in r["checkpoints"]
                    ]
                )
                entry["holdout_per_bin_r2"] = [
                    r2_score(torch.from_numpy(pb_holdout[s].targets_normalized), q)
                    for s, q in zip(seeds, extra[name]["per_bin_holdout"], strict=True)
                ]
                entry["holdout_whole_trial_r2"] = (
                    r["holdout_r2"]
                    if not is_cortex
                    else [
                        json.loads(_train_json(c).read_text())["selected_holdout_r2"]
                        for c in r["checkpoints"]
                    ]
                )
        onset: dict[str, Any] = {
            "trained_on": trained_on[name],
            "r2": on_point[name],
            "r2_seeds": [r2_score(y_ta, q) for q in onset_preds[name]],
        }
        if name != reference:
            onset["cortex_minus_this"] = ci(
                on_boot[reference] - on_boot[name], on_point[reference] - on_point[name]
            )
        entry["onset"] = onset
        models[name] = entry

    pairs = [(reference, e20_name)] if args.e20_checkpoint else []
    pairs += [(k, f"{k} (trial-aligned)") for k in ("GRU", "Transformer")]
    band_edges = range(OFFSETS_MS[0], OFFSETS_MS[-1] + BIN_MS, BAND_MS)
    res = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": hardware,
        "torch": torch.__version__,
        "protocol": {
            **sliding_protocol(args, ds),
            "offsets_ms": OFFSETS_MS,
            "n_offsets": len(OFFSETS_MS),
            "n_per_bin_val": len(pb_val),
            "n_per_bin_holdout": {s: len(d) for s, d in pb_holdout.items()},
            "behavior_lag_ms": 0,
            "n_onset_val": len(ta_val),
        },
        "n_boot": args.n_boot,
        "reference": reference,
        "trial_aligned_baselines_match": (
            "exact"
            if max(ta_match.values()) == 0
            else ", ".join(f"{k} max |Δ| {v:.1e}" for k, v in ta_match.items())
        ),
        "trial_aligned_baselines_max_abs_diff": ta_match,
        "models": models,
        "onset_sliding_minus_trial_aligned": [
            {"a": a, "b": b, **ci(on_boot[a] - on_boot[b], on_point[a] - on_point[b])}
            for a, b in pairs
        ],
        "per_offset_bands": [
            {
                "lo_ms": lo,
                "hi_ms": lo + BAND_MS,
                "r2": {
                    n: float(
                        np.mean(
                            [
                                c
                                for o, c in zip(OFFSETS_MS, curve[n], strict=True)
                                if lo <= o < lo + BAND_MS
                            ]
                        )
                    )
                    for n in curve
                },
            }
            for lo in band_edges
        ],
    }
    write_md(res, args.out)
    print("  ".join(f"{k}={v['per_bin']['r2']:.4f}" for k, v in models.items() if "per_bin" in v))


def _train_json(checkpoint: str) -> Path:
    """The train summary committed next to a sliding checkpoint (*_final.pt -> *_train.json)."""
    return Path(checkpoint.replace("_final.pt", "_train.json"))


if __name__ == "__main__":
    main()
