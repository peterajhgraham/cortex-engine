"""Trial-aligned evaluation on MC_Maze: Wiener baselines and (optionally) Cortex-S.

Protocol (default, causal)
--------------------------
One sample per reach trial.  Target = hand velocity at move_onset + target
offset; input = the `--window-ms` of spikes ending at the target time.  The
decoder never sees activity after the moment it predicts.

`--legacy-acausal` reproduces the protocol this repo originally reported
(window -100..+500 ms around onset, target at onset), for comparison only.

Baselines
---------
Both Wiener variants use an intercept and a ridge penalty chosen by 5-fold CV
on the train split (never on val):
  - mean-rate:  one window-mean rate per neuron (no timing information)
  - history:    mean rate per (50 ms history bin, neuron), the standard
                lagged-Wiener feature set.  This is the fair linear baseline
                for a model that sees spike timing.

Usage:
    python scripts/eval_trial_aligned.py [--checkpoint PATH] [--legacy-acausal]
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cortex.data.nlb import TrialAlignedDataset, build_trial_aligned_datasets, collate_events, rebin
from cortex.models.config import CORTEX_S, config_from_checkpoint
from cortex.training.baselines import WienerFilter, history_features, ridge_cv
from cortex.training.eval import r2_score, r2_score_per_dim
from cortex.utils.device import select_device
from cortex.utils.logging import configure_logging, get_logger

configure_logging(level="INFO", json=False)
log = get_logger(__name__)

NWB_REL = "000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4]
BIN_MS = 5


def _features(ds: TrialAlignedDataset, n_hist: int) -> tuple[torch.Tensor, torch.Tensor]:
    X = np.stack([history_features(ds.window_counts(i), n_hist) for i in range(len(ds))])
    Y = ds._targets_normalized
    return torch.from_numpy(X), torch.from_numpy(Y)


def run_wiener(
    train_ds: TrialAlignedDataset,
    val_ds: TrialAlignedDataset,
    n_hist: int,
    eval_offset_ms: int | None = None,
) -> dict[str, Any]:
    """Ridge with CV alpha. With several windows per training trial (augmented),
    pass eval_offset_ms: CV folds then split by trial and score that offset only."""
    X_tr, Y_tr = _features(train_ds, n_hist)
    X_va, Y_va = _features(val_ds, n_hist)
    groups = mask = None
    if eval_offset_ms is not None:
        groups = np.asarray(train_ds.trial_ids)
        mask = np.asarray(train_ds.offsets_ms) == eval_offset_ms
    alpha, cv = ridge_cv(X_tr, Y_tr, ALPHAS, groups=groups, score_mask=mask)
    model = WienerFilter(X_tr.shape[1], Y_tr.shape[1], alpha=alpha)
    model.fit_closed_form(X_tr, Y_tr)
    with torch.no_grad():
        pred = model(X_va)
    r2 = r2_score(Y_va, pred)
    per_dim = r2_score_per_dim(Y_va, pred).tolist()
    log.info("wiener_done", n_hist=n_hist, alpha=alpha, r2=round(r2, 4))
    return {
        "r2": r2,
        "r2_per_dim": per_dim,
        "alpha": alpha,
        "cv_r2": cv,
        "n_features": int(X_tr.shape[1]),
        "n_history_bins": n_hist,
        "n_train_windows": int(X_tr.shape[0]),
    }


def run_neural_baseline(
    kind: str,
    train_ds: TrialAlignedDataset,
    val_ds: TrialAlignedDataset,
    epochs: int,
    seeds: int,
    device: torch.device,
    bin_ms: int = BIN_MS,
) -> dict[str, Any]:
    """Train the GRU or vanilla Transformer on dense trial windows, over several seeds.

    bin_ms sums the counts into coarser time steps (the same view
    --token-bin-ms gives Cortex), so binning gains are tested on baselines too.

    Fixed hyperparameters and epoch count, no early stopping: val is touched
    once per seed, after training, exactly like the Wiener and Cortex rows.
    """
    from cortex.training.baselines import dense_loader, train_gru, train_transformer

    def dense(ds: TrialAlignedDataset) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.stack([rebin(ds.window_counts(i), bin_ms // BIN_MS) for i in range(len(ds))])
        x = x.astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(ds._targets_normalized)

    (X_tr, Y_tr), (X_va, Y_va) = dense(train_ds), dense(val_ds)
    n_neurons = X_tr.shape[2]
    r2s, n_params = [], 0
    for seed in range(seeds):
        torch.manual_seed(seed)
        train = dense_loader(X_tr, Y_tr, batch_size=32, shuffle=True)
        val = dense_loader(X_va, Y_va, batch_size=256, shuffle=False)
        common: dict[str, Any] = {
            "n_neurons": n_neurons,
            "behavior_dim": 2,
            "epochs": epochs,
            "device": device,
        }
        if kind == "gru":
            model, r2 = train_gru(train, val, hidden_dim=128, num_layers=2, **common)
        else:
            model, r2 = train_transformer(
                train,
                val,
                hidden_dim=256,
                num_layers=4,
                num_heads=4,
                max_time_bins=X_tr.shape[1],
                lr=3e-4,  # the lr Cortex-S trains with; 1e-3 diverges for this size
                **common,
            )
        r2s.append(r2)
        n_params = sum(p.numel() for p in model.parameters())
        log.info("neural_baseline_seed", kind=kind, seed=seed, r2=round(r2, 4))
    return {
        "r2": float(np.mean(r2s)),
        "r2_std": float(np.std(r2s)),
        "r2_seeds": r2s,
        "epochs": epochs,
        "n_params": n_params,
        "bin_ms": bin_ms,
    }


SIZES = {256: "Cortex-XS", 512: "Cortex-S", 768: "Cortex-M"}  # by latent_dim


def run_cortex(
    val_ds: TrialAlignedDataset, checkpoint: Path, device: torch.device
) -> dict[str, Any]:
    """Score one Cortex checkpoint; its architecture comes from the checkpoint itself."""
    from cortex.models import CortexModel
    from cortex.models.cortex import load_weights, unwrap_state_dict
    from cortex.training.eval import evaluate

    state = torch.load(str(checkpoint), map_location=device, weights_only=False)
    config = config_from_checkpoint(state.get("config"))
    model = CortexModel(config).to(device)
    meta = state.get("protocol") if isinstance(state, dict) else None
    expected = _protocol_of(val_ds)
    if meta is not None and {k: meta.get(k) for k in expected} != expected:
        log.warning("checkpoint_protocol_mismatch", checkpoint=meta, eval=_protocol_of(val_ds))
    load_weights(model, unwrap_state_dict(state))
    view = copy.copy(val_ds)  # score at the token resolution the model was trained with
    view.token_bin_ms = int((meta or {}).get("token_bin_ms", val_ds.bin_size_ms))
    loader = DataLoader(view, batch_size=64, shuffle=False, collate_fn=collate_events)
    return {
        "model": SIZES.get(config.latent_dim, "Cortex"),
        "r2": evaluate(model, loader, device).r2_velocity,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "token_bin_ms": view.token_bin_ms,
        "checkpoint": str(checkpoint),
        "trained_protocol": meta,
    }


def _is_lfs_pointer(path: Path) -> bool:
    """A git-lfs pointer file, which a clone holds until `make checkpoints`."""
    with path.open("rb") as f:
        return f.read(23) == b"version https://git-lfs"


def _has_weights(path: Path) -> bool:
    return path.exists() and not _is_lfs_pointer(path)


def _protocol_of(ds: TrialAlignedDataset) -> dict[str, Any]:
    return {
        "window_ms": ds.window_bins * ds.bin_size_ms,
        "post_target_ms": ds.post_target_bins * ds.bin_size_ms,
        "causal": ds.causal,
    }


def _hardware(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return f"{device.type} ({platform.processor() or platform.machine()})"


def write_results_md(out: Path, res: dict[str, Any]) -> None:
    p = res["protocol"]
    window = (
        f"−{p['window_ms'] - p['post_target_ms']} ms to +{p['post_target_ms']} ms "
        "relative to the target time"
    )
    rows = [
        f"| Wiener, mean-rate features | {res['wiener_mean_rate']['r2']:.4f} "
        f"| {res['wiener_mean_rate']['n_features']} features, CV alpha = "
        f"{res['wiener_mean_rate']['alpha']:g} |",
        f"| Wiener, {res['wiener_history']['n_history_bins']}×50 ms history bins "
        f"| {res['wiener_history']['r2']:.4f} | {res['wiener_history']['n_features']} "
        f"features, CV alpha = {res['wiener_history']['alpha']:g} |",
    ]
    for key, label in (
        ("wiener_mean_rate_aug", "mean-rate"),
        ("wiener_history_aug", "12×50 ms history"),
    ):
        if key in res:
            w = res[key]
            rows.append(
                f"| Wiener, {label}, augmented training windows | {w['r2']:.4f} | "
                f"{w['n_train_windows']} training windows ({res['wiener_train_offsets_ms']}), "
                f"trial-grouped CV alpha = {w['alpha']:g} |"
            )
    names = {
        "gru": "GRU (2-layer bidirectional, 128 hidden, lr 1e-3)",
        "transformer": "Vanilla Transformer (4 layers, 256 dim, lr 3e-4)",
    }
    for key in sorted(k for k in res if k.split("_")[0] in names):
        r = res[key]
        rows.append(
            f"| {names[key.split('_')[0]]}, {r.get('bin_ms', BIN_MS)} ms bins | {r['r2']:.4f} ± "
            f"{r['r2_std']:.4f} | {r['n_params'] / 1e3:.0f} K params, {r['epochs']} epochs, "
            f"mean ± std over {len(r['r2_seeds'])} seeds |"
        )
    for c in res.get("cortex", []):
        rows.append(
            f"| {c['model']} ({c['params_M']} M params), {c.get('token_bin_ms', BIN_MS)} ms tokens "
            f"| {c['r2']:.4f} | checkpoint `{c['checkpoint']}`"
            + (
                f" (not fetched; carried over from {c['carried_over_from']}) |"
                if "carried_over_from" in c
                else " |"
            )
        )
    if not res.get("cortex"):
        rows.append("| Cortex | not evaluated | pass `--checkpoint` |")
    if any("carried_over_from" in res.get(k, {}) for k in names):
        rows.append("")
        rows.append(
            "GRU / Transformer rows were carried over from the run on "
            f"{res['gru'].get('carried_over_from', '?')} (same protocol); see `--keep-neural-baselines`."
        )
    md = f"""# Trial-Aligned Evaluation (MC_Maze)

Measured {res['date']} on **{res['hardware']}** (CPU is fine for the Wiener rows).
Raw numbers: `{out.with_suffix('.json').name}`.

## Protocol

| Field | Value |
|---|---|
| Data | MC_Maze (DANDI 000128), train+behavior file, NWB trials `split` column |
| Train / val trials | {res['n_train']} / {res['n_val']} |
| Target | hand velocity at move_onset + {p['target_offset_ms']} ms |
| Input window | {window} |
| Causal | **{'yes' if p['causal'] else 'NO: window includes post-target activity'}** |
| Bin size | {BIN_MS} ms |

## Results (R², mean over x/y velocity, val split)

| Model | R² | Notes |
|---|---|---|
{chr(10).join(rows)}

Ridge alpha is chosen by 5-fold CV on the train split; val is used only once.
All Wiener fits include an intercept.
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    log.info("results_written", path=str(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument(
        "--checkpoint", action="append", default=[], help="Cortex checkpoint; repeat for several"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--window-ms", type=int, default=600)
    parser.add_argument("--target-offset-ms", type=int, default=0)
    parser.add_argument("--legacy-acausal", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--neural-baselines", action="store_true", help="also train GRU + Transformer"
    )
    parser.add_argument(
        "--keep-neural-baselines",
        action="store_true",
        help="reuse GRU/Transformer results already in the output JSON (same protocol) instead of "
        "retraining, and keep Cortex rows whose checkpoint file is absent (e.g. not in git-lfs)",
    )
    parser.add_argument(
        "--wiener-train-offsets",
        default=None,
        help="start:stop:step ms; also fit Wiener on these extra causal windows per training "
        "trial (the same augmentation train_benchmark --train-offsets gives Cortex)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--baseline-bin-ms", type=int, default=BIN_MS, help="GRU/Transformer time step"
    )
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    post_target_ms = 500 if args.legacy_acausal else 0
    window_ms = 600 if args.legacy_acausal else args.window_ms
    if (window_ms // BIN_MS) % 12 != 0:
        raise ValueError("window must split into 12 history bins")
    out = args.out or Path(
        "benchmarks/training/"
        + ("trial_aligned_legacy_acausal.md" if args.legacy_acausal else "trial_aligned_causal.md")
    )

    device = select_device(preference=args.device)
    nwb_path = Path(args.data_root) / NWB_REL
    if not nwb_path.exists():
        raise FileNotFoundError(
            f"NWB file not found at {nwb_path}. Download with "
            "`python -c 'from cortex.data.nlb import download_mc_maze; download_mc_maze(\"data\")'`"
        )

    train_ds, val_ds = build_trial_aligned_datasets(
        nwb_path=nwb_path,
        bin_size_ms=BIN_MS,
        window_ms=window_ms,
        target_offset_ms=args.target_offset_ms,
        post_target_ms=post_target_ms,
        max_neurons=CORTEX_S.max_neurons,
        spike_value_buckets=CORTEX_S.spike_value_buckets,
    )

    res: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": _hardware(device),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "protocol": {**_protocol_of(train_ds), "target_offset_ms": args.target_offset_ms},
        "wiener_mean_rate": run_wiener(train_ds, val_ds, n_hist=1),
        "wiener_history": run_wiener(train_ds, val_ds, n_hist=12),
    }
    if args.wiener_train_offsets:
        lo, hi, st = (int(x) for x in args.wiener_train_offsets.split(":"))
        offsets = list(range(lo, hi + 1, st))
        aug_train, _ = build_trial_aligned_datasets(
            nwb_path=nwb_path,
            bin_size_ms=BIN_MS,
            train_target_offsets_ms=offsets,
            window_ms=window_ms,
            target_offset_ms=args.target_offset_ms,
            post_target_ms=post_target_ms,
            max_neurons=CORTEX_S.max_neurons,
            spike_value_buckets=CORTEX_S.spike_value_buckets,
        )
        res["wiener_train_offsets_ms"] = args.wiener_train_offsets
        for key, n_hist in (("wiener_mean_rate_aug", 1), ("wiener_history_aug", 12)):
            res[key] = run_wiener(aug_train, val_ds, n_hist, eval_offset_ms=args.target_offset_ms)
    if args.neural_baselines:
        suffix = "" if args.baseline_bin_ms == BIN_MS else f"_{args.baseline_bin_ms}ms"
        if args.keep_neural_baselines and out.with_suffix(".json").exists():  # keep other bin sizes
            prev = json.loads(out.with_suffix(".json").read_text())
            res.update({k: v for k, v in prev.items() if k.split("_")[0] in ("gru", "transformer")})
        for kind in ("gru", "transformer"):
            res[kind + suffix] = run_neural_baseline(
                kind, train_ds, val_ds, args.epochs, args.seeds, device, args.baseline_bin_ms
            )
    elif args.keep_neural_baselines and out.with_suffix(".json").exists():
        prev = json.loads(out.with_suffix(".json").read_text())
        if prev["protocol"] != res["protocol"]:
            raise ValueError("--keep-neural-baselines: previous results used a different protocol")
        for kind in [k for k in prev if k.split("_")[0] in ("gru", "transformer")]:
            if kind in prev:
                res[kind] = {
                    **prev[kind],
                    "carried_over_from": prev[kind].get("carried_over_from", prev["date"]),
                }
    res["cortex"] = []
    for ckpt in map(Path, args.checkpoint):
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")
        if _is_lfs_pointer(ckpt):
            log.warning("checkpoint_not_fetched", checkpoint=str(ckpt), fix="make checkpoints")
            continue
        res["cortex"].append(run_cortex(val_ds, ckpt, device))
    prev_json = out.with_suffix(".json")
    if args.keep_neural_baselines and prev_json.exists():
        prev = json.loads(prev_json.read_text())
        scored = {c["checkpoint"] for c in res["cortex"]}
        if prev["protocol"] == res["protocol"]:
            res["cortex"] += [
                {**c, "carried_over_from": c.get("carried_over_from", prev["date"])}
                for c in prev.get("cortex", [])
                if c["checkpoint"] not in scored and not _has_weights(Path(c["checkpoint"]))
            ]
    res["cortex"].sort(key=lambda c: c["checkpoint"])

    write_results_md(out, res)
    print(
        f"wiener(mean-rate)={res['wiener_mean_rate']['r2']:.4f}  "
        f"wiener(history)={res['wiener_history']['r2']:.4f}  "
        + "  ".join(f"{c['model']}={c['r2']:.4f}" for c in res["cortex"])
    )


if __name__ == "__main__":
    main()
