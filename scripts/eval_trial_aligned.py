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
import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cortex.data.nlb import TrialAlignedDataset, build_trial_aligned_datasets, collate_events
from cortex.models.config import CORTEX_S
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
    train_ds: TrialAlignedDataset, val_ds: TrialAlignedDataset, n_hist: int
) -> dict[str, Any]:
    X_tr, Y_tr = _features(train_ds, n_hist)
    X_va, Y_va = _features(val_ds, n_hist)
    alpha, cv = ridge_cv(X_tr, Y_tr, ALPHAS)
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
    }


def run_cortex_s(val_ds: TrialAlignedDataset, checkpoint: Path, device: torch.device) -> float:
    from cortex.models import CortexModel
    from cortex.training.eval import evaluate

    model = CortexModel(CORTEX_S).to(device)
    state = torch.load(str(checkpoint), map_location=device, weights_only=False)
    meta = state.get("protocol") if isinstance(state, dict) else None
    expected = _protocol_of(val_ds)
    if meta is not None and {k: meta.get(k) for k in expected} != expected:
        log.warning("checkpoint_protocol_mismatch", checkpoint=meta, eval=_protocol_of(val_ds))
    model.load_state_dict(state.get("model_state_dict", state), strict=True)
    loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_events)
    return evaluate(model, loader, device).r2_velocity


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
    if res["cortex_s_r2"] is not None:
        rows.append(f"| Cortex-S | {res['cortex_s_r2']:.4f} | checkpoint `{res['checkpoint']}` |")
    else:
        rows.append("| Cortex-S | not evaluated | pass `--checkpoint` |")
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
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--window-ms", type=int, default=600)
    parser.add_argument("--target-offset-ms", type=int, default=0)
    parser.add_argument("--legacy-acausal", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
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
        "checkpoint": args.checkpoint,
        "cortex_s_r2": None,
    }
    if args.checkpoint is not None:
        ckpt = Path(args.checkpoint)
        if not ckpt.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")
        res["cortex_s_r2"] = run_cortex_s(val_ds, ckpt, device)

    write_results_md(out, res)
    print(
        f"wiener(mean-rate)={res['wiener_mean_rate']['r2']:.4f}  "
        f"wiener(history)={res['wiener_history']['r2']:.4f}  cortex_s={res['cortex_s_r2']}"
    )


if __name__ == "__main__":
    main()
