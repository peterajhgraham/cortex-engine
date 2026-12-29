"""Check that serving reproduces the offline eval R² on real MC_Maze val trials.

Sends every val window of the checkpoint's protocol (sliding or trial-aligned)
through InferenceWorker as native 5 ms events, exactly as a client would, and
scores the predictions. It also scores the same checkpoint offline (the val
dataset at the checkpoint's token width, as `make eval` / `make eval-sliding` do)
and exits 1 unless the two R² agree to 1e-4. The run without re-binning shows
what ignoring the token width would cost (skipped for a model with too few time
bins to take one).

    make data checkpoints
    python scripts/verify_serving.py \\
        benchmarks/training/sliding/cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed0_final.pt
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cortex.data.nlb import (
    MC_MAZE_NWB,
    NLBDataset,
    TrialAlignedDataset,
    build_trial_aligned_datasets,
    collate_events,
    load_sessions,
)
from cortex.models.config import PRESETS, CortexConfig
from cortex.serve.app import ServerSettings
from cortex.serve.worker import InferenceWorker, load_model_with_protocol, rebin_factor
from cortex.training.eval import evaluate, r2_score

INPUT_BIN_MS = ServerSettings.model_fields["input_bin_ms"].default
TOLERANCE = 1e-4  # batching changes float summation order, nothing else


def val_windows(
    protocol: dict[str, Any], config: CortexConfig, data_root: Path
) -> NLBDataset | TrialAlignedDataset:
    """The val set the checkpoint's offline score is reported on, in native bins."""
    if protocol.get("protocol") == "sliding_window":
        sessions = load_sessions(
            data_root, "000128", INPUT_BIN_MS, config.max_neurons, download=False
        )
        return NLBDataset(
            sessions,
            "val",
            INPUT_BIN_MS,
            protocol["window_ms"],
            protocol["stride_ms"],
            config.max_neurons,
            config.spike_value_buckets,
        )
    _, val = build_trial_aligned_datasets(
        nwb_path=data_root / MC_MAZE_NWB,
        bin_size_ms=INPUT_BIN_MS,
        window_ms=protocol["window_ms"],
        target_offset_ms=protocol["target_offset_ms"],
        post_target_ms=protocol["post_target_ms"],
        max_neurons=config.max_neurons,
        spike_value_buckets=config.spike_value_buckets,
    )
    return val


def payload(val: NLBDataset | TrialAlignedDataset, i: int) -> dict[str, Any]:
    """Window i as a client would send it: one event per nonzero (neuron, native bin)."""
    counts = val.window_counts(i)
    t, n = np.nonzero(counts)
    return {
        "request_id": str(i),
        "events": [
            {"neuron_id": int(a), "time_bin": int(b), "value": int(counts[b, a])}
            for b, a in zip(t, n, strict=True)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--model", choices=list(PRESETS), default="xs", help="preset for checkpoints without config"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--gru", action="store_true", help="the checkpoint is a GRU baseline (scripts/serve_gru.py)"
    )
    args = parser.parse_args()

    device = torch.device("cpu")
    load = load_model_with_protocol
    if args.gru:
        from serve_gru import load_gru as load
    model, config, protocol = load(PRESETS[args.model], args.checkpoint, device)
    if "window_ms" not in protocol:
        sys.exit(f"{args.checkpoint} records no protocol (window_ms, ...); nothing to compare to")
    val = val_windows(protocol, config, args.data_root)
    y = torch.from_numpy(val.targets_normalized)

    factor = rebin_factor(protocol, INPUT_BIN_MS)
    offline_view = copy.copy(val)
    offline_view.token_bin_ms = INPUT_BIN_MS * factor
    loader = DataLoader(offline_view, batch_size=64, shuffle=False, collate_fn=collate_events)
    offline = evaluate(model, loader, device).r2_velocity
    print(
        f"{'offline eval':24s} token_bin_ms={offline_view.token_bin_ms:3d}  val R² = {offline:.4f}"
    )

    served: dict[int, float] = {}
    # A rate path has one slot per token bin, so its server rejects a window of native bins.
    native_fits = protocol["window_ms"] // INPUT_BIN_MS <= config.max_time_bins
    for rebin in (factor, 1) if native_fits else (factor,):
        worker = InferenceWorker(model, config, device, time_rebin=rebin)
        preds = [
            r["behavior"]
            for k in range(0, len(val), 32)
            for r in worker.infer([payload(val, i) for i in range(k, min(k + 32, len(val)))])
        ]
        worker.shutdown()
        served[rebin] = r2_score(y, torch.tensor(preds))
        label = "served" if rebin == factor else "served, no re-binning"
        print(f"{label:24s} time_rebin={rebin:3d}     val R² = {served[rebin]:.4f}  (n={len(val)})")

    if not abs(served[factor] - offline) <= TOLERANCE:  # also fails on NaN
        sys.exit(f"serving R² {served[factor]:.6f} != offline R² {offline:.6f}")
    print(f"serving matches offline eval (|Δ| = {abs(served[factor] - offline):.2e})")


if __name__ == "__main__":
    main()
