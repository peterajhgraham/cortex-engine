"""Check that serving reproduces the offline eval R² on real MC_Maze val trials.

Sends every val window of the checkpoint's protocol through InferenceWorker as
native 5 ms events, exactly as a client would, and scores the predictions. It
also scores the same checkpoint offline (the val dataset at the checkpoint's
token width, as `make eval` does) and exits 1 unless the two R² agree to 1e-4.
The run without re-binning shows what ignoring the token width would cost.

    make data checkpoints
    python scripts/verify_serving.py benchmarks/training/cortex_xs_l32l2_tok50_seed0_final.pt
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cortex.data.nlb import MC_MAZE_NWB, build_trial_aligned_datasets, collate_events
from cortex.models.config import PRESETS
from cortex.serve.app import ServerSettings
from cortex.serve.worker import InferenceWorker, load_model_with_protocol, rebin_factor
from cortex.training.eval import evaluate, r2_score

INPUT_BIN_MS = ServerSettings.model_fields["input_bin_ms"].default
TOLERANCE = 1e-4  # batching changes float summation order, nothing else


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument(
        "--model", choices=list(PRESETS), default="xs", help="preset for checkpoints without config"
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    device = torch.device("cpu")
    model, config, protocol = load_model_with_protocol(PRESETS[args.model], args.checkpoint, device)
    if "window_ms" not in protocol:
        sys.exit(f"{args.checkpoint} records no protocol (window_ms, ...); nothing to compare to")
    _, val = build_trial_aligned_datasets(
        nwb_path=args.data_root / MC_MAZE_NWB,
        bin_size_ms=INPUT_BIN_MS,
        window_ms=protocol["window_ms"],
        target_offset_ms=protocol["target_offset_ms"],
        post_target_ms=protocol["post_target_ms"],
        max_neurons=config.max_neurons,
        spike_value_buckets=config.spike_value_buckets,
    )

    payloads = []
    for i in range(len(val)):
        counts = val.window_counts(i)  # (window bins, N) native-bin counts
        t, n = np.nonzero(counts)
        events = [
            {"neuron_id": int(a), "time_bin": int(b), "value": int(counts[b, a])}
            for b, a in zip(t, n, strict=True)
        ]
        payloads.append({"request_id": str(i), "events": events})
    y = torch.from_numpy(np.stack([val[i]["behavior"].numpy() for i in range(len(val))]))

    factor = rebin_factor(protocol, INPUT_BIN_MS)
    offline_view = copy.copy(val)
    offline_view.token_bin_ms = INPUT_BIN_MS * factor
    loader = DataLoader(offline_view, batch_size=64, shuffle=False, collate_fn=collate_events)
    offline = evaluate(model, loader, device).r2_velocity
    print(
        f"{'offline eval':24s} token_bin_ms={offline_view.token_bin_ms:3d}  val R² = {offline:.4f}"
    )

    served: dict[int, float] = {}
    for rebin in (factor, 1):
        worker = InferenceWorker(model, config, device, time_rebin=rebin)
        preds = [
            r["behavior"]
            for k in range(0, len(payloads), 32)
            for r in worker.infer(payloads[k : k + 32])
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
