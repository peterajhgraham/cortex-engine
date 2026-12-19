"""Check that serving reproduces the eval R² on real MC_Maze val trials.

Sends every causal val window through InferenceWorker as native 5 ms events,
exactly as a client would, and scores the predictions. With the checkpoint's
token width honoured the R² must equal `make eval`'s; the run without
re-binning shows what serving a coarse-token checkpoint used to cost.

    make data checkpoints
    python scripts/verify_serving.py benchmarks/training/cortex_xs_l32l2_tok50_seed0_final.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cortex.data.nlb import build_trial_aligned_datasets
from cortex.models.config import CORTEX_S, CORTEX_XS
from cortex.serve.worker import InferenceWorker, load_model_with_protocol, rebin_factor
from cortex.training.eval import r2_score

NWB_REL = "000128/sub-Jenkins/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb"
CONFIGS = {"xs": CORTEX_XS, "s": CORTEX_S}
INPUT_BIN_MS = 5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--model", choices=list(CONFIGS), default="xs")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()

    _, val = build_trial_aligned_datasets(
        nwb_path=args.data_root / NWB_REL,
        bin_size_ms=INPUT_BIN_MS,
        window_ms=600,
        target_offset_ms=0,
        post_target_ms=0,
        max_neurons=CORTEX_S.max_neurons,
        spike_value_buckets=CORTEX_S.spike_value_buckets,
    )
    config, device = CONFIGS[args.model], torch.device("cpu")
    model, config, protocol = load_model_with_protocol(config, args.checkpoint, device)

    payloads = []
    for i in range(len(val)):
        counts = val.window_counts(i)  # (120, N) native 5 ms counts
        t, n = np.nonzero(counts)
        events = [
            {"neuron_id": int(a), "time_bin": int(b), "value": int(counts[b, a])}
            for b, a in zip(t, n, strict=True)
        ]
        payloads.append({"request_id": str(i), "events": events})
    y = torch.from_numpy(np.stack([val[i]["behavior"].numpy() for i in range(len(val))]))

    factor = rebin_factor(protocol, INPUT_BIN_MS)
    for label, rebin in (("re-binned to checkpoint", factor), ("no re-binning", 1)):
        worker = InferenceWorker(model, config, device, max_batch_size=32, time_rebin=rebin)
        preds = [
            r["behavior"]
            for k in range(0, len(payloads), 32)
            for r in worker.infer(payloads[k : k + 32])
        ]
        r2 = r2_score(y, torch.tensor(preds))
        print(f"{label:24s} time_rebin={rebin:2d}  val R² = {r2:.4f}  (n={len(val)})")


if __name__ == "__main__":
    main()
