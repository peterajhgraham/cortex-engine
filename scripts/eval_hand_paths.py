"""Decoded hand paths beside the real ones, on val reaches: the data of docs/figures/hand_paths.png.

For every val trial with an onset, the shipped Cortex predicts hand velocity in each
5 ms bin of [onset - 100, onset + 650) ms from the 600 ms of spikes before it, the
per-bin protocol of scripts/eval_per_bin.py over a whole reach. Adding the
velocities up gives a path; it starts at the real hand position and is never corrected
again, so errors build up as they would without feedback. The real path is the recorded
velocity added up the same way, and it ends where the recorded position does.

Nothing is chosen here. The trials drawn are the ones at fixed ranks of the error, from
good to bad, so the picture cannot show only the best.

    python scripts/eval_hand_paths.py        # writes benchmarks/training/hand_paths.json
    python scripts/render_hand_paths.py      # draws it
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from eval_sliding_window import BIN_MS, cortex_predictions

from cortex.data.nlb import NLBDataset, load_sessions
from cortex.models.cortex import load_checkpoint_model
from cortex.training.eval import r2_score
from cortex.utils.device import hardware_name
from cortex.utils.logging import get_logger

log = get_logger(__name__)

CHECKPOINT = Path(
    "benchmarks/training/sliding/"
    "cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed0_final.pt"
)
OUT = Path("benchmarks/training/hand_paths.json")
START_MS, STOP_MS = -100, 650  # mean hand speed is under 6 mm/s before and 16 mm/s after
PERCENTILES = (10, 25, 50, 75, 90)  # of the mean distance between the two paths, over trials


def paths_mm(velocity: np.ndarray) -> np.ndarray:
    """(K, T, 2) velocity in mm/s -> (K, T + 1, 2) displacement in mm from the first bin."""
    steps = np.cumsum(velocity * (BIN_MS / 1000), axis=1)
    return np.concatenate([np.zeros_like(steps[:, :1]), steps], axis=1)


def rank_trials(error: np.ndarray, percentiles: tuple[int, ...]) -> list[int]:
    """The trial whose error is the nearest rank at each percentile."""
    order = np.argsort(error, kind="stable")
    return [int(order[round(q / 100 * (len(error) - 1))]) for q in percentiles]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    _, config, protocol = load_checkpoint_model(args.checkpoint)
    sessions = load_sessions(args.data_root, "000128", BIN_MS, config.max_neurons, download=False)
    offsets = list(range(START_MS, STOP_MS, BIN_MS))
    val = NLBDataset(
        sessions,
        "val",
        BIN_MS,
        protocol["window_ms"],
        protocol["stride_ms"],
        config.max_neurons,
        target_offsets_ms=offsets,
    )
    pred, _, _, _ = cortex_predictions(val, args.checkpoint, torch.device("cpu"))

    trials = np.array([k for _, k in val.trial_ids])
    uniq, counts = np.unique(trials, return_counts=True)
    whole = uniq[counts == len(offsets)]  # every bin of the reach has a window and a velocity
    keep = np.isin(trials, whole)
    shape = (len(whole), len(offsets), 2)
    # onset_windows goes trial by trial, offsets in order.
    np.testing.assert_array_equal(trials[keep].reshape(shape[:2])[:, 0], whole)

    def mm_per_s(z: np.ndarray) -> np.ndarray:
        out: np.ndarray = (z[keep] * val.behavior_std + val.behavior_mean).reshape(shape)
        return out

    real = paths_mm(mm_per_s(val.targets_normalized))
    decoded = paths_mm(mm_per_s(pred.numpy()))
    gap = np.linalg.norm(decoded - real, axis=2)  # (K, T + 1) mm between the two paths
    reach = np.linalg.norm(real[:, -1], axis=1)
    mean_gap, end_gap = gap.mean(axis=1), gap[:, -1]
    chosen = rank_trials(mean_gap, PERCENTILES)
    quartiles = (25, 50, 75, 90)
    res: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "hardware": hardware_name(torch.device("cpu")),
        "torch": torch.__version__,
        "checkpoint": str(args.checkpoint),
        "start_ms": START_MS,
        "stop_ms": STOP_MS,
        "bin_ms": BIN_MS,
        "n_val_trials": len(uniq),
        "n_trials": len(whole),
        "r2_velocity": r2_score(torch.from_numpy(val.targets_normalized[keep]), pred[keep]),
        "reach_mm": {str(q): float(np.percentile(reach, q)) for q in quartiles},
        "mean_gap_mm": {str(q): float(np.percentile(mean_gap, q)) for q in quartiles},
        "end_gap_mm": {str(q): float(np.percentile(end_gap, q)) for q in quartiles},
        "end_gap_share_of_reach_median": float(np.median(end_gap / reach)),
        "drawn": [
            {
                "percentile": q,
                "trial": int(whole[i]),
                "mean_gap_mm": float(mean_gap[i]),
                "end_gap_mm": float(end_gap[i]),
                "reach_mm": float(reach[i]),
                "real_mm": np.round(real[i], 2).tolist(),
                "decoded_mm": np.round(decoded[i], 2).tolist(),
            }
            for q, i in zip(PERCENTILES, chosen, strict=True)
        ],
    }
    args.out.write_text(json.dumps(res) + "\n")
    log.info("written", path=str(args.out), **{k: v for k, v in res.items() if k != "drawn"})


if __name__ == "__main__":
    main()
