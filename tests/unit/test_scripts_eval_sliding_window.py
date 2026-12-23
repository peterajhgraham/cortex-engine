"""scripts/eval_sliding_window.py: the dense-training GRU variants' budgets."""

from __future__ import annotations

import argparse

import numpy as np
import pytest
import torch

from cortex.data.nlb import NLBDataset, SessionData
from cortex.training.baselines import dense_windows
from tests.unit._scripts import load_script


def _session() -> SessionData:
    """Ten 700-bin trials (the last one val) separated by 10-bin gaps."""
    rng = np.random.default_rng(0)
    starts = np.arange(10) * 710
    T = int(starts[-1] + 710)
    spikes = rng.poisson(0.3, size=(T, 4)).astype(np.int32)
    return SessionData(
        "trials",
        spikes,
        rng.normal(size=(T, 2)).astype(np.float32),
        neuron_id_offset=0,
        trial_spans=np.stack([starts, starts + 700], axis=1),
        trial_splits=np.array(["train"] * 9 + ["val"]),
    )


@pytest.mark.parametrize("kind", ["stream", "stride5"])
def test_gru_variant_budgets_match_the_gru(kind: str) -> None:
    """stream gets the GRU's GRU cell evaluations, stride5 its samples, each to
    within one optimizer step, on the same holdout draw."""
    script = load_script("eval_sliding_window")
    torch.set_num_threads(1)
    args = argparse.Namespace(
        max_epochs=2, baseline_bin_ms=50, window_ms=600, stride_ms=50, holdout_frac=0.2
    )
    sessions = [_session()]
    ds = {
        s: NLBDataset(sessions, s, 5, 600, 50, 512, holdout_frac=0.2, holdout_seed=1)
        for s in ("train", "holdout")
    }
    train, held = (dense_windows(ds[s], 10) for s in ("train", "holdout"))
    cpu = torch.device("cpu")
    _, _, _, gru = script.fit_neural("gru", sessions, args, ds, train, held, 0, 1, cpu)
    _, step, _, budget = script.fit_neural(kind, sessions, args, ds, train, held, 0, 1, cpu)
    assert 0 < step <= budget["optimizer_steps"]
    if kind == "stream":
        per_step = 32 * script.SEGMENT_STEPS * script.GRU_LAYERS
        assert abs(budget["cell_evals"] - gru["cell_evals"]) <= per_step / 2
        assert budget["targets"] > 10 * gru["samples"]
    else:
        assert 0 <= budget["samples"] - gru["samples"] < 32 * args.max_epochs
        assert budget["cell_evals"] == budget["samples"] * 12 * 2 * 2
        assert budget["train_windows"] > 8 * len(ds["train"])
