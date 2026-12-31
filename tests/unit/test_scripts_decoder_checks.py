"""The scripts behind the decoder checks: the served GRU, the hand paths and the added future."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cortex.data.nlb import NLBDataset, SessionData, rebin, training_segments
from cortex.models.config import CORTEX_XS
from cortex.serve.worker import InferenceWorker
from cortex.training.baselines import CausalGRU, GRUDecoder
from tests.unit._scripts import load_script


@pytest.fixture(autouse=True)
def scripts_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # Scripts import their neighbours, which Python finds when one is run directly.
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])


@pytest.fixture
def serve_gru(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    from cortex.serve import app

    # Importing the script swaps the app's loader; undo that for the other tests.
    monkeypatch.setattr(app, "load_model_with_protocol", app.load_model_with_protocol)
    return load_script("serve_gru")


@pytest.mark.parametrize("one_way", [False, True])
def test_served_gru_equals_the_baseline_on_its_own_counts(  # type: ignore[no-untyped-def]
    serve_gru, tmp_path: Path, one_way: bool
) -> None:
    """Native 5 ms events, counts above any value bucket and silent neurons included."""
    torch.manual_seed(0)
    kwargs = {"n_neurons": 9, "hidden_dim": 8, "num_layers": 2, "behavior_dim": 2, "dropout": 0.1}
    if one_way:
        kwargs = {"n_neurons": 9, "hidden": 8, "layers": 2}
    gru = (CausalGRU if one_way else GRUDecoder)(**kwargs).eval()
    torch.save({"model": kwargs, "state": gru.state_dict()}, tmp_path / "gru.pt")
    rng = np.random.default_rng(0)
    windows = rng.poisson(0.2, (3, 120, 9))
    windows[1, 30, 4] = 40
    windows[:, :, 7] = 0

    model, config, _ = serve_gru.load_gru(CORTEX_XS, str(tmp_path / "gru.pt"))
    worker = InferenceWorker(model, config, torch.device("cpu"), time_rebin=10)
    payloads = [
        {
            "request_id": str(i),
            "events": [
                {"neuron_id": int(n), "time_bin": int(t), "value": int(w[t, n])}
                for t, n in zip(*np.nonzero(w), strict=True)
            ],
        }
        for i, w in enumerate(windows)
    ]
    for p in payloads:
        worker.validate_events(p["events"])
    served = [r["behavior"] for r in worker.infer(payloads)]
    worker.shutdown()
    with torch.no_grad():
        x = torch.from_numpy(np.stack([rebin(w, 10) for w in windows]).astype(np.float32))
        expected = gru(x)[:, -1] if one_way else gru(x)
    torch.testing.assert_close(torch.tensor(served), expected, atol=1e-6, rtol=0)


def _recording(n_trials: int = 12, length: int = 400) -> SessionData:
    rng = np.random.default_rng(1)
    total = n_trials * length
    spans = np.stack([np.arange(n_trials) * length, np.arange(1, n_trials + 1) * length], axis=1)
    splits = np.array(["train"] * n_trials)
    splits[[3, 8]] = "val"
    return SessionData(
        "s",
        rng.poisson(0.3, (total, 4)).astype(np.int32),
        rng.normal(size=(total, 2)).astype(np.float32),
        0,
        spans,
        splits,
        spans[:, 0] + 200,
    )


def test_added_future_keeps_targets_and_never_touches_another_split() -> None:
    script = load_script("screen_poyo_order")
    s = _recording()
    common = {"holdout_frac": 0.2, "holdout_seed": 0}
    train = NLBDataset([s], "train", 5, 600, 50, 8, **common)
    length = (600 + 400) // 5
    clean, _ = training_segments(s, length, **common)
    out = script.with_future(train, 400, clean)

    held = {k for _, k in NLBDataset([s], "holdout", 5, 600, 50, 8, **common).trial_ids} | {3, 8}
    assert held and 0 < len(out) < len(train)
    for (_, start, end), target, (_, trial) in zip(
        out.windows, out.targets_normalized, out.trial_ids, strict=True
    ):
        bins = range(start, end)
        assert not {b // 400 for b in bins} & held
        i = train.windows.index((0, start, end - 80))
        np.testing.assert_array_equal(target, train.targets_normalized[i])
        assert trial == (end - 80 - 1) // 400
    assert out.window_counts(0).shape == (length, 4)

    holdout = NLBDataset([s], "holdout", 5, 600, 50, 8, **common)
    longer = script.with_future(holdout, 400, None)
    np.testing.assert_array_equal(longer.targets_normalized, holdout.targets_normalized)


def test_hand_paths_add_up_and_rank_from_good_to_bad() -> None:
    script = load_script("eval_hand_paths")
    velocity = np.zeros((1, 4, 2))
    velocity[0, :, 0] = [100, 200, 0, -100]  # mm/s in 5 ms bins
    np.testing.assert_allclose(script.paths_mm(velocity)[0, :, 0], [0, 0.5, 1.5, 1.5, 1.0])
    error = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    assert [error[i] for i in script.rank_trials(error, (0, 50, 100))] == [1.0, 3.0, 5.0]
