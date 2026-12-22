"""Wiener-filter baseline integration test.

The synthetic signal is linearly recoverable from the spike window, so a
correctly fit ridge decoder should achieve high R² on a held-out split.
"""

from __future__ import annotations

import numpy as np
import torch

from cortex.data.nlb import NLBDataset, SessionData
from cortex.training.baselines import WienerFilter, dense_windows
from cortex.training.eval import r2_score


def _linear_session(n_bins: int = 2400, n_units: int = 16, seed: int = 0) -> SessionData:
    rng = np.random.default_rng(seed)
    spikes = rng.poisson(lam=0.4, size=(n_bins, n_units)).astype(np.int32)
    proj = rng.normal(size=(n_units, 2)).astype(np.float32) * 0.1
    behavior = (spikes.astype(np.float32) @ proj).astype(np.float32)
    behavior = behavior + rng.normal(scale=0.01, size=behavior.shape).astype(np.float32)
    return SessionData("synth", spikes, behavior, neuron_id_offset=0)


def _make_split(split: str, sessions: list[SessionData]) -> NLBDataset:
    return NLBDataset(
        split=split,
        bin_size_ms=5,
        window_ms=50,
        stride_ms=25,
        max_neurons=64,
        spike_value_buckets=8,
        sessions=sessions,
    )


def test_wiener_filter_recovers_linear_signal() -> None:
    sessions = [_linear_session(seed=10)]
    X, Y = dense_windows(_make_split("train", sessions))
    X_val, Y_val = dense_windows(_make_split("val", sessions))
    model = WienerFilter(X[0].numel(), behavior_dim=2, alpha=1e-2)
    model.fit_closed_form(X.flatten(1), Y)
    with torch.no_grad():
        r2 = r2_score(Y_val, model(X_val.flatten(1)))
    assert r2 > 0.5, f"Wiener failed to recover linear signal: R²={r2}"


def test_wiener_filter_module_shape_check() -> None:
    m = WienerFilter(n_features=20, behavior_dim=2)
    x = torch.zeros(4, 20)
    assert m(x).shape == (4, 2)


def test_wiener_fits_intercept() -> None:
    # Target = constant offset + linear term; features strictly positive.
    rng = np.random.default_rng(0)
    X = torch.from_numpy(rng.uniform(1.0, 2.0, size=(500, 5)).astype(np.float32))
    w = torch.tensor([[0.5, -1.0], [0.2, 0.3], [0.0, 0.0], [1.0, 0.1], [-0.4, 0.2]])
    Y = X @ w + torch.tensor([10.0, -7.0])
    m = WienerFilter(n_features=5, behavior_dim=2, alpha=1e-6)
    m.fit_closed_form(X, Y)
    assert torch.allclose(m(X), Y, atol=1e-2)
    assert torch.allclose(m.linear.bias, torch.tensor([10.0, -7.0]), atol=1e-1)


def test_history_features_layout() -> None:
    from cortex.training.baselines import history_features

    counts = np.arange(12 * 3).reshape(12, 3)  # T=12, N=3
    f = history_features(counts, n_history_bins=4)
    assert f.shape == (12,)
    # chunk 0 = rows 0..2, mean over time per neuron
    np.testing.assert_allclose(f[:3], counts[:3].mean(axis=0))
    np.testing.assert_allclose(f[-3:], counts[9:].mean(axis=0))
    np.testing.assert_allclose(history_features(counts, 1), counts.mean(axis=0))


def test_history_features_rejects_non_divisor() -> None:
    import pytest

    from cortex.training.baselines import history_features

    with pytest.raises(ValueError):
        history_features(np.zeros((10, 2)), n_history_bins=3)


def test_history_features_capture_timing_that_mean_rate_misses() -> None:
    # Target depends on WHEN the neuron fires (early vs late), not how often.
    from cortex.training.baselines import history_features, ridge_cv

    rng = np.random.default_rng(1)
    n, T = 600, 20
    early = rng.random(n) < 0.5
    windows = np.zeros((n, T, 1), dtype=np.int32)
    windows[early, :10, 0] = 1
    windows[~early, 10:, 0] = 1
    y = torch.from_numpy(np.where(early, 1.0, -1.0).astype(np.float32))[:, None]
    for n_hist, should_work in ((1, False), (2, True)):
        X = torch.from_numpy(np.stack([history_features(w, n_hist) for w in windows]))
        best, scores = ridge_cv(X, y, alphas=[1e-3, 1.0])
        assert (scores[best] > 0.9) is should_work, (n_hist, scores)


def test_ridge_cv_group_folds_keep_groups_together() -> None:
    from cortex.training.baselines import ridge_cv

    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 5)  # 40 "trials", 5 overlapping windows each
    X = torch.from_numpy(rng.normal(size=(200, 3)).astype(np.float32))
    Y = X[:, :2] + 0.1 * torch.from_numpy(rng.normal(size=(200, 2)).astype(np.float32))
    mask = np.tile([False, False, True, False, False], 40)  # score one window per trial
    best, scores = ridge_cv(X, Y, alphas=[1e-3, 1.0], groups=groups, score_mask=mask)
    assert set(scores) == {1e-3, 1.0} and scores[best] > 0.8
