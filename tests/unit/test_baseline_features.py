"""Dense windows for the baselines: the same windows and targets the dataset gives Cortex."""

from __future__ import annotations

import numpy as np
import torch

from cortex.data.nlb import NLBDataset, SessionData
from cortex.training.baselines import dense_loader, dense_windows


def _linear_session(n_bins: int = 600, n_units: int = 16, seed: int = 0) -> SessionData:
    rng = np.random.default_rng(seed)
    spikes = rng.poisson(lam=0.4, size=(n_bins, n_units)).astype(np.int32)
    proj = rng.normal(size=(n_units, 2)).astype(np.float32) * 0.1
    behavior = (spikes.astype(np.float32) @ proj).astype(np.float32)
    return SessionData("synth", spikes, behavior, neuron_id_offset=0)


def _make_nlb(seed: int) -> NLBDataset:
    return NLBDataset(
        split="train",
        bin_size_ms=5,
        window_ms=50,
        stride_ms=25,
        max_neurons=64,
        spike_value_buckets=8,
        sessions=[_linear_session(seed=seed)],
    )


def test_dense_windows_match_the_dataset_windows_and_targets() -> None:
    nlb = _make_nlb(seed=0)
    X, Y = dense_windows(nlb)
    assert X.shape == (len(nlb), 10, 16) and X.dtype == torch.float32
    for i in (0, len(nlb) - 1):
        np.testing.assert_array_equal(X[i].numpy(), nlb.window_counts(i))
    np.testing.assert_array_equal(Y.numpy(), nlb.targets_normalized)
    np.testing.assert_array_equal(Y[3].numpy(), nlb[3]["behavior"].numpy())


def test_dense_windows_rebin_sums_native_bins() -> None:
    nlb = _make_nlb(seed=1)
    X, _ = dense_windows(nlb, rebin_factor=5)
    assert X.shape[1:] == (2, 16)
    np.testing.assert_array_equal(X[0, 0].numpy(), nlb.window_counts(0)[:5].sum(0))


def test_dense_loader_yields_dense_batches_in_order() -> None:
    X, Y = dense_windows(_make_nlb(seed=0))
    batch = next(iter(dense_loader(X, Y, batch_size=4, shuffle=False)))
    assert torch.equal(batch.features, X[:4]) and torch.equal(batch.behavior, Y[:4])
