"""GRU baseline integration test.

Trains for a handful of epochs on a synthetic linear-recoverable dataset and
verifies the model converges to a finite R² without diverging.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cortex.data.nlb import NLBDataset, SessionData
from cortex.training.baselines import GRUDecoder, dense_loader, dense_windows, train_gru


def _session(seed: int) -> SessionData:
    rng = np.random.default_rng(seed)
    spikes = rng.poisson(lam=0.4, size=(2400, 16)).astype(np.int32)
    proj = rng.normal(size=(16, 2)).astype(np.float32) * 0.1
    behavior = (spikes.astype(np.float32) @ proj).astype(np.float32)
    return SessionData("synth", spikes, behavior, neuron_id_offset=0)


def _split(split: str, sessions: list[SessionData]) -> NLBDataset:
    return NLBDataset(
        split=split,
        bin_size_ms=5,
        window_ms=50,
        stride_ms=25,
        max_neurons=64,
        spike_value_buckets=8,
        sessions=sessions,
    )


def test_gru_baseline_trains_and_reports_finite_r2() -> None:
    sessions = [_session(seed=11)]
    train_loader = dense_loader(*dense_windows(_split("train", sessions)), 16, shuffle=True)
    val_loader = dense_loader(*dense_windows(_split("val", sessions)), 16, shuffle=False)

    model, r2 = train_gru(
        train_loader,
        val_loader,
        n_neurons=16,
        behavior_dim=2,
        hidden_dim=32,
        num_layers=1,
        lr=3e-3,
        epochs=4,
    )
    assert isinstance(model, GRUDecoder)
    assert torch.isfinite(torch.tensor(r2))
    assert r2 > -1.0


def test_gru_decoder_forward_shapes() -> None:
    model = GRUDecoder(n_neurons=16, hidden_dim=32, num_layers=1, behavior_dim=2)
    x = torch.zeros(4, 10, 16)
    assert model(x).shape == (4, 2)


def test_dense_loader_feeds_gru_from_in_memory_windows() -> None:
    import torch

    from cortex.training.baselines import dense_loader, train_gru

    torch.manual_seed(0)
    x = torch.poisson(torch.full((64, 12, 8), 0.5))
    y = x[:, -4:, :2].mean(dim=1)  # target depends on recent activity
    loader = dense_loader(x, y, batch_size=16)
    batch = next(iter(loader))
    assert batch.features.shape == (16, 12, 8) and batch.behavior.shape == (16, 2)
    _, r2 = train_gru(
        loader,
        dense_loader(x, y, 64, shuffle=False),
        n_neurons=8,
        behavior_dim=2,
        hidden_dim=16,
        num_layers=1,
        epochs=30,
    )
    assert r2 > 0.5


def test_fit_on_holdout_returns_the_best_holdout_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    from cortex.training import baselines

    sessions = [_session(seed=3)]
    train_loader = dense_loader(*dense_windows(_split("train", sessions)), 16, shuffle=True)
    held_loader = dense_loader(*dense_windows(_split("val", sessions)), 16, shuffle=False)
    scores, states = iter([0.2, 0.6, 0.4]), []
    real_r2 = baselines.r2_score

    def scripted_r2(y: torch.Tensor, p: torch.Tensor) -> float:
        states.append({k: v.clone() for k, v in model.state_dict().items()})
        real_r2(y, p)
        return next(scores)

    monkeypatch.setattr(baselines, "r2_score", scripted_r2)
    model = GRUDecoder(n_neurons=16, hidden_dim=8, num_layers=1, behavior_dim=2)
    out, epoch, r2 = baselines.fit_on_holdout(model, train_loader, held_loader, 3e-3, 3)
    assert (epoch, r2) == (2, 0.6)
    for k, v in out.state_dict().items():
        assert torch.equal(v, states[1][k]), k
