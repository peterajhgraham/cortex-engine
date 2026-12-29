"""GRU baseline integration test.

Trains for a handful of epochs on a synthetic linear-recoverable dataset and
verifies the model converges to a finite R² without diverging.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cortex.data.nlb import NLBDataset, SessionData
from cortex.training.baselines import (
    BlockGRU,
    CausalGRU,
    GRUDecoder,
    LastStep,
    StreamingSegments,
    dense_loader,
    dense_windows,
    fit_steps_on_holdout,
    train_gru,
)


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


def test_causal_gru_step_outputs_ignore_later_inputs() -> None:
    torch.manual_seed(0)
    model = CausalGRU(6, hidden=8).eval()
    x = torch.poisson(torch.full((3, 10, 6), 0.5))
    later = x.clone()
    later[:, 5:] = torch.poisson(torch.full((3, 5, 6), 2.0))
    with torch.no_grad():
        a, b = model(x), model(later)
    assert torch.equal(a[:, :5], b[:, :5])
    assert not torch.equal(a[:, 5:], b[:, 5:])
    assert torch.equal(LastStep(model)(x), a[:, -1])


def _trial_session() -> SessionData:
    """Eight 300-bin trials (the second one val) separated by 20-bin gaps."""
    rng = np.random.default_rng(0)
    starts = np.arange(8) * 320
    T = int(starts[-1] + 320)
    behavior = rng.normal(size=(T, 2)).astype(np.float32)
    behavior[5, :] = np.nan  # an unlabelled bin
    return SessionData(
        "trials",
        rng.poisson(0.5, size=(T, 4)).astype(np.int32),
        behavior,
        neuron_id_offset=0,
        trial_spans=np.stack([starts, starts + 300], axis=1),
        trial_splits=np.array(["train", "val"] + ["train"] * 6),
    )


def test_streaming_segments_target_each_steps_last_bin() -> None:
    session = _trial_session()
    mean, std = np.array([0.5, -0.5], np.float32), np.array([2.0, 4.0], np.float32)
    seg = StreamingSegments.from_session(session, mean, std, 6, 10, 0.25, 0)
    x, y, ok = seg.sample(np.random.default_rng(0), 16)
    starts = np.random.default_rng(0).choice(seg.starts, size=16)  # the same draw
    assert x.shape == (16, 6, 4) and y.shape == ok.shape == (16, 6, 2)
    for b, s in enumerate(starts):
        counts = session.bin_counts[s : s + 60].reshape(6, 10, 4).sum(1)
        np.testing.assert_array_equal(x[b].numpy(), counts)
        last = s + np.arange(6) * 10 + 9
        expected = (session.behavior[last] - mean) / std
        m = ok[b].numpy()
        np.testing.assert_allclose(y[b].numpy()[m], expected[m], rtol=1e-6)
        assert np.array_equal(m, seg.target_ok[last])
    spans = session.trial_spans
    assert spans is not None
    assert not seg.target_ok[spans[1, 0] : spans[1, 1]].any()  # val trial: never a target
    assert not seg.target_ok[5].any() and not seg.target_ok[300:320].any()  # NaN bin, gap


def test_fit_steps_on_holdout_keeps_the_best_eval_and_masks_the_loss() -> None:
    torch.manual_seed(0)
    x = torch.poisson(torch.full((8, 5, 4), 0.5))
    y = torch.randn(8, 5, 2)
    ok = torch.rand(8, 5, 2) > 0.3
    scores, states = iter([0.2, 0.6, 0.4]), []
    model = CausalGRU(4, hidden=8)

    def score(m: CausalGRU) -> float:
        states.append({k: v.clone() for k, v in m.state_dict().items()})
        return next(scores)

    out, step, r2, curve = fit_steps_on_holdout(model, lambda: (x, y, ok), score, 1e-2, 6, 2)
    assert (step, r2, curve) == (4, 0.6, [0.2, 0.6, 0.4])
    for k, v in out.state_dict().items():
        assert torch.equal(v, states[1][k]), k

    # Masked targets carry no loss: changing them leaves training unchanged.
    def train(targets: torch.Tensor) -> list[torch.Tensor]:
        torch.manual_seed(1)
        m = CausalGRU(4, hidden=8)
        m, *_ = fit_steps_on_holdout(m, lambda: (x, targets, ok), lambda _: 0.0, 1e-2, 3, 3)
        return list(m.parameters())

    moved = torch.where(ok, y, torch.full_like(y, 1e3))
    for a, b in zip(train(y), train(moved), strict=True):
        assert torch.equal(a, b)


def test_fit_steps_on_holdout_schedule_scales_the_updates() -> None:
    """A schedule that drops to 0 after step 2 freezes the weights from there on."""
    torch.manual_seed(0)
    x, y = torch.poisson(torch.full((8, 5, 4), 0.5)), torch.randn(8, 5, 2)
    states = []

    def score(m: CausalGRU) -> float:
        states.append(m.head.weight.detach().clone())
        return 0.0

    fit_steps_on_holdout(
        CausalGRU(4, hidden=8),
        lambda: (x, y, None),
        score,
        1e-2,
        4,
        1,
        make_scheduler=lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lambda s: float(s < 2)),
    )
    assert not torch.equal(states[0], states[1])
    assert torch.equal(states[1], states[2]) and torch.equal(states[2], states[3])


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


def test_block_gru_step_outputs_ignore_later_inputs() -> None:
    torch.manual_seed(0)
    model = BlockGRU(6, hidden=8, layers=2).eval()
    x = torch.poisson(torch.full((3, 10, 6), 0.5))
    later = x.clone()
    later[:, 5:] += 1
    with torch.no_grad():
        a, b = model(x), model(later)
    torch.testing.assert_close(a[:, :5], b[:, :5])
    assert not torch.allclose(a[:, 5:], b[:, 5:])
