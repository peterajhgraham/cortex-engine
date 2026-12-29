"""Unit tests for training loop helpers and a CPU smoke test of the loop."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from cortex.data.nlb import NLBDataset, SessionData, collate_events
from cortex.models import CortexConfig, CortexModel
from cortex.models.config import CORTEX_XS
from cortex.training.train import (
    TrainState,
    build_optimizer,
    build_scheduler,
    compute_loss,
    run_training_loop,
)

# ── LR schedule ────────────────────────────────────────────────────────────────


def test_lr_schedule_warmup_then_cosine() -> None:
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0)
    sched = build_scheduler(opt, warmup_steps=10, max_steps=100)

    lrs = []
    for _ in range(100):
        opt.step()
        lrs.append(sched.get_last_lr()[0])
        sched.step()

    # Step 0 multiplier = 1/10, step 9 multiplier = 1.0 (peak), then cosine decay to 0.
    assert lrs[0] == pytest.approx(0.1, abs=1e-6)
    assert lrs[9] == pytest.approx(1.0, abs=1e-6)
    # Rough monotone decay after warmup.
    assert lrs[-1] == pytest.approx(0.0, abs=1e-3)
    assert all(lrs[i] >= lrs[i + 1] - 1e-9 for i in range(10, 99))


def test_lr_schedule_zero_warmup_clamped() -> None:
    model = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0)
    sched = build_scheduler(opt, warmup_steps=0, max_steps=10)
    assert math.isfinite(sched.get_last_lr()[0])


# ── Optimizer ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ["cortex_xs", "cortex_s", "cortex_m"])
def test_hydra_configs_build_a_model_config(name: str) -> None:
    """Every key in configs/model is a CortexConfig field (unknown ones are rejected),
    and the data config's neuron table follows the model's."""
    from hydra import compose, initialize_config_dir

    configs = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base="1.3"):
        cfg = compose(config_name=name, overrides=["model.per_dim_readout=true"])
    config = CortexConfig(**OmegaConf.to_container(cfg.model, resolve=True))  # type: ignore[arg-type]
    assert config.per_dim_readout
    assert cfg.data.max_neurons == config.max_neurons


def test_build_optimizer_uses_config_values() -> None:
    cfg = OmegaConf.create(
        {"lr": 1e-3, "weight_decay": 0.05, "betas": [0.9, 0.999]},
    )
    model = torch.nn.Linear(8, 4)
    opt = build_optimizer(model, cfg)  # type: ignore[arg-type]
    g = opt.param_groups[0]
    assert g["lr"] == pytest.approx(1e-3)
    assert g["weight_decay"] == pytest.approx(0.05)
    assert tuple(g["betas"]) == (0.9, 0.999)


# ── Loss ───────────────────────────────────────────────────────────────────────


def _synthetic_batch(seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    e = 64
    return {
        "neuron_ids": torch.randint(0, CORTEX_XS.max_neurons, (e,), generator=g),
        "time_bins": torch.randint(0, CORTEX_XS.max_time_bins, (e,), generator=g),
        "values": torch.randint(0, CORTEX_XS.spike_value_buckets, (e,), generator=g),
        "batch_indices": torch.randint(0, 4, (e,), generator=g).sort().values,
        "behavior": torch.randn(4, CORTEX_XS.behavior_dim, generator=g),
    }


def test_compute_loss_returns_finite_loss_and_components() -> None:
    model = CortexModel(CORTEX_XS)
    batch = _synthetic_batch()
    loss, components = compute_loss(model, batch, behavior_weight=1.0, masked_spike_weight=0.0)
    assert torch.isfinite(loss)
    assert "behavior_loss" in components
    # Without the masked-spike head (off by default), the weight has no effect.
    _, components2 = compute_loss(model, batch, behavior_weight=1.0, masked_spike_weight=0.1)
    assert "masked_spike_loss" not in components2


def test_compute_loss_backprop_updates_params() -> None:
    model = CortexModel(CORTEX_XS)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    batch = _synthetic_batch(seed=7)
    before = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    loss, _ = compute_loss(model, batch, behavior_weight=1.0, masked_spike_weight=0.0)
    loss.backward()
    optimizer.step()

    moved = sum(
        not torch.equal(before[k], v.detach()) for k, v in model.named_parameters() if k in before
    )
    # At least the behavior head and tokenizer (both touched in forward) must update.
    assert moved >= 2


# ── Training loop smoke ────────────────────────────────────────────────────────


def _make_loop_dataset(seed: int = 0) -> NLBDataset:
    rng = np.random.default_rng(seed)
    bin_counts = rng.poisson(lam=0.3, size=(400, 32)).astype(np.int32)
    t = np.arange(400, dtype=np.float32) / 399.0
    behavior = np.stack([np.sin(t * 6.28), np.cos(t * 6.28)], axis=1).astype(np.float32)
    session = SessionData(
        session_id="loop-synth",
        bin_counts=bin_counts,
        behavior=behavior,
        neuron_id_offset=0,
    )
    return NLBDataset(
        split="train",
        bin_size_ms=5,
        window_ms=100,
        stride_ms=50,
        max_neurons=CORTEX_XS.max_neurons,
        spike_value_buckets=CORTEX_XS.spike_value_buckets,
        sessions=[session],
    )


def test_training_loop_smoke_runs_to_max_steps(tmp_path: Path) -> None:
    """End-to-end: 5 training steps on synthetic data, no eval, no W&B."""
    cfg = OmegaConf.create(
        {
            "training": {
                "grad_accum_steps": 1,
                "max_steps": 5,
                "behavior_loss_weight": 1.0,
                "masked_spike_loss_weight": 0.0,
                "grad_clip": 1.0,
                "eval_every": 10_000,
                "checkpoint_every": 10_000,
            }
        }
    )

    ds = _make_loop_dataset()
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_events)

    model = CortexModel(CORTEX_XS)
    optimizer = build_optimizer(
        model, OmegaConf.create({"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.95]})
    )
    scheduler = build_scheduler(optimizer, warmup_steps=2, max_steps=5)
    state = TrainState(step=0, epoch=0, best_holdout_r2=float("-inf"))

    run_training_loop(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=loader,
        val_loader=loader,  # unused: eval_every is huge
        cfg=cfg,  # type: ignore[arg-type]
        state=state,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path,
        wandb_run=None,
    )

    assert state.step == 5
    # A final checkpoint always lands at checkpoint_dir/final.
    assert (tmp_path / "final" / "checkpoint.pt").exists()


def test_training_loop_loss_decreases_on_overfit(tmp_path: Path) -> None:
    """Sanity: a tiny model overfitting a tiny dataset reduces training loss."""
    cfg = OmegaConf.create(
        {
            "training": {
                "grad_accum_steps": 1,
                "max_steps": 400,
                "behavior_loss_weight": 1.0,
                "masked_spike_loss_weight": 0.0,
                "grad_clip": 1.0,
                "eval_every": 10_000,
                "checkpoint_every": 10_000,
            }
        }
    )

    # Reduce the model further so 400 steps on CPU is fast.
    torch.manual_seed(0)
    tiny = CortexConfig(
        hidden_dim=64,
        num_layers=2,
        num_heads=2,
        num_latents=16,
        latent_dim=64,
        cross_attn_heads=2,
        max_neurons=256,
        max_time_bins=512,
        behavior_dim=2,
    )
    model = CortexModel(tiny)
    optimizer = build_optimizer(
        model, OmegaConf.create({"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.95]})
    )
    scheduler = build_scheduler(optimizer, warmup_steps=5, max_steps=400)

    # Spike rates follow the velocity, so the windows are learnable.
    rng = np.random.default_rng(9)
    t = np.arange(400, dtype=np.float32) / 399.0
    behavior = np.stack([np.sin(t * 6.28), np.cos(t * 6.28)], axis=1).astype(np.float32)
    rates = 0.5 + 0.45 * np.repeat(behavior, 16, axis=1)
    session = SessionData("learnable", rng.poisson(rates).astype(np.int32), behavior, 0)
    ds = NLBDataset([session], "train", 5, 100, 50, CORTEX_XS.max_neurons)
    loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_events)

    def train_set_loss() -> float:  # over every training window, not one batch
        losses = [
            compute_loss(model, b, behavior_weight=1.0, masked_spike_weight=0.0)[0].item()
            for b in loader
        ]
        return float(np.mean(losses))

    initial_loss = train_set_loss()

    state = TrainState(step=0, epoch=0, best_holdout_r2=float("-inf"))
    run_training_loop(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=loader,
        val_loader=loader,
        cfg=cfg,  # type: ignore[arg-type]
        state=state,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path,
        wandb_run=None,
    )

    assert train_set_loss() < 0.5 * initial_loss


def test_grad_accumulation_counts_optimizer_steps(tmp_path: Path) -> None:
    """max_steps counts optimizer steps, so the LR schedule (built for max_steps)
    runs to completion; each step consumes grad_accum_steps micro-batches."""
    accum, max_steps = 3, 4
    cfg = OmegaConf.create(
        {
            "training": {
                "grad_accum_steps": accum,
                "max_steps": max_steps,
                "behavior_loss_weight": 1.0,
                "masked_spike_loss_weight": 0.0,
                "grad_clip": 0.0,
                "eval_every": 10_000,
                "checkpoint_every": 10_000,
            }
        }
    )
    ds = _make_loop_dataset()
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate_events)
    model = CortexModel(CORTEX_XS)
    optimizer = build_optimizer(
        model, OmegaConf.create({"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.95]})
    )
    scheduler = build_scheduler(optimizer, warmup_steps=0, max_steps=max_steps)

    n_forward = 0
    real_forward = model.forward

    def counting_forward(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal n_forward
        n_forward += model.training  # the loop also evaluates once, at the last step
        return real_forward(*args, **kwargs)

    model.forward = counting_forward  # type: ignore[method-assign]
    state = TrainState(step=0, epoch=0, best_holdout_r2=float("-inf"))
    run_training_loop(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=loader,
        val_loader=loader,
        cfg=cfg,  # type: ignore[arg-type]
        state=state,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path,
        wandb_run=None,
    )
    assert state.step == max_steps
    assert n_forward == accum * max_steps
    assert scheduler.get_last_lr()[0] == pytest.approx(0.0, abs=1e-12)  # cosine reached its end


def test_drop_events_keeps_every_element_and_targets() -> None:
    from cortex.training.train import drop_events

    g = torch.Generator().manual_seed(0)
    bidx = torch.tensor([0] * 50 + [1] * 2 + [2] * 50)
    batch = {
        "neuron_ids": torch.arange(102),
        "time_bins": torch.arange(102),
        "values": torch.ones(102, dtype=torch.long),
        "batch_indices": bidx,
        "behavior": torch.randn(3, 2),
    }
    out = drop_events(batch, p=0.99, generator=g)
    assert torch.equal(out["behavior"], batch["behavior"])
    assert torch.equal(torch.unique(out["batch_indices"]), torch.tensor([0, 1, 2]))
    lens = {k: len(v) for k, v in out.items() if k != "behavior"}
    assert len(set(lens.values())) == 1 and lens["neuron_ids"] < 102
    assert drop_events(batch, p=0.0) is batch


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="no accelerator"
)
def test_masking_draws_from_a_cpu_generator_on_an_accelerator() -> None:
    """The scripts seed CPU generators while batches sit on the accelerator; the
    draws must work there and match the same draws made on CPU."""
    from cortex.training.train import drop_events, mask_spikes

    device = torch.device("cuda" if torch.cuda.is_available() else "mps")
    bidx = torch.arange(200) // 50
    batch = {
        "neuron_ids": torch.arange(200) % 37,
        "time_bins": torch.arange(200) % 12,
        "values": torch.ones(200, dtype=torch.long),
        "batch_indices": bidx,
        "behavior": torch.zeros(4, 2),
    }
    on_device = {k: v.to(device) for k, v in batch.items()}
    for fn in (lambda b, g: drop_events(b, 0.3, g), lambda b, g: mask_spikes(b, 0.3, g)[0]):
        ref = fn(batch, torch.Generator().manual_seed(0))
        out = fn(on_device, torch.Generator().manual_seed(0))
        for k, v in ref.items():
            assert torch.equal(out[k].cpu(), v), k


def test_mask_spikes_queries_and_targets() -> None:
    from cortex.training.train import mask_spikes

    g = torch.Generator().manual_seed(0)
    n = torch.randint(0, 20, (300,), generator=g)
    t = torch.randint(0, 50, (300,), generator=g)
    b = torch.arange(3).repeat_interleave(100)
    v = torch.randint(1, 8, (300,), generator=g)
    batch = {
        "neuron_ids": n,
        "time_bins": t,
        "values": v,
        "batch_indices": b,
        "behavior": torch.zeros(3, 2),
    }
    visible, (qn, qt, qb), targets = mask_spikes(batch, frac=0.3, generator=g)

    n_hidden = 300 - len(visible["neuron_ids"])
    assert 60 < n_hidden < 120
    assert torch.all(qb[1:] >= qb[:-1])  # batch-sorted
    assert (targets > 0).sum() == n_hidden  # hidden events keep their value bucket
    events = set(zip(b.tolist(), n.tolist(), t.tolist(), strict=True))
    for bi, ni, ti, y in zip(qb.tolist(), qn.tolist(), qt.tolist(), targets.tolist(), strict=True):
        assert ((bi, ni, ti) in events) == (y > 0)  # empty queries really are empty


def test_mask_spikes_empty_queries_stay_in_their_session() -> None:
    """With unit_range, an empty query never names another session's unit."""
    from cortex.training.train import mask_spikes

    g = torch.Generator().manual_seed(1)
    ranges = torch.tensor([[0, 10], [10, 40], [40, 45]])
    b = torch.arange(3).repeat_interleave(100)
    n = torch.cat([torch.randint(int(lo), int(hi), (100,), generator=g) for lo, hi in ranges])
    batch = {
        "neuron_ids": n,
        "time_bins": torch.randint(0, 12, (300,), generator=g),
        "values": torch.randint(1, 8, (300,), generator=g),
        "batch_indices": b,
        "behavior": torch.zeros(3, 2),
        "unit_range": ranges,
    }
    _, (qn, _, qb), targets = mask_spikes(batch, frac=0.3, generator=g)
    empty = targets == 0
    assert empty.any()
    lo, hi = ranges[qb].unbind(-1)
    assert torch.all((qn >= lo) & (qn < hi))


def test_behavior_mask_drops_unlabelled_windows_from_the_loss() -> None:
    from cortex.models import CortexModel
    from cortex.models.config import CORTEX_XS
    from cortex.training.train import compute_loss

    torch.manual_seed(0)
    model = CortexModel(CORTEX_XS.model_copy(update={"max_neurons": 32}))
    g = torch.Generator().manual_seed(0)
    batch = {
        "neuron_ids": torch.randint(0, 32, (60,), generator=g),
        "time_bins": torch.randint(0, 12, (60,), generator=g),
        "values": torch.randint(1, 8, (60,), generator=g),
        "batch_indices": torch.arange(3).repeat_interleave(20),
        "behavior": torch.tensor([[1.0, 1.0], [1e6, 1e6], [0.0, 0.0]]),
        "behavior_mask": torch.tensor([True, False, True]),
    }
    loss, _ = compute_loss(model, batch, behavior_weight=1.0, masked_spike_weight=0.0)
    assert loss.item() < 100  # the 1e6 target of the unlabelled window is ignored


def test_step_targets_train_every_labelled_step_and_no_other() -> None:
    config = CORTEX_XS.model_copy(
        update={
            "rate_path": "only",
            "max_time_bins": 6,
            "causal": True,
            "last_step_readout": True,
            "num_layers": 1,
        }
    )
    model = CortexModel(config)
    batch = _synthetic_batch()
    batch["time_bins"] = batch["time_bins"] % 6
    b = len(batch["behavior"])
    batch["step_behavior"] = torch.randn(b, 6, 2)
    batch["step_mask"] = torch.rand(b, 6) > 0.4
    kwargs = {"behavior_weight": 1.0, "masked_spike_weight": 0.0}
    loss, _ = compute_loss(model, batch, **kwargs)
    out = model(
        *(batch[k] for k in ("neuron_ids", "time_bins", "values", "batch_indices")), steps=True
    )
    keep = batch["step_mask"]
    want = (out["behavior_steps"] - batch["step_behavior"])[keep].pow(2).mean()
    torch.testing.assert_close(loss, want)
    batch["step_behavior"][~keep] = 1e6  # an unlabelled step carries no loss
    torch.testing.assert_close(compute_loss(model, batch, **kwargs)[0], loss)


def test_masked_spike_pretraining_step_reduces_loss() -> None:
    torch.manual_seed(0)
    config = CORTEX_XS.model_copy(update={"use_masked_spike_head": True, "num_layers": 1})
    model = CortexModel(config)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = _synthetic_batch()
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(30):
        loss, parts = compute_loss(
            model, batch, behavior_weight=0.0, masked_spike_weight=1.0, generator=g
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(parts["masked_spike_loss"].item())
    assert "behavior_loss" not in parts
    assert np.mean(losses[-5:]) < np.mean(losses[:5])


def test_masked_spike_head_beats_the_bucket_marginal() -> None:
    """Regression: without a query residual the head could only output a mix of
    latent values and stalled at the target marginal's entropy, even when asked
    to memorise one fixed batch and mask."""
    from cortex.training.train import mask_spikes

    torch.manual_seed(0)
    g = torch.Generator().manual_seed(1)
    e = 600
    batch = {
        "neuron_ids": torch.randint(0, 64, (e,), generator=g),
        "time_bins": torch.randint(0, 120, (e,), generator=g),
        "values": torch.randint(1, CORTEX_XS.spike_value_buckets, (e,), generator=g),
        "batch_indices": torch.randint(0, 4, (e,), generator=g).sort().values,
        "behavior": torch.zeros(4, CORTEX_XS.behavior_dim),
    }
    config = CORTEX_XS.model_copy(update={"use_masked_spike_head": True, "num_layers": 1})
    model = CortexModel(config)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(60):
        g.manual_seed(0)  # same mask every step
        loss, parts = compute_loss(
            model, batch, behavior_weight=0.0, masked_spike_weight=1.0, generator=g
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, _, targets = mask_spikes(batch, frac=0.15, generator=g.manual_seed(0))
    p = torch.bincount(targets).float() / len(targets)
    marginal_entropy = float(-(p[p > 0] * p[p > 0].log()).sum())
    assert parts["masked_spike_loss"].item() < 0.7 * marginal_entropy


# ── Checkpoint selection ───────────────────────────────────────────────────────


def _selection_run(
    monkeypatch: pytest.MonkeyPatch,
    holdout_r2: list[float] | None,
    val_r2: list[float] | None,
) -> tuple[Any, list[dict[str, torch.Tensor]]]:
    """Train 3 evals' worth of steps with scripted holdout / val R²; returns
    (TrainResult, the model's state at each eval). val_r2=None passes no val loader."""
    from cortex.training import train as train_mod
    from cortex.training.eval import EvalResults

    ds = _make_loop_dataset()
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_events)
    holdout = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_events)
    val = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_events)
    snapshots: list[dict[str, torch.Tensor]] = []
    scores = {"holdout": iter(holdout_r2 or []), "val": iter(val_r2 or [])}
    snapshot_on = "val" if val_r2 is not None else "holdout"

    def scripted(model: torch.nn.Module, data: Any, device: torch.device) -> EvalResults:
        kind = "holdout" if data is holdout else "val"
        if kind == snapshot_on:
            snapshots.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        return EvalResults(r2_velocity=next(scores[kind]), mse_velocity=0.0, n_samples=1)

    monkeypatch.setattr(train_mod, "evaluate", scripted)
    cfg = OmegaConf.create(
        {
            "training": {
                "grad_accum_steps": 1,
                "max_steps": 6,
                "behavior_loss_weight": 1.0,
                "masked_spike_loss_weight": 0.0,
                "grad_clip": 1.0,
                "eval_every": 2,
                "checkpoint_every": 0,
            }
        }
    )
    model = CortexModel(CORTEX_XS)
    optimizer = build_optimizer(
        model, OmegaConf.create({"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.95]})
    )
    result = run_training_loop(
        model=model,
        optimizer=optimizer,
        scheduler=build_scheduler(optimizer, warmup_steps=1, max_steps=6),
        train_loader=loader,
        val_loader=val if val_r2 is not None else None,
        cfg=cfg,  # type: ignore[arg-type]
        state=TrainState(step=0, epoch=0, best_holdout_r2=float("-inf")),
        device=torch.device("cpu"),
        checkpoint_dir=None,
        wandb_run=None,
        holdout_loader=holdout if holdout_r2 is not None else None,
        keep_best_state=True,
    )
    return result, snapshots


def test_loop_without_val_selects_on_the_holdout_and_reads_no_val(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # training.score_val=false: the scripted evaluate has no val score to give.
    result, snapshots = _selection_run(monkeypatch, [0.1, 0.5, 0.3], None)
    assert [e["r2_velocity"] for e in result.eval_log] == [None, None, None]
    assert (result.best_step, result.best_holdout_r2) == (4, 0.5)
    assert math.isnan(result.best_val_r2)
    assert result.best_state is not None
    for k, v in snapshots[1].items():
        assert torch.equal(result.best_state[k], v), k


def test_loop_selects_the_step_on_the_holdout_not_val(monkeypatch: pytest.MonkeyPatch) -> None:
    # Val peaks at the first eval and the holdout at the second: the second wins.
    result, snapshots = _selection_run(monkeypatch, [0.1, 0.5, 0.3], [0.9, 0.2, 0.8])
    assert [e["step"] for e in result.eval_log] == [2, 4, 6]
    assert (result.best_step, result.best_holdout_r2, result.best_val_r2) == (4, 0.5, 0.2)
    assert result.best_state is not None
    for k, v in snapshots[1].items():
        assert torch.equal(result.best_state[k], v), k


def test_loop_raises_when_no_step_is_selected(monkeypatch: pytest.MonkeyPatch) -> None:
    nan = float("nan")
    with pytest.raises(RuntimeError, match="no step was selected"):
        _selection_run(monkeypatch, [nan, nan, nan], [0.9, 0.2, 0.8])


def test_loop_without_holdout_keeps_the_last_step(monkeypatch: pytest.MonkeyPatch) -> None:
    result, snapshots = _selection_run(monkeypatch, None, [0.9, 0.2, 0.8])
    assert (result.best_step, result.best_holdout_r2, result.best_val_r2) == (6, None, 0.8)
    assert result.best_state is not None
    for k, v in snapshots[2].items():
        assert torch.equal(result.best_state[k], v), k


@pytest.mark.gpu
def test_bf16_autocast_step_keeps_fp32_weights() -> None:
    """One bf16 autocast step: the forward really runs in bf16, the loss is
    finite, and the parameters stay fp32 (and move)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cfg = OmegaConf.create(
        {
            "training": {
                "grad_accum_steps": 1,
                "max_steps": 1,
                "log_every": 1,
                "behavior_loss_weight": 1.0,
                "masked_spike_loss_weight": 0.0,
                "grad_clip": 1.0,
                "eval_every": 10_000,
                "checkpoint_every": 0,
            }
        }
    )
    device = torch.device("cuda")
    loader = DataLoader(
        _make_loop_dataset(), batch_size=4, shuffle=False, collate_fn=collate_events
    )
    model = CortexModel(CORTEX_XS).to(device)
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    out_dtypes: list[torch.dtype] = []

    def record(m: torch.nn.Module, _inputs: Any, out: torch.Tensor) -> None:
        if m.training:  # the eval after the last step runs in fp32
            out_dtypes.append(out.dtype)

    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            m.register_forward_hook(record)
    optimizer = build_optimizer(
        model, OmegaConf.create({"lr": 1e-3, "weight_decay": 0.0, "betas": [0.9, 0.95]})
    )
    result = run_training_loop(
        model=model,
        optimizer=optimizer,
        scheduler=build_scheduler(optimizer, warmup_steps=0, max_steps=1),
        train_loader=loader,
        val_loader=loader,
        cfg=cfg,  # type: ignore[arg-type]
        state=TrainState(step=0, epoch=0, best_holdout_r2=float("-inf")),
        device=device,
        checkpoint_dir=None,
        wandb_run=None,
        bf16_autocast=True,
    )
    assert out_dtypes and all(d == torch.bfloat16 for d in out_dtypes)
    assert math.isfinite(result.loss_log[0]["loss"])
    for name, p in model.named_parameters():
        assert p.dtype == torch.float32, name
    assert any(not torch.equal(p, before[n]) for n, p in model.named_parameters())
