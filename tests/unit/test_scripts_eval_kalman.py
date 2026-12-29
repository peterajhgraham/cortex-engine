"""scripts/eval_kalman.py: training steps, causality and history of both Kalman rows."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from cortex.data.nlb import NLBDataset, SessionData, rebin
from cortex.training.eval import r2_score
from tests.unit._scripts import load_script

N_TRIALS, TRIAL, GAP = 14, 400, 13  # trial starts fall on every phase of a step


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    torch.set_num_threads(1)
    return load_script("eval_kalman")


def _session() -> tuple[SessionData, np.ndarray]:
    """Smooth velocity driving Poisson counts of 12 units; the last three trials are val."""
    rng = np.random.default_rng(0)
    starts = np.arange(N_TRIALS) * (TRIAL + GAP)
    T = int(starts[-1] + TRIAL)
    vel = np.empty((T, 2))
    vel[0] = 0
    for t in range(1, T):
        vel[t] = 0.98 * vel[t - 1] + 0.2 * rng.normal(size=2)
    rate = np.clip(0.4 + vel @ rng.normal(size=(2, 12)) * 0.25, 0.01, None)
    pos = np.cumsum(vel, axis=0)
    spans = np.stack([starts, starts + TRIAL], axis=1)
    vel[np.isin(np.arange(T), [i for a, b in spans for i in range(a, b)], invert=True)] = np.nan
    session = SessionData(
        "synthetic",
        rng.poisson(rate).astype(np.int32),
        vel.astype(np.float32),
        neuron_id_offset=0,
        trial_spans=spans,
        trial_splits=np.array(["train"] * (N_TRIALS - 3) + ["val"] * 3),
        trial_onsets=starts + 250,
    )
    return session, pos


def _val(session: SessionData, per_bin: bool = False) -> NLBDataset:
    offsets = list(range(-250, 450, 5)) if per_bin else None
    return NLBDataset([session], "val", 5, 600, 50, 512, target_offsets_ms=offsets)


def test_training_steps_end_at_their_state_and_stay_in_train_trials(script: ModuleType) -> None:
    session, pos = _session()
    kin = np.hstack([session.behavior, pos]).astype(np.float32)
    train = np.zeros(len(kin), dtype=bool)
    train[slice(*session.trial_spans[1])] = True  # type: ignore[index]
    a = int(session.trial_spans[1, 0])  # type: ignore[index]
    setting = script.Setting(bin_ms=20, state="vpa")
    pairs = list(script.training_sequences(session, kin, setting, train))
    assert len(pairs) == 4  # one per 5 ms phase
    assert sum(len(x) for x, _ in pairs) == TRIAL - 4
    for phase, (x, z) in enumerate(pairs):
        for k in (0, 5):
            last = a + 4 + phase + 4 * k
            np.testing.assert_array_equal(x[k, :4], kin[last])
            np.testing.assert_array_equal(x[k, 4:], kin[last, :2] - kin[last - 4, :2])
            np.testing.assert_array_equal(z[k], session.bin_counts[last - 3 : last + 1].sum(0))


@pytest.mark.parametrize("per_bin", [False, True])
@pytest.mark.parametrize("how", ["predict_windows", "predict_from_trial_start"])
def test_no_future_spike_changes_an_output(script: ModuleType, how: str, per_bin: bool) -> None:
    session, pos = _session()
    ds = _val(session, per_bin)
    setting = script.Setting(bin_ms=20, state="vp", lag_ms=40, sqrt_counts=True, shrinkage=0.5)
    model = script.fit(session, pos, setting, ds, holdout_frac=0.0)
    run: Callable[..., torch.Tensor] = getattr(script, how)
    before = run(model, ds, setting)
    if not per_bin:  # a real fit; the per-bin targets here span too little of the velocity to tell
        assert r2_score(torch.from_numpy(ds.targets_normalized), before) > 0.5
    ends = np.array([e for _, _, e in ds.windows])
    cut = int(ends[len(ends) // 2])
    counts = session.bin_counts.copy()
    counts[cut:] += 3
    after = run(model, _val(replace(session, bin_counts=counts), per_bin), setting)
    past = torch.from_numpy(ends <= cut)
    assert torch.equal(before[past], after[past])
    assert not torch.isclose(before[~past], after[~past]).all(dim=1).any()


@pytest.mark.parametrize("bin_ms", [20, 50])
def test_a_run_from_the_trial_start_has_at_least_a_window_of_history(
    script: ModuleType, bin_ms: int
) -> None:
    session, pos = _session()
    ds, f = _val(session, per_bin=False), bin_ms // 5
    setting = script.Setting(bin_ms=bin_ms, state="v")
    model = script.fit(session, pos, setting, ds, holdout_frac=0.0)
    got = script.predict_from_trial_start(model, ds, setting)
    for i in (0, 7, len(ds) - 1):
        _, start, end = ds.windows[i]
        first = int(session.trial_spans[ds.trial_ids[i][1], 0]) - 120  # type: ignore[index]
        begin = next(b for b in range(first, first - f, -1) if (end - b) % f == 0)
        assert begin <= start
        x = torch.from_numpy(rebin(session.bin_counts[begin:end], f))
        assert torch.allclose(got[i], model(x[None])[0], atol=1e-6)
