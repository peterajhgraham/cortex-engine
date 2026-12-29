"""scripts/eval_lost_electrodes.py: the draws, what a silent electrode means, and the intervals."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from cortex.data.nlb import EVENT_KEYS, NLBDataset, SessionData, collate_events
from cortex.training.baselines import dense_windows
from tests.unit._scripts import load_script


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    return load_script("eval_lost_electrodes")


def test_losses_add_up_within_a_draw_and_depend_only_on_the_seed(script: ModuleType) -> None:
    electrodes = np.repeat(np.arange(100, 140), 2)  # 40 electrodes, two units each
    shares = (0.05, 0.2, 0.5)
    draws = script.draw_losses(electrodes, shares, 6, seed=0)
    assert draws == script.draw_losses(electrodes, shares, 6, seed=0)
    assert draws != script.draw_losses(electrodes, shares, 6, seed=1)
    for draw in draws:
        assert [len(set(e)) for e in draw] == [2, 8, 20]
        assert set(draw[0]) < set(draw[1]) < set(draw[2]) <= set(electrodes)
    assert len({tuple(d[2]) for d in draws}) == 6


def test_silencing_equals_a_recording_without_those_spikes(script: ModuleType) -> None:
    rng = np.random.default_rng(0)
    session = SessionData(
        "synthetic",
        rng.poisson(0.2, size=(3000, 6)).astype(np.int32),
        rng.normal(size=(3000, 2)).astype(np.float32),
        neuron_id_offset=0,
    )
    units = np.array([1, 4])
    zeroed = session.bin_counts.copy()
    zeroed[:, units] = 0

    def val(s: SessionData) -> NLBDataset:
        return NLBDataset([s], "val", 5, 600, 50, 512, token_bin_ms=50)

    intact = val(session)
    before = dense_windows(intact, 10)[0]
    got, want = script.silence(intact, units), val(replace(session, bin_counts=zeroed))
    for a, b in zip(dense_windows(got, 10), dense_windows(want, 10), strict=True):
        assert torch.equal(a, b)
    ours, ref = (collate_events([ds[i] for i in range(len(ds))]) for ds in (got, want))
    for k in EVENT_KEYS:
        assert torch.equal(ours[k], ref[k])
    assert set(ours["neuron_ids"].tolist()) == {0, 2, 3, 5}
    assert torch.equal(dense_windows(intact, 10)[0], before)  # the original is untouched


def test_intervals_cover_the_draws_and_the_change_of_lead(script: ModuleType) -> None:
    """Cortex C2 loses 0.1 R² or nothing depending on the draw, the rival never does."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=(400, 2)).astype(np.float32)
    trials = np.repeat(np.arange(40), 10)
    target, noise = torch.from_numpy(y), torch.from_numpy(rng.normal(size=y.shape)).float()

    def pred(r2: float) -> torch.Tensor:
        return target + (1 - r2) ** 0.5 * noise

    n_draws = 8
    hit = torch.stack([pred(0.8 if d % 2 else 0.9) for d in range(n_draws)])
    steady = torch.stack([pred(0.7)] * n_draws)
    rows = (script.ek.CORTEX, script.ek.GRU)
    intact = dict(zip(rows, ([pred(0.9)], [pred(0.7)]), strict=True))
    none, lost = script.analyse(
        y, trials, intact, dict(zip(rows, ([hit], [steady]), strict=True)), n_draws, 500
    )
    assert none["models"][script.ek.GRU]["change_of_lead"] == {"point": 0.0, "lo": 0.0, "hi": 0.0}
    cortex, gru = (lost["models"][r] for r in rows)
    assert gru["fall"]["lo"] == gru["fall"]["hi"] == 0.0 and gru["draw_sd"] == 0.0
    assert cortex["draw_sd"] > 0.04
    change = gru["change_of_lead"]
    assert change["point"] == pytest.approx(-0.05, abs=0.01)
    # Trials alone would move it by a few thousandths; which draws came up moves it by ±0.035.
    assert change["lo"] < -0.07 and -0.035 < change["hi"] < 0
