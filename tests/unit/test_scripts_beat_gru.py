"""scripts/beat_gru.py, eval_beat_gru.py and eval_cortex.py: hidden neurons, few reaches, the
interval over draws, and the checkpoints the server loads."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from cortex.models.config import CORTEX_XS
from cortex.models.cortex import CortexModel
from tests.unit._scripts import load_script


@pytest.fixture(autouse=True)
def scripts_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    # Scripts import their neighbours, which Python finds when one is run directly.
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])


def test_a_hidden_neuron_is_silent_for_the_whole_window_and_only_in_training() -> None:
    bench = load_script("beat_gru")
    torch.manual_seed(0)
    model = bench.Decoder(bench.Arm(width=16, layers=1, units=0.3), 50)
    x = torch.ones(200, 12, 5, 50)
    seen = model.train()._hide(x)
    per_window = seen[:, 0, 0]
    torch.testing.assert_close(seen, per_window[:, None, None].expand_as(seen))
    assert (per_window == 0).float().mean() == pytest.approx(0.3, abs=0.02)
    assert seen.mean() == pytest.approx(1.0, abs=0.03)  # the summed input keeps its size
    torch.testing.assert_close(model.eval()._hide(x), x)


def test_few_trials_keeps_whole_trials_and_nests_the_draws() -> None:
    bench = load_script("beat_gru")
    window, length = bench.WINDOW, 300
    spans = np.stack([np.arange(20) * length, np.arange(1, 21) * length], 1)
    session = type("S", (), {"trial_spans": spans})()
    labelled = np.ones(20 * length, bool)
    starts = np.arange(0, 20 * length - window, 7)

    def trials(n: int) -> tuple[set[int], np.ndarray]:
        kept, ok = bench.few_trials(session, starts, labelled, n, 3)
        assert set((kept + window - 1) // length) <= set(np.flatnonzero(ok) // length)
        return set(np.flatnonzero(ok) // length), ok

    (five, ok), (ten, _) = trials(5), trials(10)
    assert len(five) == 5 and len(ten) == 10 and five < ten
    assert ok.sum() == 5 * length


def test_interval_over_draws_covers_the_spread_of_the_draws() -> None:
    """Twenty draws whose trials are noise-free: the interval is that of their mean."""
    evals = load_script("eval_beat_gru")
    effect = np.random.default_rng(0).normal(0.01, 0.03, 20)
    flat = np.zeros((20, 4000))
    d = evals.draw_interval(list(effect), [0.0] * 20, flat + effect[:, None], flat)
    half = 1.96 * effect.std() / np.sqrt(20)
    assert d["wins"] == (effect > 0).sum()
    assert d["point"] == pytest.approx(effect.mean())
    assert (d["hi"] - d["lo"]) / 2 == pytest.approx(half, rel=0.1)


def test_exported_cortex_gives_the_bench_answers_from_events() -> None:
    """The served model reads spike events and has spare neurons that must stay silent."""
    bench, evals = load_script("beat_gru"), load_script("eval_beat_gru")
    torch.manual_seed(0)
    arm = replace(bench.C2, width=32, layers=2)
    decoder = bench.Decoder(arm, 9).eval()
    config = CORTEX_XS.model_copy(
        update={
            "hidden_dim": 32,
            "latent_dim": 32,
            "max_neurons": 16,
            "max_time_bins": 12,
            "num_layers": 2,
            "recurrent_layers": 2,
            "rate_path": "only",
            "rate_scale": "linear",
            "causal": True,
            "last_step_readout": True,
            "use_masked_spike_head": False,
        }
    )
    model = CortexModel(config).eval()
    model.load_state_dict(evals.cortex_state(model, decoder.state_dict()))

    counts = torch.poisson(torch.full((3, 12, 9), 0.7)).clamp(max=7)
    b, t, n = counts.nonzero(as_tuple=True)
    with torch.no_grad():
        served = model(n, t, counts[b, t, n].long(), b)["behavior"]
        expected = decoder(counts[:, :, None])[0, :, -1]
        spare = model(
            torch.cat([n, torch.tensor([12])]),
            torch.cat([t, torch.tensor([11])]),
            torch.cat([counts[b, t, n].long(), torch.tensor([3])]),
            torch.cat([b, torch.tensor([2])]),
        )["behavior"]
    torch.testing.assert_close(served, expected, atol=1e-5, rtol=0)
    torch.testing.assert_close(spare, expected, atol=1e-5, rtol=0)
