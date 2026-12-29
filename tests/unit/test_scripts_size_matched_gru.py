"""scripts/size_matched_gru.py: the arms' sizes, their training batches and the screen order."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from cortex.data.nlb import NLBDataset, SessionData, rebin
from tests.unit._scripts import load_script

C2_PARAMS, G0_PARAMS, N_NEURONS = 2_895_362, 502_018, 137


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    return load_script("size_matched_gru")


def test_plain_stacks_have_the_size_they_are_compared_at(script: ModuleType) -> None:
    def size(arm: object) -> int:
        return sum(p.numel() for p in script.build(arm, N_NEURONS).parameters())

    for arm in script.ROUND1.values():
        assert abs(size(arm) / C2_PARAMS - 1) < 0.03
    assert abs(size(script.FIXED["small"]) / G0_PARAMS - 1) < 0.03
    assert len(script.ROUND1) + script.N_ROUND2 == 16


@pytest.mark.parametrize("every_step", [True, False])
def test_step_batches_match_the_dataset_cortex_trains_on(
    script: ModuleType, every_step: bool
) -> None:
    rng = np.random.default_rng(0)
    starts = np.arange(8) * 320
    behavior = rng.normal(size=(8 * 320, 2)).astype(np.float32)
    behavior[1000] = np.nan
    session = SessionData(
        "trials",
        rng.poisson(0.5, size=(8 * 320, 4)).astype(np.int32),
        behavior,
        neuron_id_offset=0,
        trial_spans=np.stack([starts, starts + 300], axis=1),
        trial_splits=np.array(["train", "val"] + ["train"] * 6),
    )
    ds = NLBDataset(
        [session], "train", 5, 600, 25, 64, holdout_frac=0.2, token_bin_ms=50, step_targets=True
    )
    torch.manual_seed(0)
    x, y, ok = next(script.step_batches(ds, 16, every_step, torch.device("cpu")))
    torch.manual_seed(0)
    n_kept = 0
    for b, i in enumerate(torch.randperm(len(ds))[:16].tolist()):
        sample = ds[i]
        np.testing.assert_array_equal(x[b].numpy(), rebin(ds.window_counts(i), 10))
        mask = sample["step_mask"].clone()
        if not every_step:
            assert mask[-1]
            mask[:-1] = False
        assert torch.equal(ok[b], mask[:, None].expand(-1, 2))
        want = sample["step_behavior"][mask].to(torch.float32)
        torch.testing.assert_close(y[b][mask], want)
        torch.testing.assert_close(y[b, -1], sample["behavior"])
        n_kept += int(mask.sum())
    assert 16 <= n_kept < 16 * 12


def test_round_two_is_the_best_of_round_one_at_higher_dropout(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    order = list(script.ROUND1)[::-1]
    r2 = {a: 0.9 - i / 1000 for i, a in enumerate(order)}
    r2 |= dict.fromkeys(script.ROUND2, 0.5) | {"big-l4-lr10-every-drop3": 0.95}
    monkeypatch.setattr(script, "load_fit", lambda args, arm, *_: {"whole_trial_r2": r2[arm]})
    arms = script.round2(None)
    assert arms == [a.replace("drop1", "drop3") for a in order[:4]]
    assert script.finalists(None) == ["big-l4-lr10-every-drop3", order[0]]
