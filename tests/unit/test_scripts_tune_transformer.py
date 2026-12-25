"""scripts/tune_transformer.py: how stage 2 combines the stage-1 results."""

from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType

import pytest

from tests.unit._scripts import load_script


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    # The script imports its neighbours, which Python finds when it is run directly.
    monkeypatch.setattr(sys, "path", [str(Path(__file__).parents[2] / "scripts"), *sys.path])
    return load_script("tune_transformer")


def test_stage2_combines_only_the_values_that_beat_t0(script: ModuleType) -> None:
    scores = dict.fromkeys(script.STAGE1, 0.87)
    scores |= {"lr1e-4": 0.88, "lr1e-3": 0.89, "d128l2": 0.879, "d256l2": 0.878}
    arms = script.stage2_arms(scores, t0=0.875)
    k = arms["K"]
    # The best level of each factor wins; everything below T0 stays at T0's value.
    assert script.changes(k) == {
        "lr": 1e-3,
        "hidden_dim": 128,
        "num_layers": 2,
        "cortex_samples": True,
    }
    # The runner-up size replaces both dimensions, not only the one it changed.
    assert script.changes(arms["K-size"], k) == {"hidden_dim": 256}
    assert script.changes(arms["K-stride"], k) == {"train_stride_ms": 5}


def test_stage2_does_not_repeat_a_stage1_arm(script: ModuleType) -> None:
    arms = script.stage2_arms(dict.fromkeys(script.STAGE1, 0.87), t0=0.875)
    assert "K" not in arms  # nothing adopted: K would be the "long" arm again
    assert all(r not in script.STAGE1.values() for r in arms.values())
