"""scripts/eval_ensemble.py: bootstrap R² and paired intervals."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest
import torch

from cortex.training.eval import r2_score
from tests.unit._scripts import load_script


def _script() -> ModuleType:
    return load_script("eval_ensemble")


def test_bootstrap_r2_on_identity_resample_matches_r2_score() -> None:
    g = torch.Generator().manual_seed(0)
    y, pred = torch.randn(50, 2, generator=g), torch.randn(50, 2, generator=g)
    idx = np.arange(50)[None, :]
    got = _script().bootstrap_r2(y.numpy(), pred.numpy(), idx)
    assert got.shape == (1,)
    assert got[0] == pytest.approx(r2_score(y, pred), abs=1e-6)


def test_paired_intervals_center_on_the_difference() -> None:
    """A model equal to the reference has a zero-width interval at 0; a better
    model's interval sits above 0."""
    g = torch.Generator().manual_seed(1)
    y = torch.randn(400, 2, generator=g)
    noisy = [y + torch.randn(400, 2, generator=g) for _ in range(3)]
    close = [y + 0.3 * torch.randn(400, 2, generator=g) for _ in range(3)]
    out = _script().paired_intervals(
        y, {"ref": noisy, "same": noisy, "better": close}, ref="ref", n_boot=200
    )
    assert out["same"]["ensemble_diff_lo"] == out["same"]["ensemble_diff_hi"] == 0.0
    assert out["better"]["ensemble_diff_lo"] > 0 and out["better"]["single_diff_lo"] > 0
    assert out["better"]["ensemble_p_better"] == 1.0
