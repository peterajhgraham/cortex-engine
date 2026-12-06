"""scripts/train_benchmark.py: the new-session unit-identification stage."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import torch

from cortex.models import CortexModel
from cortex.models.config import CORTEX_XS


def _script() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "train_benchmark.py"
    spec = importlib.util.spec_from_file_location("train_benchmark", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["train_benchmark"] = module
    spec.loader.exec_module(module)
    return module


def _labelled_batches(n_batches: int) -> list[dict[str, torch.Tensor]]:
    """Batches of 4 windows over the new session's units 6..9, with velocity targets."""
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(n_batches):
        n = 40
        out.append(
            {
                "neuron_ids": torch.randint(6, 10, (n,), generator=g),
                "time_bins": torch.randint(0, 12, (n,), generator=g),
                "values": torch.randint(1, 4, (n,), generator=g),
                "batch_indices": torch.arange(4).repeat_interleave(10),
                "behavior": torch.randn(4, 2, generator=g),
            }
        )
    return out


def test_supervised_unit_identification_only_moves_the_new_session() -> None:
    tb = _script()
    config = CORTEX_XS.model_copy(update={"max_neurons": 10, "num_sessions": 2})
    model = CortexModel(config)
    model.tokenizer.unit_session.copy_(torch.tensor([0] * 6 + [1] * 4))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    args = argparse.Namespace(unit_id_objective="sup", unit_id_steps=5, batch_size=4, lr=1e-2)
    log = tb.unit_identification(
        model,
        train_ds=None,
        exclude=set(),
        first_row=6,
        session=1,
        args=args,
        device=torch.device("cpu"),
        gen=torch.Generator().manual_seed(0),
        labelled=_labelled_batches(5),
    )
    after = model.state_dict()
    rows = "tokenizer.neuron_emb.weight"
    sess = "tokenizer.session_emb.weight"
    torch.testing.assert_close(after[rows][:6], before[rows][:6])
    assert not torch.allclose(after[rows][6:], before[rows][6:])
    torch.testing.assert_close(after[sess][0], before[sess][0])
    assert not torch.allclose(after[sess][1], before[sess][1])
    for k, v in after.items():
        if k not in (rows, sess):
            torch.testing.assert_close(v, before[k], msg=k)
    assert all(p.requires_grad for p in model.parameters())
    assert log == []  # history is logged every 100 steps
