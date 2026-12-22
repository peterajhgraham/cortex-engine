"""scripts/train_benchmark.py: the new-session unit-identification stage and W&B logging."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from cortex.models import CortexModel
from cortex.models.config import CORTEX_XS
from tests.unit._scripts import load_script


def _script() -> ModuleType:
    return load_script("train_benchmark")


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


def test_unit_identification_stops_early_and_keeps_the_best_rows() -> None:
    from cortex.training.eval import evaluate

    tb = _script()
    torch.manual_seed(0)
    config = CORTEX_XS.model_copy(update={"max_neurons": 10, "num_sessions": 2})
    model = CortexModel(config)
    model.tokenizer.unit_session.copy_(torch.tensor([0] * 6 + [1] * 4))
    fit, held = _labelled_batches(4), _labelled_batches(6)[4:]
    args = argparse.Namespace(
        unit_id_objective="sup",
        unit_id_steps=200,
        unit_id_eval_every=1,
        unit_id_patience=2,
        batch_size=4,
        lr=0.3,
    )
    log = tb.unit_identification(
        model,
        train_ds=None,
        exclude=set(),
        first_row=6,
        session=1,
        args=args,
        device=torch.device("cpu"),
        gen=torch.Generator().manual_seed(0),
        labelled=fit,
        holdout=held,
    )
    scores = [e["holdout_r2"] for e in log if "holdout_r2" in e]
    assert len(scores) < 200  # stopped early (random targets: holdout cannot keep improving)
    assert scores[-3] == max(scores[-3:])  # two stale scores after the best one
    final = evaluate(model, held, torch.device("cpu")).r2_velocity
    assert final == pytest.approx(max(scores), abs=1e-5)


class _FakeRun:
    def __init__(self) -> None:
        self.logged: list[tuple[dict[str, object], int]] = []
        self.summary: dict[str, object] = {}
        self.artifacts: list[object] = []
        self.url = "https://wandb.example/run"
        self.finished = False

    def log(self, row: dict[str, object], step: int) -> None:
        self.logged.append((row, step))

    def log_artifact(self, artifact: object) -> None:
        self.artifacts.append(artifact)

    def finish(self) -> None:
        self.finished = True


class _FakeArtifact:
    def __init__(self, name: str, type: str) -> None:
        self.name = name
        self.type = type
        self.files: list[str] = []

    def add_file(self, path: str) -> None:
        self.files.append(path)


def _fake_wandb(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    calls: dict[str, object] = {}
    module = ModuleType("wandb")

    def init(**kwargs: object) -> _FakeRun:
        calls["init"] = kwargs
        return _FakeRun()

    module.init = init  # type: ignore[attr-defined]
    module.Artifact = _FakeArtifact  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "wandb", module)
    return calls


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, False), ("", False), ("0", False), ("false", False), ("1", True), ("True", True)],
)
def test_wandb_env_var_parsing(value: str | None, expected: bool) -> None:
    tb = _script()
    env = {} if value is None else {tb.WANDB_ENV: value}
    assert tb.wandb_requested(env) is expected


def test_wandb_off_by_default_does_not_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CORTEX_WANDB", raising=False)
    monkeypatch.setitem(sys.modules, "wandb", None)  # any import would raise
    tb = _script()
    assert tb.init_wandb(argparse.Namespace(wandb=False)) is None


def test_wandb_missing_package_raises_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    tb = _script()
    with pytest.raises(ImportError, match="pip install wandb"):
        tb.init_wandb(argparse.Namespace(wandb=True))


def test_wandb_run_gets_config_summary_and_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _fake_wandb(monkeypatch)
    tb = _script()
    args = argparse.Namespace(
        wandb=True,
        wandb_project="cortex-engine",
        wandb_entity=None,
        model="xs",
        tag="seed0",
        out_dir=tmp_path,
        lr=3e-4,
    )
    run = tb.init_wandb(args)
    init = calls["init"]
    assert isinstance(init, dict)
    assert init["name"] == "cortex_xs_seed0"
    assert init["config"]["out_dir"] == str(tmp_path)
    assert init["config"]["lr"] == 3e-4

    ckpt = tmp_path / "cortex_xs_seed0_final.pt"
    ckpt.write_bytes(b"x")
    tb.finish_wandb(run, {"selected_val_r2": 0.7, "loss_log": [1], "protocol": {}}, ckpt)
    assert run.summary == {"selected_val_r2": 0.7}
    assert run.artifacts[0].name == "cortex_xs_seed0_final"
    assert run.artifacts[0].files == [str(ckpt)]
    assert run.finished


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bf16_is_rejected_off_cuda(
    device: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--bf16 must fail, not train in fp32, when the run would not be on CUDA,
    including `--device cuda` falling back to CPU on a machine without CUDA."""
    if torch.cuda.is_available():
        pytest.skip("CUDA is available: --bf16 is valid here")
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("CORTEX_WANDB", raising=False)
    monkeypatch.setattr(sys, "argv", ["train_benchmark.py", "--device", device, "--bf16"])
    tb = _script()
    with pytest.raises(SystemExit) as exc:
        tb.main()
    assert exc.value.code == 2
    assert "--bf16 needs a CUDA device" in capsys.readouterr().err
