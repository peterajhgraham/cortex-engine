"""InferenceWorker tests on CPU with Cortex-XS."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from cortex.models.config import CORTEX_XS
from cortex.serve.worker import InferenceWorker, load_model


@pytest.fixture(scope="module")
def worker() -> InferenceWorker:
    torch.manual_seed(0)
    dev = torch.device("cpu")
    return InferenceWorker(load_model(CORTEX_XS, device=dev), CORTEX_XS, dev)


def _events(n: int, offset: int = 0) -> list[dict[str, int]]:
    return [{"neuron_id": (i + offset) % 137, "time_bin": i % 120, "value": 1} for i in range(n)]


def test_output_independent_of_batch_composition(worker: InferenceWorker) -> None:
    a = {"request_id": "a", "events": _events(16)}
    b = {"request_id": "b", "events": _events(300, offset=7)}
    solo = worker.infer([a])[0]["behavior"]
    batched = worker.infer([b, a])[1]["behavior"]
    assert solo == pytest.approx(batched, abs=1e-5)


@pytest.mark.parametrize("empty_pos", [0, 1, 2])
def test_empty_request_returns_zeros_and_does_not_disturb_others(
    worker: InferenceWorker, empty_pos: int
) -> None:
    payloads = [{"request_id": str(i), "events": _events(10, offset=i)} for i in range(3)]
    reference = worker.infer([p for i, p in enumerate(payloads) if i != empty_pos])
    payloads[empty_pos] = {"request_id": "empty", "events": []}
    out = worker.infer(payloads)
    assert out[empty_pos]["behavior"] == [0.0, 0.0]
    others = [r for i, r in enumerate(out) if i != empty_pos]
    for got, want in zip(others, reference, strict=True):
        assert got["behavior"] == pytest.approx(want["behavior"], abs=1e-5)
        assert all(math.isfinite(v) for v in got["behavior"])


@pytest.mark.parametrize(
    "bad",
    [
        {"neuron_id": CORTEX_XS.max_neurons, "time_bin": 0, "value": 0},
        {"neuron_id": 0, "time_bin": CORTEX_XS.max_time_bins, "value": 0},
        {"neuron_id": -1, "time_bin": 0, "value": 0},
        {"neuron_id": 0, "time_bin": 0, "value": -1},
    ],
)
def test_out_of_range_events_rejected_before_forward(
    worker: InferenceWorker, bad: dict[str, int]
) -> None:
    with pytest.raises(ValueError, match=r"outside|must be"):
        worker.infer([{"request_id": "x", "events": [bad]}])


def test_large_value_clipped_to_top_bucket(worker: InferenceWorker) -> None:
    top = CORTEX_XS.spike_value_buckets - 1
    hi = worker.infer(
        [{"request_id": "a", "events": [{"neuron_id": 1, "time_bin": 1, "value": 999}]}]
    )
    cap = worker.infer(
        [{"request_id": "a", "events": [{"neuron_id": 1, "time_bin": 1, "value": top}]}]
    )
    assert hi[0]["behavior"] == pytest.approx(cap[0]["behavior"])


def test_missing_checkpoint_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="refusing to serve random weights"):
        load_model(CORTEX_XS, checkpoint_path=str(tmp_path / "typo.pt"), device=torch.device("cpu"))


@pytest.mark.parametrize("layout", ["model_state_dict", "model", "bare", "dir"])
def test_checkpoint_layouts_load_strictly(tmp_path: Path, layout: str) -> None:
    from cortex.models.cortex import CortexModel

    torch.manual_seed(1)
    src = CortexModel(CORTEX_XS)
    sd = src.state_dict()
    path = tmp_path / "ckpt.pt"
    if layout == "bare":
        torch.save(sd, path)
    elif layout == "dir":
        path = tmp_path / "final"
        path.mkdir()
        torch.save({"model": sd, "optim": {}, "state": {}}, path / "checkpoint.pt")
    else:
        torch.save({layout: sd}, path)
    model = load_model(CORTEX_XS, checkpoint_path=str(path), device=torch.device("cpu"))
    for k, v in model.state_dict().items():
        assert torch.equal(v, sd[k]), k


def test_mismatched_checkpoint_fails_strict(tmp_path: Path) -> None:
    from cortex.models.config import CORTEX_S
    from cortex.models.cortex import CortexModel

    path = tmp_path / "s.pt"
    torch.save({"model_state_dict": CortexModel(CORTEX_S).state_dict()}, path)
    with pytest.raises(RuntimeError):
        load_model(CORTEX_XS, checkpoint_path=str(path), device=torch.device("cpu"))


def test_compiled_checkpoint_prefix_is_stripped(tmp_path: Path) -> None:
    from cortex.models.cortex import CortexModel

    sd = CortexModel(CORTEX_XS).state_dict()
    path = tmp_path / "compiled.pt"
    torch.save({"model_state_dict": {f"_orig_mod.{k}": v for k, v in sd.items()}}, path)
    model = load_model(CORTEX_XS, checkpoint_path=str(path), device=torch.device("cpu"))
    assert all(torch.equal(v, sd[k]) for k, v in model.state_dict().items())


def test_sharded_checkpoint_dir_gets_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "shards").mkdir()
    with pytest.raises(ValueError, match="sharded"):
        load_model(CORTEX_XS, checkpoint_path=str(tmp_path), device=torch.device("cpu"))


def test_lfs_pointer_gets_a_clear_error(tmp_path: Path) -> None:
    ptr = tmp_path / "ckpt.pt"
    ptr.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    with pytest.raises(FileNotFoundError, match="make checkpoints"):
        load_model(CORTEX_XS, str(ptr), torch.device("cpu"))
