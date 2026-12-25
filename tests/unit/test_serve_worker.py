"""InferenceWorker tests on CPU with Cortex-XS."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import hypothesis.extra.numpy as hnp
import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from cortex.data.nlb import events_from_bin_matrix, rebin
from cortex.models.config import CORTEX_XS
from cortex.serve.worker import (
    InferenceWorker,
    load_model_with_protocol,
    normalize_events,
    rebin_factor,
)


@pytest.fixture(scope="module")
def worker() -> InferenceWorker:
    torch.manual_seed(0)
    dev = torch.device("cpu")
    return InferenceWorker(load_model_with_protocol(CORTEX_XS, device=dev).model, CORTEX_XS, dev)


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
def test_out_of_range_events_rejected(worker: InferenceWorker, bad: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=r"outside|must be"):
        worker.validate_events([bad])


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
        load_model_with_protocol(
            CORTEX_XS, checkpoint_path=str(tmp_path / "typo.pt"), device=torch.device("cpu")
        )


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
    model = load_model_with_protocol(
        CORTEX_XS, checkpoint_path=str(path), device=torch.device("cpu")
    ).model
    for k, v in model.state_dict().items():
        assert torch.equal(v, sd[k]), k


def test_mismatched_checkpoint_fails_strict(tmp_path: Path) -> None:
    from cortex.models.config import CORTEX_S
    from cortex.models.cortex import CortexModel

    path = tmp_path / "s.pt"
    torch.save({"model_state_dict": CortexModel(CORTEX_S).state_dict()}, path)
    with pytest.raises(RuntimeError):
        load_model_with_protocol(CORTEX_XS, checkpoint_path=str(path), device=torch.device("cpu"))


def test_compiled_checkpoint_prefix_is_stripped(tmp_path: Path) -> None:
    from cortex.models.cortex import CortexModel

    sd = CortexModel(CORTEX_XS).state_dict()
    path = tmp_path / "compiled.pt"
    torch.save({"model_state_dict": {f"_orig_mod.{k}": v for k, v in sd.items()}}, path)
    model = load_model_with_protocol(
        CORTEX_XS, checkpoint_path=str(path), device=torch.device("cpu")
    ).model
    assert all(torch.equal(v, sd[k]) for k, v in model.state_dict().items())


def test_sharded_checkpoint_dir_gets_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "shards").mkdir()
    with pytest.raises(ValueError, match="sharded"):
        load_model_with_protocol(
            CORTEX_XS, checkpoint_path=str(tmp_path), device=torch.device("cpu")
        )


def test_lfs_pointer_gets_a_clear_error(tmp_path: Path) -> None:
    ptr = tmp_path / "ckpt.pt"
    ptr.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 1\n")
    with pytest.raises(FileNotFoundError, match="make checkpoints"):
        load_model_with_protocol(CORTEX_XS, str(ptr), torch.device("cpu"))


# ── Re-binning to the checkpoint's token width ────────────────────────────────


def _tokens(window: torch.Tensor) -> list[tuple[int, int, int]]:
    """(time_bin, neuron_id, value) per token, in the worker's column order."""
    n, t, v = window.tolist()
    return list(zip(t, n, v, strict=True))


@settings(max_examples=50, deadline=None)
@given(
    counts=hnp.arrays(np.int64, (120, 6), elements=st.integers(0, 4)),
    factor=st.sampled_from([1, 2, 10, 12]),
)
def test_normalize_events_matches_training_pipeline(counts: np.ndarray, factor: int) -> None:
    """Server-side tokens of native events == nlb.rebin + events_from_bin_matrix, in order."""
    n_buckets = CORTEX_XS.spike_value_buckets
    t, n = np.nonzero(counts)
    native = [
        {"neuron_id": int(ni), "time_bin": int(ti), "value": int(counts[ti, ni])}
        for ti, ni in zip(t, n, strict=True)
    ]
    want_n, want_t, want_v = events_from_bin_matrix(rebin(counts, factor), n_buckets)
    got = [
        (ti, ni, min(v, n_buckets - 1)) for ti, ni, v in _tokens(normalize_events(native, factor))
    ]
    assert got == list(zip(want_t.tolist(), want_n.tolist(), want_v.tolist(), strict=True))


def test_normalize_events_sums_duplicates_before_clipping() -> None:
    events = [{"neuron_id": 3, "time_bin": t, "value": 5} for t in range(10)]
    assert _tokens(normalize_events(events, 10)) == [(0, 3, 50)]


def test_normalize_events_at_native_width_sums_duplicates_and_drops_zeros() -> None:
    """Token width == API bin still yields training-distribution tokens."""
    events = [
        {"neuron_id": 4, "time_bin": 2, "value": 1},
        {"neuron_id": 1, "time_bin": 2, "value": 0},
        {"neuron_id": 4, "time_bin": 2, "value": 2},
        {"neuron_id": 0, "time_bin": 0, "value": 1},
    ]
    assert _tokens(normalize_events(events, 1)) == [(0, 0, 1), (2, 4, 3)]


@pytest.mark.parametrize("time_rebin", [1, 10])
def test_warmup_runs_a_forward_pass(worker: InferenceWorker, time_rebin: int) -> None:
    w = InferenceWorker(worker.model, CORTEX_XS, worker.device, time_rebin=time_rebin)
    calls: list[int] = []
    handle = w.model.register_forward_hook(lambda *_: calls.append(1))
    try:
        w.warmup(n_iters=2)
    finally:
        handle.remove()
    assert len(calls) == 2


def test_kernel_warmup_covers_every_live_batch_size() -> None:
    """Triton retunes for each new power of two of tokens, which must not happen in live traffic."""
    config = CORTEX_XS.model_copy(update={"use_kernels": True})
    dev = torch.device("cpu")
    worker = InferenceWorker(load_model_with_protocol(config, device=dev).model, config, dev)
    tuned: set[int] = set()  # exponents of next_power_of_2(tokens), the kernel's autotune key
    worker.model.register_forward_pre_hook(
        lambda _, args: tuned.add((args[0].numel() - 1).bit_length())
    )
    worker.warmup(n_iters=1)
    live_sizes = [1, 3, 100, 205, 413, 32 * 512]
    assert {(n - 1).bit_length() for n in live_sizes} <= tuned


@pytest.mark.parametrize(
    ("protocol", "expected"),
    [({}, 1), ({"token_bin_ms": 5}, 1), ({"token_bin_ms": 50}, 10), ({"token_bin_ms": None}, 1)],
)
def test_rebin_factor(protocol: dict[str, Any], expected: int) -> None:
    assert rebin_factor(protocol, 5) == expected


def test_rebin_factor_rejects_non_multiple() -> None:
    with pytest.raises(ValueError, match="multiple"):
        rebin_factor({"token_bin_ms": 12}, 5)


def test_load_model_with_protocol_returns_saved_protocol(tmp_path: Path) -> None:
    from cortex.models.cortex import CortexModel

    path = tmp_path / "ckpt.pt"
    protocol = {"window_ms": 600, "token_bin_ms": 50, "causal": True}
    torch.save(
        {"model_state_dict": CortexModel(CORTEX_XS).state_dict(), "protocol": protocol}, path
    )
    got = load_model_with_protocol(CORTEX_XS, str(path), torch.device("cpu")).protocol
    assert got == protocol
    assert load_model_with_protocol(CORTEX_XS, None, torch.device("cpu")).protocol == {}


def test_checkpoint_config_overrides_preset(tmp_path: Path) -> None:
    """A checkpoint trained with a non-preset architecture loads as trained."""
    from cortex.models.cortex import CortexModel

    small = CORTEX_XS.model_copy(update={"num_latents": 32, "num_layers": 2})
    sd = CortexModel(small).state_dict()
    path = tmp_path / "small.pt"
    torch.save({"model_state_dict": sd, "config": small}, path)
    model, config, _ = load_model_with_protocol(CORTEX_XS, str(path), torch.device("cpu"))
    assert (config.num_latents, config.num_layers) == (32, 2)
    assert all(torch.equal(v, sd[k]) for k, v in model.state_dict().items())


def test_worker_rebins_native_events(worker: InferenceWorker) -> None:
    """A time_rebin=10 worker on 5 ms events == a plain worker on pre-binned 50 ms events."""
    coarse = InferenceWorker(worker.model, CORTEX_XS, worker.device, time_rebin=10)
    native = _events(240)  # time_bin in [0, 120): a 600 ms window of 5 ms bins
    got = coarse.infer([{"request_id": "n", "events": native}])[0]["behavior"]
    n, t, v = normalize_events(native, 10).tolist()
    pre_binned = [
        {"neuron_id": a, "time_bin": b, "value": c} for a, b, c in zip(n, t, v, strict=True)
    ]
    pre = worker.infer([{"request_id": "p", "events": pre_binned}])[0]["behavior"]
    assert got == pytest.approx(pre, abs=1e-6)


def test_time_bin_limit_is_in_native_bins(worker: InferenceWorker) -> None:
    coarse = InferenceWorker(worker.model, CORTEX_XS, worker.device, time_rebin=10)
    top = CORTEX_XS.max_time_bins * 10
    coarse.validate_events([{"neuron_id": 0, "time_bin": top - 1, "value": 1}])
    with pytest.raises(ValueError, match="time_bin"):
        coarse.validate_events([{"neuron_id": 0, "time_bin": top, "value": 1}])
