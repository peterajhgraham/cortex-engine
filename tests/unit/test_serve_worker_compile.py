"""The bucketed compiled path of InferenceWorker gives every request its eager output."""

from __future__ import annotations

import random
from typing import Any

import pytest
import torch
import torch._dynamo
from prometheus_client import REGISTRY
from torch._dynamo.utils import counters

from cortex.models.config import CORTEX_XS
from cortex.serve.worker import CompileBuckets, InferenceWorker, load_model_with_protocol

BUCKETS = CompileBuckets(batch=(1, 2, 4), events=(32, 64, 128))


def _passes(path: str) -> float:
    return REGISTRY.get_sample_value("cortex_forward_passes_total", {"path": path}) or 0.0


def _payloads(event_counts: list[int], seed: int = 0) -> list[dict[str, Any]]:
    """One window per count, each with exactly that many distinct (neuron, bin) tokens."""
    rng = random.Random(seed)
    out = []
    for i, n in enumerate(event_counts):
        cells = rng.sample(range(137 * 120), n)
        events = [
            {"neuron_id": c % 137, "time_bin": c // 137, "value": rng.randint(1, 3)} for c in cells
        ]
        out.append({"request_id": str(i), "events": events})
    return out


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    torch.manual_seed(0)
    return load_model_with_protocol(CORTEX_XS, device=torch.device("cpu")).model


@pytest.mark.parametrize(
    ("event_counts", "path"),
    [
        ([1], "compiled"),  # 1 event padded to 32
        ([32], "compiled"),  # exactly a bucket
        ([33], "compiled"),
        ([64, 1, 100], "compiled"),  # batch 3 -> 4, events -> 128
        ([0, 5], "compiled"),  # empty window skips the model, near-empty one is padded
        ([7, 0, 0, 2], "compiled"),
        ([128, 128, 128, 128], "compiled"),  # largest bucket, no padding
        ([129], "eager"),  # above the largest event bucket
        ([3, 4, 5, 6, 7], "eager"),  # above the largest batch bucket
    ],
)
def test_padded_forward_matches_eager(
    model: torch.nn.Module, event_counts: list[int], path: str
) -> None:
    dev = torch.device("cpu")
    eager = InferenceWorker(model, CORTEX_XS, dev)
    padded = InferenceWorker(model, CORTEX_XS, dev, compile_buckets=BUCKETS)
    payloads = _payloads(event_counts)

    want = eager.infer(payloads)
    before = _passes(path)
    # Padding logic only: torch.compile is a no-op, the padded forward runs eager.
    with torch._dynamo.config.patch(disable=True):
        got = padded.infer(payloads)
    assert _passes(path) == before + 1
    for g, w, n in zip(got, want, event_counts, strict=True):
        assert g["request_id"] == w["request_id"]
        assert g["behavior"] == pytest.approx(w["behavior"], abs=1e-5)
        if n == 0:
            assert g["behavior"] == [0.0] * CORTEX_XS.behavior_dim


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.gpu),  # CUDA graphs
    ],
)
def test_compiled_forward_matches_eager_without_compiling_at_request_time(
    model: torch.nn.Module, device: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device(device)
    m = model.to(dev)
    buckets = CompileBuckets(batch=(1, 2), events=(32, 64))
    eager = InferenceWorker(m, CORTEX_XS, dev)
    compiled = InferenceWorker(m, CORTEX_XS, dev, compile_buckets=buckets)
    try:
        compiled.warmup(n_iters=1)
        graphs = counters["stats"]["unique_graphs"]
        before = _passes("compiled")
        batches = [[1], [40], [0, 64], [5, 33], [64, 64]]
        for counts in batches:
            payloads = _payloads(counts, seed=len(counts))
            for g, w in zip(compiled.infer(payloads), eager.infer(payloads), strict=True):
                assert g["behavior"] == pytest.approx(w["behavior"], abs=1e-4)
        assert _passes("compiled") == before + len(batches)
        assert counters["stats"]["unique_graphs"] == graphs  # warmup compiled every bucket
    finally:
        model.to("cpu")
        eager.shutdown()
        compiled.shutdown()
