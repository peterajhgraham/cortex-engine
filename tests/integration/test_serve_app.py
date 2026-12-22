"""End-to-end tests of the FastAPI app (REST + WebSocket) on CPU with Cortex-XS."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cortex.models.config import CORTEX_XS

pytestmark = pytest.mark.integration


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("CORTEX_DEVICE", "cpu")
    monkeypatch.setenv("CORTEX_MODEL", "xs")
    monkeypatch.setenv("CORTEX_WARMUP_ITERS", "1")
    monkeypatch.delenv("CORTEX_CHECKPOINT", raising=False)
    from cortex.serve.app import app

    with TestClient(app) as c:
        yield c


def _events(n: int = 8) -> list[dict[str, int]]:
    return [{"neuron_id": i, "time_bin": i, "value": 1} for i in range(n)]


def test_health_and_ready_report_random_weights(client: TestClient) -> None:
    for path in ("/health", "/ready"):
        body = client.get(path).json()
        assert body["weights_source"] == "random"
        assert body["model_loaded"] is False


def test_decode_roundtrip(client: TestClient) -> None:
    r = client.post("/decode", json={"request_id": "r1", "session_id": "s", "events": _events()})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["request_id"] == "r1"
    assert len(body["behavior"]) == CORTEX_XS.behavior_dim
    assert body["latency_ms"] >= body["inference_ms"] > 0


def test_decode_out_of_range_neuron_is_422(client: TestClient) -> None:
    bad = [{"neuron_id": CORTEX_XS.max_neurons, "time_bin": 0, "value": 1}]
    r = client.post("/decode", json={"request_id": "r", "session_id": "s", "events": bad})
    assert r.status_code == 422
    assert "neuron_id" in r.json()["detail"]
    # Server still healthy afterwards
    ok = client.post("/decode", json={"request_id": "r2", "session_id": "s", "events": _events()})
    assert ok.status_code == 200


def test_decode_schema_violation_is_422(client: TestClient) -> None:
    r = client.post("/decode", json={"request_id": "r", "session_id": "s", "events": [{"x": 1}]})
    assert r.status_code == 422


def test_decode_value_above_cap_is_422_not_500(client: TestClient) -> None:
    # Values past int64 used to reach the worker's tensor build and fail the whole batch.
    huge = [{"neuron_id": 0, "time_bin": 0, "value": 2**63}]
    r = client.post("/decode", json={"request_id": "r", "session_id": "s", "events": huge})
    assert r.status_code == 422


def test_stream_roundtrip_multiple_frames(client: TestClient) -> None:
    with client.websocket_connect("/stream") as ws:
        for seq in range(3):
            ws.send_json({"sequence_number": seq, "events": _events()})
            msg = ws.receive_json()
            assert msg["sequence_number"] == seq
            assert len(msg["behavior"]) == CORTEX_XS.behavior_dim


def test_stream_bad_frame_reports_error_and_session_survives(client: TestClient) -> None:
    with client.websocket_connect("/stream") as ws:
        ws.send_json({"sequence_number": 0, "events": "not a list"})
        err = ws.receive_json()
        assert err["status"] == 422 and err["sequence_number"] == 0

        oob = [{"neuron_id": 0, "time_bin": CORTEX_XS.max_time_bins, "value": 1}]
        ws.send_json({"sequence_number": 1, "events": oob})
        err = ws.receive_json()
        assert err["status"] == 422 and "time_bin" in err["error"]

        ws.send_json({"sequence_number": 2, "events": _events()})
        assert ws.receive_json()["sequence_number"] == 2


def _metric(client: TestClient, prefix: str) -> float:
    for line in client.get("/metrics/").text.splitlines():
        if line.startswith(prefix):
            return float(line.split()[-1])
    return 0.0  # a labelled series is absent until first observed


def test_metrics_endpoint_counts_each_batch_once(client: TestClient) -> None:
    before = _metric(client, "cortex_batch_size_count")
    client.post("/decode", json={"request_id": "m", "session_id": "s", "events": _events()})
    assert _metric(client, "cortex_batch_size_count") - before == 1


def test_stream_frames_feed_the_latency_histogram(client: TestClient) -> None:
    """The SLO alerts read cortex_request_latency_seconds; streaming must be in it."""
    series = 'cortex_request_latency_seconds_count{endpoint="stream"}'
    before = _metric(client, series)
    with client.websocket_connect("/stream") as ws:
        for seq in range(2):
            ws.send_json({"sequence_number": seq, "events": _events()})
            ws.receive_json()
        ws.send_json({"sequence_number": 2, "events": "bad"})
        assert ws.receive_json()["status"] == 422
    assert _metric(client, series) - before == 2


def test_missing_checkpoint_fails_startup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CORTEX_DEVICE", "cpu")
    monkeypatch.setenv("CORTEX_MODEL", "xs")
    monkeypatch.setenv("CORTEX_CHECKPOINT", str(tmp_path / "typo.pt"))
    from cortex.serve.app import app

    with pytest.raises(FileNotFoundError), TestClient(app):
        pass


def test_stream_non_int_sequence_and_non_json_frames_get_422(client: TestClient) -> None:
    with client.websocket_connect("/stream") as ws:
        ws.send_json({"sequence_number": "abc", "events": []})
        err = ws.receive_json()
        assert err["status"] == 422 and err["sequence_number"] is None
        ws.send_text("this is not json")
        assert ws.receive_json()["status"] == 422
        ws.send_json({"sequence_number": 7, "events": _events()})
        assert ws.receive_json()["sequence_number"] == 7  # session survived both


def test_explicit_unavailable_device_fails_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from cortex.serve.app import _resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requested but cuda is unavailable"):
        _resolve_device("cuda:1")
    assert _resolve_device("cpu").type == "cpu"
    assert _resolve_device("auto").type in ("cpu", "mps")


def test_device_index_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from cortex.serve.app import _resolve_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert _resolve_device("cuda:1") == torch.device("cuda:1")
