"""scripts/latency_test.py: the clock never waits for the server, and bad answers fail a run."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from websockets.asyncio.server import ServerConnection, serve

from tests.unit._scripts import load_script

lt = load_script("latency_test")

ANSWER = [0.25, -0.5]


def _run(reply: Callable[[int], Any], n_streams: int = 1, n_requests: int = 60) -> Any:
    """Replay against a server that awaits reply(sequence_number) and sends the result."""
    pool = lt.Pool(events=["[]"] * 7, answers=np.tile(ANSWER, (7, 1)), n_events=[0] * 7)

    async def handler(ws: ServerConnection) -> None:
        async for text in ws:
            seq = json.loads(text)["sequence_number"]
            out = await reply(seq)
            if out is not None:
                await ws.send(json.dumps({"sequence_number": seq, "latency_ms": 0.1, **out}))

    async def go() -> Any:
        async with serve(handler, "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
            return await lt.replay(
                f"ws://127.0.0.1:{port}", pool, n_streams, n_requests, interval_ms=5, aligned=False
            )

    return asyncio.run(go())


def test_one_stall_counts_against_every_request_it_delays() -> None:
    """A 150 ms freeze at a 5 ms pace delays about 30 requests. A client that waits
    for each answer would record a single slow one."""

    async def reply(seq: int) -> dict[str, Any]:
        if seq == 10:
            await asyncio.sleep(0.15)
        return {"behavior": ANSWER}

    replies = _run(reply)
    stats = lt.summarize(replies, warmup=0, target_ms=50)
    assert stats["unanswered"] == stats["wrong_answers"] == 0 and not stats["errors"]
    late = ((replies.received - replies.due) * 1000 > 50).sum()
    assert 15 <= late <= 30  # those due in the first ~100 ms of the freeze
    assert not stats["passed"]


@pytest.mark.parametrize(
    ("bad", "field", "expected"),
    [
        ({"behavior": [0.25, 0.5]}, "wrong_answers", 3),
        ({"status": 504, "error": "timeout"}, "errors", {"504: timeout": 3}),
        (None, "unanswered", 3),
    ],
)
def test_a_single_bad_answer_fails_a_fast_run(
    bad: dict[str, Any] | None, field: str, expected: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lt, "GRACE_S", 0.3)

    async def good(seq: int) -> dict[str, Any]:
        return {"behavior": ANSWER}

    async def one_bad(seq: int) -> dict[str, Any] | None:
        return bad if seq == 20 else {"behavior": ANSWER}

    # The target is generous: only the bad answer can fail the run.
    assert lt.summarize(_run(good, n_streams=3), warmup=5, target_ms=1000)["passed"]
    stats = lt.summarize(_run(one_bad, n_streams=3), warmup=5, target_ms=1000)
    assert stats[field] == expected and not stats["passed"]


@pytest.mark.parametrize("capacity", [0, 1, 2, 5, 8, 23, 100])
def test_find_capacity_returns_the_last_passing_load(capacity: int) -> None:
    tried: list[int] = []

    async def probe(n: int) -> bool:
        tried.append(n)
        return n <= capacity

    assert asyncio.run(lt.find_capacity(probe, limit=100)) == capacity
    assert max(tried) <= 100 and len(tried) == len(set(tried))


@pytest.mark.parametrize(("n_late", "passed"), [(1, True), (2, False)])
def test_passing_counts_late_answers_instead_of_interpolating(n_late: int, passed: bool) -> None:
    """Of 101 answers, 2 late is 98%. np.percentile(…, 99) of 100 with 1 late is 1.1 ms."""
    due = np.arange(101)[None] * 0.01
    took = np.full((1, 101), 0.001)
    took[0, :n_late] = 0.011
    r = lt.Replies(due, due, due, due + took, due + 1, wrong=0, errors={})
    assert lt.summarize(r, warmup=0, target_ms=10)["passed"] is passed


def test_a_server_that_stops_reading_is_not_blamed_on_the_load_generator() -> None:
    due = np.arange(20)[None] * 0.01
    sent, done = due.copy(), due + 1e-5
    done[0, 4] = 0.10  # send() blocked for 60 ms, so requests 5 to 10 left late
    sent[0, 5:11] = done[0, 5:11] = 0.10
    ok = lt.Replies(due, sent, done, due + 0.001, due + 1, wrong=0, errors={})
    assert lt.summarize(ok, warmup=0, target_ms=10)["valid"]
    late = lt.Replies(due, due + 0.005, due + 0.005, due + 0.006, due + 1, wrong=0, errors={})
    assert not lt.summarize(late, warmup=0, target_ms=10)["valid"]
