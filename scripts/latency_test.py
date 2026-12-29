"""Latency test: is every answer back within 10 ms, and for how many people at once?

Starts the real server (uvicorn) and replays MC_Maze to it the way live sessions
would. Each simulated person holds one /stream connection and sends the last
600 ms of spikes every 10 ms, on a fixed clock. The goal is one number for any
load: 99 of 100 answers within --target-ms.

What makes the numbers trustworthy
----------------------------------
* The clock never waits for the server. A client that sends the next request only
  after the last answer slows down with the server and hides its stalls. Here an
  answer is timed from the moment its request was *due*, so a stall counts against
  every request it delays.
* The windows are consecutive windows of real val trials, and every answer is
  compared with the same model run offline on the same window.
* Each load point is measured on --repeats freshly started servers, --answers in
  total, after --warmup-s of discarded traffic. Every repeat has its own people:
  different arrival moments, different places in the recordings. Neighbouring
  answers are correlated, so the spread between repeats says more than one large
  sample.
* A run passes only if at most 1 in 100 answers is late, counting a missing answer
  as late, and no answer is missing or wrong. A wrong answer or a server error fails
  it even during warm-up.
* The load generator runs in its own process and reports how late it sent, not
  counting time a server that stopped reading kept it waiting. If it cannot keep its
  own clock (p99 lateness above 1 ms), the run is marked invalid.

The time covers JSON both ways, validation, queueing, batching and the model, on
one machine. It does not cover the recording hardware, a network or a display.

    # one person
    python scripts/latency_test.py --checkpoint CKPT --streams 1
    # the most people served within the target, then a long run at that number
    python scripts/latency_test.py --checkpoint CKPT --find-capacity --output report.md

CORTEX_* variables reach the server (CORTEX_DEVICE=cuda, CORTEX_COMPILE=1, ...) and
are recorded in the report. For maximum throughput use scripts/load_test.py.
--gru times the GRU baseline behind the same server (scripts/serve_gru.py).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import contextlib
import gc
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import websockets

from cortex.data.nlb import NLBDataset, load_sessions
from cortex.models.config import PRESETS
from cortex.serve.app import ServerSettings
from cortex.serve.worker import (
    InferenceWorker,
    LoadedModel,
    load_model_with_protocol,
    rebin_factor,
)
from cortex.utils.device import hardware_name, select_device
from cortex.utils.logging import configure_logging

BIN_MS = ServerSettings.model_fields["input_bin_ms"].default
POOL_BLOCKS, POOL_BLOCK_LEN = 20, 100  # 20 stretches of 100 consecutive windows
MAX_SEND_LAG_MS = 1.0  # p99 lateness of the load generator itself
ANSWER_TOLERANCE = 1e-3  # z-scored velocity; batching and the device change rounding only
GRACE_S = 5.0  # wait for late answers after the last request
MAX_STREAMS = 1024


@dataclass
class Pool:
    """Request windows shared by all streams: JSON event lists and the model's offline answers."""

    events: list[str]
    answers: np.ndarray  # (len(events), D)
    n_events: list[int]


@dataclass
class Replies:
    """One run, (streams, requests) arrays in seconds; NaN where no answer came."""

    due: np.ndarray
    sent: np.ndarray
    send_done: np.ndarray  # when send() returned: later than sent if the server stopped reading
    received: np.ndarray
    server_ms: np.ndarray
    wrong: int
    errors: dict[str, int]  # server error replies, by "status: message"


# ── Requests ──────────────────────────────────────────────────────────────────


def server_device() -> torch.device:
    return select_device(os.environ.get("CORTEX_DEVICE", "auto").partition(":")[0])


def load(args: argparse.Namespace, device: torch.device) -> LoadedModel:
    """The model the server under test serves."""
    if args.gru:
        from serve_gru import load_gru  # importing it makes this process's app serve a GRU

        return load_gru(PRESETS[args.model], str(args.checkpoint), device)
    return load_model_with_protocol(PRESETS[args.model], str(args.checkpoint), device)


def build_pool(
    loaded: LoadedModel, device: torch.device, data_root: Path, interval_ms: int
) -> Pool:
    """Consecutive val windows as JSON, with the served model's own offline predictions."""
    model, config, protocol = loaded
    sessions = load_sessions(data_root, "000128", BIN_MS, config.max_neurons, download=False)
    window_ms = int(protocol.get("window_ms", 600))
    val = NLBDataset(sessions, "val", BIN_MS, window_ms, interval_ms, config.max_neurons)
    starts = np.linspace(0, len(val) - POOL_BLOCK_LEN, POOL_BLOCKS).astype(int)
    payloads = []
    for i in (starts[:, None] + np.arange(POOL_BLOCK_LEN)).ravel():
        counts = val.window_counts(int(i))
        t, n = np.nonzero(counts)
        payloads.append(
            {
                "request_id": str(i),
                "events": [
                    {"neuron_id": int(a), "time_bin": int(b), "value": int(counts[b, a])}
                    for b, a in zip(t, n, strict=True)
                ],
            }
        )
    worker = InferenceWorker(model, config, device, time_rebin=rebin_factor(protocol, BIN_MS))
    answers = [
        r["behavior"]
        for k in range(0, len(payloads), 32)
        for r in worker.infer(payloads[k : k + 32])
    ]
    worker.shutdown()
    return Pool(
        events=[json.dumps(p["events"], separators=(",", ":")) for p in payloads],
        answers=np.asarray(answers),
        n_events=[len(p["events"]) for p in payloads],
    )


# ── Load generator ────────────────────────────────────────────────────────────


async def sleep_until(t: float) -> None:
    """Wake at perf_counter() == t. Event loop timers are only good to about 1 ms,
    so the last stretch polls (this process does nothing else)."""
    while (left := t - time.perf_counter()) > 0:
        await asyncio.sleep(left - 0.0015 if left > 0.002 else 0)


async def replay(
    url: str,
    pool: Pool,
    n_streams: int,
    n_requests: int,
    interval_ms: float,
    aligned: bool,
    seed: int = 0,
) -> Replies:
    """Every stream sends `n_requests` windows, one per interval, whatever the server does.

    Streams start at random points inside the interval, as independent sessions
    would; `aligned` makes them all send at the same instant, the worst case. `seed`
    draws those points and each stream's place in the pool.
    """
    shape = (n_streams, n_requests)
    sent, send_done, received, server_ms = (np.full(shape, np.nan) for _ in range(4))
    interval = interval_ms / 1000
    rng = np.random.default_rng(seed)
    phase = np.zeros(n_streams) if aligned else rng.random(n_streams) * interval
    first = rng.integers(0, len(pool.events), n_streams)
    wrong = 0
    errors: collections.Counter[str] = collections.Counter()
    # compression off: deflate costs CPU on both sides and saves nothing on one machine
    conns = await asyncio.gather(
        *(
            websockets.connect(url, compression=None, max_size=None, ping_interval=None)
            for _ in range(n_streams)
        )
    )
    due = time.perf_counter() + 0.5 + phase[:, None] + np.arange(n_requests) * interval

    async def send(k: int) -> None:
        for i in range(n_requests):
            events = pool.events[(first[k] + i) % len(pool.events)]
            frame = f'{{"sequence_number":{i},"events":{events}}}'
            await sleep_until(due[k, i])
            sent[k, i] = time.perf_counter()
            await conns[k].send(frame)
            send_done[k, i] = time.perf_counter()

    async def receive(k: int) -> None:
        nonlocal wrong
        for _ in range(n_requests):
            text = await conns[k].recv()
            now = time.perf_counter()
            reply = json.loads(text)
            if "behavior" not in reply:
                errors[f"{reply.get('status')}: {reply.get('error')}"] += 1
                continue
            i = reply["sequence_number"]
            received[k, i], server_ms[k, i] = now, reply["latency_ms"]
            expected = pool.answers[(first[k] + i) % len(pool.events)]
            if not np.allclose(reply["behavior"], expected, rtol=0, atol=ANSWER_TOLERANCE):
                wrong += 1

    tasks = [asyncio.create_task(f(k)) for k in range(n_streams) for f in (send, receive)]
    timeout = due[:, -1].max() - time.perf_counter() + GRACE_S
    done, late = await asyncio.wait(tasks, timeout=timeout)
    for task in late:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    for (
        task
    ) in done:  # a dropped connection shows up as unanswered requests; anything else is a bug
        if not isinstance(exc := task.exception(), websockets.ConnectionClosed | None):
            raise exc
    await asyncio.gather(*(c.close() for c in conns), return_exceptions=True)
    return Replies(due, sent, send_done, received, server_ms, wrong, dict(errors))


def summarize(r: Replies, warmup: int, target_ms: float) -> dict[str, Any]:
    """Statistics of one run without its first `warmup` requests per stream.

    `passed`: at least 99 of 100 requests answered within target_ms (counted, not
    read off an interpolated percentile), none unanswered, and no wrong answer or
    server error at any time, warm-up included. `valid`: the load generator kept its
    own schedule.
    """
    due, sent, received = r.due[:, warmup:], r.sent[:, warmup:], r.received[:, warmup:]
    ms = (received - due) * 1000
    ok = ms[np.isfinite(ms)]
    # Late only from the moment the stream could send: its previous send had returned.
    free = np.hstack([r.due[:, :1], r.send_done[:, :-1]])[:, warmup:]
    lag = (sent - np.fmax(due, free)) * 1000
    lag_p99 = float(np.nanpercentile(lag, 99)) if np.isfinite(lag).any() else float("inf")
    unanswered = int(ms.size - ok.size)
    out: dict[str, Any] = {
        "streams": int(ms.shape[0]),
        "requests": int(ms.size),
        "unanswered": unanswered,
        "errors": r.errors,
        "wrong_answers": r.wrong,
        "send_lag_p99_ms": round(lag_p99, 3),
        "valid": lag_p99 <= MAX_SEND_LAG_MS,
        "passed": False,
    }
    if ok.size:
        for name, q in (("p50", 50), ("p95", 95), ("p99", 99), ("p99.9", 99.9), ("max", 100)):
            out[name] = round(float(np.percentile(ok, q)), 2)
        out["worst_stream_p99"] = round(
            max(float(np.nanpercentile(row, 99)) for row in ms if np.isfinite(row).any()), 2
        )
        # An unanswered request missed the target too.
        late = ~(ms <= target_ms)
        out["over_target"] = round(float(late.mean()), 6)
        # A few bad seconds point at the machine, many at the server.
        second = (due - due.min()).astype(int)
        out["seconds"] = int(second.max()) + 1
        out["seconds_with_late_answers"] = len(np.unique(second[late]))
        out["over_target_by_second"] = np.bincount(second[late], minlength=0).tolist()
        server = r.server_ms[:, warmup:]
        out["server_p50"], out["server_p99"] = (
            round(float(np.nanpercentile(server, q)), 2) for q in (50, 99)
        )
        out["passed"] = bool(late.mean() <= 0.01 and unanswered == r.wrong == 0 and not r.errors)
    return out


# ── Capacity search ───────────────────────────────────────────────────────────


async def find_capacity(probe: Callable[[int], Awaitable[bool]], limit: int = MAX_STREAMS) -> int:
    """Largest n in [0, limit] with probe(n) true: doubles until a failure, then bisects.

    Assumes more load is never easier. Where that fails the result is a load that
    passed, not necessarily the largest one.
    """
    best, n = 0, 1
    while n <= limit and await probe(n):
        best, n = n, 2 * n
    low, high = best, min(n, limit + 1)
    while high - low > 1:
        mid = (low + high) // 2
        if await probe(mid):
            low = mid
        else:
            high = mid
    return low


# ── Server ────────────────────────────────────────────────────────────────────


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


def _get(url: str) -> str:
    with urllib.request.urlopen(url, timeout=5) as r:
        body: bytes = r.read()
        return body.decode()


@contextlib.contextmanager
def fresh_server(args: argparse.Namespace) -> Iterator[int]:
    """uvicorn with the checkpoint loaded and warmed up; yields its port."""
    port = _free_port()
    env = {
        **os.environ,
        "CORTEX_MODEL": args.model,
        "CORTEX_CHECKPOINT": str(args.checkpoint),
        "CORTEX_LOG_LEVEL": "WARNING",
    }
    if args.threads:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(args.threads)
    app = ["--app-dir", "scripts", "serve_gru:app"] if args.gru else ["cortex.serve.app:app"]
    cmd = [sys.executable, "-m", "uvicorn", *app, "--port", str(port)]
    proc = subprocess.Popen([*cmd, "--log-level", "warning"], env=env)
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with code {proc.returncode}")
            try:
                _get(f"http://127.0.0.1:{port}/ready")
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                time.sleep(0.2)
        yield port
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def batch_totals(port: int) -> tuple[float, float]:
    """(requests, batches) the server has run so far."""
    text = _get(f"http://127.0.0.1:{port}/metrics/")
    total, count = (
        float(re.findall(rf"^cortex_batch_size_{k} (\S+)$", text, re.MULTILINE)[0])
        for k in ("sum", "count")
    )
    return total, count


# ── Runs ──────────────────────────────────────────────────────────────────────


async def measure(
    port: int,
    pool: Pool,
    n_streams: int,
    n_measured: int,
    aligned: bool,
    seed: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    warmup = round(args.warmup_s * 1000 / args.interval_ms)
    before = batch_totals(port)
    gc.collect()
    gc.disable()  # a collection here would count as server latency
    try:
        replies = await replay(
            f"ws://127.0.0.1:{port}/stream",
            pool,
            n_streams,
            warmup + n_measured,
            args.interval_ms,
            aligned,
            seed,
        )
    finally:
        gc.enable()
    after = batch_totals(port)
    out = summarize(replies, warmup, args.target_ms)
    # Over the whole run: warm-up traffic has the same load.
    out["mean_batch"] = round((after[0] - before[0]) / max(after[1] - before[1], 1), 2)
    return out


def _line(r: dict[str, Any]) -> str:
    verdict = "ok" if r["passed"] else "over"
    return (
        f"{r['streams']:>4} people: p50={r.get('p50')} p99={r.get('p99')} max={r.get('max')} ms  "
        f"unanswered={r['unanswered']} wrong={r['wrong_answers']} batch={r['mean_batch']}  "
        f"{verdict}{'' if r['valid'] else '  INVALID: load generator ran late'}"
        f"{'  errors: ' + str(r['errors']) if r['errors'] else ''}"
    )


def long_run(pool: Pool, n_streams: int, aligned: bool, args: argparse.Namespace) -> dict[str, Any]:
    """`args.answers` answers at one load, split over fresh servers."""
    per_stream = -(-args.answers // (args.repeats * n_streams))
    repeats = []
    for seed in range(args.repeats):
        with fresh_server(args) as port:
            repeats.append(
                asyncio.run(measure(port, pool, n_streams, per_stream, aligned, seed, args))
            )
        print("  " + _line(repeats[-1]), flush=True)
    return {
        "streams": n_streams,
        "arrivals": "at the same instant" if aligned else "independently",
        "passed": all(r["passed"] and r["valid"] for r in repeats),
        "repeats": repeats,
    }


def search(pool: Pool, args: argparse.Namespace) -> tuple[int, list[dict[str, Any]]]:
    """Short probes for the largest passing load; the long run has the last word."""
    probes: list[dict[str, Any]] = []
    n_measured = round(args.probe_s * 1000 / args.interval_ms)

    async def run(port: int) -> int:
        async def probe(n: int) -> bool:
            r = await measure(port, pool, n, n_measured, False, args.repeats + len(probes), args)
            probes.append(r)
            print("  probe " + _line(r), flush=True)
            await asyncio.sleep(1)
            return bool(r["passed"] and r["valid"])

        return await find_capacity(probe)

    with fresh_server(args) as port:
        return asyncio.run(run(port)), probes


# ── Report ────────────────────────────────────────────────────────────────────


def _span(point: dict[str, Any], key: str) -> str:
    """One value per repeat, collapsed to a range."""
    values = [r[key] for r in point["repeats"] if key in r]
    if not values:
        return "—"
    lo, hi = min(values), max(values)
    return f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"


def write_report(meta: dict[str, Any], points: list[dict[str, Any]], out: Path) -> None:
    def misses(p: dict[str, Any]) -> str:
        shares = [r.get("over_target", 1.0) for r in p["repeats"]]
        return f"{100 * sum(shares) / len(shares):.2f}%"

    rows = [
        f"| {p['streams']} | {p['arrivals']} | {_span(p, 'p50')} | **{_span(p, 'p99')}** | "
        f"{_span(p, 'p99.9')} | {_span(p, 'max')} | {misses(p)} | "
        f"{sum(r['unanswered'] for r in p['repeats'])} / "
        f"{sum(r['wrong_answers'] for r in p['repeats'])} | {_span(p, 'mean_batch')} | "
        f"{'yes' if p['passed'] else 'no'} |"
        for p in points
    ]
    capacity = meta["capacity"]
    if capacity is not None:
        headline = (
            f"**{capacity} {'person' if capacity == 1 else 'people'} at once**, arriving "
            f"independently, with 99 of 100 answers inside {meta['target_ms']:g} ms on every "
            "repeat."
            if capacity
            else f"**Not met for one person** at {meta['target_ms']:g} ms."
        )
        for p in points:
            n_ok = sum(r["passed"] and r["valid"] for r in p["repeats"])
            if 0 < p["streams"] <= capacity and not p["passed"]:
                headline += (
                    f" With {p['streams']} arriving {p['arrivals']}, "
                    f"{n_ok} of {len(p['repeats'])} repeats met it."
                )
    else:
        headline = f"Target: 99 of 100 answers within {meta['target_ms']:g} ms."
    env = ", ".join(f"{k}={v}" for k, v in meta["server_env"].items()) or "defaults"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""# Latency at a live pace

{headline}

Measured {meta['date']} on **{meta['hardware']}** (torch {meta['torch']}).
Model: `{meta['checkpoint']}`, {meta['params'] / 1e6:.2f} M parameters.
Server settings: {env}.

| People | Requests arrive | p50 ms | p99 ms | p99.9 ms | max ms | Over {meta['target_ms']:g} ms \
| Unanswered / wrong | Mean batch | Target met |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Ranges are the lowest and highest of {meta['repeats']} freshly started servers.

Each person sends the last {meta['window_ms']} ms of spikes every {meta['interval_ms']} ms over \
`/stream`, on a clock that
never waits for the server, and each answer is timed from when its request was due. Windows are
consecutive real MC_Maze val windows ({meta['events_mean']:.0f} events on average, at most \
{meta['events_max']}). "Wrong" compares every
answer with the same model run offline. The time covers JSON, validation, queueing, batching and
the model on one machine, and leaves out recording hardware, network and display. Replaying a
recording shows speed, not better control.

```bash
{meta['command']}
```

Raw numbers, with every probe: `{out.with_suffix('.json').name}`.
""")
    out.with_suffix(".json").write_text(json.dumps(meta | {"points": points}, indent=2) + "\n")
    print(f"Results written to {out} (+ .json)")


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--gru", action="store_true", help="--checkpoint is a GRU baseline")
    p.add_argument("--model", choices=list(PRESETS), default="xs")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--streams", type=int, nargs="+", default=[1], help="people at once; repeatable")
    p.add_argument(
        "--find-capacity",
        action="store_true",
        help="also search for the most people within the target, and measure that load",
    )
    p.add_argument(
        "--interval-ms", type=int, default=10, help="one request per person per interval"
    )
    p.add_argument("--target-ms", type=float, default=10.0, help="p99 target")
    p.add_argument("--answers", type=int, default=100_000, help="per load point, over all repeats")
    p.add_argument("--repeats", type=int, default=3, help="fresh servers per load point")
    p.add_argument("--warmup-s", type=float, default=3.0, help="discarded traffic per run")
    p.add_argument("--probe-s", type=float, default=15.0, help="length of a capacity probe")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for the server")
    p.add_argument("--output", type=Path, default=None, help="write markdown + json report")
    args = p.parse_args()
    if args.interval_ms % BIN_MS:
        p.error(f"--interval-ms must be a multiple of the {BIN_MS} ms input bin")
    configure_logging(level="WARNING")
    if args.threads:  # hardware_name() reports this process's count
        torch.set_num_threads(args.threads)

    device = server_device()
    loaded = load(args, device)
    pool = build_pool(loaded, device, args.data_root, args.interval_ms)
    points = []
    for n in args.streams:
        print(f"{n} at once, {args.answers} answers over {args.repeats} fresh servers", flush=True)
        points.append(long_run(pool, n, False, args))

    capacity, probes = None, []
    if args.find_capacity:
        print("Searching for the most people within the target", flush=True)
        capacity, probes = search(pool, args)
        while capacity > 0:
            known = next((q for q in points if q["streams"] == capacity), None)
            point = known or long_run(pool, capacity, False, args)
            if known is None:
                points.append(point)
            if point["passed"]:
                break
            capacity -= max(1, capacity // 20)
        if capacity > 1:  # the worst case: everyone's request lands at the same instant
            points.append(long_run(pool, capacity, True, args))
        print(f"Capacity: {capacity} at once within {args.target_ms:g} ms")

    if args.output:
        meta = {
            "date": time.strftime("%Y-%m-%d"),
            "hardware": hardware_name(device),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "threads": args.threads,
            "checkpoint": str(args.checkpoint),
            "params": sum(q.numel() for q in loaded.model.parameters()),
            "window_ms": int(loaded.protocol.get("window_ms", 600)),
            "server_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("CORTEX_")},
            "interval_ms": args.interval_ms,
            "target_ms": args.target_ms,
            "repeats": args.repeats,
            "warmup_s": args.warmup_s,
            "events_mean": float(np.mean(pool.n_events)),
            "events_max": max(pool.n_events),
            "capacity": capacity,
            "command": "python scripts/latency_test.py " + shlex.join(sys.argv[1:]),
            "probes": probes,
        }
        write_report(meta, points, args.output)


if __name__ == "__main__":
    main()
