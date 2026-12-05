"""End-to-end demo: start the server, send a REST decode, stream WebSocket frames.

Runs Cortex-XS on whatever device is available (CPU is fine) with random
weights unless CORTEX_CHECKPOINT is set, so predictions are meaningless; the
point is to see the full request path (validation -> scheduler -> worker ->
response) and the latency breakdown the API reports.

    make demo
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import subprocess
import sys
import time

import httpx
import websockets

PORT = int(os.environ.get("DEMO_PORT", "8085"))
BASE = f"http://127.0.0.1:{PORT}"


def _window(seed: int, n_events: int = 256) -> list[dict[str, int]]:
    rng = random.Random(seed)
    return [
        {
            "neuron_id": rng.randrange(137),
            "time_bin": rng.randrange(120),
            "value": rng.randint(1, 3),
        }
        for _ in range(n_events)
    ]


def _wait_ready(proc: subprocess.Popen[bytes], timeout_s: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            if httpx.get(f"{BASE}/ready", timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("server did not become ready")


async def _stream(n_frames: int) -> None:
    async with websockets.connect(f"ws://127.0.0.1:{PORT}/stream") as ws:
        for seq in range(n_frames):
            await ws.send(json.dumps({"sequence_number": seq, "events": _window(100 + seq)}))
            msg = json.loads(await ws.recv())
            vx, vy = msg["behavior"]
            print(f"  frame {seq}: velocity=({vx:+.3f}, {vy:+.3f})  {msg['latency_ms']:.1f} ms")
        # A malformed frame gets a per-frame error; the session stays up.
        await ws.send(json.dumps({"sequence_number": n_frames, "events": [{"neuron_id": 99999}]}))
        print(f"  bad frame -> {json.loads(await ws.recv())['status']} (session still open)")


def main() -> None:
    env = {
        **os.environ,
        "CORTEX_MODEL": os.environ.get("CORTEX_MODEL", "xs"),
        "CORTEX_LOG_LEVEL": "WARNING",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "cortex.serve.app:app",
            "--port",
            str(PORT),
            "--log-level",
            "warning",
        ],
        env=env,
    )
    try:
        print(f"Starting server on {BASE} (Cortex-{env['CORTEX_MODEL'].upper()}) ...")
        _wait_ready(proc)
        health = httpx.get(f"{BASE}/health").json()
        print(
            f"Ready. weights={health['weights_source']}  "
            f"tokens={health['token_bin_ms']} ms (input {health['input_bin_ms']} ms bins)"
        )

        print("\nREST /decode, one 600 ms window (256 spike events):")
        body = {"request_id": "demo-1", "session_id": "demo", "events": _window(1)}
        r = httpx.post(f"{BASE}/decode", json=body, timeout=10.0).json()
        print(
            f"  velocity={r['behavior']}\n  latency={r['latency_ms']:.1f} ms "
            f"(queue {r['queue_wait_ms']:.1f} + inference {r['inference_ms']:.1f})"
        )

        print("\nWebSocket /stream, 5 frames:")
        asyncio.run(_stream(5))

        print("\nPrometheus /metrics (excerpt):")
        for line in httpx.get(f"{BASE}/metrics/").text.splitlines():
            if line.startswith(("cortex_requests_total", "cortex_batch_size_count")):
                print(f"  {line}")
    finally:
        proc.terminate()
        proc.wait(timeout=15)


if __name__ == "__main__":
    main()
