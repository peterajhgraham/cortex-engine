"""Load test: maximum throughput of the inference engine, scheduler against naive batch-1.

Every client sends its next request as soon as the last answer arrives, which keeps
the server saturated. That is the right load for requests per second and the wrong
one for the latency goal: when the server stalls, the clients stop sending, so a
stall is counted once per client instead of once per request it would have delayed.
Whether answers arrive within 10 ms at a live pace is measured by
scripts/latency_test.py.

Modes
-----
  scheduler  (default)
      The production path minus HTTP: InferenceWorker + continuous-batching
      Scheduler, requests submitted via scheduler.submit() from `concurrency`
      closed-loop clients.

  naive
      The 1x baseline: one request at a time, batch size 1, no scheduler, a
      direct synchronous forward per request.  Same model, same device, same
      payloads.  `--compare` runs naive then scheduler and reports the ratio.

  http  (--url http://host:port)
      End-to-end through uvicorn + JSON against a live server.

Methodology
-----------
* `--warmup-requests` requests are sent through the measured path first and
  discarded, so one-time costs (allocator growth, cuDNN/Triton autotune, lazy
  CUDA init) do not land in the percentiles.
* Requests are built before the clock starts: the client shares a process with the
  server, so building them in the loop would count as server time.
* `--events` is raw events per request, drawn at random, so some repeat a
  (neuron, bin); the worker sums those, so the model sees somewhat fewer tokens.
* Every request has a hard timeout; a stall shows up as a failure count, not a
  hung benchmark.
* The scheduler run records the real batch-size distribution from the worker,
  so "batches contain N requests" is measured, not assumed.
* Weights are random unless --checkpoint is given.  Latency does not depend on
  weight values, but the report says which was used.

Usage
-----
  python scripts/load_test.py --compare --concurrency 8 --requests 500
  python scripts/load_test.py --model s --concurrency 32 --requests 2000
  python scripts/load_test.py --url http://localhost:8080 --concurrency 32
  python scripts/load_test.py --model s --checkpoint CKPT --use-kernels   # CUDA: fused tokenizer
  python scripts/load_test.py --model s --checkpoint CKPT --compile       # CUDA graphs per bucket
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import math
import platform
import random
import time
from pathlib import Path
from typing import Any

# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_payload(request_id: str, n_events: int, seed: int) -> dict[str, Any]:
    """Synthetic window: MC_Maze-like ranges (137 neurons, 120 bins of 5 ms)."""
    rng = random.Random(seed)
    return {
        "request_id": request_id,
        "session_id": "load_test",
        "events": [
            {
                "neuron_id": rng.randint(0, 136),
                "time_bin": rng.randint(0, 119),
                "value": rng.randint(1, 3),
            }
            for _ in range(n_events)
        ],
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sv = sorted(values)
    idx = (len(sv) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return sv[lo]
    return sv[lo] + (sv[hi] - sv[lo]) * (idx - lo)


def compute_stats(latencies: list[float]) -> dict[str, float]:
    if not latencies:
        return {}
    out: dict[str, float] = {
        "count": len(latencies),
        "mean": round(sum(latencies) / len(latencies), 2),
        "min": round(min(latencies), 2),
    }
    for p in (50, 75, 90, 95, 99):
        out[f"p{p}"] = round(percentile(latencies, p), 2)
    out["max"] = round(max(latencies), 2)
    return out


def _build_worker(
    model_name: str, checkpoint: str | None, use_kernels: bool, compile_buckets: Any
) -> tuple[Any, Any]:
    from cortex.models.config import PRESETS
    from cortex.serve.app import ServerSettings
    from cortex.serve.worker import InferenceWorker, load_model_with_protocol, rebin_factor
    from cortex.utils.device import select_device

    config = PRESETS[model_name].model_copy(update={"use_kernels": use_kernels})
    device = select_device()
    model, config, protocol = load_model_with_protocol(
        config, checkpoint_path=checkpoint, device=device
    )
    time_rebin = rebin_factor(protocol, ServerSettings.model_fields["input_bin_ms"].default)
    worker = InferenceWorker(
        model=model,
        config=config,
        device=device,
        time_rebin=time_rebin,
        compile_buckets=compile_buckets,
    )
    worker.warmup(3)
    return worker, device


def _forward_passes() -> dict[str, int]:
    """Worker forward passes so far, by path (compiled bucket or eager)."""
    from prometheus_client import REGISTRY

    return {
        path: int(REGISTRY.get_sample_value("cortex_forward_passes_total", {"path": path}) or 0)
        for path in ("compiled", "eager")
    }


# ── Naive baseline: sequential, batch=1, no scheduler ─────────────────────────


def run_naive(worker: Any, n_requests: int, n_events: int, warmup: int) -> dict[str, Any]:
    for i in range(warmup):
        worker.infer([_make_payload(f"w{i}", n_events, seed=10_000 + i)])
    latencies: list[float] = []
    payloads = [_make_payload(f"req_{i:05d}", n_events, seed=i) for i in range(n_requests)]
    t_wall = time.perf_counter()
    for payload in payloads:
        t0 = time.perf_counter()
        worker.infer([payload])
        latencies.append((time.perf_counter() - t0) * 1000)
    total_s = time.perf_counter() - t_wall
    return {
        "mode": "naive_sequential_batch1",
        "concurrency": 1,
        "successes": len(latencies),
        "failures": 0,
        "throughput_rps": round(len(latencies) / total_s, 1),
        "total_s": round(total_s, 2),
        "latency_ms": compute_stats(latencies),
        "batch_sizes": {1: n_requests},
    }


# ── Scheduler path ────────────────────────────────────────────────────────────


async def run_scheduler(
    worker: Any,
    n_requests: int,
    concurrency: int,
    n_events: int,
    warmup: int,
    max_batch: int,
    batch_timeout_ms: float,
    request_timeout_ms: float,
) -> dict[str, Any]:
    from cortex.serve.scheduler import Scheduler

    batch_sizes: collections.Counter[int] = collections.Counter()
    recording = False
    inner_run_batch = worker.run_batch

    async def recording_run_batch(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if recording:
            batch_sizes[len(payloads)] += 1
        result: list[dict[str, Any]] = await inner_run_batch(payloads)
        return result

    worker.run_batch = recording_run_batch
    scheduler = Scheduler(
        worker=worker,
        max_batch_size=max_batch,
        batch_timeout_ms=batch_timeout_ms,
        request_timeout_ms=request_timeout_ms,
    )
    sched_task = asyncio.create_task(scheduler.run())

    latencies: list[float] = []
    errors: collections.Counter[str] = collections.Counter()

    async def client(ids: list[int], record: bool) -> None:
        for i in ids:
            payload = payloads[i]
            t0 = time.perf_counter()
            try:
                await scheduler.submit(payload)
            except Exception as exc:  # benchmark harness: count every failure type
                errors[type(exc).__name__] += 1
                continue
            if record:
                latencies.append((time.perf_counter() - t0) * 1000)

    def split(ids: list[int]) -> list[list[int]]:
        return [ids[k::concurrency] for k in range(concurrency)]

    payloads = {
        i: _make_payload(f"req_{i:05d}", n_events, seed=i) for i in range(-warmup, n_requests)
    }
    # Warmup through the same path, discarded
    await asyncio.gather(*[client(c, False) for c in split(list(range(-warmup, 0)))])
    errors.clear()

    recording = True
    t_wall = time.perf_counter()
    await asyncio.gather(*[client(c, True) for c in split(list(range(n_requests)))])
    total_s = time.perf_counter() - t_wall
    recording = False

    await scheduler.stop()
    await sched_task
    worker.run_batch = inner_run_batch

    n_batches = sum(batch_sizes.values())
    return {
        "mode": "scheduler",
        "concurrency": concurrency,
        "max_batch": max_batch,
        "batch_timeout_ms": batch_timeout_ms,
        "successes": len(latencies),
        "failures": sum(errors.values()),
        "failure_types": dict(errors),
        "throughput_rps": round(len(latencies) / total_s, 1) if total_s > 0 else 0.0,
        "total_s": round(total_s, 2),
        "latency_ms": compute_stats(latencies),
        "batch_sizes": dict(sorted(batch_sizes.items())),
        "mean_batch_size": round(n_requests / n_batches, 2) if n_batches else 0.0,
    }


# ── HTTP runner ───────────────────────────────────────────────────────────────


async def run_http(
    url: str, n_requests: int, concurrency: int, n_events: int, warmup: int
) -> dict[str, Any]:
    import httpx

    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors: collections.Counter[str] = collections.Counter()

    async with httpx.AsyncClient(base_url=url, timeout=30.0) as http:

        async def one(payload: dict[str, Any]) -> None:
            async with semaphore:
                t0 = time.perf_counter()
                try:
                    r = await http.post("/decode", json=payload)
                except httpx.HTTPError as exc:
                    errors[type(exc).__name__] += 1
                    return
                if r.status_code == 200:
                    latencies.append((time.perf_counter() - t0) * 1000)
                else:
                    errors[f"HTTP {r.status_code}"] += 1

        payloads = [
            _make_payload(f"req_{i:05d}", n_events, seed=i) for i in range(-warmup, n_requests)
        ]
        await asyncio.gather(*[one(p) for p in payloads[:warmup]])
        latencies.clear()
        errors.clear()
        t0 = time.perf_counter()
        await asyncio.gather(*[one(p) for p in payloads[warmup:]])
        total_s = time.perf_counter() - t0

    return {
        "mode": f"http:{url}",
        "concurrency": concurrency,
        "successes": len(latencies),
        "failures": sum(errors.values()),
        "failure_types": dict(errors),
        "throughput_rps": round(len(latencies) / total_s, 1),
        "total_s": round(total_s, 2),
        "latency_ms": compute_stats(latencies),
    }


# ── Report writer ─────────────────────────────────────────────────────────────


def _row(r: dict[str, Any]) -> str:
    lat = r["latency_ms"]
    return (
        f"| {r['mode']} | {r['concurrency']} | {r.get('mean_batch_size', 1)} | "
        f"**{r['throughput_rps']}** | {lat.get('p50')} | {lat.get('p95')} | "
        f"**{lat.get('p99')}** | {lat.get('max')} | {r['failures']} |"
    )


def _execution(meta: dict[str, Any]) -> str:
    buckets = meta.get("compile_buckets")
    if meta["hardware"] == "remote":
        return "the server's (CORTEX_COMPILE, CORTEX_USE_KERNELS)"
    if not buckets:
        return "eager" + (", fused tokenizer" if meta.get("use_kernels") else "")
    return (
        'torch.compile(mode="reduce-overhead"), padded to batch buckets '
        f"{buckets['batch']} and event buckets {buckets['events']} "
        "(per-run compiled/eager pass counts are in the .json)"
    )


def write_report(meta: dict[str, Any], runs: list[dict[str, Any]], output: Path) -> None:
    remote = meta["hardware"] == "remote"
    scope = (
        "over HTTP, JSON included."
        if remote
        else "from `scheduler.submit()` (or the direct forward call in naive mode) to the "
        "result, without HTTP/JSON."
    )
    model = (
        "whatever the server at --url has loaded"
        if remote
        else f"Cortex-{meta['model'].upper()} ({meta['weights']} weights)"
    )
    lines = [
        "# Inference Engine Load Test",
        "",
        f"Measured: {meta['date']}  ",
        f"Hardware: {meta['hardware']}  ",
        f"Model: {model}  ",
        f"Events per request: {meta['n_events']}  ",
        f"Forward: {_execution(meta)}  ",
        f"Measured requests per run: {meta['n_requests']} "
        f"(after {meta['warmup']} discarded warmup requests)",
        "",
        "Throughput with the server kept saturated: each client sends its next request as",
        "soon as the last answer arrives. The latencies are what a saturated server gives,",
        scope,
        "They do not say whether the 10 ms goal is met at a live pace;",
        "`scripts/latency_test.py` measures that.",
        "",
        "| Mode | Concurrency | Mean batch | Throughput (req/s) | p50 ms | p95 ms "
        "| p99 ms | max ms | Failures |",
        "|---|---|---|---|---|---|---|---|---|",
        *[_row(r) for r in runs],
        "",
    ]
    naive = next((r for r in runs if r["mode"].startswith("naive")), None)
    sched = next((r for r in runs if r["mode"] == "scheduler"), None)
    if naive and sched and naive["throughput_rps"] > 0:
        ratio = sched["throughput_rps"] / naive["throughput_rps"]
        lines += [
            f"**Throughput vs naive baseline: {ratio:.2f}x** "
            f"({sched['throughput_rps']} vs {naive['throughput_rps']} req/s).",
            "",
        ]
    if sched:
        lines += [
            "## Batch-size distribution (scheduler run, measured)",
            "",
            "| Batch size | Batches |",
            "|---|---|",
            *[f"| {k} | {v} |" for k, v in sched["batch_sizes"].items()],
            "",
            f"Scheduler config: max_batch={sched['max_batch']}, "
            f"batch_timeout={sched['batch_timeout_ms']} ms.",
            "",
        ]
    lines += [
        "## Reproduce",
        "",
        "```bash",
        f"python scripts/load_test.py {meta['argv']}",
        "```",
        "",
        "Raw numbers: the `.json` file next to this report.",
        "",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    output.with_suffix(".json").write_text(json.dumps({"meta": meta, "runs": runs}, indent=2))
    print(f"Results written to {output} (+ .json)")


# ── Entry point ───────────────────────────────────────────────────────────────


def main() -> None:
    import sys

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--url", default=None, help="HTTP server URL; omit for in-process")
    parser.add_argument("--mode", choices=["scheduler", "naive"], default="scheduler")
    parser.add_argument("--compare", action="store_true", help="run naive then scheduler")
    parser.add_argument("--model", choices=["xs", "s", "m"], default="s")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--use-kernels", action="store_true", help="fused Triton tokenizer (CUDA only)"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help='torch.compile(mode="reduce-overhead") over bucketed shapes (CUDA graphs on CUDA)',
    )
    parser.add_argument(
        "--compile-max-events",
        type=int,
        default=None,
        help="largest event bucket with --compile (default: the CORTEX_COMPILE_MAX_EVENTS default)",
    )
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--warmup-requests", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--events", type=int, default=256)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--batch-timeout-ms", type=float, default=0.0)
    parser.add_argument("--request-timeout-ms", type=float, default=10_000.0)
    parser.add_argument("--output", type=Path, default=None, help="write markdown + json report")
    args = parser.parse_args()

    from cortex.utils.logging import configure_logging

    configure_logging(level="WARNING")
    runs: list[dict[str, Any]] = []
    compile_buckets = None
    if args.url:
        runs.append(
            asyncio.run(
                run_http(
                    args.url, args.requests, args.concurrency, args.events, args.warmup_requests
                )
            )
        )
        hardware, software = "remote", {}
    else:
        import torch

        from cortex.serve.app import ServerSettings
        from cortex.serve.worker import CompileBuckets
        from cortex.utils.device import hardware_name

        if args.compile:
            max_events = args.compile_max_events or (
                ServerSettings.model_fields["compile_max_events"].default
            )
            compile_buckets = CompileBuckets.up_to(args.max_batch, max_events)
        worker, device = _build_worker(
            args.model, args.checkpoint, args.use_kernels, compile_buckets
        )
        hardware = hardware_name(device)
        software = {"torch": torch.__version__, "cuda": torch.version.cuda}
        print(f"Hardware: {hardware}")
        if args.compare or args.mode == "naive":
            before = _forward_passes()
            runs.append(run_naive(worker, args.requests, args.events, args.warmup_requests))
            runs[-1]["forward_passes"] = {k: v - before[k] for k, v in _forward_passes().items()}
        if args.compare or args.mode == "scheduler":
            before = _forward_passes()
            runs.append(
                asyncio.run(
                    run_scheduler(
                        worker,
                        args.requests,
                        args.concurrency,
                        args.events,
                        args.warmup_requests,
                        args.max_batch,
                        args.batch_timeout_ms,
                        args.request_timeout_ms,
                    )
                )
            )
            runs[-1]["forward_passes"] = {k: v - before[k] for k, v in _forward_passes().items()}
        worker.shutdown()

    for r in runs:
        lat = r["latency_ms"]
        print(
            f"{r['mode']:>24}: {r['throughput_rps']:>8} req/s  p50={lat.get('p50')}  "
            f"p99={lat.get('p99')}  max={lat.get('max')}  failures={r['failures']}  "
            f"batches={r.get('batch_sizes')}  forward_passes={r.get('forward_passes')}"
        )

    if args.output:
        meta = {
            "date": time.strftime("%Y-%m-%d"),
            "hardware": hardware,
            "model": args.model,
            "weights": "checkpoint" if args.checkpoint else "random",
            "use_kernels": args.use_kernels,
            "compile_buckets": compile_buckets._asdict() if compile_buckets else None,
            "python": platform.python_version(),
            **software,
            "n_events": args.events,
            "n_requests": args.requests,
            "warmup": args.warmup_requests,
            "argv": " ".join(sys.argv[1:]),
        }
        write_report(meta, runs, args.output)


if __name__ == "__main__":
    main()
