# Serving Benchmarks

Status: **A10 numbers need a rerun.** The CPU numbers below were measured through
the real scheduler path, before serving began merging repeated (neuron, bin)
events and dropping zero-count events (2026-12-21); the synthetic payloads contain
repeats, so a re-run sends fewer tokens per request. The previous A10 numbers came
from a harness that skipped the scheduler; they are kept at the bottom and labelled
as such.

## How to measure

`python scripts/load_test.py --compare --model s --concurrency 8 --requests 500 --output <report>.md`
runs the naive batch-1 baseline and the continuous-batching scheduler on the same
model, device and payloads (`make bench-serving` writes `benchmarks/serving/latest.md`).
The A10 commands, in order, are in
[ROADMAP item 1](../../ROADMAP.md#1-a10-re-run-of-the-numbers-that-need-a-gpu).

The harness ([`scripts/load_test.py`](../../scripts/load_test.py)):

- sends requests through `Scheduler.submit()`, the same path `/decode` uses (HTTP excluded);
- throws away `--warmup-requests` requests before it starts timing;
- records the actual batch-size distribution from the worker;
- puts a hard timeout on every request, so a stall shows up as a failure instead of hanging the run;
- runs the naive baseline (sequential, batch=1, no scheduler) on the same hardware for the throughput ratio.

## CPU (measured, 4-thread x86 container, random weights)

400 measured requests after 32 warmup requests, 256 events per request, concurrency 8, max_batch 32, batch_timeout 5 ms
(the default then; it is now 0, see [Batch timeout](#batch-timeout-5-ms-vs-0) below).

| Model | Mode | Mean batch | Throughput (req/s) | p50 ms | p99 ms |
|---|---|---|---|---|---|
| Cortex-XS | naive, batch=1 | 1 | 159.9 | 5.8 | 8.2 |
| Cortex-XS | scheduler | 8 | 184.4 (**1.15×**) | 40.1 | 99.0 |
| Cortex-S | naive, batch=1 | 1 | 27.4 | 34.5 | 49.2 |
| Cortex-S | scheduler | 8 | 31.9 (**1.16×**) | 247.7 | 307.0 |

Full reports: [`cpu/cortex_xs.md`](cpu/cortex_xs.md), [`cpu/cortex_s.md`](cpu/cortex_s.md).

**What this shows.** On CPU, batching barely helps throughput (about 1.15×) and makes
latency much worse. A single request already saturates the cores, so
batch-8 takes roughly 8× as long as batch-1. Continuous batching pays off when one
request leaves the hardware idle, which is the GPU case. These CPU numbers are not
evidence for or against the A10 SLO. They show that the scheduler works
(no failures, batches of 8 form as expected) and give the per-device
baseline that a throughput claim has to be measured against.

## Batch timeout: 5 ms vs 0

Measured 2026-12-05, same 4-thread x86 container. Settings alternate run by run in one session,
because this container's speed varies between days: the 5 ms Cortex-XS c=8 row above (184 req/s,
2026-11-29) measured 147–157 req/s here. Raw numbers: [`cpu/batch_timeout.json`](cpu/batch_timeout.json).

**A bug first.** With `batch_timeout_ms=0`, `_collect_batch` took one request and stopped, even
with others already queued: Cortex-XS at c=8 ran at batch size 1.0 and 76–83 req/s. The
scheduler now takes everything already queued before it waits for more
(`test_zero_timeout_still_batches_what_is_queued`). The rows below are after that fix.

| Workload | Metric | 5 ms wait (old default) | 0 ms (new default) |
|---|---|---|---|
| `/stream`, 1 session, Cortex-XS checkpoint, real MC_Maze windows every 50 ms | round trip mean / p50 / p99 | 19.3 / 18.6 / 29.7 and 18.9 / 18.5 / 24.7 ms | **14.0 / 13.6 / 21.3 ms** |
| Load test, Cortex-XS, 1 client | throughput; p50 / p99 | 58.0, 55.5 req/s; 16.6–17.3 / 21.8–23.8 ms | **84.6, 81.8 req/s; 11.1–11.5 / 15.9–18.0 ms** |
| Load test, Cortex-XS, 8 clients | throughput; p50 | 157.2, 146.9 req/s; 46.8, 50.9 ms | **173.4, 185.2 req/s; 43.0, 41.8 ms** |
| Load test, Cortex-S, 8 clients | throughput; p50 | 26.0, 26.5 req/s; 292 ms | 26.7, 28.0 req/s; 282–291 ms |

Each cell lists every run. Mean batch size was 8.0 at c=8 with either setting, because requests
queue while the previous batch runs. p99 at 400 requests moves by ±40 ms between repeats of the
same setting at c=8, so it is not compared there.

So the default is now 0, in the scheduler, the server settings, `load_test.py`, docker-compose
and the Helm values. A wait only helps when the device would otherwise idle between arrivals,
which a closed-loop CPU test never shows. The A10 rerun (ROADMAP item 1) should run
`--batch-timeout-ms 0` and `5` side by side before that default is trusted on GPU.

**In-server worker time.** The worker's `cortex_inference_latency_seconds` averaged 12.0–12.4 ms
per `/stream` frame against 6.7–7.0 ms for the same forward called back-to-back. That is not server
overhead: the same forward paced at 50 ms is 12–13 ms in a plain script too, on the main thread or
on an executor thread. Intra-op CPU threads go idle between frames and pay to wake up. 4 threads
was the best paced setting (1: 17.9 ms, 2: 13.1, 3: 15.0, 4: 12.9), and `OMP_WAIT_POLICY=ACTIVE`
made it 31 ms by starving the other threads. The 23 ms recorded on 2026-11-30 in
[`../profiling/stream_cache.md`](../profiling/stream_cache.md) is the same effect on a slower
container that day (its forward was 10 ms). This is a CPU artefact; it says nothing about the GPU path.

## Superseded: earlier A10 numbers (scheduler bypassed)

Measured 2026-05-19 on an NVIDIA A10 with the previous `load_test.py`. (The report itself
recorded only `Hardware: cuda`; the GPU model is from the author. The current harness
records `torch.cuda.get_device_name()`.)

| Throughput | p50 | p95 | p99 | Failures |
|---|---|---|---|---|
| 254.7 req/s | 27.3 ms | 27.7 ms | 261.5 ms | 0 / 500 |

That harness called `worker.run_batch([payload])` directly. Every request was a
**batch of 1**, run one after another on the worker's single-thread executor, and
**the scheduler was never exercised**. Its report text ("includes scheduler queue
wait", "batches typically contain 8 requests") was hardcoded in the template, not
measured. No warmup was discarded, so the p99 is a first-batch JIT spike, and
the "~28 ms steady-state p99" quoted elsewhere was never measured.

These numbers still give one rough figure. 500 serial batch-1 requests in 1.96 s is
**about 3.9 ms per Cortex-S request on the A10**: wall time divided by requests, so it
includes host overhead and the warm-up spike, and the GPU model is from the author.
The 27 ms p50 was almost all queueing: each request waited behind the other 7
concurrent requests in the serial executor. So per-request compute is well inside
the 30 ms budget. The A10 batch-1 rerun replaces this figure. Whether
p99 stays under 30 ms with real batching at load is the open question the rerun
above answers.
