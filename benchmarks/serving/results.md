# Serving Benchmarks

Two questions, two tests. **Is every answer back within 10 ms, and for how many people?**
is measured at a live pace by `scripts/latency_test.py`. **How many requests per second at
most?** is measured on a saturated server by `scripts/load_test.py`. GPU numbers are
pending, on an NVIDIA L4
([ROADMAP item 1](../../ROADMAP.md#1-the-l4-session-numbers-that-need-a-gpu)).

## Latency at a live pace

2026-12-26, Apple M4 Pro laptop, CPU only, 2 threads for the server, Cortex (2.90 M, seed 0
of `make train-rate-path`, the weights before the new training of 2026-12-31; the network and its
calculations are the same). Report: [`cpu/latency_xs_rate_path.md`](cpu/latency_xs_rate_path.md).

**20 people at once with 99 of 100 answers inside 10 ms**, on each of three freshly started
servers, also when all 20 requests land at the same instant.

| People | Requests arrive | p50 ms | p99 ms, three servers | Inside 10 ms |
|---|---|---|---|---|
| 1 | independently | 5.0 | 6.6, 6.7, 6.9 | on 3 of 3 |
| 20 | independently | 5.4–5.6 | 7.7, 7.8, 7.9 | on 3 of 3 |
| 20 | at the same instant | 8.7 | 9.1, 9.2, 9.2 | on 3 of 3 |
| 21 | independently | 5.7–5.9 | 8.4, 10.1, 21.2 | on 1 of 3 |

Every request was answered, and every answer matched the same model run offline to within 0.001.

**The first version of Cortex** (2.44 M, seed 0 of `make train-sliding`) held 18 people in the
same test on 2026-12-25 ([report](cpu/latency_xs.md)). Rerun on 2026-12-26, right before the
table above and with 30,000 answers per row instead of 100,000, it held 19, although not when
all 19 landed at the same instant ([report](cpu/latency_xs_rerun.md)). The two are about equally
fast: the first version alone moved by one person between days, so these runs cannot say that
the new model holds more.

**The GRU baseline** (0.50 M, seed 0 of the committed recipe) holds **36 people** in the same test,
measured 2026-12-28 with 100,000 answers per row ([report](cpu/latency_gru.md)). It sits behind the
same server, so only the network differs (`scripts/serve_gru.py`, `make bench-latency GRU=1`), and
its served val R² equals the offline one on all three seeds (0.8972, 0.9022, 0.8975).

| People | Requests arrive | p50 ms | p99 ms, three servers | Inside 10 ms |
|---|---|---|---|---|
| 1 | independently | 4.3–4.4 | 6.1, 6.4, 6.8 | on 3 of 3 |
| 36 | independently | 4.2–4.6 | 6.0, 6.1, 7.0 | on 3 of 3 |
| 36 | at the same instant | 8.9 | 9.9, 10.0, 10.5 | on 1 of 3 |

It fell behind at 37 people in a 15-second probe (p99 22 ms). Cortex holds 20, and all 20 may send
at the same instant. The GRU needs 12 MFLOPs per window against 66, so its limit is further away.

One person alone is slower than four (p50 4.8 against 1.3–1.8 ms with the first version). The
likely reason is that the processor idles between requests and takes time to speed up again, as in
[in-server worker time](#batch-timeout-5-ms-vs-0) below. This is a laptop with a desktop
session running, so short interruptions are part of these numbers: one person's single worst
answer took 56 ms here and 211 ms on 2026-12-25.

**Method.** Each person holds one `/stream` connection and sends the last 600 ms of real
MC_Maze val spikes every 10 ms, on a clock that never waits for the server. An answer is timed
from when its request was due, so a stall counts against every request it delays. The load
generator is a separate process and a run is marked invalid if it falls behind its own clock.
The time covers JSON, validation, queueing, batching and the model, and leaves out recording
hardware, network and display. The search used 15-second probes; the table is 100,000 answers
per row, and the three servers see different arrival patterns. Replaying a recording shows speed, not better control.

### What the paced test found

The old test sent each request only after the last answer, so when the server froze, the test
stopped asking. At a live pace two costs showed up, both now fixed:

- **Garbage collection.** Every full collection rescanned the loaded model and libraries and
  froze the server for 24 ms (median), about four times a second with 8 people. The server now
  marks them permanent after warm-up (`gc.freeze()` in `cortex/serve/app.py`), and the same run
  had no full collection after startup ([pauses](cpu/gc_pauses.json)).
- **One object per spike.** Each request built a Pydantic object per event and turned it back
  into a dictionary. Requests are now validated straight from the JSON.

Both fixes together, first version of Cortex, same machine, three fresh servers each, 36,000 answers per row
([before](cpu/latency_before_fixes.md), [after](cpu/latency_after_fixes.md)):

| People | p99 before, ms | p99 after, ms |
|---|---|---|
| 1 | 7.5–13.5 | 6.3–7.7 |
| 4 | 20.9–22.5 | 2.1–3.1 |
| 8 | 30.1–30.8 | 2.7–3.3 |

## Maximum throughput: how to measure

`python scripts/load_test.py --compare --model s --concurrency 8 --requests 500 --output <report>.md`
runs the naive batch-1 baseline and the continuous-batching scheduler on the same
model, device and payloads (`make bench-serving` writes `benchmarks/serving/latest.md`).

The harness ([`scripts/load_test.py`](../../scripts/load_test.py)):

- sends requests through `Scheduler.submit()`, the same path `/decode` uses (HTTP excluded);
- throws away `--warmup-requests` requests before it starts timing, and builds the measured
  ones before the clock starts;
- records the actual batch-size distribution from the worker;
- puts a hard timeout on every request, so a stall shows up as a failure instead of hanging the run;
- runs the naive baseline (sequential, batch=1, no scheduler) on the same hardware for the throughput ratio.

The CPU numbers below predate two changes: serving now merges repeated (neuron, bin) events
and drops zero-count ones (2026-12-21), and the fixes above (2026-12-25). Their latencies come
from a saturated server and are not evidence for or against the 10 ms goal.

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
request leaves the hardware idle, which is the GPU case. These CPU numbers show that the
scheduler works (no failures, batches of 8 form as expected) and give the per-device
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
which a closed-loop CPU test never shows. The L4 session (ROADMAP item 1) compares 0 and
5 ms at a live pace before that default is trusted there.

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
concurrent requests in the serial executor. The coming session runs on a different card, an
NVIDIA L4, so it will not correct this figure. It measures the L4's own batch-1 time and
answers the open question: how many people Cortex-S can serve inside 10 ms.
