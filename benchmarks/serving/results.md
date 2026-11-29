# Serving Benchmarks

Status: **GPU numbers need a rerun on an A10, the SLO's target hardware.** The CPU numbers below were measured through
the real scheduler path. The previous GPU numbers came from a harness that
skipped the scheduler; they are kept at the bottom and labelled as such.

## How to measure

```bash
# naive 1x baseline + continuous-batching scheduler, same model / device / payloads
python scripts/load_test.py --compare --model s --concurrency 8  --requests 500 \
    --output benchmarks/serving/a10/cortex_s_c8.md
python scripts/load_test.py --compare --model s --concurrency 32 --requests 2000 \
    --output benchmarks/serving/a10/cortex_s_c32.md
```

The harness ([`scripts/load_test.py`](../../scripts/load_test.py)):

- sends requests through `Scheduler.submit()`, the same path `/decode` uses (HTTP excluded);
- throws away `--warmup-requests` requests before it starts timing;
- records the actual batch-size distribution from the worker;
- puts a hard timeout on every request, so a stall shows up as a failure instead of hanging the run;
- runs the naive baseline (sequential, batch=1, no scheduler) on the same hardware for the throughput ratio.

## CPU (measured, 4-thread x86 container, random weights)

400 measured requests after 32 warmup requests, 256 events per request, concurrency 8, max_batch 32, batch_timeout 5 ms.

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

## Superseded: earlier GPU numbers (scheduler bypassed)

Measured 2026-05-19 on a CUDA GPU with the previous `load_test.py`. The report recorded only
`Hardware: cuda`; the "A10" in the commit message came from an earlier docs relabel, so the
GPU model is unknown.

| Throughput | p50 | p95 | p99 | Failures |
|---|---|---|---|---|
| 254.7 req/s | 27.3 ms | 27.7 ms | 261.5 ms | 0 / 500 |

That harness called `worker.run_batch([payload])` directly. Every request was a
**batch of 1**, run one after another on the worker's single-thread executor, and
**the scheduler was never exercised**. Its report text ("includes scheduler queue
wait", "batches typically contain 8 requests") was hardcoded in the template, not
measured. No warmup was discarded, so the p99 is a first-batch JIT spike, and
the "~28 ms steady-state p99" quoted elsewhere was never measured.

These numbers still tell us one thing. 500 requests in 1.96 s means **one batch-1
Cortex-S forward took about 3.9 ms on that GPU**. The 27 ms p50 was almost all
queueing: each request waited behind the other 7 concurrent requests in the
serial executor. On an A10 that is plausible but unconfirmed. Whether
p99 stays under 30 ms with real batching at load is the open question the rerun
above answers.
