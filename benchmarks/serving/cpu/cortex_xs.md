# Inference Engine Load Test

Measured: 2026-11-29  
Hardware: cpu (x86_64, 4 threads)  
Model: Cortex-XS (random weights)  
Events per request: 256  
Measured requests per run: 400 (after 32 discarded warmup requests)

Latency is client-side: from `scheduler.submit()` (or the direct forward call
in naive mode) until the result is returned.  It includes queue wait and
inference, but not HTTP/JSON (use `--url` for that).

| Mode | Concurrency | Mean batch | Throughput (req/s) | p50 ms | p95 ms | p99 ms | max ms | Failures |
|---|---|---|---|---|---|---|---|---|
| naive_sequential_batch1 | 1 | 1 | **159.9** | 5.83 | 7.1 | **8.16** | 24.22 | 0 |
| scheduler | 8 | 8.0 | **184.4** | 40.05 | 52.98 | **99.04** | 99.23 | 0 |

**Throughput vs naive baseline: 1.15x** (184.4 vs 159.9 req/s).

## Batch-size distribution (scheduler run, measured)

| Batch size | Batches |
|---|---|
| 8 | 50 |

Scheduler config: max_batch=32, batch_timeout=5.0 ms.

## Reproduce

```bash
python scripts/load_test.py --compare --model xs --concurrency 8 --requests 400 --warmup-requests 32 --output benchmarks/serving/cpu/cortex_xs.md
```

Raw numbers: the `.json` file next to this report.
