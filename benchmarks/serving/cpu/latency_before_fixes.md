# Latency at a live pace

Target: 99 of 100 answers within 10 ms.

Measured 2026-12-25 on **cpu (Apple M4 Pro, 2 threads)** (torch 2.16.0).
Model: `benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt`, 2.44 M parameters.
Server code: main at 8748656, before the garbage-collection and request-parsing fixes.
Server settings: CORTEX_DEVICE=cpu.

| People | Requests arrive | p50 ms | p99 ms | p99.9 ms | max ms | Over 10 ms | Unanswered / wrong | Mean batch | Target met |
|---|---|---|---|---|---|---|---|---|---|
| 1 | independently | 4.71–5 | **7.49–13.49** | 44.41–49.06 | 55.66–86.46 | 1.62% | 0 / 0 | 1 | no |
| 4 | independently | 1.69–1.98 | **20.86–22.48** | 27.68–28 | 28.72–30.81 | 2.90% | 0 / 0 | 1.02–1.31 | no |
| 8 | independently | 3.03–4.09 | **30.07–30.76** | 31.51–32.05 | 32.43–34.06 | 24.50% | 0 / 0 | 1.71–2.12 | no |

Ranges are the lowest and highest of 3 freshly started servers.

Each person sends the last 600 ms of spikes every 10 ms over `/stream`, on a clock that
never waits for the server, and each answer is timed from when its request was due. Windows are
consecutive real MC_Maze val windows (267 events on average, at most 413). "Wrong" compares every
answer with the same model run offline. The time covers JSON, validation, queueing, batching and
the model on one machine, and leaves out recording hardware, network and display. Replaying a
recording shows speed, not better control.

```bash
python scripts/latency_test.py --checkpoint benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt --threads 2 --streams 1 4 8 --answers 36000 --output benchmarks/serving/cpu/latency_before_fixes.md
```

Raw numbers, with every probe: `latency_before_fixes.json`.
