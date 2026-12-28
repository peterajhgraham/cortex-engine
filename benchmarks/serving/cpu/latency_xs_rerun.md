# Latency at a live pace

**19 people at once**, arriving independently, with 99 of 100 answers inside 10 ms on every repeat. With 19 arriving at the same instant, 2 of 3 repeats met it.

Measured 2026-12-26 on **cpu (Apple M4 Pro, 2 threads)** (torch 2.16.0).
Model: `benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt`, 2.44 M parameters.
Server settings: CORTEX_DEVICE=cpu.

| People | Requests arrive | p50 ms | p99 ms | p99.9 ms | max ms | Over 10 ms | Unanswered / wrong | Mean batch | Target met |
|---|---|---|---|---|---|---|---|---|---|
| 1 | independently | 4.88 | **6.52–6.81** | 12.2–32.46 | 18.38–73.12 | 0.23% | 0 / 0 | 1 | yes |
| 19 | independently | 6.09–6.24 | **8.75–8.78** | 9.14–9.73 | 10.17–11.28 | 0.04% | 0 / 0 | 6.9–7.31 | yes |
| 19 | at the same instant | 8.74–8.92 | **9.26–14.72** | 10.26–20.65 | 10.5–21.62 | 0.65% | 0 / 0 | 9.5 | no |

Ranges are the lowest and highest of 3 freshly started servers.

Each person sends the last 600 ms of spikes every 10 ms over `/stream`, on a clock that
never waits for the server, and each answer is timed from when its request was due. Windows are
consecutive real MC_Maze val windows (267 events on average, at most 413). "Wrong" compares every
answer with the same model run offline. The time covers JSON, validation, queueing, batching and
the model on one machine, and leaves out recording hardware, network and display. Replaying a
recording shows speed, not better control.

```bash
python scripts/latency_test.py --checkpoint benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt --threads 2 --streams 1 --find-capacity --answers 30000 --output benchmarks/serving/cpu/latency_xs_rerun.md
```

Raw numbers, with every probe: `latency_xs_rerun.json`.
