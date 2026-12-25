# Latency at a live pace

Target: 99 of 100 answers within 10 ms.

Measured 2026-12-25 on **cpu (Apple M4 Pro, 2 threads)** (torch 2.16.0).
Model: `benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt`, 2.44 M parameters.
Server code: with the garbage-collection and request-parsing fixes.
Server settings: CORTEX_DEVICE=cpu.

| People | Requests arrive | p50 ms | p99 ms | p99.9 ms | max ms | Over 10 ms | Unanswered / wrong | Mean batch | Target met |
|---|---|---|---|---|---|---|---|---|---|
| 1 | independently | 4.79–4.8 | **6.26–7.73** | 10.01–99.05 | 17.95–173.15 | 0.29% | 0 / 0 | 1 | yes |
| 4 | independently | 1.33–1.78 | **2.09–3.08** | 2.49–3.59 | 4.6–12.33 | 0.01% | 0 / 0 | 1–1.29 | yes |
| 8 | independently | 1.68–2.38 | **2.68–3.3** | 2.88–4.14 | 4.43–5.7 | 0.00% | 0 / 0 | 1.27–1.34 | yes |

Ranges are the lowest and highest of 3 freshly started servers.

Each person sends the last 600 ms of spikes every 10 ms over `/stream`, on a clock that
never waits for the server, and each answer is timed from when its request was due. Windows are
consecutive real MC_Maze val windows (267 events on average, at most 413). "Wrong" compares every
answer with the same model run offline. The time covers JSON, validation, queueing, batching and
the model on one machine, and leaves out recording hardware, network and display. Replaying a
recording shows speed, not better control.

```bash
python scripts/latency_test.py --checkpoint benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt --threads 2 --streams 1 4 8 --answers 36000 --output benchmarks/serving/cpu/latency_after_fixes.md
```

Raw numbers, with every probe: `latency_after_fixes.json`.
