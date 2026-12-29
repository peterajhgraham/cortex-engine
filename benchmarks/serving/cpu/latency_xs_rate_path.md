# Latency at a live pace

**20 people at once**, arriving independently, with 99 of 100 answers inside 10 ms on every repeat.

Measured 2026-12-26 on **cpu (Apple M4 Pro, 2 threads)** (torch 2.16.0).
Model: `benchmarks/training/sliding/cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed0_final.pt`, 2.90 M parameters.
Server settings: CORTEX_DEVICE=cpu.

| People | Requests arrive | p50 ms | p99 ms | p99.9 ms | max ms | Over 10 ms | Unanswered / wrong | Mean batch | Target met |
|---|---|---|---|---|---|---|---|---|---|
| 1 | independently | 4.97–4.98 | **6.6–6.88** | 11.06–11.39 | 30.93–55.9 | 0.13% | 0 / 0 | 1 | yes |
| 21 | independently | 5.69–5.92 | **8.41–21.18** | 9.3–23.11 | 11.77–23.64 | 1.98% | 0 / 0 | 7.3–7.42 | no |
| 20 | independently | 5.35–5.63 | **7.7–7.89** | 9.26–11.6 | 11.25–13.68 | 0.24% | 0 / 0 | 6.68–6.72 | yes |
| 20 | at the same instant | 8.67–8.7 | **9.11–9.15** | 11.03–12.23 | 13.4–13.83 | 0.19% | 0 / 0 | 10 | yes |

Ranges are the lowest and highest of 3 freshly started servers.

Each person sends the last 600 ms of spikes every 10 ms over `/stream`, on a clock that
never waits for the server, and each answer is timed from when its request was due. Windows are
consecutive real MC_Maze val windows (267 events on average, at most 413). "Wrong" compares every
answer with the same model run offline. The time covers JSON, validation, queueing, batching and
the model on one machine, and leaves out recording hardware, network and display. Replaying a
recording shows speed, not better control.

```bash
python scripts/latency_test.py --checkpoint benchmarks/training/sliding/cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed0_final.pt --threads 2 --streams 1 --find-capacity --output benchmarks/serving/cpu/latency_xs_rate_path.md
```

Raw numbers, with every probe: `latency_xs_rate_path.json`.
