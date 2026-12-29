# Latency at a live pace

**36 people at once**, arriving independently, with 99 of 100 answers inside 10 ms on every repeat. With 36 arriving at the same instant, 1 of 3 repeats met it.

Measured 2026-12-28 on **cpu (Apple M4 Pro, 2 threads)** (torch 2.16.0).
Model: `benchmarks/training/sliding/gru_sliding_seed0_final.pt`, 0.50 M parameters.
Server settings: CORTEX_DEVICE=cpu.

| People | Requests arrive | p50 ms | p99 ms | p99.9 ms | max ms | Over 10 ms | Unanswered / wrong | Mean batch | Target met |
|---|---|---|---|---|---|---|---|---|---|
| 1 | independently | 4.32–4.37 | **6.1–6.77** | 13.01–16.93 | 40.71–102.43 | 0.23% | 0 / 0 | 1 | yes |
| 36 | independently | 4.23–4.59 | **6.02–7.03** | 7.41–9.96 | 8.27–11.82 | 0.04% | 0 / 0 | 8.97–9.64 | yes |
| 36 | at the same instant | 8.85–8.91 | **9.92–10.49** | 13.34–13.53 | 15.23–16.02 | 1.01% | 0 / 0 | 12.2–12.36 | no |

Ranges are the lowest and highest of 3 freshly started servers.

Each person sends the last 600 ms of spikes every 10 ms over `/stream`, on a clock that
never waits for the server, and each answer is timed from when its request was due. Windows are
consecutive real MC_Maze val windows (267 events on average, at most 413). "Wrong" compares every
answer with the same model run offline. The time covers JSON, validation, queueing, batching and
the model on one machine, and leaves out recording hardware, network and display. Replaying a
recording shows speed, not better control.

```bash
python scripts/latency_test.py --gru --checkpoint benchmarks/training/sliding/gru_sliding_seed0_final.pt --threads 2 --streams 1 --find-capacity --output benchmarks/serving/cpu/latency_gru.md
```

Raw numbers, with every probe: `latency_gru.json`.
