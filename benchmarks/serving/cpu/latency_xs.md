# Latency at a live pace

**18 people at once**, arriving independently, with 99 of 100 answers inside 10 ms on every repeat.

Measured 2026-12-25 on **cpu (Apple M4 Pro, 2 threads)** (torch 2.16.0).
Model: `benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt`, 2.44 M parameters.
Server settings: CORTEX_DEVICE=cpu.

| People | Requests arrive | p50 ms | p99 ms | p99.9 ms | max ms | Over 10 ms | Unanswered / wrong | Mean batch | Target met |
|---|---|---|---|---|---|---|---|---|---|
| 1 | independently | 4.78–4.79 | **6.18–6.76** | 10.46–41.02 | 45.46–211.39 | 0.21% | 0 / 0 | 1 | yes |
| 19 | independently | 5.87–6.18 | **8.69–16.95** | 9.56–24.48 | 10.42–26.79 | 0.66% | 0 / 0 | 6.72–7.17 | no |
| 18 | independently | 5.36–5.5 | **7.68–8.19** | 8.28–13.69 | 9.54–15.09 | 0.18% | 0 / 0 | 5.63–5.99 | yes |
| 18 | at the same instant | 8.39–8.54 | **9.32–9.39** | 9.78–12.76 | 10.55–14.05 | 0.16% | 0 / 0 | 9 | yes |

Ranges are the lowest and highest of 3 freshly started servers.

Each person sends the last 600 ms of spikes every 10 ms over `/stream`, on a clock that
never waits for the server, and each answer is timed from when its request was due. Windows are
consecutive real MC_Maze val windows (267 events on average, at most 413). "Wrong" compares every
answer with the same model run offline. The time covers JSON, validation, queueing, batching and
the model on one machine, and leaves out recording hardware, network and display. Replaying a
recording shows speed, not better control.

```bash
python scripts/latency_test.py --checkpoint benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed0_final.pt --threads 2 --streams 1 --find-capacity --output benchmarks/serving/cpu/latency_xs.md
```

Raw numbers, with every probe: `latency_xs.json`.
