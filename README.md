# Cortex-Engine

A transformer decoder for motor cortex spikes, and the real-time serving system around it.

A few hundred neurons in motor cortex carry enough information to say where a hand is
moving. What matters is how the population evolves together over time
([Churchland et al., 2012](https://doi.org/10.1038/nature11129)), not what any one cell
does. A closed-loop brain-computer interface has to read that code fast. If the decoder
misses its deadline, the cursor lags behind the user's intent. And the input doesn't arrive
as a fixed tensor: it arrives as a stream of asynchronous spikes from whichever electrodes
picked something up that day.

I built Cortex-Engine to work through that problem end to end. It has three parts:

- **Decoder.** A Perceiver-style model that compresses a variable-length set of spike
  events into a fixed set of latents ([Jaegle et al., 2021](https://arxiv.org/abs/2107.14795)).
- **Serving stack.** A deadline-aware scheduler behind FastAPI (REST + WebSocket), with
  Triton kernels, INT8 quantization, and Prometheus / Grafana / OpenTelemetry.
- **Evaluation.** Every model is trained and scored on real macaque recordings, MC_Maze from
  the [Neural Latents Benchmark](https://neurallatents.github.io/)
  ([Pei et al., 2021](https://arxiv.org/abs/2109.04463)), under a causal protocol: a model
  only ever sees spikes from the past.

Every number below links to the script that produced it. When a result is negative,
unresolved or still waiting on a GPU, I say so.

![Per-bin val R² for Cortex-XS, GRU and Transformer on MC_Maze, with paired 95% intervals of Cortex minus each model](docs/figures/hero_r2.png)

<sub>Rendered from [`dense_training_val.json`](benchmarks/training/dense_training_val.json) by `make figures`.</sub>

## The short version

- **Cortex-XS decodes hand velocity at R² 0.897** from 600 ms of past spikes, scored at
  every 5 ms bin of 574 held-out reaches.
- **It beats a vanilla Transformer** by +0.014 (95% CI +0.010 to +0.017), **and a Wiener
  filter** with spike history by +0.20.
- **It does not beat a 0.5 M-parameter GRU.** The GRU leads by 0.006 (95% CI 0.002 to
  0.010). The gap is small, but it is real on this val set.
- **INT8 costs nothing in accuracy:** R² 0.7071 against 0.7067 in bf16, in 3.7 MB instead of
  9.8 MB. The saving is storage only for now.
- **GPU latency is not measured yet.** On a 4-core CPU, a streaming window round-trips in
  13.6 ms p50 / 21.3 ms p99. The A10 numbers (p99 through the scheduler, kernel timings)
  come from one session at the end; none of them are estimated.

## Decoding results

**Continuous decoding** (MC_Maze, causal 600 ms windows, 3 seeds, val R²; intervals are
paired bootstraps over whole val trials, so an interval that excludes 0 is a real
difference; [per-bin report](benchmarks/training/dense_training_val.md),
[sliding-window report](benchmarks/training/sliding_window.md)):

| Model | Params | Sliding windows | Every 5 ms bin | Cortex − model, every bin |
|---|---|---|---|---|
| **Cortex-XS** (`make train-sliding`) | 2.4 M | 0.892 | **0.897** | reference |
| GRU | 0.5 M | **0.899** | **0.903** | −0.006 [−0.010, −0.002] |
| Vanilla Transformer | 3.2 M | 0.878 | 0.884 | +0.014 [+0.010, +0.017] |
| Wiener filter, 12×50 ms history | — | 0.572 | 0.697 | +0.201 [+0.191, +0.211] |

"Sliding windows" scores the velocity at the end of a window placed every 50 ms through
each trial. "Every 5 ms bin" scores each bin from 250 ms before movement onset to 450 ms
after. Neither is the NLB leaderboard metric, which decodes acausally with a 100 ms lag.

**One target per trial** (velocity at movement onset, 574 targets;
[report](benchmarks/training/trial_aligned_causal.md)): Wiener 0.671, GRU 0.725 ± 0.007,
Transformer 0.711 ± 0.012, Cortex-XS 0.702 ± 0.007. With one target per trial the val set
is too small to rank these models: the Cortex − GRU interval is −0.051 to +0.007, and every
seed-ensemble comparison with the GRU also contains 0
([ensembles](benchmarks/training/ensemble_causal.md)). Scoring many bins per trial is what
made the differences measurable.

### What moved the numbers, and what didn't

The full log, with every run, is in
[`benchmarks/training/experiments/README.md`](benchmarks/training/experiments/README.md).

- **Two early results were wrong, and I've retracted them.** A velocity/spike alignment bug
  (up to 128 s of drift) made every sliding-window model score R² ≈ 0. An early
  "Cortex 0.60 vs Wiener 0.48" came from a Wiener filter with no intercept and too strong a
  ridge penalty. Both are fixed, and the old numbers are kept in the
  [training results](benchmarks/training/results.md) as superseded.
- **Input representation mattered most.** Grouping spikes into 50 ms tokens instead of 5 ms
  took Cortex-XS from 0.617 to 0.705 on the onset protocol. The baselines gained from the
  same 50 ms bins.
- **More varied training data helped.** Training windows every 5 ms instead of every 50 ms,
  at the same compute, added +0.006 [+0.004, +0.008] and halved the gap to the GRU
  ([dense training](benchmarks/training/dense_training.md)).
- **Capacity did not help.** Cortex-S (24.8 M) scored 0.631, below the 2.4 M XS. With 1,549
  training trials, model size is not the constraint.
- **These did not help:** masked-spike pretraining on MC_Maze alone (0.699), an auxiliary
  masked-spike loss, weight EMA, twice the spike history (1,200 ms; its small gain on
  held-out trials is not resolvable), and a first, small multi-session pretraining tier
  ([design](docs/multi_session_pretraining.md)). The latent bottleneck makes the model
  independent of electrode count. That's where a Perceiver should have an edge over a GRU:
  pretraining across sessions and animals, as POYO does
  ([Azabou et al., 2023](https://arxiv.org/abs/2310.16046)). The larger multi-session tiers
  need a GPU and were not run.

## Systems results

**Serving** (through the real scheduler, warm-up discarded;
[details](benchmarks/serving/results.md)):

| Hardware | Model | Measurement | Result |
|---|---|---|---|
| 4-core CPU | Cortex-XS | Throughput, naive batch 1 → scheduler, 8 clients | 160 → 184 req/s (1.15×) |
| 4-core CPU | Cortex-S | Same | 27 → 32 req/s (1.16×), p99 307 ms |
| 4-core CPU | Cortex-XS | `/stream` round trip p50 / p99, one session | 13.6 / 21.3 ms |
| NVIDIA A10 | Cortex-S | p99 through the scheduler (target < 30 ms) | pending |

The two CPU throughput rows used random weights and the old 5 ms batch timeout. The new
default is 0 ms, which measured 173–185 req/s for XS in a paired run
([batch timeout](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0)). An earlier A10
report (255 req/s, "p99 ≈ 28 ms") came from a harness that never called the scheduler, so I
withdrew it.

**Kernels** (NVIDIA A10, against the baseline the model actually runs;
[details](benchmarks/kernels/results.md)):

| Kernel | Result at serving shapes | Used by model |
|---|---|---|
| Fused tokenizer | 0.64–0.79× (slower) at batch ≤ 4, 2.5–7.9× at batch ≥ 16 | opt-in |
| Block-sparse cross-attention | 0.27–0.53× vs SDPA; 1.57× only at E=2048 / 25% density | no |
| Fused RMSNorm + linear | 0.78–1.87×; model uses LayerNorm | no |

At these small shapes, FlashAttention and cuBLAS win. The earlier "27×" was measured against
an eager reference, not SDPA. All three kernels have CUDA correctness tests against PyTorch
references (`tests/unit/test_kernel_*.py`).

**INT8** (per-channel; [details](benchmarks/quantization/results_causal_xs_l32l2_tok50.md)):
weight-only 0.7071 and W8A8 0.7072 against bf16 0.7067 for the trial-aligned Cortex-XS,
in 3.7 MB instead of 9.8 MB fp32. The default forward pass still dequantizes, so it is no
faster. A real INT8 GEMM is available as an opt-in; its GPU speed is measured in the A10
session.

## Architecture

```mermaid
flowchart TD
    A["Spike events<br/>(neuron_id, time_bin, value)"]
    B["<b>SpikeTokenizer</b><br/>3 embedding lookups, summed → (E, D) tokens<br/>(fused Triton kernel available, off by default)"]
    C["<b>Cross-attention</b><br/>L latent queries × E spike tokens (SDPA)"]
    D["<b>Self-attention × N</b><br/>LayerNorm → QKV → SDPA → MLP"]
    E["<b>Behavior head</b><br/>hand velocity (x, y)"]
    A --> B --> C --> D --> E
```

```mermaid
flowchart LR
    client(["client"])
    validate["<b>validate</b><br/>(bounds, schema)"]
    sched["<b>Scheduler</b><br/>EDF queue, batch ≤ 32"]
    worker["<b>InferenceWorker</b><br/>1 thread, 1 GPU stream<br/>pinned H2D → forward → split per request"]
    errors["<b>422 / 429 / 503 / 504</b><br/>per-batch failure isolation, request timeout"]
    client -- "REST /decode" --> validate
    client -- "WS /stream" --> validate
    validate --> sched --> worker
    validate -.-> errors
    sched -.-> errors
    worker -.-> errors
    errors -.-> client
```

Each active (neuron, time bin) pair becomes one token, so a quiet window costs less than a
busy one. Nothing is cached between streaming windows. Tokens carry window-relative time
bins, so a spike's cross-attention K/V changes every time the window slides. An exact
per-token K/V table would save 0.3 ms of a 10 ms CPU forward, so I removed the earlier
embedding cache ([profile](benchmarks/profiling/stream_cache.md)). The engineering
decisions are written up in [`docs/writeup.md`](docs/writeup.md).

## Quickstart

Install [Git LFS](https://git-lfs.com/) before `make checkpoints`; a normal clone does not
download the weights.

```bash
pip install -c constraints.txt -e ".[dev,train]"   # Python 3.12; or: make dev-install
make test-fast                      # CPU test suite
make demo                           # start the server, send REST + WebSocket requests
make data                           # download MC_Maze (~690 MB)
make checkpoints                    # trained checkpoints (245 MB)
make train-sliding SEED=0           # train Cortex-XS, continuous-decoding recipe
make eval-dense                     # score Cortex and the baselines at every 5 ms bin
make train-xs                       # trial-aligned recipe (also train-s, train-m)
make eval                           # onset protocol: Wiener + every trained checkpoint
make train-fsdp MODEL=s NPROC=2     # multi-GPU FSDP2 via torchrun
make bench-serving                  # naive vs scheduler load test
make docker-up                      # engine + Prometheus + Grafana (docker-up-cpu without a GPU)
```

![make demo on CPU with the trained Cortex-XS checkpoint](docs/figures/demo.gif)

<sub>`make demo` on a 4-core CPU with `make checkpoints` weights (Cortex-XS trial-aligned recipe, 2.4 M params, 50 ms tokens); re-record with `make demo-gif`.</sub>

`make help` lists every target.

## Monitoring

`make docker-up` (NVIDIA GPU) or `make docker-up-cpu` starts the engine with Prometheus and
Grafana; dashboards are at `localhost:3000` (admin / admin). Below: Cortex-S on a 4-core CPU
under 13 minutes of closed-loop load stepping from 4 to 40 clients, through saturation and a
burst that times out (`scripts/grafana_screenshots.py` drives the traffic and takes the captures).

![Grafana traffic dashboard: request rate, error rate, queue depth, requests in flight](docs/figures/grafana_traffic.png)

![Grafana latency dashboard: p50 to p99.9 latency on a log scale, queue wait vs inference, SLO burn, batch sizes](docs/figures/grafana_latency.png)

![Grafana resources dashboard: process CPU and memory; GPU panels empty on a CPU deployment](docs/figures/grafana_resources.png)

<sub>CPU numbers, not the A10 SLO: p99 sits far above the 30 ms line (dashed) once requests
queue. The GPU panels fill during the A10 session.</sub>

## What is still open

- **The A10 session.** Serving p99 through the scheduler, batch timeout 0 vs 5 ms, kernel
  timings against SDPA, batch-1 latency, real INT8 GEMM speed, and Cortex-M training. The
  commands, in order, are in [ROADMAP item 1](ROADMAP.md#1-a10-re-run-of-the-numbers-that-need-a-gpu).
- **The GRU gap.** On one session, a small recurrent model is still the better decoder.
  The open question is whether multi-session pretraining changes that.

Everything is tracked in [`ROADMAP.md`](ROADMAP.md); every number is collected in
[`BENCHMARKS.md`](BENCHMARKS.md).

## Layout

```
cortex/
  models/        tokenizer, perceiver, cortex (XS/S/M)
  kernels/       Triton kernels + benchmarks
  quantization/  per-channel INT8 (weight-only and W8A8)
  training/      FSDP2 loop, eval, sharded checkpointing, baselines
  data/          NLB / MC_Maze loader (pynwb + DANDI)
  serve/         FastAPI app, EDF scheduler, worker, metrics, tracing
configs/         Hydra configs (model / data / training / serving)
benchmarks/      per-concern results + raw JSON
ops/             Dockerfile, docker-compose, Grafana dashboards, Helm, k6
docs/            writeup, runbook, SLOs
```

## License

MIT
