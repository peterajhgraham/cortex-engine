# Cortex-Engine

Real-time inference infrastructure for transformer-based neural decoders, built from the GPU kernels up.

A closed-loop brain-computer interface has a hard latency budget: a decoder that misses its deadline is a cursor that lags. The signal is awkward for accelerators: hundreds of neurons firing asynchronously, a population code spread across cells and time in shapes that don't fit a fixed tensor. Cortex-Engine is a Perceiver-style decoder that compresses variable-length spike events into a fixed latent set, served by a continuous-batching scheduler behind FastAPI (REST + WebSocket), with Triton kernels, INT8 quantization, and a Prometheus / Grafana / OpenTelemetry stack. It is trained and evaluated on real motor cortex data from the [Neural Latents Benchmark](https://neurallatents.github.io/) (MC_Maze).

Every number below links to a script that reproduces it. Where a result is negative or still pending, it says so. The engineering story, including what re-measuring everything changed, is in
[`docs/writeup.md`](docs/writeup.md).

![Val R² per model on MC_Maze, causal protocol, 5 ms vs 50 ms input bins, mean ± seed std](docs/figures/hero_r2.png)

<sub>Rendered from [`trial_aligned_causal.json`](benchmarks/training/trial_aligned_causal.json) by `make figures`.</sub>

## Results

**Decoding** (MC_Maze, one sample per reach trial, target = hand velocity at movement onset, val R²):

| Model | Causal window (−600..0 ms) | Legacy window (−100..+500 ms, sees the future) |
|---|---|---|
| Wiener filter, mean rates | 0.649 | 0.576 |
| Wiener filter, 12×50 ms spike history | 0.671 | **0.697** |
| GRU (0.5 M params, 3 seeds) | 0.704 ± 0.006 | 0.542 ± 0.017 |
| GRU, 50 ms bins (3 seeds) | **0.725 ± 0.007** | — |
| Vanilla Transformer (3.2 M params, 3 seeds) | 0.700 ± 0.022 | 0.646 ± 0.030 |
| Vanilla Transformer, 50 ms bins (3 seeds) | 0.711 ± 0.012 | — |
| Cortex-S (24.8 M params), 5 ms / 50 ms tokens | 0.623 / 0.631 | 0.597 (5 ms) |
| **Cortex-XS, 32 latents × 2 layers (2.4 M params), 50 ms tokens (3 seeds)** | **0.702 ± 0.007** | — |
| Cortex-XS (4.8 M params), 50 ms tokens (3 seeds) | 0.705 ± 0.019 | — |

**Cortex beats the linear decoder now, but not the GRU.** With 5 ms tokens both
Cortex sizes scored below every baseline (XS 0.617, S 0.623). Regularisation,
target jitter and masked-spike pretraining did not fix that ([experiment
log](benchmarks/training/experiments/README.md)). Coarser time tokens did: with
50 ms tokens Cortex-XS reaches 0.705 ± 0.019, above the Wiener filter (0.671)
on every seed. The selected recipe (`make train-xs`) cuts it to 32 latents and
2 layers with one readout per velocity dimension: level on val (0.702 ± 0.007),
best on the holdout that selects it, half the parameters, a third of the seed
spread and about 6.5× less training time. The baselines gain from the same 50 ms bins (GRU 0.725), so most
of the gain is the input representation, and a 0.5 M-parameter GRU still leads
by about one seed std. The 5× larger Cortex-S stays at 0.631: with 1,549
training trials, capacity is not the constraint. The earlier "0.60 vs 0.48" came
from a Wiener filter with no intercept and an over-strong ridge penalty, scored on a
window that included post-target activity. The [training results](benchmarks/training/results.md)
break this down step by step, including a velocity/spike misalignment bug (up to 128 s
of drift) that made every sliding-window model score R² ≈ 0.

**Serving** (through the real scheduler, warmup discarded; CPU rows use random weights and the 5 ms batch timeout that was the default then; [details](benchmarks/serving/results.md)):

| Hardware | Model | Naive batch=1 | Scheduler (batch ≈ 8) | p99 (scheduler) |
|---|---|---|---|---|
| 4-core CPU | Cortex-XS | 160 req/s | 184 req/s (1.15×) | 99 ms |
| 4-core CPU | Cortex-S | 27 req/s | 32 req/s (1.16×) | 307 ms |
| NVIDIA A10 | Cortex-S | ≈ 3.9 ms per request (old harness, see below) | rerun pending | rerun pending |

The earlier A10 report (255 req/s, "p99 ≈ 28 ms") came from a harness that never
called the scheduler, so it is superseded. One rough figure survives: 500 serial batch-1
Cortex-S requests took 1.96 s, about 3.9 ms each including warm-up and host overhead,
well inside the 30 ms budget. That report recorded only `cuda`, not the GPU model.

**Kernels** (NVIDIA A10, against the baseline the model actually runs; [details](benchmarks/kernels/results.md)):

| Kernel | Result at serving shapes | Used by model |
|---|---|---|
| Fused tokenizer | 0.64–0.79× (slower) at batch ≤ 4, 2.5–7.9× at batch ≥ 16 | opt-in |
| Block-sparse cross-attention | 0.27–0.53× vs SDPA; 1.57× only at E=2048 / 25% density | no |
| Fused RMSNorm + linear | 0.78–1.87×; model uses LayerNorm | no |

All three have CUDA-only correctness tests against PyTorch references (fp32 within 1e-4; bf16 looser, per kernel, in `tests/unit/test_kernel_*.py`).
FlashAttention and cuBLAS win at these small shapes. The earlier "27×" was measured
against an eager reference, not SDPA.

**INT8** (legacy acausal Cortex-S, 574 real val trials; [details](benchmarks/quantization/results.md)):

| Mode | Val R² | Δ vs bf16 | Weight memory |
|---|---|---|---|
| bf16 | 0.5972 | — | 49.6 MB |
| INT8 weight-only (per-channel) | 0.5973 | +0.01% | 27.8 MB |
| INT8 W8A8 (calibrated, fake-quant) | 0.5972 | −0.00% | 27.8 MB |

Passes the <1% R² budget with a wide margin, and holds on the current best model:
the selected Cortex-XS scores 0.7071 (weight-only) and 0.7072 (W8A8) against
bf16 0.7067, in 3.7 MB instead of 9.8 MB fp32 / 4.9 MB bf16 ([details](benchmarks/quantization/results_causal_xs_l32l2_tok50.md);
the 4.8 M XS: 0.7096 / 0.7100 vs 0.7096, [details](benchmarks/quantization/results_causal_xs_tok50.md)). Memory savings are for storage only:
dequantizing in the forward pass means no runtime speedup until an INT8 GEMM is wired in.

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

The latent bottleneck makes the model independent of electrode count, so it can work across sessions. There is no cache between streaming windows. Tokens use window-relative time bins, so a spike's cross-attention K/V changes every time the window slides. Even an exact per-token K/V table saves only 0.3 ms of a 10 ms CPU forward, about 2% of the 14 ms `/stream` round trip, so the earlier embedding cache was removed ([profile](benchmarks/profiling/stream_cache.md)).

## Quickstart

Install [Git LFS](https://git-lfs.com/) before running `make checkpoints`. The
model weights are not downloaded by a normal clone.

```bash
pip install -c constraints.txt -e ".[dev,train]"   # Python 3.12; or: make dev-install
make test-fast                      # CPU test suite
make demo                           # start the server, send REST + WebSocket requests
make data                           # download MC_Maze (~690 MB)
make checkpoints                    # trained checkpoints (216 MB) into benchmarks/training/
make eval                           # Wiener baselines + every trained Cortex checkpoint
make train-xs                       # train Cortex-XS, selected recipe (also train-s, train-m)
make train-fsdp MODEL=s NPROC=2     # multi-GPU FSDP2 via torchrun
make bench-serving                  # naive vs scheduler load test
make docker-up                      # engine + Prometheus + Grafana (docker-up-cpu without a GPU)
```

![make demo on CPU with the trained Cortex-XS checkpoint](docs/figures/demo.gif)

<sub>`make demo` on a 4-core CPU with `make checkpoints` weights (Cortex-XS selected recipe, 2.4 M params, 50 ms tokens); re-record with `make demo-gif`.</sub>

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
