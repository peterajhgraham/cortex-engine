# Cortex-Engine

Real-time inference infrastructure for transformer-based neural decoders, built from the GPU kernels up.

A closed-loop brain-computer interface has a hard latency budget: a decoder that misses its deadline is a cursor that lags. The signal is awkward for accelerators: hundreds of neurons firing asynchronously, a population code spread across cells and time in shapes that don't fit a fixed tensor. Cortex-Engine is a Perceiver-style decoder that compresses variable-length spike events into a fixed latent set, served by a continuous-batching scheduler behind FastAPI (REST + WebSocket), with Triton kernels, INT8 quantization, and a Prometheus / Grafana / OpenTelemetry stack. It is trained and evaluated on real motor cortex data from the [Neural Latents Benchmark](https://neurallatents.github.io/) (MC_Maze).

Every number below links to a script that reproduces it. Where a result is negative or still pending, it says so. The engineering story, including what re-measuring everything changed, is in
[`docs/writeup.md`](docs/writeup.md).

## Results

**Decoding** (MC_Maze, one sample per reach trial, target = hand velocity at movement onset, val R²):

| Model | Causal window (−600..0 ms) | Legacy window (−100..+500 ms, sees the future) |
|---|---|---|
| Wiener filter, mean rates | 0.649 | 0.576 |
| Wiener filter, 12×50 ms spike history | 0.671 | **0.697** |
| GRU (0.5 M params, 3 seeds) | **0.704 ± 0.006** | 0.542 ± 0.017 |
| Vanilla Transformer (3.2 M params, 3 seeds) | 0.700 ± 0.022 | 0.646 ± 0.030 |
| Cortex-XS (4.8 M params) | 0.617 | — |
| Cortex-S (24.8 M params) | 0.623 | 0.597 |

**Cortex does not beat the baselines yet.** On the causal protocol both Cortex sizes
score below every baseline, the linear decoder included, while a 0.5 M-parameter GRU
leads at 0.704. Cortex-S's single-batch training loss falls to 0.016 while validation
MSE flattens at 0.37 from step 1,000: it memorises 1,721 training trials, and the 5×
smaller XS does no better. That points to more supervision per trial (per-bin targets,
sliding-window pretraining) rather than capacity as the next lever ([roadmap](ROADMAP.md)). The earlier "0.60 vs 0.48" came
from a Wiener filter with no intercept and an over-strong ridge penalty, scored on a
window that included post-target activity. The [training results](benchmarks/training/results.md)
break this down step by step, including a velocity/spike misalignment bug (up to 128 s
of drift) that made every sliding-window model score R² ≈ 0.

**Serving** (through the real scheduler, warmup discarded; [details](benchmarks/serving/results.md)):

| Hardware | Model | Naive batch=1 | Scheduler (batch ≈ 8) | p99 (scheduler) |
|---|---|---|---|---|
| 4-core CPU | Cortex-XS | 160 req/s | 184 req/s (1.15×) | 99 ms |
| 4-core CPU | Cortex-S | 27 req/s | 32 req/s (1.16×) | 307 ms |
| NVIDIA A10 | Cortex-S | ≈ 3.9 ms per forward | rerun pending | rerun pending |

The earlier A10 report (255 req/s, "p99 ≈ 28 ms") came from a harness that never
called the scheduler, so it is superseded. One fact from it still stands: a batch-1
Cortex-S forward takes about 3.9 ms on an A10, well inside the 30 ms budget.

**Kernels** (NVIDIA A10, against the baseline the model actually runs; [details](benchmarks/kernels/results.md)):

| Kernel | Result at serving shapes | Used by model |
|---|---|---|
| Fused tokenizer | 0.64–0.79× (slower) at batch ≤ 4, 2.5–7.9× at batch ≥ 16 | opt-in |
| Block-sparse cross-attention | 0.27–0.53× vs SDPA; 1.57× only at E=2048 / 25% density | no |
| Fused RMSNorm + linear | 0.78–1.87×; model uses LayerNorm | no |

All three are correctness-tested against PyTorch references (`rtol=atol=1e-3`).
FlashAttention and cuBLAS win at these small shapes. The earlier "27×" was measured
against an eager reference, not SDPA.

**INT8** (trained Cortex-S, 574 real val trials; [details](benchmarks/quantization/results.md)):

| Mode | Val R² | Δ vs bf16 | Weight memory |
|---|---|---|---|
| bf16 | 0.5972 | — | 49.6 MB |
| INT8 weight-only (per-channel) | 0.5973 | +0.01% | 27.8 MB |
| INT8 W8A8 (calibrated, fake-quant) | 0.5973 | +0.02% | 27.8 MB |

Passes the <1% R² budget with a wide margin. Memory savings are for storage only:
dequantizing in the forward pass means no runtime speedup until an INT8 GEMM is wired in.

## Architecture

```
Spike events (neuron_id, time_bin, value)
        │
        ▼
  SpikeTokenizer          3 embedding lookups, summed → (E, D) tokens
        │                 (fused Triton kernel available, off by default)
        ▼
  Cross-attention         L latent queries × E spike tokens (SDPA)
        │
        ▼
  Self-attention × N      LayerNorm → QKV → SDPA → MLP
        │
        ▼
  Behavior head           hand velocity (x, y)
```

```
client ─REST /decode─┐                       ┌─ InferenceWorker (1 thread, 1 GPU stream)
       ─WS /stream ──┼─ validate ─ Scheduler ┤    pinned H2D → forward → split per request
                     │  (bounds,   EDF queue,│
                     │   schema)   batch ≤ 32│
                     └── 422/429/503/504 ◄───┘  per-batch failure isolation, request timeout
```

The latent bottleneck makes the model independent of electrode count, so it can work across sessions. `StreamingEmbeddingCache` (paged, LRU) is implemented and tested but not yet wired into the request path.

## Quickstart

```bash
pip install -e ".[dev,baselines]"   # or: make dev-install
make test-fast                      # CPU test suite
make demo                           # start the server, send REST + WebSocket requests
make data                           # download MC_Maze (~690 MB)
make eval                           # Wiener baselines (+ Cortex-S if trained)
make train-s                        # train Cortex-S (also train-xs, train-m)
make train-fsdp MODEL=s NPROC=2     # multi-GPU FSDP2 via torchrun
make bench-serving                  # naive vs scheduler load test
make docker-up                      # engine + Prometheus + Grafana
```

`make help` lists every target.

## Layout

```
cortex/
  models/        tokenizer, perceiver, cortex (XS/S/M)
  kernels/       Triton kernels + benchmarks
  quantization/  per-channel INT8 (weight-only and W8A8)
  training/      FSDP2 loop, eval, sharded checkpointing, baselines
  data/          NLB / MC_Maze loader (pynwb + DANDI)
  serve/         FastAPI app, EDF scheduler, worker, metrics, tracing
  cache/         paged streaming embedding cache (not yet in the request path)
configs/         Hydra configs (model / data / training / serving)
benchmarks/      per-concern results + raw JSON
ops/             Dockerfile, docker-compose, Grafana dashboards, Helm, k6
docs/            writeup, runbook, SLOs
```

## License

MIT
