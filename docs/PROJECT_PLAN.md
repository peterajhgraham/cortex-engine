# Project Plan: Cortex-Engine

What cortex-engine is, the targets it was planned against, and each phase's
deliverables and definition of done. How to work on it is in
[`CONTRIBUTING.md`](../CONTRIBUTING.md).

The checklists below are the original definitions of done, not live status.
Status lives in [`ROADMAP.md`](../ROADMAP.md#status-at-a-glance) and every
measured number in [`BENCHMARKS.md`](../BENCHMARKS.md).

## Project identity

**cortex-engine:** production inference infrastructure for transformer-based
neural decoders. Custom Triton kernels, FSDP training, continuous batching,
p99 latency under 10 ms.

**Hero targets** (targets, not results):

- p99 latency under 10 ms for live streaming inference, for as many people as one GPU
  holds (the plan first said 30 ms for Cortex-S on an A10; [why 10 ms](slo.md#why-10-ms))
- 5x throughput over a naive PyTorch baseline at saturating load
- 4x memory reduction via INT8 quantization with less than 1% accuracy regression
- Greater than 80% GPU utilization at peak throughput

## Phase order

Phases run in order: phase N+1 starts once phase N's deliverables are complete
and its benchmarks are recorded.

## Phase 1: Model + Training Pipeline (weeks 1-3)

### Deliverables

- Three model sizes: Cortex-XS (~5M), Cortex-S (~25M), Cortex-M (~80M)
- Spike tokenizer that turns (neuron_id, time, value) triplets into embedded tokens
- Perceiver-style cross-attention encoder
- Decoder heads for behavior regression and masked spike prediction
- FSDP training loop with bf16 mixed precision (FSDP's policy across ranks,
  autocast on a single CUDA GPU; CPU runs are fp32) and sharded checkpointing
- W&B integration: per-step logging, eval metrics, artifact storage
- Hydra config system
- NLB MC_Maze dataset loader via DANDI/pynwb
- Three baselines: Wiener filter (ridge), GRU sequence model, vanilla Transformer
- Benchmarks documented in `benchmarks/training/results.md`

### Tasks

| ID | Task | Files | Status |
|----|------|-------|--------|
| 1.1 | Spike tokenizer | `cortex/models/tokenizer.py` | done |
| 1.2 | Perceiver encoder | `cortex/models/perceiver.py` | done |
| 1.3 | Decoder heads | `cortex/models/cortex.py` | done |
| 1.4 | NLB data loader | `cortex/data/nlb.py` | done |
| 1.5 | FSDP training loop | `cortex/training/train.py` | done |
| 1.6 | W&B integration | `cortex/training/train.py` | done |
| 1.7 | Sharded checkpoints | `cortex/training/checkpoint.py` | done |
| 1.8 | Wiener filter baseline | `cortex/training/baselines.py` | done |
| 1.9 | GRU baseline | `cortex/training/baselines.py` | done |
| 1.10 | Vanilla transformer baseline | `cortex/training/baselines.py` | done |
| 1.11 | Eval pipeline + R² metric | `cortex/training/eval.py` | done |

### Definition of Done

- [ ] All three Cortex sizes (XS, S, M) train to convergence on MC_Maze
- [ ] The best Cortex size beats all three baselines on R² for hand velocity decoding, on the causal protocol and against baselines given the same input binning (the original plan said Cortex-S by at least 0.05)
- [x] W&B run links pasted into `benchmarks/training/results.md`
- [ ] Sharded checkpoints saved and loadable
- [ ] `make train-xs` / `make train-s` produce trained checkpoints reproducibly (bit for bit on the same CPU and thread count; other CPUs give different floating-point trajectories)
- [ ] All unit tests pass; integration smoke test passes
- [ ] mypy --strict passes on the cortex package

## Phase 2: Going Down to the Metal (weeks 4-6)

### Deliverables

- Profiling reports (PyTorch profiler, plus nsys if available) for inference and training
- Three Triton kernels:
  1. Fused spike tokenizer (embedding lookup + position encoding + value scaling)
  2. Sparse cross-attention (exploits the temporal sparsity of spike events)
  3. Fused RMSNorm + linear projection
- Each kernel: PyTorch reference, Triton implementation, correctness test, benchmark sweep
- INT8 quantization with calibration on a held-out trial subset
- Quantization accuracy/memory tradeoff documented

### Tasks

| ID | Task | Files | Status |
|----|------|-------|--------|
| 2.1 | Profile baseline inference | `benchmarks/profiling/baseline_report.md` | done |
| 2.2 | Fused tokenizer kernel | `cortex/kernels/tokenizer.py` | done |
| 2.3 | Sparse cross-attention kernel | `cortex/kernels/sparse_xattn.py` | done |
| 2.4 | Fused RMSNorm kernel | `cortex/kernels/fused_rmsnorm.py` | done |
| 2.5 | Kernel benchmarks | `benchmarks/kernels/results.md` | done (A10, 2026-05; the L4 session adds a second set beside it) |
| 2.6 | INT8 calibration | `cortex/quantization/calibrate.py` | done |
| 2.7 | QuantizedLinear + conversion | `cortex/quantization/calibrate.py` | done |
| 2.8 | Quantization benchmark | `benchmarks/quantization/results.md` | done |

### Definition of Done

- [ ] Each kernel demonstrates measurable speedup at production input shapes
- [ ] All kernels pass correctness tests at `rtol=1e-3, atol=1e-3`
- [ ] INT8 model loses less than 1% R² vs bf16
- [ ] Profiling reports show the bottlenecks moved to the expected places after optimization
- [ ] Roofline analysis included for at least one kernel

## Phase 3: Inference Engine (weeks 6-9)

### Deliverables

- Async request scheduler with continuous batching
- Inference worker using CUDA streams for overlap
- FastAPI server with a WebSocket streaming endpoint and a REST batch endpoint
- Pydantic schemas for all I/O
- k6 load-testing scripts
- Latency distribution analysis at several concurrent loads

### Tasks

| ID | Task | Files | Status |
|----|------|-------|--------|
| 3.1 | Pydantic API schemas | `cortex/serve/schemas.py` | done |
| 3.2 | Continuous batching scheduler | `cortex/serve/scheduler.py` | done |
| 3.3 | Inference worker | `cortex/serve/worker.py` | done |
| 3.4 | Streaming KV cache | removed: about 2% of the `/stream` round trip at best ([profile](../benchmarks/profiling/stream_cache.md)) | dropped |
| 3.5 | FastAPI app | `cortex/serve/app.py` | done |
| 3.6 | WebSocket streaming endpoint | `cortex/serve/app.py` | done |
| 3.7 | Load test scripts | `ops/k6/*.js` | done |
| 3.8 | Latency benchmarks | `benchmarks/serving/*.md` | done |

### Definition of Done

- [ ] p99 latency under 10 ms for streaming inference, with the number of people served
- [ ] 5x throughput vs naive PyTorch baseline at saturating load
- [ ] Greater than 80% GPU utilization at peak throughput
- [ ] Load test passes k6 SLO threshold; load test reports in `benchmarks/serving/`
- [ ] Request lifecycle diagram in README

## Phase 4: Operations and Observability (weeks 8-10)

### Deliverables

- Prometheus metrics endpoint with custom counters, histograms and gauges
- Three Grafana dashboards (traffic, latency, resources) with JSON exports
- OpenTelemetry tracing through the full request path
- Structured logging via structlog
- Alerting rules for SLO violations
- Multi-stage Dockerfile (target under 500 MB)
- docker-compose stack: engine + Prometheus + Grafana + load generator
- Helm chart skeleton (manifests must validate; full deployment optional)
- Runbook docs

### Tasks

| ID | Task | Files | Status |
|----|------|-------|--------|
| 4.1 | Prometheus metrics | `cortex/serve/metrics.py` | done |
| 4.2 | Grafana dashboards | `ops/dashboards/*.json` | done |
| 4.3 | OpenTelemetry tracing | `cortex/serve/tracing.py` | done |
| 4.4 | Structured logging | `cortex/utils/logging.py` | done |
| 4.5 | Prometheus alert rules (SLO burn rates and thresholds) | `ops/docker/alerts.yml` | done |
| 4.6 | Multi-stage Dockerfile | `ops/docker/Dockerfile` | done |
| 4.7 | docker-compose stack | `ops/docker/docker-compose.yml` | done |
| 4.8 | Helm chart skeleton | `ops/helm/cortex-engine/` | done |
| 4.9 | Runbook | `docs/runbook.md` | done |
| 4.10 | SLO doc | `docs/slo.md` | done |

### Definition of Done

- [ ] `docker compose up` brings up the full stack with live metrics in Grafana
- [ ] All three Grafana dashboards (traffic, latency, resources) populated; screenshots in the README
- [ ] SLO definitions documented in `docs/slo.md`
- [ ] At least one end-to-end OTel trace captured in screenshot
- [ ] Helm manifests pass `helm lint`

## Phase 5: Writeup (week 11)

### Deliverables

- Top-level README polished to 90-second readability (hero figure, headline, results table, links)
- Long-form writeup in `docs/writeup.md` (~4000 words, engineering-postmortem tone)
- Architecture diagrams (SVG, drawn by `make figures`)
- Demo gif or video of the inference engine in action

### Tasks

| ID | Task | Files | Status |
|----|------|-------|--------|
| 5.1 | README polish | `README.md` | done |
| 5.2 | Long-form writeup | `docs/writeup.md` | done |
| 5.3 | Architecture diagrams | Mermaid in `README.md` and `docs/writeup.md` | done |
| 5.4 | Demo gif/video | `docs/figures/demo.gif` (`make demo-gif`, recorded on CPU) | done |

### Definition of Done

- [ ] 30-second README test: someone unfamiliar can extract hero metrics in 30s
- [ ] Writeup covers motivation, architecture, optimization, serving, ops, results
- [ ] All diagrams render correctly in GitHub markdown
- [ ] Demo shows end-to-end inference at target latency

## Success criteria for the whole project

The repo is done when an ML lead opening it for the first time can:

1. In 30 seconds: understand what was built and see the hero metrics
2. In 2 minutes: read the README and understand the architecture
3. In 10 minutes: read the writeup and understand the engineering decisions
4. In 30 minutes: clone, run `make demo`, and see the inference engine respond to a request

If any of those four checkpoints fails, the corresponding artifact (README,
writeup, demo) needs more work.
