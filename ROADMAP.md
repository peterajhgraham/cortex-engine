# Roadmap

All five phases have working code. The 2026-11 re-measurement
([`BENCHMARKS.md`](BENCHMARKS.md)) turned several headline claims into open
questions. These are ordered by how much they change what the project can claim.

## 1. A10 re-run of the numbers that need a GPU

About 30 minutes on one A10. No code changes needed.

- `make bench-serving`, then the same at concurrency 32: real p99 through the scheduler.
  This settles whether the 30 ms SLO holds with batching.
- `make bench-kernels`: fills the new `sdpa_masked_ms` column.

## 2. Close the gap to the baselines

Under the legacy (acausal) protocol a ridge filter on spike-count history scores
0.70 R² against Cortex-S's 0.60. Under the causal protocol the bar is a 0.5 M-parameter
GRU at 0.704 (Transformer 0.700, Wiener 0.671), while Cortex-S scores 0.623 and
Cortex-XS 0.617. Cortex-S's training loss reaches ~0.02 while val MSE plateaus from
step 1,000, so it is overfitting. Cheapest levers first:

- **Too many parameters for the data.** 24.8 M parameters, 1,721 training trials, 2,000 steps.
  Cortex-XS (tested) overfits less but scores no better (0.617). Next: weight decay and
  dropout sweeps (dropout needs wiring back into the model; the old config knob was never
  read), and early stopping on a held-out slice of train.
- **Single-point target.** Training on every bin of the trial (per-bin velocity, the
  NLB protocol) multiplies the supervision about 100×.
- **The sliding-window pipeline can now be used.** Its velocity labels were misaligned by
  up to 128 s; with that fixed it offers about 100 K labelled windows for pretraining.

If Cortex-S still loses after this, that is a legitimate finding worth writing up.

## 3. Masked-spike self-supervision

`MaskedSpikeHead` is a stub (mean-pooled latents → one value distribution per sample),
and the data pipeline never produces `masked_spike_targets`, so the auxiliary loss
never runs. A real version masks a fraction of events, queries the latents with
their (neuron, time) embeddings, and predicts the value bucket. This is the piece that
makes the Perceiver design pay off across sessions.

## 4. Serving latency at batch 1–8

At serving shapes, launch overhead rather than FLOPs is the cost, which is why every
Triton kernel loses to vendor libraries there. Try `torch.compile(mode="reduce-overhead")` /
CUDA graphs with bucketed event counts before writing more kernels. A pipelined
scheduler (form batch N+1 while batch N runs) would give the CUDA streams something to overlap.

## 5. Streaming cache in the request path

`StreamingEmbeddingCache` is tested in isolation but no request uses it. It also stores
tokenizer embeddings, which are cheap (the tokenizer is about 1% of the forward pass). The cost
is in cross-attention, so caching per-event K/V projections is where the win would be.
Either wire it in with a hit-rate benchmark or remove it.

## 6. True INT8 matmul

W8A8 accuracy is now measurable through fake-quantization
([results](benchmarks/quantization/results.md)). An INT8 GEMM (Triton or
`torch._int_mm`) would turn that into actual speed and memory wins.

## 7. GPU CI

GitHub Actions runs lint, mypy --strict, and the CPU suite, including the serving
integration tests and a two-process sharded-checkpoint test. The Triton correctness
tests still have no continuous coverage; they need a self-hosted CUDA runner.
