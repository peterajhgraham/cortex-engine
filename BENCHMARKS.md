# Cortex-Engine: Consolidated Benchmarks

One place for every number in the repo. Each row links to the full report, which has
raw JSON, hardware, and the command that produced it.

GPU provenance: kernel rows recorded `NVIDIA A10` automatically. The earlier serving and
training runs logged only "cuda"; that they ran on an A10 is per the author. Current
scripts record the device name.

Status key: **measured** = produced by the linked script on the stated hardware;
**derived** = computed from recorded timings, no new run; **pending** = needs the
stated hardware, not estimated; **superseded** = earlier number shown to be wrong
or mis-measured, kept for the record.

## Headline table

| Area | Metric | Value | Hardware | Status | Report |
|---|---|---|---|---|---|
| Decoding | Wiener (history bins), causal | **0.671** R² | CPU | measured | [training](benchmarks/training/results.md) |
| Decoding | Wiener (mean rate), causal | 0.649 R² | CPU | measured | [training](benchmarks/training/results.md) |
| Decoding | GRU / vanilla Transformer, causal (3 seeds) | **0.704** / 0.700 R² | CPU | measured | [training](benchmarks/training/results.md) |
| Decoding | GRU / vanilla Transformer, causal, 50 ms bins (3 seeds) | **0.725** / 0.711 R² | CPU | measured | [training](benchmarks/training/results.md) |
| Decoding | Cortex-XS selected recipe (32 latents × 2 layers, 2.44 M, per-dim readout), causal, 50 ms tokens (3 seeds, holdout-selected) | **0.702 ± 0.007** R² | CPU | measured | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Cortex-XS (4.83 M preset), causal, 50 ms tokens (3 seeds, holdout-selected) | 0.705 ± 0.019 R² | CPU | measured | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Seed ensembles of 3, causal, 50 ms: Cortex-XS 2.44 M / 4.83 M / GRU / Transformer | 0.733 / 0.749 / 0.741 / 0.741 R²; every Cortex − GRU 95% CI contains 0 | CPU | measured | [ensembles](benchmarks/training/ensemble_causal.md) |
| Decoding | Weight EMA, lr 1e-4 / 1e-3, refit on all train trials (XS, 50 ms, 3 seeds) | 0.627 / 0.687 / 0.653 / 0.700 R² | CPU | measured: no gain | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Cortex-S, causal, 50 ms tokens (seed 0, holdout-selected) | 0.631 R² | CPU | measured | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Cortex-S / Cortex-XS, causal, 5 ms tokens (seed 0) | 0.623 / 0.617 R² | CPU | measured | [training](benchmarks/training/results.md) |
| Decoding | Masked-spike pretraining / auxiliary loss (XS, 50 ms) | 0.699 (1 seed) / 0.636 ± 0.056 R² | CPU | measured: no gain | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Wiener (history bins), legacy acausal | **0.697** R² | CPU | measured | [training](benchmarks/training/trial_aligned_legacy_acausal.md) |
| Decoding | GRU / vanilla Transformer, legacy acausal (3 seeds) | 0.542 / 0.646 R² | CPU | measured | [training](benchmarks/training/trial_aligned_legacy_acausal.md) |
| Decoding | Cortex-S, legacy acausal | 0.597 R² | CPU eval of A10-trained ckpt | measured | [training](benchmarks/training/trial_aligned_legacy_acausal.md) |
| Decoding | "Cortex-S 0.60 beats Wiener 0.48" | — | — | superseded: baseline under-fit | [training](benchmarks/training/results.md) |
| Decoding | Sliding-window R² ≈ 0 (all models) | — | — | superseded: loader misalignment bug | [training](benchmarks/training/results.md) |
| Serving | Cortex-S naive / scheduler throughput, c=8 | 27.4 / 31.9 req/s (1.16×) | 4-core CPU | measured | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-S scheduler p50 / p99, c=8 | 248 / 307 ms | 4-core CPU | measured | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-XS naive / scheduler, c=8, 5 ms batch timeout | 160 / 184 req/s (1.15×) | 4-core CPU | measured | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-S batch-1 forward | ≈ 3.9 ms | A10 | derived | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-XS `/stream` round trip p50 / p99, 1 session, MC_Maze windows, 5 ms batch timeout | 30.4 / 55.5 ms | 4-core CPU | measured, slower container day | [stream cache](benchmarks/profiling/stream_cache.md) |
| Serving | Same, paired same session: 5 ms timeout vs 0 (new default) | 18.5–18.6 / 24.7–29.7 vs **13.6 / 21.3 ms** | 4-core CPU | measured | [serving](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0) |
| Serving | Cortex-XS scheduler throughput c=8, 5 ms vs 0 timeout (paired) | 147–157 vs **173–185 req/s** | 4-core CPU | measured | [serving](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0) |
| Serving | Exact per-token K/V cache, saving per window (Cortex-XS) | 0.25–0.35 ms of 10 ms (cache removed) | 4-core CPU | measured | [stream cache](benchmarks/profiling/stream_cache.md) |
| Serving | Cortex-S p99 through scheduler | — | A10 | pending | [serving](benchmarks/serving/results.md) |
| Serving | "255 req/s, p99 ≈ 28 ms" | — | A10 | superseded: scheduler bypassed | [serving](benchmarks/serving/results.md) |
| Kernel | Sparse cross-attn vs SDPA | 0.27–0.9×; 1.57× at one shape | A10 | measured | [kernels](benchmarks/kernels/results.md) |
| Kernel | Fused tokenizer vs eager | 0.64× (B=1) … 7.89× (B=128) | A10 | measured | [kernels](benchmarks/kernels/results.md) |
| Kernel | Fused RMSNorm+linear vs eager | 0.78–1.87× | A10 | measured | [kernels](benchmarks/kernels/results.md) |
| Kernel | "Sparse cross-attn up to 27×" | — | A10 | superseded: vs eager reference | [kernels](benchmarks/kernels/results.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), causal Cortex-XS selected recipe | 0.7071 / 0.7072 vs 0.7067 (+0.06% / +0.08%), 3.7 MB vs 9.8 MB fp32 | CPU | measured | [quantization](benchmarks/quantization/results_causal_xs_l32l2_tok50.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), causal Cortex-XS 4.83 M, 50 ms | 0.7096 / 0.7100 vs 0.7096 (+0.01% / +0.05%) | CPU | measured | [quantization](benchmarks/quantization/results_causal_xs_tok50.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), causal Cortex-S | 0.6230 / 0.6225 vs 0.6231 (−0.02% / −0.09%) | CPU | measured | [quantization](benchmarks/quantization/results_causal.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), legacy Cortex-S | +0.01% / +0.02% (0.5973 vs 0.5972) | CPU | measured | [quantization](benchmarks/quantization/results.md) |
| Quantization | Weight memory fp32 / bf16 / INT8 | 99.2 / 49.6 / 27.8 MB | — | measured (bf16 computed) | [quantization](benchmarks/quantization/results.md) |
| Profiling | Self-attention share of forward | 78% | MPS | measured | [profiling](benchmarks/profiling/baseline_report.md) |
| Profiling | `_pack_events` fix (Python loop → cumsum) | −4.2 ms (−3.2%) | MPS | measured | [profiling](benchmarks/profiling/baseline_report.md) |

## What is still pending, and the command for each

All of these need an NVIDIA GPU. Nothing in the table above is estimated.
They are scheduled as one A10 session at the end, after the Cortex-XS 50 ms
tuning sweep merges ([ROADMAP item 1](ROADMAP.md#1-a10-re-run-of-the-numbers-that-need-a-gpu)).
Record the GPU name in every result and move each row above from "pending" to
"measured" with a link to its report.

```bash
make checkpoints                                # trained weights from git-lfs
make bench-serving                              # A10 naive vs scheduler, c=8
nvidia-smi dmon -s u > benchmarks/serving/a10/gpu_util.txt &   # GPU utilisation during the c=32 run
python scripts/load_test.py --compare --concurrency 32 --requests 2000 \
    --output benchmarks/serving/a10/cortex_s_c32.md
# batch-timeout default (0) was chosen on CPU: compare 0 and 5 ms on the A10
python scripts/load_test.py --concurrency 32 --requests 2000 --batch-timeout-ms 0 \
    --output benchmarks/serving/a10/cortex_s_c32_bt0.md
python scripts/load_test.py --concurrency 32 --requests 2000 --batch-timeout-ms 5 \
    --output benchmarks/serving/a10/cortex_s_c32_bt5.md
make bench-kernels                              # adds sdpa_masked_ms column
make test-gpu                                   # Triton correctness (no CI runner covers it)
make train-m                                    # Cortex-M has never been trained (Phase 1)
make eval                                       # score it with the others
# optional, only if every accuracy number should come from one machine:
# python scripts/eval_trial_aligned.py --neural-baselines [--baseline-bin-ms 50] \
#     --checkpoint <ckpt> ... --out benchmarks/training/a10/trial_aligned_causal.md
# (write under a10/ so the CPU reports stay as the reference)
```

## Tests

```bash
make test-fast        # CPU suite, including serving integration tests and a
                      # 2-process gloo test of sharded checkpointing
make test-gpu         # Triton kernel correctness (CUDA only)
```
