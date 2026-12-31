# Cortex-Engine: Consolidated Benchmarks

One place for every number in the repo. Each row links to the full report, which has
raw JSON, hardware, and the command that produced it.

GPU provenance: kernel rows recorded `NVIDIA A10` automatically. The earlier serving and
training runs logged only "cuda"; that they ran on an A10 is per the author. Current
scripts record the device name. The pending GPU rows will run on an NVIDIA L4, a different
card, so they get their own rows and the A10 rows stay as measured.

The CPU serving rows were measured before serving began merging repeated
(neuron, bin) events and dropping zero-count events (2026-12-21). The load-test
payloads contain repeats, so a re-run sends fewer tokens per request. The INT8 W8A8
row for causal Cortex-S predates the 2026-12-21 calibration-percentile fix; the
other INT8 rows were re-run with it.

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
| Decoding | Weight EMA, lr 1e-4 / 1e-3 (XS, 50 ms, 3 seeds); refit of the selected recipe on all train trials (e23) | 0.627 / 0.687 / 0.653; 0.700 R² | CPU | measured: no gain | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Cortex-S, causal, 50 ms tokens (seed 0, holdout-selected) | 0.631 R² | CPU | measured | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Cortex-S / Cortex-XS, causal, 5 ms tokens (seed 0) | 0.623 / 0.617 R² | CPU | measured | [training](benchmarks/training/results.md) |
| Decoding | Masked-spike pretraining / auxiliary loss (XS, 50 ms) | 0.699 (1 seed) / 0.636 ± 0.056 R² | CPU | measured: no gain | [experiments](benchmarks/training/experiments/README.md) |
| Decoding | Wiener (history bins), legacy acausal | **0.697** R² | CPU | measured | [training](benchmarks/training/trial_aligned_legacy_acausal.md) |
| Decoding | GRU / vanilla Transformer, legacy acausal (3 seeds) | 0.542 / 0.646 R² | CPU | measured | [training](benchmarks/training/trial_aligned_legacy_acausal.md) |
| Decoding | Cortex-S, legacy acausal | 0.597 R² | CPU eval of A10-trained ckpt | measured | [training](benchmarks/training/trial_aligned_legacy_acausal.md) |
| Decoding | "Cortex-S 0.60 beats Wiener 0.48" | — | — | superseded: baseline under-fit | [training](benchmarks/training/results.md) |
| Decoding | Sliding-window R² ≈ 0 (all models) | — | — | superseded: loader misalignment bug | [training](benchmarks/training/results.md) |
| Decoding | Sliding windows (600 ms causal, 50 ms stride, trial-split), 3 seeds: Cortex-XS e20 architecture / GRU / Transformer (untuned recipe) / Wiener history | 0.886 / **0.899** / 0.878 / 0.572 R²; Cortex − GRU −0.013 [−0.017, −0.009], Cortex − Transformer +0.008 [+0.004, +0.012] | CPU (Apple M4 Pro) | measured | [sliding window](benchmarks/training/sliding_window.md) |
| Decoding | Per-bin (every 5 ms of [onset − 250, onset + 450) ms, 600 ms causal, lag 0; not the NLB leaderboard metric), sliding-trained, 3 seeds: Cortex-XS e20 architecture / GRU / Transformer (untuned recipe) / Wiener history | 0.892 / **0.903** / 0.884 / 0.697 pooled R²; Cortex − GRU −0.012 [−0.016, −0.008], Cortex − Transformer +0.008 [+0.004, +0.011] | CPU (Apple M4 Pro, 10 threads, torch 2.16) | measured | [per-bin](benchmarks/training/per_bin.md) |
| Decoding | At onset, sliding-trained vs trial-aligned (same 574 targets): Cortex / GRU / Transformer | −1.69 / −1.24 / −1.32 vs 0.702 / 0.725 / 0.711 R²; every sliding − trial-aligned CI excludes 0 | CPU (Apple M4 Pro, 10 threads, torch 2.16) | measured | [per-bin](benchmarks/training/per_bin.md) |
| Decoding | History probe, seed-0 holdout, per-bin: windowed (600 ms) vs streaming unidirectional GRU, 3 seeds | 0.895 vs 0.904 (+0.009 [+0.002, +0.017]); the same streaming weights on 600 ms windows score 0.904, so history adds +0.0006 [−0.0003, +0.0017] (unresolved) | CPU (Apple M4 Pro, 4 threads, torch 2.16) | measured | [experiments](benchmarks/training/experiments/README.md#history-probe-does-a-causal-gru-gain-from-more-than-600-ms-seed-0-holdout) |
| Decoding | Dense training at matched compute, seed-0 holdout, whole-trial: BiGRU (committed) vs streaming GRU with a loss at every step (same GRU cell evaluations) vs BiGRU on 5 ms-stride windows (same samples), 3 seeds | 0.897 vs 0.902 (+0.004 [−0.004, +0.014], unresolved) vs 0.894 (−0.003 [−0.008, +0.002]); no GRU arm passes, GRU unchanged | CPU (Apple M4 Pro, 5 threads, torch 2.16) | measured | [dense training](benchmarks/training/dense_training.md) |
| Decoding | Sliding / per-bin val, 3 seeds: Cortex-XS e20 architecture with a 5 ms train stride (same 12,000 × 128 samples; now `make train-sliding`) vs the 50 ms-stride recipe | 0.892 / 0.897 vs 0.886 / 0.892 (+0.006 [+0.004, +0.008] both); vs GRU 0.899 / 0.903: −0.007 [−0.012, −0.003] / −0.006 [−0.010, −0.002] | CPU (Apple M4 Pro, 10 threads, torch 2.16) | measured | [dense training](benchmarks/training/dense_training.md) |
| Decoding | Tuned Transformer (18 settings, chosen on the holdout), sliding / per-bin val, 3 seeds | 0.895 / 0.900 R²; Cortex (5 ms train stride) − tuned −0.003 [−0.007, +0.000] / −0.003 [−0.006, +0.001] (unresolved); GRU − tuned +0.004 [+0.000, +0.008] / +0.003 [−0.000, +0.007] | CPU (Apple M4 Pro, 10 threads, torch 2.16) | measured | [log](benchmarks/training/experiments/README.md#tuning-the-transformer-2026-12-24-cpu) |
| Decoding | Tuning the GRU (17 settings), holdout, whole-trial, 3 seeds: best arm (3 layers, 1.536 M samples) vs the committed GRU | 0.905 vs 0.901 (+0.004 [−0.001, +0.009], unresolved); does not pass, GRU unchanged, val not read | CPU (Apple M4 Pro, 1 thread per fit, torch 2.16) | measured: no resolvable gain | [log](benchmarks/training/experiments/README.md#tuning-the-gru-2026-12-25-cpu) |
| Decoding | **Cortex** (`make train-cortex`: summed events per 50 ms bin, three residual GRU blocks, 2.90 M; trained with 30% of the units hidden per window, after four earlier sessions, 24,000 steps; 19 settings, chosen on the holdout), sliding / per-bin val, 3 seeds | **0.925 / 0.929** R²; − plain GRU of its size trained the same way (0.927 / 0.929) −0.002 [−0.004, +0.000] / −0.001 [−0.003, +0.001]; − the same Cortex without that training +0.012 [+0.009, +0.015] / +0.010 [+0.007, +0.013]; − 0.5 M GRU +0.026 [+0.022, +0.031] / +0.025 [+0.021, +0.029]; − tuned Transformer +0.030 [+0.026, +0.034] / +0.029 [+0.025, +0.033] | trained on MPS, scored on CPU (Apple M4 Pro, 3 threads, torch 2.16) | measured: the training is what helps, on both networks | [report](benchmarks/training/cortex_val.md), [log](benchmarks/training/experiments/README.md#beating-a-gru-of-cortexs-size-2026-12-29) |
| Decoding | Same two networks, frozen recipes trained from scratch on other days, per-bin val, 3 seeds: MC_Maze_Large (125 trials) / MC_Maze_Medium (62 trials), Cortex against the plain GRU | 0.921 / 0.828 against 0.923 / 0.849 R²; difference −0.002 [−0.006, +0.002] / **−0.022 [−0.038, −0.006]** | MPS (Apple M4 Pro, torch 2.16) | measured: level on one, behind on the small one | [Large](benchmarks/training/beat_gru_large.json), [Medium](benchmarks/training/beat_gru_val.json) |
| Decoding | Trained on only 50 reaches (velocity scale from all train trials), 20 random draws, sliding val: Cortex / plain GRU of its size, MC_Maze and MC_Maze_Medium | 0.773 / 0.761 (+0.012 [+0.006, +0.019], 18 of 20 draws) and 0.750 / 0.743 (+0.007 [−0.009, +0.024], 13 of 20) | MPS (Apple M4 Pro, torch 2.16) | measured: holds on one recording of two, no claim | [log](benchmarks/training/experiments/README.md#val-on-two-recordings-read-once-2026-12-31) |
| Decoding | Lost electrodes, no retraining, sliding val, 3 seeds, 20 draws, 0 / 10 / 20 / 30 / 50% of 80 electrodes silent: Cortex / plain GRU of its size trained the same way / Cortex without that training | 0.925 / 0.918 / 0.906 / 0.881 / 0.660, 0.927 / 0.920 / 0.910 / 0.890 / 0.694 and 0.914 / 0.889 / 0.846 / 0.764 / 0.475 R²; Cortex − that GRU at 30 / 50%: −0.009 [−0.012, −0.006] / −0.034 [−0.045, −0.024] | MPS (Apple M4 Pro, torch 2.16) | measured | [report](benchmarks/training/lost_electrodes_cortex.md) |
| Decoding | Cortex before 2026-12-31 (`make train-rate-path`: the same network without the new training; 24 settings, chosen on the holdout), sliding / per-bin val, 3 seeds | **0.914 / 0.918** R²; − GRU +0.015 [+0.011, +0.019] both; − tuned Transformer +0.019 [+0.015, +0.022] / +0.018 [+0.015, +0.022]; − first version (5 ms train stride) +0.022 [+0.018, +0.026] / +0.021 [+0.017, +0.025] | CPU (Apple M4 Pro, 10 threads, torch 2.16) | measured | [report](benchmarks/training/rate_path_val.md), [log](benchmarks/training/experiments/README.md#a-rate-path-for-cortex-2026-12-26-cpu) |
| Decoding | Plain GRU of Cortex's size (3 × 425, 2.89 M, 16 settings, chosen on the holdout) without the new training, against that Cortex, sliding / per-bin val, 3 seeds | 0.913 / **0.918** R²; Cortex − it +0.000 [−0.003, +0.004] / +0.001 [−0.002, +0.004]; it − 0.5 M GRU +0.014 [+0.011, +0.017] both; MC_Maze_Large per-bin 0.908, Cortex − it +0.001 [−0.009, +0.013] | CPU (Apple M4 Pro, 3 threads, torch 2.16) | measured: Cortex's lead over the 0.5 M GRU does not depend on its design | [log](benchmarks/training/experiments/README.md#a-gru-of-cortexs-size-2026-12-28) |
| Decoding | One-way 0.5 M GRU on Cortex's training recipe before 2026-12-31 / GRU with Cortex's three blocks (2.80 M), sliding / per-bin val, 3 seeds | 0.907 / 0.912 and 0.914 / 0.917 R²; that Cortex − each, per-bin: +0.006 [+0.004, +0.009] and +0.001 [−0.001, +0.003] | CPU (Apple M4 Pro, 3 threads, torch 2.16) | measured | [log](benchmarks/training/experiments/README.md#a-gru-of-cortexs-size-2026-12-28) |
| Decoding | Kalman filter (18 settings, chosen on the holdout), one closed-form fit, sliding / per-bin val | 0.471 / 0.612 R²; − Wiener −0.101 [−0.108, −0.094] / −0.084 [−0.091, −0.078] | CPU (Apple M4 Pro, 4 threads, torch 2.16) | measured | [report](benchmarks/training/kalman_val.md) |
| Decoding | Lost electrodes, first report, no retraining, sliding val, 3 seeds, 20 draws: Cortex without the new training / 0.5 M GRU with 0 / 10 / 20 / 30 / 50% of 80 electrodes silent | 0.914 / 0.889 / 0.846 / 0.764 / 0.475 against 0.899 / 0.871 / 0.829 / 0.765 / 0.527 R²; Cortex − GRU at 20 / 30 / 50%: +0.018 [+0.009, +0.026] / −0.001 [−0.011, +0.010] / **−0.052 [−0.077, −0.027]** | CPU (Apple M4 Pro, torch 2.16) | measured: the lead is gone at 30% | [report](benchmarks/training/lost_electrodes.md) |
| Decoding | Decoded hand paths, Cortex (seed 0), 574 val reaches from 100 ms before onset to 650 ms after, velocity added up from the true start with no correction: median distance between the paths / at the end | 11.7 / 15.7 mm, on reaches with a median length of 129 mm | CPU (Apple M4 Pro, 3 threads, torch 2.16) | measured | [data](benchmarks/training/hand_paths.json), [figure](docs/figures/hand_paths.png) |
| Decoding | Second recording, MC_Maze_Large, every recipe frozen and trained from scratch, per-bin val, 3 seeds: Cortex without the new training / GRU with 1.536 M samples / tuned Transformer / GRU recipe / first version | **0.909** / 0.900 / 0.887 / 0.882 / 0.865 R²; Cortex − GRU at equal samples +0.009 [+0.002, +0.018] | CPU (Apple M4 Pro, 3 threads, torch 2.16) | measured | [log](benchmarks/training/experiments/README.md#val-on-mc_maze_large-scored-once-2026-12-26) |
| Decoding | Trial edges closed (no 5 ms bin shared with a val trial), retrained, per-bin val, 3 seeds: Cortex / GRU with 1.536 M samples / GRU recipe | 0.919 / 0.907 / 0.903 R²; Cortex − GRU +0.012 [+0.009, +0.016] at equal samples, +0.016 [+0.012, +0.020] against the recipe | CPU (Apple M4 Pro, torch 2.16) | measured: the lead holds | [log](benchmarks/training/experiments/README.md#closing-the-trial-edges) |
| Decoding | Why POYO reports a transformer ahead of a GRU, holdout, whole-trial, 3 seeds: tuned Transformer − GRU with both on 50 ms bins / GRU on POYO's 5 ms bins / both also seeing 400 ms after the target | −0.005 [−0.010, −0.000] / **+0.021 [+0.015, +0.029]** / −0.009 [−0.013, −0.005]; val not read | CPU (Apple M4 Pro, 1 thread per fit, torch 2.16) | measured: the bin width is enough to turn the order around | [log](benchmarks/training/experiments/README.md#why-poyo-finds-the-opposite-order-2026-12-28-cpu) |
| Decoding | Longer history for Cortex, holdout, whole-trial, 3 seeds: 1,200 ms vs 600 ms of spikes, same 12,000 × 128 samples | 0.890 vs 0.888 (+0.002 [−0.002, +0.005], unresolved); does not pass, recipe unchanged, val not read | CPU (Apple M4 Pro, 5 threads, torch 2.16) | measured: no resolvable gain | [experiments](benchmarks/training/experiments/README.md#longer-spike-history-for-cortex-2026-12-23-cpu) |
| Serving | People served at once with p99 ≤ 10 ms, Cortex (seed 0, weights before the new training, same calculations), live pace (`/stream`, 100 requests/s each, open loop, real MC_Maze windows), 100,000 answers over 3 fresh servers | **20**: p50 5.4–5.6, p99 7.7–7.9 ms (all sending at the same instant: 9.1–9.2 ms); 1 person: p50 5.0, p99 6.6–6.9 ms; 21 people pass on 1 of 3 servers | CPU (Apple M4 Pro, 2 threads, torch 2.16) | measured | [serving](benchmarks/serving/results.md#latency-at-a-live-pace) |
| Serving | Same, GRU baseline (0.50 M, seed 0) behind the same server | **36**: p50 4.2–4.6, p99 6.0–7.0 ms (all sending at the same instant: 9.9–10.5 ms, 1 of 3 servers); 1 person: p50 4.3–4.4, p99 6.1–6.8 ms | CPU (Apple M4 Pro, 2 threads, torch 2.16) | measured | [serving](benchmarks/serving/results.md#latency-at-a-live-pace) |
| Serving | Same, first version of Cortex-XS (seed 0, 5 ms train stride) | 18 (19 in a shorter rerun on 2026-12-26): p50 5.4–5.5, p99 7.7–8.2 ms (all sending at the same instant: 9.3–9.4 ms); 1 person: p50 4.8, p99 6.2–6.8 ms; 19 people pass on 2 of 3 servers | CPU (Apple M4 Pro, 2 threads, torch 2.16) | measured | [serving](benchmarks/serving/results.md#latency-at-a-live-pace) |
| Serving | Same test, p99 with 4 / 8 people, before and after the garbage-collection and request-parsing fixes | 20.9–22.5 / 30.1–30.8 ms → **2.1–3.1 / 2.7–3.3 ms** | CPU (Apple M4 Pro, 2 threads, torch 2.16) | measured | [serving](benchmarks/serving/results.md#what-the-paced-test-found) |
| Serving | Served R² equals the offline eval on 33,650 sliding val windows, Cortex / plain GRU of its size / first version (seed 0) | 0.9249 = 0.9249 / 0.9254 = 0.9254 / 0.8895 = 0.8895 | CPU (Apple M4 Pro) | measured | `make verify-serving` |
| Serving | Cortex-S naive / scheduler throughput, c=8, random weights, 5 ms batch timeout | 27.4 / 31.9 req/s (1.16×) | 4-core CPU | measured | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-S scheduler p50 / p99, c=8, same run | 248 / 307 ms | 4-core CPU | measured | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-XS naive / scheduler, c=8, random weights, 5 ms batch timeout | 160 / 184 req/s (1.15×) | 4-core CPU | measured | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-S per request, serial batch-1 (old harness: wall time / requests, warm-up and host overhead included) | ≈ 3.9 ms | A10 per the author (report recorded only `cuda`) | derived; the L4 session measures batch-1 on its own card | [serving](benchmarks/serving/results.md#superseded-earlier-a10-numbers-scheduler-bypassed) |
| Serving | Cortex-XS `/stream` round trip p50 / p99, 1 session, MC_Maze windows, 5 ms batch timeout | 30.4 / 55.5 ms | 4-core CPU | measured, slower container day | [stream cache](benchmarks/profiling/stream_cache.md) |
| Serving | Same, paired same session: 5 ms timeout vs 0 (new default) | 18.5–18.6 / 24.7–29.7 vs **13.6 / 21.3 ms** | 4-core CPU | measured | [serving](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0) |
| Serving | Cortex-XS scheduler throughput c=8, 5 ms vs 0 timeout (paired) | 147–157 vs **173–185 req/s** | 4-core CPU | measured | [serving](benchmarks/serving/results.md#batch-timeout-5-ms-vs-0) |
| Serving | Exact per-token K/V cache, saving per window (Cortex-XS) | 0.25–0.35 ms of 10 ms (cache removed) | 4-core CPU | measured | [stream cache](benchmarks/profiling/stream_cache.md) |
| Serving | People served at once with p99 ≤ 10 ms: Cortex-XS and Cortex-S | — | NVIDIA L4 | pending | [serving](benchmarks/serving/results.md) |
| Serving | Same for Cortex-S with a 5 ms batch timeout, the fused tokenizer, and `torch.compile(mode="reduce-overhead")` over bucketed shapes (CUDA graphs) | — | NVIDIA L4 | pending | [serving](benchmarks/serving/results.md) |
| Serving | Cortex-S maximum throughput against naive batch-1, c=32, and GPU utilisation | — | NVIDIA L4 | pending | [serving](benchmarks/serving/results.md) |
| Serving | "255 req/s, p99 ≈ 28 ms" | — | A10 | superseded: scheduler bypassed | [serving](benchmarks/serving/results.md) |
| Kernel | Sparse cross-attn vs SDPA | 0.27–0.9×; 1.57× at one shape | A10 | measured | [kernels](benchmarks/kernels/results.md) |
| Kernel | Fused tokenizer vs eager | 0.64× (B=1) … 7.89× (B=128) | A10 | measured | [kernels](benchmarks/kernels/results.md) |
| Kernel | Fused RMSNorm+linear vs eager | 0.78–1.87× | A10 | measured | [kernels](benchmarks/kernels/results.md) |
| Kernel | "Sparse cross-attn up to 27×" | — | A10 | superseded: vs eager reference | [kernels](benchmarks/kernels/results.md) |
| Kernel | The same three sweeps on the current code, plus SDPA with the block mask | — | NVIDIA L4 | pending | [ROADMAP item 1](ROADMAP.md#1-the-l4-session-numbers-that-need-a-gpu) |
| Quantization | INT8 sliding val R² vs bf16 (weight-only / W8A8 / real int8 GEMM), **Cortex** (seed 0; the linear layers, 54% of the parameters, convert and the GRU layers stay fp32) | 0.9249 / 0.9246 / 0.9246 vs 0.9249, 6.9 MB vs 11.6 MB fp32 | CPU (Apple M4 Pro, 3 threads) | measured | [quantization](benchmarks/quantization/results_cortex.md) |
| Quantization | Same, Cortex without the new training | 0.9136 / 0.9134 / 0.9134 vs 0.9137 | CPU (Apple M4 Pro, 4 threads) | measured | [quantization](benchmarks/quantization/results_rate_path.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), causal Cortex-XS selected recipe | 0.7071 / 0.7072 vs 0.7067 (+0.06% / +0.07%), 3.7 MB vs 9.8 MB fp32 | CPU | measured | [quantization](benchmarks/quantization/results_causal_xs_l32l2_tok50.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), causal Cortex-XS 4.83 M, 50 ms | 0.7096 / 0.7100 vs 0.7096 (+0.01% / +0.06%) | CPU | measured | [quantization](benchmarks/quantization/results_causal_xs_tok50.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), causal Cortex-S | 0.6230 / 0.6225 vs 0.6231 (−0.02% / −0.09%) | CPU | measured | [quantization](benchmarks/quantization/results_causal.md) |
| Quantization | INT8 R² vs bf16 (weight-only / W8A8), legacy Cortex-S | +0.01% / −0.00% (0.5973 / 0.5972 vs 0.5972) | CPU | measured | [quantization](benchmarks/quantization/results.md) |
| Quantization | INT8 W8A8 run as a real int8 GEMM (`torch._int_mm`), val R², causal Cortex-XS selected recipe / Cortex-S, 50 ms | 0.7072 / 0.6317 (fake-quant 0.7072 / 0.6316) | CPU (Apple M4 Pro, 10 threads) | measured | [XS](benchmarks/quantization/results_causal_xs_l32l2_tok50_int8_gemm.md), [S](benchmarks/quantization/results_causal_s_tok50_int8_gemm.md) |
| Quantization | Real INT8 GEMM vs fp32 / bf16 / INT8 dequant: Cortex-S forward latency and peak memory, batch 1–32, 256 events; per-layer latency and weight memory, Cortex-S and Cortex-XS | — | NVIDIA L4 | pending | [quantization](benchmarks/quantization/results.md) |
| Quantization | Weight memory fp32 / bf16 / INT8 | 99.2 / 49.6 / 27.8 MB | — | measured (bf16 computed) | [quantization](benchmarks/quantization/results.md) |
| Profiling | Self-attention share of forward | 78% | MPS | measured | [profiling](benchmarks/profiling/baseline_report.md) |
| Profiling | `_pack_events` fix (Python loop → cumsum) | −4.2 ms (−3.2%) | MPS | measured | [profiling](benchmarks/profiling/baseline_report.md) |
| Packaging | CPU serving image `cortex-engine:cpu`, disk / compressed | 1.5 GB / 316 MB | Apple M4 Pro, Docker Desktop 4.94.0, linux/arm64 | measured | [runbook](docs/runbook.md#image-sizes) |
| Packaging | CUDA serving image (`ops/docker/Dockerfile`), disk / compressed | 9.5 GB / 3.29 GB | Apple M4 Pro, Docker Desktop 4.94.0, linux/amd64 (emulated build) | measured | [runbook](docs/runbook.md#image-sizes) |

## What is still pending

Every "pending" row needs an NVIDIA GPU. Nothing in the table above is estimated.
They run in one L4 session at the end, after the CPU work; the exact commands,
in order, are in [ROADMAP item 1](ROADMAP.md#1-the-l4-session-numbers-that-need-a-gpu),
the only GPU to-do list. Record the GPU name in every result and move each row
above from "pending" to "measured" with a link to its report.

## Tests

```bash
make test-fast        # CPU suite, including serving integration tests and a
                      # 2-process gloo test of sharded checkpointing
make test-gpu         # Triton kernel correctness (CUDA only)
```
