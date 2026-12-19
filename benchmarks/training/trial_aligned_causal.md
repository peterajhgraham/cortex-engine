# Trial-Aligned Evaluation (MC_Maze)

Measured 2026-12-14 on **cpu (x86_64)** (CPU is fine for the Wiener rows).
Raw numbers: `trial_aligned_causal.json`.

## Protocol

| Field | Value |
|---|---|
| Data | MC_Maze (DANDI 000128), train+behavior file, NWB trials `split` column |
| Train / val trials | 1721 / 574 |
| Target | hand velocity at move_onset + 0 ms |
| Input window | −600 ms to +0 ms relative to the target time |
| Causal | **yes** |
| Bin size | 5 ms |

## Results (R², mean over x/y velocity, val split)

| Model | R² | Notes |
|---|---|---|
| Wiener, mean-rate features | 0.6487 | 137 features, CV alpha = 0.1 |
| Wiener, 12×50 ms history bins | 0.6707 | 1644 features, CV alpha = 10 |
| GRU (2-layer bidirectional, 128 hidden, lr 1e-3), 5 ms bins | 0.7038 ± 0.0055 | 502 K params, 20 epochs, mean ± std over 3 seeds |
| GRU (2-layer bidirectional, 128 hidden, lr 1e-3), 50 ms bins | 0.7247 ± 0.0065 | 502 K params, 20 epochs, mean ± std over 3 seeds |
| Vanilla Transformer (4 layers, 256 dim, lr 3e-4), 5 ms bins | 0.7003 ± 0.0215 | 3226 K params, 20 epochs, mean ± std over 3 seeds |
| Vanilla Transformer (4 layers, 256 dim, lr 3e-4), 50 ms bins | 0.7109 ± 0.0116 | 3198 K params, 20 epochs, mean ± std over 3 seeds |
| Cortex-S (24.8 M params), 5 ms tokens | 0.6230 | checkpoint `benchmarks/training/cortex_s_final.pt` (not fetched; carried over from 2026-11-30) |
| Cortex-S (24.8 M params), 50 ms tokens | 0.6313 | checkpoint `benchmarks/training/cortex_s_tok50_seed0_final.pt` |
| Cortex-XS (4.83 M params), 5 ms tokens | 0.6170 | checkpoint `benchmarks/training/cortex_xs_final.pt` (not fetched; carried over from 2026-11-30) |
| Cortex-XS (2.44 M params), 50 ms tokens | 0.7069 | checkpoint `benchmarks/training/cortex_xs_l32l2_tok50_seed0_final.pt` |
| Cortex-XS (2.44 M params), 50 ms tokens | 0.7077 | checkpoint `benchmarks/training/cortex_xs_l32l2_tok50_seed1_final.pt` |
| Cortex-XS (2.44 M params), 50 ms tokens | 0.6927 | checkpoint `benchmarks/training/cortex_xs_l32l2_tok50_seed2_final.pt` |
| Cortex-XS (4.83 M params), 50 ms tokens | 0.7095 | checkpoint `benchmarks/training/cortex_xs_tok50_seed0_final.pt` |
| Cortex-XS (4.83 M params), 50 ms tokens | 0.6803 | checkpoint `benchmarks/training/cortex_xs_tok50_seed1_final.pt` |
| Cortex-XS (4.83 M params), 50 ms tokens | 0.7254 | checkpoint `benchmarks/training/cortex_xs_tok50_seed2_final.pt` |

GRU / Transformer rows were carried over from the run on 2026-11-29 (same protocol); see `--keep-neural-baselines`.

Ridge alpha is chosen by 5-fold CV on the train split; val is used only once.
All Wiener fits include an intercept.
