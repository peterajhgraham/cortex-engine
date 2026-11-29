# Trial-Aligned Evaluation (MC_Maze)

Measured 2026-11-29 on **cpu (x86_64)** (CPU is fine for the Wiener rows).
Raw numbers: `trial_aligned_legacy_acausal.json`.

## Protocol

| Field | Value |
|---|---|
| Data | MC_Maze (DANDI 000128), train+behavior file, NWB trials `split` column |
| Train / val trials | 1721 / 574 |
| Target | hand velocity at move_onset + 0 ms |
| Input window | −100 ms to +500 ms relative to the target time |
| Causal | **NO: window includes post-target activity** |
| Bin size | 5 ms |

## Results (R², mean over x/y velocity, val split)

| Model | R² | Notes |
|---|---|---|
| Wiener, mean-rate features | 0.5756 | 137 features, CV alpha = 0.01 |
| Wiener, 12×50 ms history bins | 0.6968 | 1644 features, CV alpha = 10 |
| Cortex-S | 0.5972 | checkpoint `cortex_s_final.pt (git 5150c7a)` |

Ridge alpha is chosen by 5-fold CV on the train split; val is used only once.
All Wiener fits include an intercept.
