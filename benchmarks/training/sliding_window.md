# Sliding-window evaluation (MC_Maze)

Measured 2026-12-21 on **cpu (Apple M4 Pro, 10 threads)** (torch 2.16.0).
Script: `scripts/eval_sliding_window.py`; raw numbers: `sliding_window.json`.

## Protocol

| Field | Value |
|---|---|
| Data | MC_Maze (DANDI 000128), train+behavior file |
| Window | 600 ms of spikes ending at the target bin (causal), 5 ms bins |
| Target | z-scored hand velocity in the window's last bin |
| Stride | 50 ms through every trial |
| Splits | NWB trials `split` column, by the trial the target falls in |
| Train / holdout / val windows | 86110 / 10197 / 33650 (seed 0) |
| Val trials | 574 |
| Selection | holdout (10% of train trials, drawn per seed); val scored once |

Training windows never contain a 5 ms bin of a holdout or val trial.

## Results (val R², mean over x/y velocity)

R² is the mean of the single-seed scores. "Cortex − model" is the paired
difference with a 95% bootstrap interval over val trials (2000
resamples of whole trials); an interval that contains 0 is not resolvable. The
interval covers which trials are in val, not which seeds were trained; the
seed-to-seed spread is in the Seeds column.

| Model | R² | Seeds | Cortex − model [95% CI] | Notes |
|---|---|---|---|---|
| Cortex (2.44 M) | 0.886 | 0.885, 0.888, 0.885 | reference | 50 ms tokens, step chosen on holdout |
| Wiener, mean rate | 0.176 | 0.176 | +0.710 [+0.703, +0.718] | CV alpha = 0.1 |
| Wiener, 12×50 ms history | 0.572 | 0.572 | +0.313 [+0.303, +0.324] | CV alpha = 1 |
| GRU | 0.899 | 0.897, 0.902, 0.898 | -0.013 [-0.017, -0.009] | 50 ms bins, 502 K params, epoch chosen on holdout (8, 6, 10 of 10) |
| Transformer | 0.878 | 0.868, 0.883, 0.882 | +0.008 [+0.004, +0.012] | 50 ms bins, 3198 K params, epoch chosen on holdout (8, 8, 10 of 10) |
