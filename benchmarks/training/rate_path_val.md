# Per-bin evaluation (MC_Maze, causal)

Measured 2026-12-26 on **cpu (Apple M4 Pro, 10 threads)** (torch 2.16.0).
Script: `scripts/eval_per_bin.py` (`make eval-per-bin`); raw numbers, including
the full per-offset curves: `rate_path_val.json`.

## Protocol

| Field | Value |
|---|---|
| Data | MC_Maze (DANDI 000128), train+behavior file; val = the 574 NWB val trials |
| Scored bins | every 5 ms bin t of [onset -250, onset +450) ms: 140 per trial, 80360 on val |
| Input | the 600 ms of spikes ending with t's bin (causal; the sliding window ending at t) |
| Target | hand velocity in t's bin, behaviour lag 0, z-scored with all train-trial bins (one scale for every offset) |
| Onset | `move_onset_time`; it only picks the scored bins, never enters the inputs |
| Models | trained on sliding windows exactly as `sliding_window.md` (50 ms stride, same seeds and holdout) |
| Selection | unchanged: Cortex step and GRU / Transformer epoch on whole-trial holdout R²; per-bin holdout R² logged only |
| R² | pooled over all (trial, bin) samples per dimension, mean of vx and vy (NLB convention); per-offset R² across trials at each offset |
| Intervals | paired bootstrap, 2000 resamples of whole val trials, the same resamples for every model and column |

**Not comparable to the NLB leaderboard**, which scores acausal rates through a
ridge decoder with a +100 ms behaviour lag. Here every output sees only past
spikes and the lag is 0, as in both existing protocols.

## Results (val R², mean of 3 seeds)

"Sliding" reproduces `sliding_window.json` exactly (checked by the script).
"Cortex − model" is the paired difference with its 95% bootstrap interval; an
interval containing 0 is not resolvable. It covers which trials are in val,
not which seeds were trained (the seed spread is in the Seeds column).
"Offset mean" averages the per-offset R² curve, which removes the credit for
predicting the mean time course; before onset the hand is nearly still, the
across-trial variance at each offset is tiny and every model's per-offset R²
there is far below 0, so those bins dominate the mean (see the last table).
Holdout: whole-trial / per-bin R² per seed.

| Model | Sliding | Per-bin pooled | Seeds (per-bin) | Cortex − model | Offset mean | Cortex − model | Holdout (whole / per-bin) |
|---|---|---|---|---|---|---|---|
| Cortex (2.44 M) | 0.886 | **0.892** | 0.891, 0.894, 0.890 | reference | -1.239 | reference | 0.883/0.887 / 0.885/0.888 / 0.885/0.889 |
| Cortex, 5 ms train stride (2.44 M) | 0.892 | **0.897** | 0.896, 0.899, 0.897 | -0.006 [-0.008, -0.004] | -0.677 | -0.563 [-1.445, -0.073] | 0.884/0.889 / 0.890/0.896 / 0.891/0.894 |
| Cortex, rate path (2.90 M) | 0.914 | **0.918** | 0.919, 0.918, 0.919 | -0.027 [-0.031, -0.023] | -0.172 | -1.067 [-2.613, -0.103] | 0.908/0.912 / 0.911/0.916 / 0.912/0.917 |
| Wiener, mean rate | 0.176 | **0.247** | 0.247 | +0.644 [+0.636, +0.653] | -173.405 | +172.166 [+157.069, +197.467] | — |
| Wiener, 12×50 ms history | 0.572 | **0.697** | 0.697 | +0.195 [+0.185, +0.205] | -170.054 | +168.815 [+155.098, +192.657] | — |
| GRU | 0.899 | **0.903** | 0.902, 0.905, 0.903 | -0.012 [-0.016, -0.008] | -1.720 | +0.481 [-1.197, +2.356] | 0.901/0.904 / 0.901/0.903 / 0.901/0.909 |
| Transformer | 0.878 | **0.884** | 0.875, 0.890, 0.887 | +0.008 [+0.004, +0.011] | -1.731 | +0.491 [-1.050, +1.807] | 0.875/0.880 / 0.877/0.881 / 0.885/0.889 |
| Transformer, tuned | 0.895 | **0.900** | 0.901, 0.899, 0.900 | -0.008 [-0.012, -0.005] | -0.009 | -1.230 [-2.978, -0.250] | 0.894/0.897 / 0.895/0.898 / 0.903/0.904 |

## Extra rows against the committed row they would replace, then every other row (val, mean of seeds)

The Models and Selection lines above describe the committed rows. The extra rows:

- Cortex, 5 ms train stride (2.44 M): 50 ms tokens, step chosen on holdout, train stride 5 ms
- Cortex, rate path (2.90 M): 50 ms tokens, step chosen on holdout, train stride 5 ms
- Transformer, tuned: 50 ms bins, 3198 K params, sweep arm sched+long, step chosen on holdout (40000, 38000, 48000 of 48000)

| Pair | Sliding [95% CI] | Per-bin pooled [95% CI] |
|---|---|---|
| Cortex, 5 ms train stride (2.44 M) − Cortex (2.44 M) | +0.006 [+0.004, +0.008] | +0.006 [+0.004, +0.008] |
| Cortex, 5 ms train stride (2.44 M) − Cortex, rate path (2.90 M) | -0.022 [-0.026, -0.018] | -0.021 [-0.025, -0.017] |
| Cortex, 5 ms train stride (2.44 M) − Wiener, mean rate | +0.716 [+0.709, +0.724] | +0.650 [+0.642, +0.659] |
| Cortex, 5 ms train stride (2.44 M) − Wiener, 12×50 ms history | +0.319 [+0.309, +0.330] | +0.201 [+0.191, +0.211] |
| Cortex, 5 ms train stride (2.44 M) − GRU | -0.007 [-0.012, -0.003] | -0.006 [-0.010, -0.002] |
| Cortex, 5 ms train stride (2.44 M) − Transformer | +0.014 [+0.010, +0.018] | +0.014 [+0.010, +0.017] |
| Cortex, 5 ms train stride (2.44 M) − Transformer, tuned | -0.003 [-0.007, +0.000] | -0.003 [-0.006, +0.001] |
| Cortex, rate path (2.90 M) − Cortex, 5 ms train stride (2.44 M) | +0.022 [+0.018, +0.026] | +0.021 [+0.017, +0.025] |
| Cortex, rate path (2.90 M) − Cortex (2.44 M) | +0.028 [+0.024, +0.032] | +0.027 [+0.023, +0.031] |
| Cortex, rate path (2.90 M) − Wiener, mean rate | +0.738 [+0.731, +0.745] | +0.671 [+0.663, +0.679] |
| Cortex, rate path (2.90 M) − Wiener, 12×50 ms history | +0.341 [+0.330, +0.353] | +0.222 [+0.211, +0.232] |
| Cortex, rate path (2.90 M) − GRU | +0.015 [+0.011, +0.019] | +0.015 [+0.011, +0.019] |
| Cortex, rate path (2.90 M) − Transformer | +0.036 [+0.032, +0.040] | +0.035 [+0.031, +0.038] |
| Cortex, rate path (2.90 M) − Transformer, tuned | +0.019 [+0.015, +0.022] | +0.018 [+0.015, +0.022] |
| Transformer, tuned − Transformer | +0.017 [+0.015, +0.020] | +0.016 [+0.014, +0.019] |
| Transformer, tuned − Cortex (2.44 M) | +0.009 [+0.005, +0.013] | +0.008 [+0.005, +0.012] |
| Transformer, tuned − Cortex, 5 ms train stride (2.44 M) | +0.003 [-0.000, +0.007] | +0.003 [-0.001, +0.006] |
| Transformer, tuned − Cortex, rate path (2.90 M) | -0.019 [-0.022, -0.015] | -0.018 [-0.022, -0.015] |
| Transformer, tuned − Wiener, mean rate | +0.719 [+0.712, +0.727] | +0.653 [+0.644, +0.661] |
| Transformer, tuned − Wiener, 12×50 ms history | +0.323 [+0.312, +0.334] | +0.203 [+0.193, +0.213] |
| Transformer, tuned − GRU | -0.004 [-0.008, -0.000] | -0.003 [-0.007, +0.000] |

## At movement onset (trial-aligned targets, 574 trials)

The trial-aligned convention: target = the velocity sample nearest onset,
spikes ending before onset's bin. Sliding-trained models were trained with
targets inside their last bin, so this ≤5 ms offset works against them.
R² at one offset is relative to the across-trial variance at that offset,
which is small at onset; the trial-aligned models are trained on onset alone,
z-scored at onset, while the sliding-trained ones weight onset like any bin.
The e20 rows reproduce `trial_aligned_causal.json` per seed (checked by the
script); trial-aligned GRU / Transformer per-seed match: GRU max |Δ| 1.2e-07, Transformer max |Δ| 4.8e-07.

| Model | Trained on | Onset R² | Seeds | Cortex (sliding) − model |
|---|---|---|---|---|
| Cortex (2.44 M) | sliding windows | -1.687 | -1.421, -1.938, -1.702 | reference |
| Cortex, 5 ms train stride (2.44 M) | sliding windows | -1.431 | -1.535, -1.236, -1.523 | -0.256 [-0.694, +0.150] |
| Cortex, rate path (2.90 M) | sliding windows | -0.431 | -0.509, -0.415, -0.370 | -1.256 [-1.920, -0.717] |
| Wiener, mean rate | sliding windows | -6.617 | -6.617 | +4.930 [+3.935, +5.924] |
| Wiener, 12×50 ms history | sliding windows | -9.398 | -9.398 | +7.711 [+6.640, +8.809] |
| GRU | sliding windows | -1.236 | -0.909, -1.517, -1.282 | -0.451 [-1.052, +0.084] |
| Transformer | sliding windows | -1.324 | -1.238, -0.798, -1.935 | -0.363 [-0.980, +0.154] |
| Transformer, tuned | sliding windows | -0.919 | -0.762, -1.113, -0.883 | -0.768 [-1.509, -0.189] |
| Cortex e20 (2.44 M) | onset only (trial-aligned) | 0.702 | 0.707, 0.708, 0.693 | -2.390 [-3.265, -1.763] |
| GRU (trial-aligned) | onset only (trial-aligned) | 0.725 | 0.723, 0.733, 0.718 | -2.412 [-3.290, -1.779] |
| Transformer (trial-aligned) | onset only (trial-aligned) | 0.711 | 0.699, 0.707, 0.727 | -2.398 [-3.268, -1.764] |

Does training on every bin help at onset? Same architecture, sliding-trained
minus trial-aligned:

| Pair | Difference [95% CI] |
|---|---|
| Cortex (2.44 M) − Cortex e20 (2.44 M) | -2.390 [-3.265, -1.763] |
| GRU − GRU (trial-aligned) | -1.961 [-2.623, -1.461] |
| Transformer − Transformer (trial-aligned) | -2.035 [-2.568, -1.621] |

## Per-offset R² (50 ms bands, mean of the per-offset R² in each band)

| Offset from onset (ms) | Cortex (2.44 M) | Cortex, 5 ms train stride (2.44 M) | Cortex, rate path (2.90 M) | Wiener, mean rate | Wiener, 12×50 ms history | GRU | Transformer | Transformer, tuned |
|---|---|---|---|---|---|---|---|---|
| -250 to -200 | -1.024 | -0.988 | -0.521 | -496.740 | -561.090 | -2.211 | -6.412 | -0.291 |
| -200 to -150 | -2.362 | -1.970 | -0.897 | -593.994 | -596.913 | -4.240 | -5.643 | -1.999 |
| -150 to -100 | -5.059 | -3.364 | -1.705 | -668.379 | -627.159 | -7.718 | -5.787 | -1.148 |
| -100 to -50 | -8.584 | -4.493 | -3.649 | -563.556 | -496.918 | -10.498 | -7.560 | -0.903 |
| -50 to +0 | -7.092 | -5.598 | -3.114 | -105.467 | -102.558 | -6.530 | -5.725 | -2.854 |
| +0 to +50 | -0.182 | -0.060 | 0.265 | -0.886 | -1.536 | 0.035 | 0.025 | 0.024 |
| +50 to +100 | 0.856 | 0.861 | 0.886 | 0.296 | 0.697 | 0.867 | 0.846 | 0.866 |
| +100 to +150 | 0.923 | 0.927 | 0.944 | 0.259 | 0.729 | 0.930 | 0.912 | 0.929 |
| +150 to +200 | 0.924 | 0.930 | 0.943 | 0.302 | 0.765 | 0.931 | 0.917 | 0.928 |
| +200 to +250 | 0.875 | 0.883 | 0.907 | 0.352 | 0.731 | 0.893 | 0.871 | 0.885 |
| +250 to +300 | 0.858 | 0.867 | 0.893 | 0.235 | 0.665 | 0.877 | 0.850 | 0.871 |
| +300 to +350 | 0.870 | 0.878 | 0.904 | 0.115 | 0.684 | 0.889 | 0.864 | 0.886 |
| +350 to +400 | 0.834 | 0.837 | 0.873 | 0.004 | 0.651 | 0.855 | 0.813 | 0.841 |
| +400 to +450 | 0.810 | 0.814 | 0.860 | -0.211 | 0.491 | 0.839 | 0.796 | 0.835 |
