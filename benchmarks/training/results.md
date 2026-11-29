# Phase 1 Training and Decoding Benchmarks

All numbers on this page were re-measured on 2026-11-29 on CPU (x86_64) against the
real MC_Maze data (DANDI 000128, `sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb`).
Reports and raw JSON:

- [`trial_aligned_causal.md`](trial_aligned_causal.md) / `.json`: the protocol to cite
- [`trial_aligned_legacy_acausal.md`](trial_aligned_legacy_acausal.md) / `.json`: the protocol originally reported, kept for comparison

## Headline

| Model | **Causal** (−600..0 ms before target) | Legacy acausal (−100..+500 ms) |
|---|---|---|
| Wiener, mean-rate | 0.649 | 0.576 |
| Wiener, 12×50 ms history | 0.671 | **0.697** |
| GRU, 2-layer bidirectional (0.5 M) | **0.704 ± 0.006** | 0.542 ± 0.017 |
| Vanilla Transformer, 4×256 (3.2 M) | 0.700 ± 0.022 | 0.646 ± 0.030 |
| Cortex-XS (4.8 M) | 0.617 | — |
| Cortex-S (24.8 M) | 0.623 | 0.597 |

GRU and Transformer: mean ± std over 3 seeds, 20 epochs, fixed hyperparameters,
no early stopping (val is used once per seed, after training).

Target: z-scored hand velocity at `move_onset_time`, one sample per trial,
1,721 train / 574 val trials from the NWB `split` column. R² is averaged over x/y.

**On this task, a properly fit linear decoder currently beats Cortex-S.** Under
the protocol Cortex-S was trained and evaluated on, a ridge filter on spike-count
history scores 0.697 against Cortex-S's 0.597. The earlier claim "Cortex-S 0.60
beats Wiener 0.48" came from a baseline with two handicaps, isolated below.

## What changed and why

### 1. The Wiener baseline was under-fit (0.48 → 0.58 → 0.70)

Ablation on the legacy protocol, same features (window-mean rate per neuron):

| Fit | Val R² |
|---|---|
| no intercept, alpha = 1.0 (original) | 0.482 (reproduces the reported 0.48) |
| intercept, alpha = 1.0 | 0.491 |
| intercept, alpha chosen by 5-fold CV on train (0.01) | 0.576 |
| intercept, CV alpha, 12×50 ms history features | **0.697** |

Spike rates per 5 ms bin are small numbers (≈0.01–0.1), so alpha = 1 was a very
strong penalty. The biggest fix is choosing alpha by cross-validation. History bins
then give the linear model the same spike-timing information Cortex-S gets.

### 2. The original window looked into the future

The original window ran from −100 to +500 ms around movement onset, with the
target at onset. The decoder saw 500 ms of neural activity after the moment it
predicted, which is not possible in a closed-loop BCI. The default is now causal
(`TrialAlignedDataset(post_target_ms=0)`). The Wiener numbers show that the causal
window is actually *more* informative for this target (0.649 vs 0.576 mean-rate),
because preparatory activity before onset encodes the upcoming reach.

### 3. Sliding-window training data was misaligned (R² ≈ 0 explained)

Earlier versions of this page reported R² ≈ 0 for *every* model on sliding
windows (Cortex-S −0.0002, Wiener −0.003, GRU −0.006, Transformer −0.013) and put it
down to "85% rest windows". That explanation does not hold, because R² is
normalised by target variance. The real cause was a loader bug, now confirmed on
the data:

- `hand_vel` is recorded only during trials. It has **2,294 gaps** (145 s in total)
  across the 6,952 s recording.
- The old `_resample_to_bins` reshaped velocity samples by array position, while
  spikes were binned by absolute time. The velocity trace drifted out of
  register with the spikes by **14.7 s at 10%** of the recording, **71.1 s at 50%**, and
  **128.5 s at 90%**.

Velocity is now binned by timestamp (`velocity_on_bin_grid`). Bins inside gaps
are NaN, and sliding windows whose target falls in a gap are dropped. Regression
tests cover both. **The sliding-window numbers above are invalid and need to be
re-run.** They are not reproduced here.

## Cortex under the causal protocol

Trained with `make train-xs` / `make train-s` (2,000 steps, batch 32, lr 3e-4,
warmup 200, seed 0) on the same 4-core CPU: 12 min for XS, 1 h 50 min for S. Val
R² is the final-step value, not the best one; val is not used for model selection.

| Step | Cortex-XS train / val MSE | val R² | Cortex-S train / val MSE | val R² |
|---|---|---|---|---|
| 500 | 0.664 / 0.530 | 0.476 | 0.596 / 0.571 | 0.433 |
| 1,000 | 0.485 / 0.534 | 0.470 | 0.176 / 0.368 | 0.636 |
| 1,500 | 0.265 / 0.378 | 0.626 | 0.020 / 0.368 | 0.637 |
| 2,000 | 0.087 / 0.387 | **0.617** | 0.016 / 0.382 | **0.623** |

(Train MSE is the loss on a single batch at that step, so it is noisy; the trend is not.)

Both sizes land below every baseline, the linear decoder included. Cortex-S drives
its training loss to near zero while validation MSE stops improving at step 1,000:
with 1,721 training trials and one target per trial, the model memorises. The
5× smaller XS overfits less but learns less. Each run is a single seed; the
Transformer baseline's seed spread (±0.02) is a reminder that this is one draw.

## GRU and Transformer baselines

Measured on CPU with `python scripts/eval_trial_aligned.py --neural-baselines`
(add `--legacy-acausal` for the legacy protocol). Hyperparameters are fixed in
advance: GRU lr 1e-3; Transformer lr 3e-4, the rate Cortex-S trains with,
because 1e-3 diverged in a one-epoch timing check.

- **Causal:** both neural baselines beat the best linear decoder (0.704 and
  0.700 vs 0.671). Spike timing carries information that a linear readout
  of history bins doesn't fully use.
- **Legacy:** the ranking flips. The history Wiener (0.697) beats everything,
  the GRU drops to 0.542, and seeds vary more. With 500 ms of post-target
  activity in the window, the recurrent model's final-step readout sits far
  from the target time, which may explain it; that is a hypothesis, not tested.
- The Transformer's seed spread (±0.02–0.03) is as large as some of the gaps
  between models, so differences under ~0.03 should not be read as rankings.

## Cortex-M

Not trained: with Cortex-S already overfitting, a 3× larger model is not the next experiment.

## Reproduce

```bash
python -c "from cortex.data.nlb import download_mc_maze; download_mc_maze('data')"
python scripts/eval_trial_aligned.py                       # causal Wiener rows
python scripts/eval_trial_aligned.py --legacy-acausal \
    --checkpoint path/to/cortex_s_final.pt                 # legacy rows
```

The checkpoint behind the 0.597 is recoverable from history:
`git cat-file -p 5150c7a:cortex_s_final.pt > cortex_s_final.pt`.
