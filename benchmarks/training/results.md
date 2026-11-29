# Phase 1 Training and Decoding Benchmarks

All numbers on this page were re-measured on 2026-11-29 on CPU (x86_64) against the
real MC_Maze data (DANDI 000128, `sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb`).
Reports and raw JSON:

- [`trial_aligned_causal.md`](trial_aligned_causal.md) / `.json`: the protocol to cite
- [`trial_aligned_legacy_acausal.md`](trial_aligned_legacy_acausal.md) / `.json`: the protocol originally reported, kept for comparison

## Headline

| Protocol | Wiener, mean-rate | Wiener, 12×50 ms history | Cortex-S (24.8 M) |
|---|---|---|---|
| **Causal** (window −600..0 ms before target) | 0.649 | **0.671** | pending, see below |
| Legacy acausal (window −100..+500 ms around target) | 0.576 | **0.697** | 0.597 |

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

## Cortex-S under the causal protocol

The existing checkpoint was trained on the acausal window, so it cannot be scored
on the causal protocol. A causal Cortex-S needs retraining with the same
hyperparameters (2,000 steps, batch 32, lr 3e-4, warmup 200):

```bash
make train-s        # scripts/train_benchmark.py, causal by default
python scripts/eval_trial_aligned.py --checkpoint benchmarks/training/cortex_s_final.pt
```

Pending: about 2 min on an A10, or about 4 h on the 4-core CPU used for this page.

## Cortex-XS / Cortex-M, GRU / vanilla Transformer

Not yet measured under either trial-aligned protocol. The GRU and Transformer
baselines exist (`cortex/training/baselines.py`). Their only earlier numbers came from the
misaligned sliding-window data and are void.

## Reproduce

```bash
python -c "from cortex.data.nlb import download_mc_maze; download_mc_maze('data')"
python scripts/eval_trial_aligned.py                       # causal Wiener rows
python scripts/eval_trial_aligned.py --legacy-acausal \
    --checkpoint path/to/cortex_s_final.pt                 # legacy rows
```

The checkpoint behind the 0.597 is recoverable from history:
`git cat-file -p 5150c7a:cortex_s_final.pt > cortex_s_final.pt`.
