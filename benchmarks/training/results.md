# Phase 1 Training and Decoding Benchmarks

Every number on this page is measured on CPU against the real MC_Maze data (DANDI
000128, `sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb`). The trial-aligned
rows were measured from 2026-11-29 to 2026-12-14 on a 4-core x86_64 CPU (each linked
report and JSON gives its date), the sliding-window table on 2026-12-21 on an Apple
M4 Pro. Reports and raw JSON:

- [`trial_aligned_causal.md`](trial_aligned_causal.md) / `.json`: the protocol to cite
- [`trial_aligned_legacy_acausal.md`](trial_aligned_legacy_acausal.md) / `.json`: the protocol originally reported, kept for comparison

## Headline

| Model | **Causal** (−600..0 ms before target) | Legacy acausal (−100..+500 ms) |
|---|---|---|
| Wiener, mean-rate | 0.649 | 0.576 |
| Wiener, 12×50 ms history | 0.671 | **0.697** |
| GRU, 2-layer bidirectional (0.5 M) | 0.704 ± 0.006 | 0.542 ± 0.017 |
| GRU, 50 ms bins | **0.725 ± 0.007** | — |
| Vanilla Transformer, 4×256 (3.2 M) | 0.700 ± 0.022 | 0.646 ± 0.030 |
| Vanilla Transformer, 50 ms bins | 0.711 ± 0.012 | — |
| Cortex-XS (4.8 M), 5 ms tokens | 0.617 | — |
| Cortex-S (24.8 M), 5 ms tokens | 0.623 | 0.597 |
| Cortex-XS (4.8 M), 50 ms tokens | 0.705 ± 0.019 | — |
| **Cortex-XS, 32 latents × 2 layers (2.4 M), 50 ms tokens, selected recipe** | **0.702 ± 0.007** | — |
| Cortex-S (24.8 M), 50 ms tokens | 0.631 | — |

GRU, Transformer and Cortex-XS at 50 ms: mean ± std over 3 seeds. Baselines:
20 epochs, fixed hyperparameters, no early stopping. Cortex 50 ms runs select
their checkpoint on a 10% holdout of the training trials; val is scored once.

Target: z-scored hand velocity at `move_onset_time`, one sample per trial,
1,721 train / 574 val trials from the NWB `split` column. R² is averaged over x/y.

**Cortex-XS with 50 ms tokens now beats the linear decoder on every seed**
(0.705 ± 0.019 vs Wiener 0.671) and ties the 5 ms GRU, but the GRU and
Transformer given the same 50 ms bins still lead (0.725, 0.711). The full
experiment log, including what did not work, is in
[`experiments/README.md`](experiments/README.md). The earlier claim "Cortex-S
0.60 beats Wiener 0.48" came from a baseline with two handicaps, isolated below.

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
tests cover both. The pre-fix sliding-window numbers were invalid.

They were re-run on 2026-12-19 ([report](sliding_window.md)). The old split also
had a leak: it shuffled overlapping windows into train and val at random, so most
val windows shared 550 ms of spikes with a training window. Windows are now split
by the NWB trial their target falls in, and no training window contains a spike
from a val or holdout trial. Every model now decodes, and the 574 val trials give
33,650 targets instead of 574, enough to resolve the gaps. Cortex's training
recipe for this protocol (batch 128, lr 1e-4) was chosen on the holdout on
2026-12-21 ([experiment log](experiments/README.md#closing-the-gap-with-the-gru-2026-12-21-cpu));
the first recipe scored 0.861.

| Model (3 seeds unless noted) | Val R² | Cortex − model, 95% CI over val trials |
|---|---|---|
| Cortex-XS, e20 architecture (2.44 M), 50 ms tokens | 0.886 | — |
| GRU, 50 ms bins | **0.899** | −0.013 [−0.017, −0.009] |
| Transformer, 50 ms bins, untuned | 0.878 | +0.008 [+0.004, +0.012] |
| Wiener, 12×50 ms history (1 fit) | 0.572 | +0.313 [+0.303, +0.324] |

Three later recipes score higher: this Cortex with a 5 ms train stride, 0.892
([dense training](dense_training.md)), a tuned Transformer, 0.895
([log](experiments/README.md#tuning-the-transformer-2026-12-24-cpu)), and the Cortex that
replaced this one, 0.914, which is ahead of the GRU by +0.015 [+0.011, +0.019]
([log](experiments/README.md#a-rate-path-for-cortex-2026-12-26-cpu)). The gap between the
first two is not resolvable. The current Cortex scores 0.925 on the same windows
([every decoder](cortex_val.md)).

## Cortex under the causal protocol, 5 ms tokens (the original recipe)

Trained before holdout selection and token binning existed, on all 1,721
training trials (2,000 steps, batch 32, lr 3e-4, warmup 200, seed 0; the closest
equivalent today is `scripts/train_benchmark.py --model xs --token-bin-ms 5`, which
holds out 10% for selection and gives e0's 0.593) on the same 4-core CPU: 12 min for XS, 1 h 50 min for S. Val R² is the
final-step value, not the best one; val is not used for model selection.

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

## Attacking the overfitting

Every lever, run on Cortex-XS on CPU with holdout selection (10% of training
trials) and val scored once, is in the [experiment log](experiments/README.md)
with its raw JSON. Target jitter and regularisation hurt; 50 ms token bins, chosen
on the holdout over 25 and 100 ms, lifted Cortex-XS from 0.593 to 0.705 ± 0.019 (3
seeds); masked-spike pretraining, an auxiliary masked-spike loss, weight EMA, other
learning rates and Cortex-S did not beat that on val. The selected recipe since
2026-12-14 (e20) is level with it on val at half the parameters.

The lever was the input representation: coarser token time bins give each
time embedding 10× more training examples and turn the value into a local
rate. The baselines gain from the same change (GRU 0.704 → 0.725), so most of
the improvement is binning, not architecture, and Cortex still trails the GRU
by 0.02, about one seed std. The masked-spike objective trains now (a missing
query residual in the head had kept it at chance) but does not help with one
137-neuron session.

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

## W&B runs

The selected trial-aligned recipe (e20, `make train-xs WANDB=1 SEED=n`) logged to
W&B on 2026-12-22, CPU (Apple M4 Pro, 10 threads, torch 2.16). Each run logs the
loss, the holdout and val curves, and the selected step. Floating-point results
depend on the CPU and thread count, so these are this Mac's runs, not the committed
x86 ones (val 0.7069 / 0.7077 / 0.6927, `trial_aligned_causal.json`).

| Seed | Run | Selected step | Holdout R² | Val R² |
|---|---|---|---|---|
| 0 | [2k7ou1ra](https://forge.coreweave.com/wandb/pajhg-me/cortex-engine/runs/2k7ou1ra) | 500 | 0.769 | 0.708 |
| 1 | [sm5snx48](https://forge.coreweave.com/wandb/pajhg-me/cortex-engine/runs/sm5snx48) | 1,000 | 0.686 | 0.708 |
| 2 | [8iq5mmhf](https://forge.coreweave.com/wandb/pajhg-me/cortex-engine/runs/8iq5mmhf) | 750 | 0.733 | 0.699 |

Project: [pajhg-me/cortex-engine](https://forge.coreweave.com/wandb/pajhg-me/cortex-engine)
(private; the links open only for the project owner).

## Cortex-M

Not trained: Cortex-S is level with Cortex-XS at 5 ms tokens (0.623 vs 0.617) and far
below it at 50 ms (0.631 vs 0.705), so a 3× larger model is not the next experiment.

## Reproduce

```bash
python -c "from cortex.data.nlb import download_mc_maze; download_mc_maze('data')"
python scripts/eval_trial_aligned.py                       # causal Wiener rows
python scripts/eval_trial_aligned.py --legacy-acausal \
    --checkpoint path/to/cortex_s_final.pt                 # legacy rows
```

The checkpoint behind the 0.597 is recoverable from history:
`git cat-file -p 5150c7a:cortex_s_final.pt > cortex_s_final.pt`.
