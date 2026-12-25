# Dense training at matched compute (MC_Maze, CPU)

2026-12-22/23, Apple M4 Pro CPU, torch 2.16.0. The history probe found that a
streaming GRU with a loss at every 50 ms step beat a 600 ms windowed GRU by
+0.009 per-bin holdout R², and that the gain came from the dense training, not
from longer history. That run was not matched for compute (~16 M targets
against ~0.86 M). Here dense training is matched for compute, for the GRU and
for Cortex. Raw numbers:
[`experiments/dense_training_gru_holdout.json`](experiments/dense_training_gru_holdout.json),
[`experiments/dense_training_cortex_holdout.json`](experiments/dense_training_cortex_holdout.json)
(holdout screens, `scripts/screen_dense_training.py`) and
[`dense_training_val.json`](dense_training_val.json) (val, scored once, `make eval-dense`).

## Arms and compute

Compute for the GRUs is **GRU cell evaluations in training**: one per sample,
50 ms step, layer and direction. This choice was fixed before any arm ran. It
counts the recurrent work of the forward pass, and the backward pass scales
with it. The committed BiGRU (G0) trains 10 epochs × 86,110 windows × 12 steps
× 2 layers × 2 directions = 41.3 M. Measured CPU seconds per fit (training plus
its 10 holdout evals, 5 threads) are reported alongside.

| Arm | What changes from G0 | Training budget |
|---|---|---|
| G0 | the committed windowed BiGRU (`eval_sliding_window.run_neural`) | 861,100 windows, 41.3 M cells |
| G1 | unidirectional GRU (the probe's windowed model) | the same windows: 20.7 M cells (not matched, as in the probe) |
| G2 | unidirectional GRU on 3.2 s streaming segments, a loss at every 50 ms step; scored on the 600 ms windows (its last step) like every other model | 10,091 steps × 32 segments × 64 steps: 41.3 M cells, 20.7 M targets |
| G3 | G0 on 5 ms-stride train windows (865,837 distinct, phase-shifted windows instead of 86,110) | G0's optimizer steps and samples (861,120), 41.3 M cells |
| C0 | the committed sliding Cortex recipe (batch 128, lr 1e-4, 12,000 steps, 50 ms train stride) | 1.536 M samples (~18 passes) |
| C1 | C0 with a 5 ms train stride (`data.train_stride_ms=5`); holdout and val windows unchanged | the same 1.536 M samples (~1.8 passes) |

Every arm uses the GRU's optimiser (AdamW, lr 1e-3, batch 32) or Cortex's
recipe, and picks its epoch or step on the whole-trial holdout. The GRUs
score 10 evenly spaced evals, which for G0 are its 10 epochs. Training
segments and windows never contain a bin of a holdout or val trial. Streaming
targets come from train-trial bins only.

**Why C1 and not a per-step Cortex readout.** Design D1 gives each output bin
its own copy of the latents and shares token K/V across a segment. The design
note measured it at 700–870 µs of fwd+bwd per target against 794 µs for
windowed Cortex (M4 Pro, 4 threads). A 600 ms window holds only ~205 tokens,
so the per-output latent work dominates and sharing tokens saves nothing. At
Cortex's training compute, D1 would therefore see about as many targets as
windowed training, not ~20× more as the streaming GRU does. The GRU's dense
targets are cheap because one recurrent step serves every later output;
Cortex has no such state. The compute-matched dense analogue for Cortex is to
keep the model, the steps and the 12,000 × 128 samples, and draw those
samples from ten times as many distinct, phase-shifted targets: a 5 ms train
stride. G3 is the same test for the GRU.

## Rules (fixed before any arm ran)

- **Selection metric:** the whole-trial (sliding) holdout R², which selects
  every committed model. The per-bin holdout R² is logged only.
- **GRU:** 3 training seeds, all on the seed-0 holdout draw (172 trials), so
  the seed noise shows on one set. An arm replaces G0 only if every arm seed
  beats every G0 seed and the paired 95% trial-bootstrap interval (2,000
  resamples, mean of seeds) excludes 0.
- **Cortex:** seed s is scored on its own holdout draw s, the one its step was
  chosen on. Screen: seeds 1 and 2 of C1 are trained only if C1 seed 0 beats
  C0 seed 0, which the rule needs anyway. C1 replaces C0 only if every C1
  seed beats the C0 seed with the same holdout and the paired interval
  excludes 0. That interval resamples each seed's holdout trials
  independently and averages the per-seed differences.
- Val is read only for arms that pass, once, through both protocols.

## GRU holdout screen (seed-0 holdout, 3 training seeds, 5 threads)

| Arm | Whole-trial R² (seeds) | Mean | − G0 [95% CI] | Per-bin R² (seeds) | Mean | − G0 [95% CI] | Selected epoch / step |
|---|---|---|---|---|---|---|---|
| G0 BiGRU, 50 ms windows (committed) | 0.9010, 0.8985, 0.8917 | **0.8971** | — | 0.9043, 0.9026, 0.8988 | 0.9019 | — | 8, 9, 8 |
| G1 unidirectional GRU | 0.8935, 0.8939, 0.8942 | 0.8939 | −0.0032 [−0.0093, +0.0040] | 0.8992, 0.9008, 0.8992 | 0.8997 | −0.0022 [−0.0081, +0.0047] | 5, 10, 9 |
| G2 streaming GRU, loss at every step | 0.9018, 0.9039, 0.8989 | **0.9016** | +0.0045 [−0.0041, +0.0144] | 0.9064, 0.9070, 0.9038 | 0.9057 | +0.0038 [−0.0047, +0.0139] | 10,091, 8,080, 5,050 |
| G3 BiGRU, 5 ms train stride | 0.8934, 0.8898, 0.8989 | 0.8940 | −0.0031 [−0.0083, +0.0021] | 0.8991, 0.8929, 0.9014 | 0.8978 | −0.0041 [−0.0090, +0.0012] | 26,910, 18,837, 24,219 |

| Arm | Cells (M) | Samples | Targets | CPU s per fit (mean of 3) |
|---|---|---|---|---|
| G0 | 41.33 | 861,100 | 861,100 | 454 |
| G1 | 20.67 | 861,100 | 861,100 | 228 |
| G2 | 41.33 | 322,912 segments | 20,666,368 | 299 |
| G3 | 41.33 | 861,120 | 861,120 | 373 |

**No GRU arm passes.** G2 has the best mean, but its seed 2 (0.8989) is below
G0's seed 0 (0.9010) and its interval contains 0. Against the probe's
baseline, the unidirectional G1, G2 still gains +0.0077 [+0.0014, +0.0140]
whole-trial (+0.0060 [−0.0005, +0.0123] per-bin), with twice G1's cells.
Matched to the stronger BiGRU and given the same holdout selection, the
dense-training gain shrinks to +0.0045 and is not resolvable. G3 does not
help the GRU: more distinct targets at the same samples score slightly lower
(unresolved). The GRU row stays G0, and no GRU variant was scored on val.

CPU time: G2 uses 0.66× G0's CPU seconds at the same cells. Cells ignore that
the BiGRU's second layer reads 256 inputs against the unidirectional GRU's
128, and that streaming has no per-window overhead. Matching CPU time instead
would give G2 ~1.5× more steps; that was not run. Wall time is not used: one
G1 fit includes a 16-minute system sleep (its CPU time is unaffected).

## Cortex holdout screen (seed s on holdout draw s)

| | Seed 0 | Seed 1 | Seed 2 | C1 − C0, mean [95% CI] |
|---|---|---|---|---|
| C0 whole-trial (committed checkpoints) | 0.8832 | 0.8846 | 0.8853 | — |
| **C1 whole-trial** | **0.8842** | **0.8898** | **0.8909** | **+0.0039 [+0.0009, +0.0070]** |
| C0 per-bin | 0.8867 | 0.8878 | 0.8891 | — |
| C1 per-bin | 0.8895 | 0.8961 | 0.8943 | +0.0054 [+0.0026, +0.0083] |
| C1 selected step (of 12,000) | 12,000 | 10,500 | 12,000 | |

C1 seed 0 passed the screen (+0.0010), so seeds 1 and 2 ran. **C1 passes the
rule**: every seed beats its C0 seed (+0.0010, +0.0052, +0.0056) and the
interval excludes 0. Recomputing C0's holdout reproduces its committed values
(0.88325 against 0.8832452 in the train summary; per-bin 0.88665, as in
`per_bin.json`). C1 trained at 5 threads, with two runs sharing the machine;
C0 at 3–5 threads. Per-sample work is the same model on the same window
length, so the compute is matched by construction. Two of three C1 seeds
picked their last eval, so the curve had not flattened at 12,000 steps.

C1 is adopted as the sliding recipe (`make train-sliding`, checkpoints
`benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed*`).
The committed 50 ms-stride checkpoints stay alongside them, because
`sliding_window.md` and `per_bin.md` score them.

**Optional C2, not compute-matched.** C1's recipe ran for 24,000 steps (2×
compute), seed 0 only and on the holdout only. It was never scored on val and
not adopted. Holdout 0.8855 (step 15,000), against C1's 0.8842: one seed,
within seed noise. Summary:
[`experiments/cortex_xs_l32l2_tok50_stride5_24k_sliding_seed0_train.json`](experiments/cortex_xs_l32l2_tok50_stride5_24k_sliding_seed0_train.json).

## Val (574 trials, both protocols, 10 threads)

`make eval-dense` runs `scripts/eval_per_bin.py` with the committed sliding
checkpoints as the Cortex row and C1 as an extra row (`--extra-checkpoint`).
It stops unless the committed rows reproduce `sliding_window.json` exactly;
they did. Paired bootstrap over whole val trials, 2,000 resamples, the same
for every model and column. Full report:
[`dense_training_val.md`](dense_training_val.md).

| Model | Sliding R² | Per-bin pooled R² (seeds) | C1 − model, sliding [95% CI] | C1 − model, per-bin [95% CI] |
|---|---|---|---|---|
| **Cortex, 5 ms train stride (C1)** | **0.892** | **0.897** (0.896, 0.899, 0.897) | — | — |
| Cortex, committed (C0) | 0.886 | 0.892 (0.891, 0.894, 0.890) | +0.006 [+0.004, +0.008] | +0.006 [+0.004, +0.008] |
| GRU | 0.899 | 0.903 (0.902, 0.905, 0.903) | −0.007 [−0.012, −0.003] | −0.006 [−0.010, −0.002] |
| Transformer | 0.878 | 0.884 (0.875, 0.890, 0.887) | +0.014 [+0.010, +0.018] | +0.014 [+0.010, +0.017] |
| Wiener, 12×50 ms history | 0.572 | 0.697 | +0.319 [+0.309, +0.330] | +0.201 [+0.191, +0.211] |

C1 beats C0 on val in both protocols, and the intervals exclude 0. It closes
about half of the gap to the GRU (sliding −0.013 → −0.007, per-bin −0.012 →
−0.006). The gap is still resolvable: Cortex trails the GRU. The intervals
cover which trials are in val, not which seeds were trained. The Transformer row
is the untuned recipe; a tuned one scores 0.895 / 0.900, level with C1
([log](experiments/README.md#tuning-the-transformer-2026-12-24-cpu)).

Val was read by two runs of `make eval-dense` on the same final models. The
first run stored only C1 − C0. The second added C1 − every other row, which
had been fixed before the first run. Every value present in both runs is
identical. No model, step or rule changed after val was read.

## Reproduce

```bash
OMP_NUM_THREADS=5 python scripts/screen_dense_training.py gru --seeds 3 --threads 5   # G0-G3, ~1 h
OMP_NUM_THREADS=5 MKL_NUM_THREADS=5 make train-sliding SEED=0   # C1; then SEED=1, 2 (~25 min each)
python scripts/screen_dense_training.py cortex --threads 5 \
  $(for s in 0 1 2; do echo --baseline benchmarks/training/sliding/cortex_xs_l32l2_tok50_sliding_seed${s}_final.pt \
    --arm benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed${s}_final.pt; done)
make eval-dense             # val, 10 threads, ~65 min
```

The default data path is unchanged. With `train_stride_ms` unset, the e20
reference run (1,000 steps) and the 600-step sliding reference run, both at 4
threads, give bitwise-identical checkpoints, loss and eval logs and selected
steps. `scripts/probe_history.py` now imports `CausalGRU` and the streaming
sampler from `cortex/training/baselines.py`. A short run of the old and new
probe (1 seed, 1 epoch, 80 steps) writes identical JSON.
