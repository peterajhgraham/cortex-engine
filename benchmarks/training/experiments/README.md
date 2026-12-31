# Overfitting experiments (causal protocol, MC_Maze)

Goal: close the gap between Cortex and the baselines without touching val during
model selection. At the start (2026-11-30) the bar was the 5 ms baselines (Wiener
0.671, GRU 0.704, Transformer 0.700 val R²); given the same 50 ms bins as Cortex,
the GRU and Transformer later scored 0.725 and 0.711.

All runs: `scripts/train_benchmark.py --device cpu`, 600 ms causal window,
target = hand velocity at movement onset, batch 32, lr 3e-4, 2,000 steps unless a
section says otherwise (e17, e18, e20 and the sliding-window runs differ).
10% of the training trials (split by trial) are held out; the checkpoint with
the best **holdout** R² is kept and only then scored on val (574 trials). Each
`*_train.json` here holds the full config, loss curve and eval log.

## Results (Cortex-XS, 4.83 M params; 5.03 M with the masked-spike head in e10/e11)

| Run | Change vs plain | Holdout R² (selects) | Val R² |
|---|---|---|---|
| e0_plain | none (5 ms tokens) | 0.641 | 0.593 |
| e1_jitter | 11 training offsets, −50..+50 ms (11× labelled windows) | 0.629 | 0.561 |
| e2_jitter_reg | e1 + dropout 0.1, event dropout 0.1, weight decay 0.05 | 0.530 | 0.457 |
| e5_tok25 | 25 ms token bins | 0.710 | 0.634 |
| **e6_tok50** | **50 ms token bins** | **0.749** | **0.710** |
| e6_tok50_seed1 | same, seed 1 | 0.671 | 0.680 |
| e6_tok50_seed2 | same, seed 2 | 0.738 | 0.725 |
| e8_tok100 | 100 ms token bins | 0.724 | 0.689 |
| e9_tok50_reg | e6 + dropout/event dropout/weight decay as e2 | 0.585 | 0.540 |
| e10_tok50_pretrain | e6 + 1,500 masked-spike pretraining steps on unlabelled windows | 0.742 | 0.699 |
| e11_tok50_aux | e6 + masked-spike auxiliary loss (weight 0.5) | 0.761 | 0.709 |
| e11_tok50_aux_seed1 | same, seed 1 | 0.534 | 0.573 |
| e11_tok50_aux_seed2 | same, seed 2 | 0.657 | 0.625 |

Cortex-S (24.8 M) with the winning recipe, `cortex_s_s1_tok50`: holdout 0.716,
**val 0.631** (5 ms tokens: 0.623). The larger model gains far less from
coarse tokens and stays below XS: at 1,549 training trials capacity is not
the constraint. 2 h 13 min on the 4-core CPU.

50 ms tokens over 3 seeds: **0.705 ± 0.019 val R²**. Every seed beats the
Wiener filter (0.671); the mean matches the 5 ms GRU (0.704).

## What worked: coarser time tokens

Rebinning sums spike counts into coarser bins before tokenising. It barely
shortens the input (mean 288 events per window at 5 ms, 229 at 50 ms, 184 at
100 ms: most neurons fire sparsely, so few events merge). What changes is
what each token says: 12 time positions instead of 120, each embedding
trained on 10× more examples, and a value that is a local rate rather than
almost always "1 spike". With 1,549 training trials the 5 ms model has to
learn that smoothing itself, and overfits doing it. Holdout R² chose 50 ms
over 25 and 100 ms.

The baselines gain from the same change, which keeps the comparison fair
(`trial_aligned_causal.md`, `--baseline-bin-ms 50`): GRU 0.725 ± 0.007,
Transformer 0.711 ± 0.012. Most of Cortex's improvement is the input
representation, not the architecture.

## What did not work

- **Offset jitter (more labelled windows).** Wider jitter (±300 ms) collapsed
  training because hand speed changes ~90× around onset; per-offset target
  z-scoring fixed the collapse, but even ±50 ms jitter lowered val R²: the
  extra windows mostly teach velocities at other movement phases.
- **Regularisation.** Dropout, event dropout and stronger weight decay hurt at
  both 5 ms and 50 ms. The models are not overfitting in the classic sense
  once selection is by holdout; they are under-informed.
- **Masked-spike self-supervision.** The first attempts sat at the marginal
  entropy. That was an architecture bug, not the objective: the head had no
  query residual, so its output could not depend on the queried neuron, and
  it could not even memorise one fixed batch (regression test added). With
  the residual the pretraining loss falls (1.00 → ~0.85 over 1,500 steps on
  94,699 unlabelled windows that avoid every val/test trial), but neither use
  of it improves decoding:
  - pretrain then fine-tune: 0.699 val (seed 0; plain 0.710);
  - auxiliary loss during fine-tuning: 0.636 ± 0.056 over 3 seeds, with one
    good seed (0.709) and two bad ones. Unstable, so not adopted.

  One recording of 137 neurons is little data for self-supervision; the
  objective is meant to pay off across sessions. Five sessions (Tier A, below)
  did not change that.

## Multi-session pretraining, Tier A (2026-12)

Design: [`docs/multi_session_pretraining.md`](../../../docs/multi_session_pretraining.md).
Pretraining mix: the five NLB sessions with hand or finger velocity (MC_Maze,
MC_Maze L/M/S, MC_RTT; 578 held-in units in total). MC_Maze val and test trials and the
fine-tuning holdout of the paired seed are never read; a manifest audit checks
every span before training. Pretraining is 3,000 steps of Cortex-XS (per-session
vectors added to the neuron embeddings, sessions sampled by sqrt of size), then
the normal fine-tuning run (`scripts/train_benchmark.py --token-bin-ms 50
--init-checkpoint ...`). Raw numbers: `../multisession/*.json`.

**A0 was retrained here.** With the torch build on this machine the committed
recipe trains to a slightly different trajectory (the original code gives the
same losses as the refactor here, step for step, and the committed checkpoints
rescore exactly), so all arms are compared with A0 trained on this machine.

| Arm | Pretraining | Val R² (3 seeds) | Holdout R² (mean) |
|---|---|---|---|
| A0 | none | 0.695 ± 0.023 (0.690 / 0.669 / 0.726) | 0.692 |
| A1 | masked spikes only, MC_Maze train spans in mix | 0.678 (seed 0 only) | 0.725 |
| A2 | masked spikes + velocity, MC_Maze train spans in mix | 0.696 ± 0.020 (0.722 / 0.673 / 0.692) | 0.694 |
| A2′ | A2 without MC_Maze; 500 steps fitting MC_Maze's new neuron rows first | 0.685 ± 0.010 (0.689 / 0.670 / 0.695) | 0.705 |

Label-scarce runs (seed 0; holdout carved from the subset, so 17 and 43 trials):

| MC_Maze train trials used | A0 val R² | A2′ val R² |
|---|---|---|
| 10% | 0.466 | 0.316 |
| 25% | 0.498 | 0.483 |

**Verdict: no arm adopted.** The rule was "mean val beats A0 by more than its
seed std and the holdout agrees". A2 ties A0 (+0.001), A2′ is 0.010 below, A1 is
below on its one seed, and pretraining does not help with fewer labels either.

What the logs show:

- Pretraining learns velocity across sessions (held-out behavior loss 0.96 → 0.68
  in z-units) but barely moves the masked-spike loss (0.88 → 0.87), the same
  plateau seen on one session.
- A2 selects step 500 on every seed: the fine-tune peaks early and then drifts
  back to where training from scratch ends up. The pretrained start is reached
  faster, not exceeded.
- In A2′ the new-neuron fitting stage looked flat in its log (0.83 → 0.84 from
  step 100 to 500), but it had already done its work by step 100 (from 1.03).
  What it learns does not help decoding; see the follow-up below.
- Tier A is small: the four extra sessions add ~54 k training windows from 441 units,
  and three are other days of the same monkey and task. Whether more and more
  varied data (Tiers B and C, a GPU job) changes this is still open.

### Follow-up: why the new-neuron step failed, and a supervised version

Diagnosis on the A2 seed-0 checkpoint (MC_Maze in the mix), masked-spike loss on
MC_Maze windows: learned rows 0.845, rows shuffled between neurons 1.247, fresh
random rows 1.017. So the pretrained model does use neuron identity. Re-learning
MC_Maze's rows with the masked-spike step brings the loss back to 0.848 within
100 steps, so the step does learn; but zero-shot holdout R² (no fine-tuning)
falls from −1.46 to −2.62 by step 1,500. On the A2′ checkpoint the same step
takes the loss from 1.027 to 0.839 and zero-shot R² goes from −0.40 to −0.43.
The identities it finds explain *how often* neurons fire, not what movement they
encode.

Fix tried: `--unit-id-objective sup` trains only the new rows and session vector
on the velocity labels of the fit trials (the ones fine-tuning uses next), 500
steps. Results (A2′-sup, `cortex_xs_a2ps_*`):

| | Scratch (A0) | A2′, masked-spike step | A2′, supervised step |
|---|---|---|---|
| All labels, 3 seeds | 0.695 ± 0.023 | 0.685 ± 0.010 | 0.651 ± 0.016 |
| 25% of labels (seed 0) | 0.498 | 0.483 | 0.534 |
| 10% of labels (seed 0) | 0.466 | 0.316 | 0.415 |

With seed 0 only, the supervised step looked like it helped with few labels
(25%: 0.534 vs scratch 0.498). Two more seeds and an early-stopped version
(`--unit-id-eval-every 25 --unit-id-patience 4`, keeps the rows with the best
holdout R²; `cortex_xs_a2pe_*`) settle it:

| Val R², 3 seeds | Scratch (A0) | A2′, supervised step, early-stopped |
|---|---|---|
| All labels | 0.695 ± 0.023 | 0.654 ± 0.025 |
| 25% of labels | 0.514 ± 0.012 | 0.507 ± 0.024 |
| 10% of labels | 0.471 ± 0.010 | 0.320 ± 0.066 |

- **Not memorisation.** With all labels the stage's holdout R² keeps rising to
  step 400–500 (best 0.47–0.56 zero-shot, from −0.40), so it does not overfit;
  that guess was wrong. With 10–25% of labels it stops at 150–275 steps.
- **The seed-0 gain was noise.** Scratch at 25% averages 0.514 over 3 seeds.
- **Label-scarce selection is unreliable.** The holdout is 17 trials at 10% and
  43 at 25%. For the pretrained arm at 10%, holdout R² is 0.576 while val is 0.320,
  so checkpoint and stopping choices are made on noise. Scratch's 10% curve
  is flat enough that this matters less.

**Verdict for the new-session arm: not adopted.** A Tier A-pretrained trunk
is a worse starting point for an unseen session than random weights, however
its neurons are introduced. A2 (MC_Maze in the mix) only ties scratch, so the
shared weights carry little that MC_Maze decoding needs. Fixing the neuron
step does not change that.

## 50 ms hyperparameter sweep (2026-12-14, CPU)

The 50 ms recipe kept settings tuned for 5 ms tokens. This sweep changes one
setting at a time from the default (lr 3e-4, 2,000 steps, 128 latents, 5 layers),
3 seeds each, all on the same CPU machine as the A0 rerun. The checkpoint and the
winner are picked on the holdout (10% of train trials) only; val is reported but
not used to choose. ± is the seed std (ddof=0, as everywhere in this log).

| Setting | Holdout R² (picks) | Val R² | Per-seed val |
|---|---|---|---|
| Default (A0 rerun) | 0.692 ± 0.039 | **0.695 ± 0.023** | 0.690 / 0.669 / 0.726 |
| lr 1e-4 | **0.699 ± 0.040** | 0.673 ± 0.020 | 0.700 / 0.669 / 0.651 |
| lr 1e-3 | 0.667 ± 0.065 | 0.662 ± 0.038 | 0.706 / 0.614 / 0.665 |
| 4,000 steps | 0.667 ± 0.033 | 0.666 ± 0.006 | 0.662 / 0.662 / 0.675 |
| 32 latents | 0.678 ± 0.036 | 0.677 ± 0.011 | 0.682 / 0.662 / 0.688 |
| 64 latents | 0.686 ± 0.041 | 0.664 ± 0.005 | 0.660 / 0.671 / 0.662 |
| 3 layers | 0.685 ± 0.039 | 0.682 ± 0.021 | 0.684 / 0.655 / 0.708 |

**Verdict: not adopted; the default stays.** The holdout pick (lr 1e-4) is
0.007 above the default, far inside its seed spread (0.040), and its val score
is lower. No setting beats the default on val. The holdout is 172 trials and
swings by ±0.05 between seeds, so it cannot separate settings this close.
Results: `../sweep_tok50/cortex_xs_sweep_{setting}_seed{0,1,2}_train.json`.
Because Cortex did not improve, the GRU did not get a matching tuning pass.
This sweep tuned the 4.83 M preset; the recipe later moved to e20 (below).

## Second sweep: averaging, size, learning rate, schedule (2026-12-06)

Starting point: e6_tok50 (holdout 0.719, val 0.705 ± 0.019 over 3 seeds). The
training curves showed val peaking near step 1,000 and decaying after, and a
seed std almost three times the GRU's. Each row is 3 seeds (0, 1, 2), 50 ms
tokens, everything else as e6; ± is the seed std (ddof=0, as in
`../trial_aligned_causal.json`). Flags: `--ema-decay`, `--num-latents`,
`--num-layers`, `--lr`, `--max-steps`, `--holdout-frac` (all opt-in; the
defaults reproduce e6 exactly, checked on seed 0 at every eval step).

| Run | Change vs e6 | Params | Holdout R² (selects) | Val R² | CPU s/run |
|---|---|---|---|---|---|
| e6_tok50 | none | 4.83 M | 0.719 | 0.705 ± 0.019 | 753 (median; seed 1 took 3,716) |
| e12_ema999 | weight EMA, decay 0.999 | 4.83 M | 0.621 | 0.627 ± 0.050 | 750 |
| e13_lat32 | 32 latents (from 128) | 4.80 M | 0.722 | 0.701 ± 0.006 | 258 |
| e14_lat32l2 | 32 latents, 2 layers (from 5) | 2.44 M | 0.726 | 0.702 ± 0.013 | 166 |
| e15_lr1e4 | lr 1e-4 | 4.83 M | 0.706 | 0.687 ± 0.014 | 673 |
| e16_lr1e3 | lr 1e-3 | 4.83 M | 0.684 | 0.653 ± 0.017 | 798 |
| **e17_lat32l2_s1000** | **e14, 1,000 steps (warmup 100)** | **2.44 M** | **0.728** | **0.704 ± 0.006** | **90** |
| e18_lat32l2_s1500 | e14, 1,500 steps (warmup 150) | 2.44 M | 0.727 | 0.693 ± 0.006 | 122 |
| e19_refit_all | e17 refit on all 1,721 train trials, last step kept | 2.44 M | — | 0.674 ± 0.053 | 78 |

None of it closes the gap to the GRU (0.725 ± 0.007). What it does show:

- **Smaller is as good.** A quarter of the latents and two of five layers
  lose nothing (holdout 0.726 vs 0.719). With the cosine schedule cut to the
  step where val used to peak, e17 has the best holdout of any recipe, val
  equal to e6 (0.704 vs 0.705) at a third of e6's seed std, half the
  parameters and about 8× less CPU training time than e6's median run. By the
  selection rule it was the holdout winner; its per-dim-readout version, e20,
  became the selected recipe on 2026-12-14 (below).
- **EMA hurts here.** At decay 0.999 the average spans ~1,000 of 2,000 steps
  and carries the weak early weights; its best step is always the last.
- **The learning rate is already right.** 1e-4 and 1e-3 are both worse.
- **More data did not help, because training has a plateau.** Refitting on
  all train trials (the GRU's setup: 1,000 steps ≈ 19 epochs, close to its 20)
  scored 0.705 and 0.718 on seeds 0 and 2, but seed 1 sat on a loss plateau
  (~0.55) until step ~700 and ended at 0.600. Every config shows the same
  shape: a few hundred steps flat, then a sudden drop whose timing depends on
  the seed. That escape time, not capacity or regularisation, is where most
  of Cortex's seed variance comes from, and holdout selection is what hides it
  in the earlier rows. The next lever is optimisation of the early phase
  (initialisation of the latents and cross-attention, input normalisation),
  not more sweeps of the knobs above.

## The early plateau: cause and fix (2026-12-07)

**Diagnosis.** `plateau/diag.py` trains the e14 model (32 latents, 2 layers,
1,000 steps) and logs, every 50 steps, train loss, cross-attention entropy
and per-module gradient norms. Holdout only; val is never read. Three
findings on the base model:

- The behaviour head's `query` and `q_proj` gradients are ~0 (< 0.005 while
  the total is 20–60). Both start at small scale, so the logits they produce
  are ~0 and stay there: each behaviour query attends uniformly to the latents.
- Every query was projected by one shared `out_proj` (`Linear(d, 1)`). With
  uniform attention both queries read the same vector, so **vx and vy were
  predicted identical** until that symmetry broke.
- Cross-attention stays near uniform (entropy 0.85–0.9 of the maximum), and
  the latents start at std 0.02, so they are near-copies of each other too.

Train loss sat at ~0.5 until step 700–750 on all three seeds.

**Fix.** `CortexConfig.per_dim_readout`: one readout vector per behaviour
dimension (`PerDimReadout`, weight `(behavior_dim, d)`). Variants on the same
model, 3 seeds (`plateau/*.json`):

| Variant | Step loss < 0.3 | Holdout R² at step 500 | Holdout R² at step 1,000 |
|---|---|---|---|
| base | 700, 700, 750 | 0.574, 0.570, 0.597 | 0.717 |
| embeddings at std 1 | 550, 750, 600 | 0.724, 0.420, 0.683 | 0.709 |
| latents at std 1 | 550, 500, 450 | 0.722, 0.650, 0.718 | 0.723 |
| **per-dim readout** | **350, 300, 350** | **0.773, 0.681, 0.724** | 0.721 |
| per-dim + latents std 1 | 350, 350, 350 | 0.729, 0.681, 0.689 | 0.719 |
| per-dim + latents + queries std 1 | 350, 350, 350 | 0.754, 0.696, 0.741 | 0.724 |

The per-dim readout alone halves the plateau on every seed. The init-scale
changes add nothing on top of it. The flag is off by default, so every
existing checkpoint loads with the shared readout; `--per-dim-readout`
turns it on. With the flag off, training reproduces e17 seed 0's eval log
exactly.

**Effect on the official runs** (`train_benchmark.py`, 3 seeds, holdout
selection):

| Run | Change | Holdout R² (selects) | Val R² | CPU s/run |
|---|---|---|---|---|
| e17_lat32l2_s1000 | shared readout | 0.728 | 0.704 ± 0.006 | 90 |
| **e20_pd_lat32l2_s1000** | **e17 + per-dim readout** | **0.744** | **0.702 ± 0.007** | 115 |
| e21_pd_lat32l2 | e14 (2,000 steps) + per-dim | 0.721 | 0.686 ± 0.019 | 192 |
| e22_pd_xs | e6 (full XS) + per-dim | 0.736 | 0.679 ± 0.025 | 916 |
| e19_refit_all | e17 refit on all train | — | 0.674 ± 0.053 (worst seed 0.600) | 78 |
| e23_pd_refit_all | e20 refit on all train | — | 0.700 ± 0.021 (worst seed 0.680) | 98 |

**What this shows.**
- **The plateau is fixed.** Training fits faster and more reliably, and the
  all-train refit no longer loses a seed to it (worst seed 0.680, was 0.600).
- **Val R² does not improve.** e20 has the best holdout R² of any run, but its
  val R² equals e17's. With the plateau gone the larger models peak sooner
  and then overfit (e22 selects steps 500, 750 and 1,500 of 2,000, with val
  falling after its peak on every seed). The 172-trial
  holdout also ranks these configurations less reliably than val does.
- **The plateau was not what kept Cortex below the GRU.** The gap
  (0.725 vs ~0.70) is generalisation from 1,549–1,721 trials, not optimisation.

## Seed ensembles and how big a difference val can resolve (2026-12-14)

`scripts/eval_ensemble.py` averages each model's val predictions over its 3
committed seeds and scores the average once, for Cortex and for the GRU and
Transformer on 50 ms bins (retrained with the same seeds; every per-seed R²
reproduces `../trial_aligned_causal.json` exactly, which the script checks).
Intervals are a paired bootstrap over the 574 val trials
([`../ensemble_causal.md`](../ensemble_causal.md)):

| Model, 50 ms bins | Mean of 3 seeds | Ensemble of 3 | Ensemble minus GRU ensemble, 95% CI |
|---|---|---|---|
| Cortex-XS 2.44 M (selected) | 0.702 | 0.733 | −0.036 to +0.020 |
| Cortex-XS 4.83 M | 0.705 | **0.749** | −0.016 to +0.032 |
| GRU | 0.725 | 0.741 | reference |
| Transformer | 0.711 | 0.741 | −0.019 to +0.020 |

- **Averaging helps every model, Cortex most.** Cortex gains +0.03 to +0.04 against
  the GRU's +0.016: its seeds disagree more, so their errors cancel more. Ensembled,
  the 4.83 M Cortex-XS scores highest of all (0.749).
- **None of these differences is resolvable on this val set.** Every interval
  contains 0. That includes the single-model gap this log has been chasing:
  the selected Cortex-XS minus the GRU, both as means of 3 seeds, is −0.022
  with a 95% interval of −0.051 to +0.007. With 574 val trials, differences
  under ~0.03 R² are within val-set sampling noise. So "Cortex trails the GRU"
  and "the ensembled Cortex beats it" are both unsupported. The fair reading
  is that the neural models are tied here.
- **Not a selection.** The 4.83 M ensemble beats the 2.44 M ensemble on val
  (0.749 vs 0.733), but val is report-only. Choosing an ensemble recipe needs
  holdout predictions from seeds that were not selected on that holdout.

## Sliding-window protocol (2026-12-19)

Continuous decoding instead of one target per trial: 600 ms causal windows every
50 ms through each trial, split by the NWB trial that the target falls in. The
results are in [`../sliding_window.md`](../sliding_window.md). Cortex is the e20
architecture (32 latents, 2 layers, per-dim readout, 50 ms tokens), trained
through the Hydra / FSDP loop (`make train-sliding`), with its step chosen on the
holdout.

| Schedule | Selected steps (seeds 0, 1, 2) | Holdout R² | Val R² |
|---|---|---|---|
| 8,000 steps (~3 epochs), eval every 250 | 8,000 / 7,750 / 8,000 | 0.836 / 0.836 / 0.842 | 0.832 / 0.835 / 0.843 |
| **24,000 steps (~9 epochs), eval every 1,000** | 24,000 / 22,000 / 24,000 | 0.857 / 0.861 / 0.862 | 0.857 / 0.860 / 0.866 |

The first schedule chose its last eval on two seeds and its holdout was still
rising, so it ran three times longer. That choice was made on the holdout curve.
The 24,000-step checkpoints were scored in #34 (val 0.861). The recipe below
replaces them. The baselines get up to 10 epochs and pick theirs on the same
holdout.

## Closing the gap with the GRU (2026-12-21, CPU)

On sliding windows the GRU led Cortex by 0.038 R² (95% CI 0.033 to 0.043). Every
change below was screened on the **seed-0 holdout** only; val was scored once, for
the selected recipe. Hardware: Apple M4 Pro CPU, torch 2.16, 3–5 threads per run.

Cortex was not overfitting (final training loss ≈ holdout MSE), and 50 ms counts
do not saturate the 8 value buckets (p99 of nonzero counts is 3). Starting point:
batch 32, lr 3e-4, 24,000 steps, holdout **0.857**.

| Change (everything else as the starting point) | Seed-0 holdout R² |
|---|---|
| 48,000 steps | 0.860 |
| lr 1e-3 (24,000 / 48,000 steps) | 0.635 / 0.618 |
| 64 latents × 4 layers (stopped at step 23,000) | 0.844 |
| One learned "sink" token in cross-attention | 0.856 |
| Tokens for zero-count bins too (stopped at step 7,000, far behind) | — |
| Warmup 2,000 steps | 0.863 |
| lr 1e-4 (24,000 / 48,000 steps) | 0.875 / 0.874 |
| lr 5e-5 | 0.877 |
| Batch 128, lr 3e-4, 12,000 / 24,000 steps | 0.876 / 0.869 |
| Batch 128, lr 2e-4, 12,000 steps | 0.879 |
| **Batch 128, lr 1e-4, 12,000 steps (~18 epochs)** | **0.883** |
| Batch 128, lr 1e-4, 64 latents × 4 layers | 0.879 |
| Batch 128, lr 1e-4, dropout 0.1 | 0.875 |
| Batch 256, lr 1e-4 / 2e-4, 6,000 steps | 0.875 / 0.879 |

Less gradient noise (a lower learning rate, a larger batch) is what helped; more
capacity, longer training, regularisation and the token changes did not. The
top five rows are within 0.008 of each other on one seed, so the choice among
them is not sharp; the gain over the starting point is.

The GRU got the same treatment on the same holdout, so the comparison stays fair.
Its default (hidden 128, lr 1e-3, batch 32, up to 10 epochs) was already best:

| GRU variant | Seed-0 holdout R² |
|---|---|
| **Default** | **0.901** |
| Up to 20 epochs | 0.901 (picks epoch 8) |
| Hidden 256 | 0.894 |
| lr 3e-4, up to 20 epochs | 0.897 |
| Batch 128, up to 20 epochs | 0.899 |

The selected recipe on three seeds (`make train-sliding` until 2026-12-23, when
the 5 ms train stride below replaced it), holdout 0.883 / 0.885 /
0.885 (GRU 0.901 on all three). Val, scored once
([report](../sliding_window.md)):

| Model | Val R² | Cortex − model, 95% CI over val trials |
|---|---|---|
| Cortex, new recipe | **0.886** (0.885, 0.888, 0.885) | — |
| Cortex, #34 recipe | 0.861 | (+0.025 point gain) |
| GRU | 0.899 | −0.013 [−0.017, −0.009] |
| Transformer | 0.878 | +0.008 [+0.004, +0.012] |
| Wiener, 12×50 ms history | 0.572 | +0.313 [+0.303, +0.324] |

The gap to the GRU shrank by two thirds but is still resolvable: Cortex trails
it. Cortex now beats the Transformer, and that is resolvable too (this Transformer
was untuned; see [Tuning the Transformer](#tuning-the-transformer-2026-12-24-cpu)). The GRU and
Transformer val scores match the #34 run to the last digit (same seeds, same
machine).

## Per-bin targets (2026-12-22, CPU)

ROADMAP item 2, step 2. Every 5 ms bin t of [onset − 250, onset + 450) ms on the
574 val trials (140 bins per trial, 80,360 targets, the NLB MC_Maze region) is
decoded from the 600 ms of spikes ending with t's bin; the target is the
velocity in that bin, z-scored with all train-trial bins. Movement onset only
chooses the scored bins: each input is the sliding window ending at t
(`cortex.data.nlb.onset_windows`; `NLBDataset(target_offsets_ms=...)`).
Report: [`../per_bin.md`](../per_bin.md) (`make eval-per-bin`).

Decisions fixed before val was read:
- **No new training for the windowed models.** At a fixed 600 ms history a
  per-bin output sees exactly the spikes of the sliding window ending at that
  bin, and sliding training already supervises every 50 ms bin. So the three
  sliding Cortex checkpoints, Wiener, and the GRU / Transformer retrained
  exactly as the sliding eval trains them (same seeds, same holdout) are scored.
- **Selection unchanged**: Cortex step and GRU / Transformer epoch on
  whole-trial holdout R². Per-bin holdout R² is logged only (GRU 0.903–0.909,
  Cortex 0.887–0.889, Transformer 0.880–0.889 over the three seeds).
- **Behaviour lag 0, causal inputs**, as in both existing protocols. Not
  comparable to the NLB leaderboard (acausal rates, ridge, +100 ms lag).
- Pooled R² is primary (NLB convention), the per-offset curve secondary;
  paired bootstrap over whole val trials, 2,000 resamples, the same for every
  model and column.
- **10 threads** (Apple M4 Pro, torch 2.16), the setting of
  `sliding_window.json`: the script recomputes the sliding rows and stops unless
  they equal that report exactly. They did, to the last digit.

The data change is additive. The default `NLBDataset` path was checked by
re-running both reference commands at 4 threads: e20 seed 0 (1,000 steps) and the
600-step sliding run give the same checkpoint tensors, loss log, eval log and
selected step as before the change, bit for bit.

| Model | Sliding R² | Per-bin pooled R² (seeds) | Cortex − model, 95% CI |
|---|---|---|---|
| Cortex (sliding recipe) | 0.886 | **0.892** (0.891, 0.894, 0.890) | — |
| GRU | 0.899 | **0.903** (0.902, 0.905, 0.903) | −0.012 [−0.016, −0.008] |
| Transformer | 0.878 | 0.884 (0.875, 0.890, 0.887) | +0.008 [+0.004, +0.011] |
| Wiener, 12×50 ms history | 0.572 | 0.697 | +0.195 [+0.185, +0.205] |

The per-bin protocol keeps the sliding ranking, and both comparisons resolve:
Cortex still trails the GRU (by 0.012) and beats the untuned Transformer. Every model
scores a little higher than on sliding windows. The likely reason: the per-bin
region holds about 97% of the sliding val variance but leaves out most hold
and inter-trial bins and their residuals.

Two secondary readings:
- **Per-offset R²** (across trials at each offset) is far below 0 for every
  model before onset, where the hand is nearly still and the across-trial
  variance is tiny. From +50 ms on it is 0.81–0.93 for Cortex and the GRU leads
  in every 50 ms band. The mean over offsets is dominated by the pre-onset bins,
  and its Cortex − GRU interval (+0.48 [−1.20, +2.36]) contains 0.
- **At onset** (the trial-aligned target) the sliding-trained models score
  negative R² (Cortex −1.69, GRU −1.24, Transformer −1.32), while the
  trial-aligned models trained on onset alone score 0.70–0.73. These are the
  e20 checkpoints, which reproduce their committed per-seed R² exactly, and the
  trial-aligned GRU / Transformer, which reproduce theirs to within 5e-7.
  Every sliding − trial-aligned interval excludes 0 (Cortex −2.39 [−3.27,
  −1.76]). Training on every bin does not help at onset: one offset's R² is
  relative to that offset's small across-trial variance, which only
  onset-trained, onset-z-scored models fit.

A smoke run of the evaluation script (1 epoch, seed 0) also read val for the
seed-0 sliding checkpoint before the full run. No model, step or metric choice
changed after it.

### History probe: does a causal GRU gain from more than 600 ms? (seed-0 holdout)

Design option D2 (streaming decoding) only pays if history longer than 600 ms
carries information; target onset comes about 1 s before movement onset. Probe
(`scripts/probe_history.py`, raw numbers in
[`history_probe.json`](history_probe.json)): two unidirectional GRUs
(2 × 128, 50 ms inputs, AdamW lr 1e-3), 3 seeds each, scored on the per-bin
bins of the 172 seed-0 **holdout** trials (24,080 targets). Val was never read.
Budgets were fixed in advance and the last epoch / step is reported, with no
selection. Apple M4 Pro, 4 threads, torch 2.16.

- *Windowed*: trained on the sliding train windows (600 ms), 10 epochs, batch 32.
- *Streaming*: 8,000 steps of 32 segments × 3.2 s with a loss at every 50 ms
  step. Segments start at random bins whose whole span avoids holdout and val
  trials (629,690 possible starts), and targets come from train trials only.
  It is scored by streaming from each trial's `start_time`, a task event:
  0.9–3.05 s of history, median 1.95 s.

| Scoring | Holdout per-bin R² (seeds 0, 1, 2) | Mean | − windowed, 95% CI |
|---|---|---|---|
| Windowed GRU | 0.899, 0.894, 0.891 | 0.895 | — |
| Streaming GRU, from trial start | 0.904, 0.905, 0.904 | **0.904** | +0.009 [+0.002, +0.017] |
| Streaming GRU, stream started 0–1 s earlier at random | 0.904, 0.905, 0.904 | 0.904 | +0.009 [+0.002, +0.017] |
| Streaming GRU weights, scored on 600 ms windows only | 0.902, 0.906, 0.903 | 0.904 | +0.009 [+0.002, +0.017] |

The streaming GRU beats the windowed one beyond seed noise: every streaming
seed is above every windowed seed, and the paired interval excludes 0 (the
rule fixed before the run). So this is reported here and step d is not started.
But the gain does not come from history. The same streaming weights scored on
600 ms windows alone keep almost all of it: full history minus 600 ms is
+0.0006 [−0.0003, +0.0017], per seed +0.0017 / −0.0005 / +0.0007, so that
difference is unresolved. A random earlier start changes nothing, so there is no
clock leak. What helped is the streaming training regime: a target at every step
of a segment, about 16 M targets in 8,000 steps against 0.86 M per windowed run.
It was not matched for targets or compute, and it says nothing yet about Cortex.
The windowed curve was also still noisy at epoch 10 (0.890–0.900 over epochs 7–10).

## Dense training at matched compute (2026-12-23, CPU)

The history probe's streaming gain was not matched for compute. Here dense
training gets the committed baseline's compute, for the GRU and for Cortex.
Report: [`../dense_training.md`](../dense_training.md); raw numbers:
[`dense_training_gru_holdout.json`](dense_training_gru_holdout.json),
[`dense_training_cortex_holdout.json`](dense_training_cortex_holdout.json),
[`../dense_training_val.json`](../dense_training_val.json). Scripts:
`scripts/screen_dense_training.py` (holdout only) and `make eval-dense` (val).
Apple M4 Pro, torch 2.16; screens at 5 threads, val at 10.

Fixed before any arm ran:
- **Compute = GRU cell evaluations in training** (one per sample, 50 ms step,
  layer and direction). The committed BiGRU (G0) spends 41.3 M. Measured CPU
  seconds are reported too.
- **Arms.** G1: the probe's windowed unidirectional GRU. G2: the streaming
  GRU with a loss at every step, 10,091 steps so its cells match G0's, scored
  on 600 ms windows like every model. G3: G0 on 5 ms-stride train windows
  (10× as many phase-shifted windows) for G0's samples. C1: the sliding Cortex
  recipe with a 5 ms train stride (`data.train_stride_ms=5`) for C0's 12,000 ×
  128 samples. Holdout and val windows are unchanged.
- **Selection** on the whole-trial holdout R², with the per-bin holdout R²
  logged only. A GRU arm replaces G0 only if all 3 seeds (on the seed-0
  holdout) beat every G0 seed and the paired interval excludes 0. For Cortex,
  seed s is scored on holdout draw s. C1 seeds 1 and 2 ran only if C1 seed 0
  beat C0 seed 0. C1 replaces C0 only if every seed beats its C0 seed and the
  interval excludes 0.

**Why no per-step Cortex readout (design D1).** The design note measured D1
at 700–870 µs of fwd+bwd per target against 794 µs for windowed Cortex. A
600 ms window holds only ~205 tokens, so the latent work per output dominates
and sharing the tokens across outputs saves nothing. At matched compute, D1
would therefore train on about as many targets as windowed Cortex, not the
~20× more that make streaming cheap for a GRU (one recurrent step serves
every later output). The compute-matched dense test for Cortex is to keep the
model and the samples and draw them from ten times as many distinct,
phase-shifted targets. That is C1, and G3 is the same test for the GRU.

Seed-0 holdout, GRU, 3 training seeds (whole-trial R²; per-bin in the report):

| Arm | Seeds | Mean | − G0, 95% CI | CPU s per fit |
|---|---|---|---|---|
| G0 BiGRU (committed) | 0.901, 0.899, 0.892 | 0.897 | — | 454 |
| G1 unidirectional | 0.894, 0.894, 0.894 | 0.894 | −0.003 [−0.009, +0.004] | 228 |
| G2 streaming, loss at every step | 0.902, 0.904, 0.899 | **0.902** | +0.004 [−0.004, +0.014] | 299 |
| G3 BiGRU, 5 ms train stride | 0.893, 0.890, 0.899 | 0.894 | −0.003 [−0.008, +0.002] | 373 |

No GRU arm passes. G2's seed 2 is below G0's seed 0 and its interval
contains 0, and the per-bin interval contains 0 as well (+0.004 [−0.005,
+0.014]). G2 still beats the probe's baseline G1 (+0.008 [+0.001, +0.014]),
but against the stronger, compute-matched BiGRU with the same holdout
selection its gain is not resolvable. The GRU row stays as it is, and no GRU
variant was scored on val.

Cortex, seed s on holdout draw s (whole-trial R²):

| | Seed 0 | Seed 1 | Seed 2 | C1 − C0, 95% CI |
|---|---|---|---|---|
| C0 (committed) | 0.883 | 0.885 | 0.885 | — |
| **C1, 5 ms train stride** | **0.884** | **0.890** | **0.891** | **+0.004 [+0.001, +0.007]** |

C1 passes. Every seed beats its C0 seed (+0.0010, +0.0052, +0.0056); per-bin
holdout +0.005 [+0.003, +0.008]. So C1 became the sliding recipe (`make
train-sliding`, checkpoints `../sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed*`),
and val was scored (`make eval-dense`, both protocols, 10 threads). The
committed rows were checked to reproduce `sliding_window.json` exactly:

| Model | Sliding val R² | Per-bin val R² (seeds) | C1 − model, sliding | C1 − model, per-bin |
|---|---|---|---|---|
| **Cortex, 5 ms train stride (C1)** | **0.892** | **0.897** (0.896, 0.899, 0.897) | — | — |
| Cortex, committed (C0) | 0.886 | 0.892 (0.891, 0.894, 0.890) | +0.006 [+0.004, +0.008] | +0.006 [+0.004, +0.008] |
| GRU | 0.899 | 0.903 (0.902, 0.905, 0.903) | −0.007 [−0.012, −0.003] | −0.006 [−0.010, −0.002] |
| Transformer | 0.878 | 0.884 (0.875, 0.890, 0.887) | +0.014 [+0.010, +0.018] | +0.014 [+0.010, +0.017] |

The 5 ms train stride closes about half of the remaining gap to the GRU
(sliding −0.013 → −0.007, per-bin −0.012 → −0.006). The gap is still
resolvable: Cortex trails the GRU. The same change gave the GRU nothing on the
holdout (G3, −0.003, unresolved). Why only Cortex gains is untested.

Val was read by two runs of the same command on the same final models. The
first run stored only C1 − C0. The second added C1 − every other row, which
was fixed before the first run. Every value present in both runs is identical.

Optional C2, **not compute-matched**: C1's recipe for 24,000 steps, seed 0
only, holdout only (never scored on val, not adopted). Holdout 0.8855 at step
15,000, against C1's 0.8842. That is a single seed and within seed noise.

## Longer spike history for Cortex (2026-12-23, CPU)

The history probe found nothing to gain from more than 600 ms for a GRU. This is
the same question for Cortex: H1 is C1 (`make train-sliding`) with a 1,200 ms
window (`data.window_ms=1200`, 24 token bins instead of 12). Everything else is
C1's: model, 12,000 steps × 128 samples, 5 ms train stride. Target onset comes
about 1 s before movement onset, so the longer window often contains the
response to it at movement onset. Raw numbers:
[`long_history_cortex_holdout.json`](long_history_cortex_holdout.json), training
logs `cortex_xs_l32l2_tok50_stride5_hist1200_sliding_seed{0,1,2}_train.json`.
Apple M4 Pro, 5 threads, torch 2.16.

Fixed before any run: H1 replaces C1 only if every seed beats its C1 seed on the
whole-trial holdout and the paired 95% interval excludes 0 (the C1 rule). Val is
read only if H1 passes. All three seeds were trained, with no seed-0 screen.

The runs are matched in samples, not in compute: each window holds about twice
the spike tokens. H1 has ~7% fewer distinct train windows (805,237 against
865,837 for seed 0), because a longer window touches a holdout or val trial more
often. Both models are scored on identical targets: every whole-trial holdout
target, and the per-bin ones whose 1,200 ms window fits inside the trial (96–98%).

| Holdout R² | Seed 0 | Seed 1 | Seed 2 | H1 − C1, mean [95% CI] |
|---|---|---|---|---|
| C1, 600 ms, whole-trial | 0.8842 | 0.8898 | 0.8909 | — |
| H1, 1,200 ms, whole-trial | 0.8881 | 0.8900 | 0.8925 | +0.0019 [−0.0016, +0.0052] |
| C1, per-bin (logged only) | 0.8896 | 0.8960 | 0.8944 | — |
| H1, per-bin (logged only) | 0.8933 | 0.8950 | 0.8959 | +0.0014 [−0.0020, +0.0048] |

**H1 does not pass.** Every seed is above its C1 seed, seed 1 by only 0.0002, but
the interval contains 0. A gain, if there is one, is too small to resolve on
these holdouts. C1 stays the recipe, and H1 was never scored on val.

Reproduce with the `train-sliding` command plus `data.window_ms=1200` and an
`experiment_name` of its own (24–34 min per seed), then:

```bash
python scripts/screen_dense_training.py cortex --names C1 H1 --threads 5 \
  --out benchmarks/training/experiments/long_history_cortex_holdout.json \
  $(for s in 0 1 2; do echo --baseline benchmarks/training/sliding/cortex_xs_l32l2_tok50_stride5_sliding_seed${s}_final.pt \
    --arm checkpoints/sliding/cortex_xs_l32l2_tok50_stride5_hist1200_sliding_seed${s}/selected.pt; done)
```

## Tuning the Transformer (2026-12-24, CPU)

The Transformer row is one fixed recipe, while Cortex got about 17 settings and a
5 ms train stride and the GRU five variants. This section gives the Transformer
a comparable search. Script: `scripts/tune_baseline.py transformer`. Apple M4 Pro CPU,
torch 2.16.0.

**Conclusion.** The tuned Transformer (T1: T0 with Cortex's learning-rate schedule
and Cortex's 1.536 M training samples) scores 0.895 sliding and 0.900 per-bin on val,
up from 0.878 and 0.884. Cortex's advantage over the Transformer was a tuning
advantage. Against Cortex with the 5 ms train stride (0.892 / 0.897) the tuned
Transformer is 0.003 ahead in both protocols, and both intervals contain 0. So the
two cannot be ranked, and Cortex can no longer be said to beat the Transformer. The GRU
(0.899 / 0.903) still has the best score: it is ahead of T1 by 0.004 on sliding
windows, just resolvable, and by 0.003 per-bin, not resolvable.

The rules come next as they were written before training, then the one amendment,
then the results.

### Rules (written before any arm ran)

**T0** is the committed recipe: 4 layers, d = 256, 4 heads, 3.20 M params, 50 ms
bins, dropout 0.1, AdamW (weight decay 0.01), constant lr 3e-4, batch 32, 10 passes over the
50 ms-stride train windows (861,100 samples), best of 10 evals.

**Selection** uses the whole-trial holdout R² only. The per-bin holdout R² is
logged and never used. Seed s trains and is scored on holdout draw s. Val is not
read unless the decision rule below passes.

**T0 check.** The sweep's own training path must first reproduce T0's committed
holdout R² and selected epoch (`sliding_window.json`) exactly. These committed
values are the T0 scores used everywhere below.

**Stage 1**, seed 0: one change from T0 at a time, 11 arms.

| Factor | Arms (T0's value) |
|---|---|
| Learning rate | 1e-4, 1e-3 (3e-4) |
| Batch size, same samples | 128 (32) |
| Training length | 1.536 M samples, Cortex's budget (0.861 M) |
| Size | d 128 × 2 layers, d 128 × 4 layers, d 256 × 2 layers (d 256 × 4 layers) |
| Dropout | 0.3 (0.1) |
| Weight decay | 0.1 (0.01) |
| Train stride, same samples | 5 ms (50 ms) |
| Schedule | Cortex's: 100 warmup steps, cosine to 0, gradient clip 1.0 (constant, no clip) |

**Stage 2**, seed 0, up to 6 arms, all with Cortex's 1.536 M samples. For each
factor the best stage-1 value is adopted if its arm beats T0 seed 0.
- K: every adopted value together.
- K-lr2, K-lr0.5: K with its learning rate doubled or halved.
- K-stride: K with the other train stride.
- K-size: K with the next-best of the four sizes in stage 1 (T0 counts for its own size).
- K-sched: K with the schedule switched on or off.

An arm identical to one already run is not repeated.

**Stage 3.** The two settings with the best seed-0 holdout over stages 1 and 2
are trained on seeds 1 and 2. The one with the higher three-seed mean is the
tuned Transformer, T1.

**Decision.** T1 replaces T0 only if every seed (0, 1, 2) beats the T0 seed with
the same holdout and the paired 95% interval of the mean difference excludes 0
(2,000 resamples of whole trials, each seed's holdout resampled independently,
as for Cortex's C1). If it passes, val is scored once in both protocols. If it
fails, val is not read.

**Budget.** At most 17 new settings. Arms with T0's budget are scored at 10 evenly
spaced evals like T0; arms with 1.536 M samples every 64,000 samples (24 evals),
like Cortex. Sweep fits use one torch thread each. T0 itself is also run that
way (T0-1thread, logged only) to show how much floating-point differences move
the score.

### Amendment (2026-12-25 04:44 EST): one extra arm

Written after stages 1 and 2 finished and before the arm below was started. The
stage-3 fits (sched and long, seeds 1 and 2) were running; none of their results
had been looked at. Val is unread.

Seed-0 holdout R² that prompted it (T0 0.8754): sched 0.8885, long 0.8882,
d128l4 0.8835, lr1e-4 0.8843, bs128 0.8813, stride5 0.8782, wd0.1 0.8769; K-size
0.8867, K-lr2 0.8855, K-sched 0.8783, K-stride 0.8736, K 0.8736, K-lr0.5 0.8539.
Stacking the low learning rate, the large batch and the smaller model underfits
(K rises with its learning rate), so the plan never tests the two best single
changes together.

- **Extra arm, sched+long**: T0 with Cortex's schedule and 1.536 M samples,
  nothing else changed. Seeds 0, 1 and 2, one thread per fit like the other
  finalists. 18 settings in total.
- It joins sched and long as a third finalist. The pick (best three-seed mean)
  and the decision rule against the committed 10-thread T0 are unchanged.
- No further amendments. Anything else is listed as a limitation.

### Results: holdout

T0 reproduced its committed holdout R² and epochs exactly on all three seeds, at
the 10 threads of `sliding_window.json`. Raw numbers, with every eval curve:
[`tune_transformer_holdout.json`](tune_transformer_holdout.json). A single number is
seed 0; three are seeds 0, 1, 2. "× C" is samples relative to Cortex's 1.536 M. CPU
seconds are process time per fit, including the holdout evals. Every arm ran at one thread.

| Stage | Setting (else T0) | Params | Samples (× C) | Whole-trial holdout R² | − T0 [95% CI] | Per-bin (logged) | Selected step | CPU s |
|---|---|---|---|---|---|---|---|---|
| — | T0, committed, 10 threads (decides) | 3.20 M | 0.861 M (0.56×) | 0.8754, 0.8773, 0.8851 (mean **0.8792**) | — | 0.8796, 0.8814, 0.8889 | 21,528, 21,576, 26,870 of 26,910 / 26,970 / 26,870 | 2,069 |
| — | T0 at one thread (logged only) | 3.20 M | 0.861 M (0.56×) | 0.8736, 0.8747, 0.8759 (mean **0.8747**) | — | 0.8780, 0.8808, 0.8842 | 18,837, 21,576, 24,183 of 26,910 / 26,970 / 26,870 | 1,929 |
| 1 | lr 1e-4 | 3.20 M | 0.861 M (0.56×) | 0.8843 | — | 0.8899 | 21,528 of 26,910 | 2,752 |
| 1 | lr 1e-3 | 3.20 M | 0.861 M (0.56×) | 0.8268 | — | 0.8387 | 26,910 of 26,910 | 2,608 |
| 1 | batch 128 | 3.20 M | 0.861 M (0.56×) | 0.8813 | — | 0.8871 | 5,384 of 6,730 | 2,368 |
| 1 | 1.536 M samples | 3.20 M | 1.536 M (1.00×) | 0.8882, 0.8815, 0.8905 (mean **0.8867**) | +0.0075 [+0.0026, +0.0125] | 0.8917, 0.8903, 0.8961 | 32,000, 38,000, 38,000 of 48,000 | 4,050 |
| 1 | d 128, 2 layers | 0.42 M | 0.861 M (0.56×) | 0.8728 | — | 0.8787 | 18,837 of 26,910 | 673 |
| 1 | d 128, 4 layers | 0.81 M | 0.861 M (0.56×) | 0.8835 | — | 0.8899 | 24,219 of 26,910 | 1,413 |
| 1 | d 256, 2 layers | 1.62 M | 0.861 M (0.56×) | 0.8610 | — | 0.8685 | 21,528 of 26,910 | 1,359 |
| 1 | dropout 0.3 | 3.20 M | 0.861 M (0.56×) | 0.8591 | — | 0.8639 | 21,528 of 26,910 | 2,654 |
| 1 | weight decay 0.1 | 3.20 M | 0.861 M (0.56×) | 0.8769 | — | 0.8816 | 26,910 of 26,910 | 2,706 |
| 1 | 5 ms train stride | 3.20 M | 0.861 M (0.56×) | 0.8782 | — | 0.8826 | 24,219 of 26,910 | 2,428 |
| 1 | Cortex's schedule | 3.20 M | 0.861 M (0.56×) | 0.8885, 0.8956, 0.8968 (mean **0.8937**) | +0.0144 [+0.0097, +0.0192] | 0.8948, 0.8999, 0.9013 | 26,910, 26,970, 26,870 of 26,910 / 26,970 / 26,870 | 2,449 |
| 2 | K: lr 1e-4, batch 128, d 128 × 4 layers, wd 0.1, 5 ms stride, schedule | 0.81 M | 1.536 M (1.00×) | 0.8736 | — | 0.8799 | 12,000 of 12,000 | 1,783 |
| 2 | K with lr 2e-4 | 0.81 M | 1.536 M (1.00×) | 0.8855 | — | 0.8914 | 12,000 of 12,000 | 1,786 |
| 2 | K with lr 5e-5 | 0.81 M | 1.536 M (1.00×) | 0.8539 | — | 0.8605 | 11,500 of 12,000 | 1,775 |
| 2 | K with 50 ms stride | 0.81 M | 1.536 M (1.00×) | 0.8736 | — | 0.8800 | 10,500 of 12,000 | 1,790 |
| 2 | K with d 256 × 4 layers | 3.20 M | 1.536 M (1.00×) | 0.8867 | — | 0.8927 | 11,000 of 12,000 | 2,669 |
| 2 | K without the schedule | 0.81 M | 1.536 M (1.00×) | 0.8783 | — | 0.8835 | 12,000 of 12,000 | 1,780 |
| amend. | **schedule + 1.536 M samples (T1)** | 3.20 M | 1.536 M (1.00×) | 0.8943, 0.8946, 0.9026 (mean **0.8972**) | +0.0179 [+0.0129, +0.0232] | 0.8975, 0.8981, 0.9036 | 40,000, 38,000, 48,000 of 48,000 | 4,015 |

- Stage 1 adopted six values for K: lr 1e-4, batch 128, d 128 × 4 layers, weight
  decay 0.1, the 5 ms stride and the schedule. Together they underfit.
- **T1 is sched+long.** It has the best three-seed mean, beats T0 on every seed
  (+0.0189, +0.0173, +0.0175) and the interval excludes 0, so the rule passes.
  Against T0 at the matching one thread it gains +0.0224 [+0.0175, +0.0280].
- The amendment did not decide whether the rule passes: without it the pick would
  have been sched (0.8937), which passes too.
- The thread count alone moves T0 by 0.002 to 0.009 per seed, so a single-seed
  difference of that size in stages 1 and 2 means little.
- T1 is chosen and tested on the same holdouts, so its holdout gain is
  optimistic. Val is the unbiased check.
- The sweep cost 74,079 CPU seconds (20.6 hours), T0 runs included.

### Results: val, read once

`make eval-tuned-transformer` (10 threads) scores the exported T1 checkpoints as an
extra row, after the rule passed. The committed sliding rows reproduced
`sliding_window.json` exactly, and every value shared with `dense_training_val.json`
is identical. Paired bootstrap over 574 val trials, 2,000 resamples. Report:
[`../tuned_transformer_val.md`](../tuned_transformer_val.md).

| Model | Params | Sliding R² | Per-bin R² (seeds) | Model − T1, sliding [95% CI] | Model − T1, per-bin [95% CI] |
|---|---|---|---|---|---|
| GRU | 0.50 M | **0.899** | **0.903** (0.902, 0.905, 0.903) | +0.0039 [+0.0002, +0.0076] | +0.0034 [−0.0001, +0.0068] |
| **Transformer, tuned (T1)** | 3.20 M | 0.895 | 0.900 (0.901, 0.899, 0.900) | — | — |
| Cortex, 5 ms train stride | 2.44 M | 0.892 | 0.897 (0.896, 0.899, 0.897) | −0.0035 [−0.0072, +0.0004] | −0.0025 [−0.0062, +0.0010] |
| Cortex, 50 ms train stride | 2.44 M | 0.886 | 0.892 (0.891, 0.894, 0.890) | −0.0091 [−0.0130, −0.0052] | −0.0083 [−0.0119, −0.0046] |
| Transformer, committed (T0) | 3.20 M | 0.878 | 0.884 (0.875, 0.890, 0.887) | −0.0174 [−0.0203, −0.0146] | −0.0162 [−0.0187, −0.0136] |

### Limits

- Samples are matched to Cortex's, CPU time is not: Cortex's was not recorded.
  T1 also takes 48,000 steps of 32 windows, Cortex 12,000 of 128.
- The GRU had not been given the schedule or 1.536 M samples when this was written. It
  has since: [no setting passed](#tuning-the-gru-2026-12-25-cpu).
- Nothing around T1 was searched (its learning rate, size or stride), so T1 is not
  the Transformer's ceiling. One T1 seed selected its last eval.
- The intervals cover which trials are in val, not which three seeds were trained.

Reproduce with `make tune-transformer` (holdout only), then `make eval-tuned-transformer`.

## Tuning the GRU (2026-12-25, CPU)

Cortex and the Transformer have each had a search of about 18 settings. The GRU
has had seven variants, none with a learning-rate schedule. This section gives it
the same search. Script: `scripts/tune_baseline.py gru`. Apple M4 Pro CPU, torch 2.16.0.

**Conclusion.** No setting passed, so the GRU row stays the committed one, 0.899
sliding and 0.903 per-bin on val. The best arm, three layers instead of two and
Cortex's 1.536 M samples, beat it on all three holdouts, by +0.0036 on average, but
the interval contains 0 ([−0.0012, +0.0085]). Cortex's schedule, which lifted the
Transformer by 0.014, did not help the GRU: 0.8972 against 0.9010 on seed 0. So the
comparison stands: Cortex trails a GRU that a search of the same kind did not
measurably improve. Val was not read.

The rules come next as they were written before the first fit, then the results.

### Rules (written before any fit)

**G0** is the committed recipe: bidirectional, 2 layers, hidden 128, 0.50 M params,
50 ms bins, dropout 0.1 between layers, AdamW (weight decay 0.01), constant lr 1e-3,
batch 32, 10 passes over the 50 ms-stride train windows (861,100 samples on seed 0),
best of 10 evals.

The metric, holdout draws, eval cadence, one-thread fits and stages are those of
"Tuning the Transformer" above. Selection uses the whole-trial holdout R² only; the
per-bin holdout R² is logged. Seed s trains and is scored on holdout draw s.

**G0 check.** The sweep's training path must first reproduce G0's committed holdout
R² and selected epoch (`sliding_window.json`) exactly on seeds 0, 1 and 2, at 10
threads. Those committed values are the G0 scores used everywhere below. G0 is also run at
one thread (G0-1thread, logged only).

**Already covered.** Five arms of the one-factor stage were run before on the seed-0
holdout, at 3 to 5 threads. They are not repeated; their recorded scores stand in
stage 2.

| Arm | Earlier run | Seed-0 holdout R² (G0: 0.9010) |
|---|---|---|
| lr 3e-4 | 2026-12-21, up to 20 epochs | 0.897 |
| Batch 128 | 2026-12-21, up to 20 epochs | 0.899 |
| Longer training | 2026-12-21, 20 epochs = 1.72 M samples, picks epoch 8 like G0 | 0.901 (a tie, not a gain) |
| Hidden 256, 2 layers | 2026-12-21 | 0.894 |
| 5 ms train stride, same samples | 2026-12-23, G3 seed 0 | 0.8934 |

G1 (unidirectional) and G2 (streaming, a loss at every step) of the dense-training
step are different designs, not tuning settings. They were tested on three seeds and did not pass.

**Stage 1**, seed 0, 7 new arms: lr 3e-3; hidden 64 × 2 layers; hidden 128 × 3 layers;
dropout 0.3; weight decay 0.1; sched (Cortex's schedule: 100 warmup steps, cosine to
0, gradient clip 1.0); sched+long (that schedule and Cortex's 1.536 M samples).

**Stage 2**, seed 0, up to 6 arms, all with 1.536 M samples. For each factor the best
stage-1 value is adopted if its arm beats G0 seed 0; the schedule is adopted if
sched or sched+long does.
- K: every adopted value together.
- K-lr2, K-lr0.5: K with its learning rate doubled or halved.
- K-stride: K with the other train stride.
- K-size: K with the next-best size in stage 1, covered sizes and G0's included.
- K-sched: K with the schedule switched on or off.

An arm identical to one already run or covered is not repeated.

**Stage 3.** Up to three settings, those with the best seed-0 holdout among the arms
run here, are trained on seeds 1 and 2. An arm that does not beat G0 seed 0 cannot
pass and does not go on. The one with the highest three-seed mean is the tuned GRU, G*.

**Decision.** G* replaces G0 only if every seed beats the G0 seed with the same
holdout and the paired 95% interval of the mean difference excludes 0 (2,000
resamples of whole trials, each seed's holdout resampled independently). If it
passes, val is scored once in both protocols, next to the tuned Transformer. If it
fails, or no arm reaches stage 3, the GRU row stays G0 and val is not read. There
will be no amendments.

**Budget.** At most 18 settings: 5 covered and up to 13 new.

### Results: holdout

G0 reproduced its committed holdout R² and epochs exactly on all three seeds at 10
threads, and at one thread too (the Transformer's scores change with the thread count,
the GRU's did not). Raw numbers, with every eval curve:
[`tune_gru_holdout.json`](tune_gru_holdout.json). A single number is seed 0; three are
seeds 0, 1, 2. "× C" is samples relative to Cortex's 1.536 M. CPU seconds are process
time per fit, including the holdout evals; other work shared the machine. Every arm run
here used one thread.

| Stage | Setting (else G0) | Params | Samples (× C) | Whole-trial holdout R² | − G0 [95% CI] | Per-bin (logged) | Selected step | CPU s |
|---|---|---|---|---|---|---|---|---|
| — | G0, committed, 10 threads (decides) | 0.50 M | 0.861 M (0.56×) | 0.9010, 0.9012, 0.9011 (mean **0.9011**) | — | 0.9043, 0.9030, 0.9088 | 21,528, 16,182, 26,870 of 26,910 / 26,970 / 26,870 | 898 |
| — | G0 at one thread (logged only) | 0.50 M | 0.861 M (0.56×) | 0.9010, 0.9012, 0.9011 (mean **0.9011**) | — | 0.9043, 0.9030, 0.9088 | 21,528, 16,182, 26,870 of 26,910 / 26,970 / 26,870 | 434 |
| 1 | lr 3e-3 | 0.50 M | 0.861 M (0.56×) | 0.8764 | — | 0.8836 | 10,764 of 26,910 | 600 |
| 1 | hidden 64, 2 layers | 0.15 M | 0.861 M (0.56×) | 0.8919 | — | 0.8976 | 18,837 of 26,910 | 385 |
| 1 | hidden 128, 3 layers | 0.80 M | 0.861 M (0.56×) | 0.8964 | — | 0.9005 | 26,910 of 26,910 | 783 |
| 1 | dropout 0.3 | 0.50 M | 0.861 M (0.56×) | 0.8990 | — | 0.9052 | 18,837 of 26,910 | 593 |
| 1 | weight decay 0.1 | 0.50 M | 0.861 M (0.56×) | 0.8918 | — | 0.8970 | 10,764 of 26,910 | 598 |
| 1 | Cortex's schedule (sched) | 0.50 M | 0.861 M (0.56×) | 0.8972 | — | 0.9051 | 21,528 of 26,910 | 621 |
| 1 | schedule + 1.536 M samples (sched+long) | 0.50 M | 1.536 M (1.00×) | 0.8998 | — | 0.9055 | 42,000 of 48,000 | 869 |
| 2 | K: 1.536 M samples | 0.50 M | 1.536 M (1.00×) | 0.9018, 0.9008, 0.9035 (mean **0.9021**) | +0.0010 [−0.0030, +0.0052] | 0.9051, 0.9034, 0.9114 | 46,000, 10,000, 48,000 of 48,000 | 409 |
| 2 | K-lr2: lr 2e-3, 1.536 M samples | 0.50 M | 1.536 M (1.00×) | 0.8855 | — | 0.8931 | 26,000 of 48,000 | 519 |
| 2 | K-lr0.5: lr 5e-4, 1.536 M samples | 0.50 M | 1.536 M (1.00×) | 0.9009 | — | 0.9061 | 42,000 of 48,000 | 520 |
| 2 | K-stride: 5 ms stride, 1.536 M samples | 0.50 M | 1.536 M (1.00×) | 0.8973 | — | 0.9010 | 38,000 of 48,000 | 521 |
| 2 | **K-size: hidden 128 × 3 layers, 1.536 M samples (G\*)** | 0.80 M | 1.536 M (1.00×) | 0.9020, 0.9044, 0.9077 (mean **0.9047**) | +0.0036 [−0.0012, +0.0085] | 0.9071, 0.9082, 0.9130 | 36,000, 28,000, 44,000 of 48,000 | 616 |

- 17 settings: the 5 covered ones (table above) and 12 new.
- No one-factor value beat G0 on seed 0, so K is G0 with 1.536 M samples, and K-sched is
  sched+long, which was not repeated.
- K was first skipped as a repeat of the covered longer-training arm. A check of the
  finished sweep found that arm had 1.72 M samples, so the two are not identical and the
  rules call for K. It was then run on 2026-12-26, after every other result was known.
- K and K-size beat G0 on seed 0 and went on to seeds 1 and 2. K lost to G0 on seed 1 and
  fails. K-size has the higher mean, so it is G\*. It beat G0 on every seed
  (+0.0010, +0.0032, +0.0066) but **fails the rule**, because the interval contains 0.
  Per-bin (logged): +0.0040 [−0.0002, +0.0087].
- The sweep cost 13,079 CPU seconds (3.6 hours), G0 runs included. Stage 2 was
  interrupted once and its four fits were restarted from the beginning.

### Limits

- Failing the rule is not proof that K-size is no better. The interval reaches +0.0085,
  so a small gain is possible, and the GRU's lead may be slightly understated.
  Its gain is also optimistic, since it was picked on the seed-0 holdout it is tested on.
- Most arms ran on seed 0 only. G0's late evals move by up to 0.012 from one epoch to the
  next, so small differences between arms mean little.
- The covered arms ran at 3 to 5 threads and four are recorded to three decimals. The
  longer-training one was 20 epochs (1.72 M samples), not exactly 1.536 M.

Reproduce with `make tune-gru` (holdout only).

## A rate path for Cortex (2026-12-26, CPU)

Can Cortex catch the GRU by getting the GRU's input? Scripts:
`scripts/screen_rate_path.py`, and the sliding training loop. Apple M4 Pro, torch 2.16.0.

**Conclusion.** Yes, but by borrowing the GRU's recurrence as well as its input. The new model, C2, scores 0.914
sliding and 0.918 per-bin on val, against 0.899 and 0.903 for the GRU: +0.015 [+0.011, +0.019] in both. Trained from
scratch on a second recording that chose nothing, it is again first, +0.010 [+0.001, +0.020] over a
GRU given the same number of samples. The Perceiver part of Cortex did not close the gap. C2 keeps
Cortex's spike-event input and has no attention left; the best design without recurrence only drew
level with the tuned Transformer. The hypothesis that started this, that the softmax loses the
spike counts, was mostly wrong. Cortex also had more settings tried than either rival (see Limits).

### Hypothesis and rules (written 2026-12-25 09:23 EST, before any diagnosis or screen ran)

**Hypothesis.** Cortex sees one token per nonzero (neuron, 50 ms bin), and its latents read
them by softmax cross-attention, a weighted average. An average drops how many
spikes there were and mixes the bins; silent neurons are invisible and the 32
latents have no order. The GRU and the Transformer start from a linear map of the count
vector of each bin: a sum over neurons of count × vector, in time order.

**Diagnosis**, seed-0 holdout, committed checkpoints, before any new design is trained:
- Ridge probes (30,000 train windows, penalty chosen on held-out train trials) from C1's
  latents after the cross-attention, C1's final latents, the same latents of an
  untrained C1, T1's input projection and the raw counts, to (a) the population
  spike count of each of the 12 bins and (b) the velocity target. The hypothesis
  predicts that C1's latents give (a) clearly worse than T1's input projection.
- Squared error of C1, T1 and the GRU against the window's spike count, the count in
  its last bin, and hand speed. The hypothesis predicts that C1's excess error over the
  GRU grows with the spike count.

**The change.** A rate path: for each time bin, the sum over its events of count ×
learned neuron vector, plus a time vector. That is one latent per bin, in time order. It is the
baselines' input projection computed from events, so the model still takes any number
of neurons and any number of spikes.

**Baseline.** C1, `make train-sliding`: holdout 0.8842 / 0.8898 / 0.8909. Unless an arm
says otherwise it keeps C1's recipe: batch 128, lr 1e-4, 12,000 steps (1.536 M samples), 100 warmup
steps, cosine to 0, gradient clip 1.0, 5 ms train stride, 24 holdout evals.

**Selection** uses the whole-trial holdout R² only; the per-bin holdout R² is logged.
Seed s trains and is scored on holdout draw s. Val is not read before the decision.

**Stage 1**, seed 0: at most 24 settings, run in rounds. Each round's arms are written
here, with the time and the results that prompted them, before the round starts.
Screens may run on the Apple GPU (MPS) if C1 seed 0 retrained there lands close to its
CPU score; the difference is reported. All 24 settings reuse one holdout draw of 172 trials,
so the best seed-0 score is optimistic.

**Stage 2**: the two settings with the best seed-0 holdout are trained on CPU, seeds 0, 1
and 2, at one fixed thread count. The one with the better three-seed mean is **C2**. (The
dense-training section called an unrelated 24,000-step probe "C2"; it was never adopted.)

**Decision.** C2 replaces C1 only if every seed beats the C1 seed with the same holdout and the
paired 95% interval of the mean difference excludes 0 (2,000 resamples of whole
trials, each seed's holdout resampled independently). C2 minus the GRU on the same
holdouts is logged. If C2 passes, val is scored once, in both protocols. If it fails, val
is not read.

**Limits on C2.** At most 3.2 M parameters (T1's size), spike events of any number
of neurons as input, and the same serving path as C1.

**Search so far.** On sliding windows Cortex has had 23 settings (20 in "Closing the gap", C1, its
24,000-step probe and H1), the Transformer 19 and the GRU 8, with a search of up to
13 more under way for the GRU. The total with this section's settings is reported
with the results.

### Diagnosis (seed-0 holdout, 10,197 windows)

Raw numbers: [`rate_path_diagnosis.json`](rate_path_diagnosis.json), CPU, 3 threads.

| Ridge probe from | Dimensions | Population count per bin, R² | Velocity, R² |
|---|---|---|---|
| C1, latents after the cross-attention | 8,192 | 0.923 | 0.651 |
| C1, final latents | 8,192 | 0.852 | 0.883 |
| C1 untrained, latents after the cross-attention | 8,192 | 0.926 | 0.480 |
| T1, input projection | 3,072 | 1.000 | 0.572 |
| Raw counts | 1,644 | 1.000 | 0.572 |

**The hypothesis is mostly wrong.** The softmax does lose part of the counts (0.92 against
1.00), but only a small part, and an untrained cross-attention loses no more. C1's latents
are a better linear basis for velocity than the count projection. The excess error of C1 over
the GRU does not follow the spike count either: its rank correlation is −0.02 with the
window's count, −0.02 with the last bin's and −0.05 with speed. What separates the
models is fast movement: the fastest tenth of the windows holds 80% of every model's squared
error, and there C1's is 19% above the GRU's (T1's 8%). The rate path is still screened, because
ordered latents and a loss at every step are worth testing on their own.

### Can MPS rank arms?

C1 seed 0 retrained on MPS scores 0.8856 (per-bin 0.8910) against 0.8842 (0.8895) on
CPU: +0.0014, with the same selected step. Differences under about 0.005 between
seed-0 screens mean little anyway (thread count alone moved T0 by up to 0.009). Screens run
on MPS; the finalists run on CPU.

### Round 1 (registered 2026-12-25 09:50 EST)

Six arms. `rate` means rate latents only (12 of them), 2 self-attention blocks.
The Transformer on the same kind of latents was best at lr 3e-4 and underfit at 1e-4 with batch
128, so half of the arms use 3e-4.

| Arm | Changes from C1 |
|---|---|
| `rate` | rate latents replace the 32 learned ones; no cross-attention |
| `rate-tokens` | rate latents that also cross-attend to their own bin's tokens |
| `rate-latents` | rate latents next to the 32 learned ones |
| `rate-lr3` | `rate` at lr 3e-4 |
| `dense-lr3` | `rate-lr3`, causal attention, linear readout of each latent, a loss at all 12 steps |
| `gru1-lr3` | `rate-lr3`, first block recurrent (GRU in place of attention), causal, readout of the last latent, loss at the last step only |

### Round 1 results and round 2 (registered 2026-12-26 08:12 EST)

Round 1 was interrupted before `rate-latents` finished; that arm is started again
together with round 2, and its score was not known when round 2 was written. Seed-0
holdout, whole-trial (per-bin), MPS: `gru1-lr3` 0.8986 (0.9036), `rate-lr3` 0.8941 (0.8983),
`dense-lr3` 0.8908 (0.8960), `rate` 0.8844 (0.8890), `rate-tokens` 0.8793 (0.8865); C1 on MPS
0.8856 (0.8910), the GRU 0.9010.

The rate latents alone match C1 at C1's learning rate and do better at 3e-4. The recurrent block
is best. `dense-lr3` peaks at half its training and then falls, so it overfits. Six arms:

| Arm | Changes from C1 | Why |
|---|---|---|
| `gru1-dense-lr3` | `gru1-lr3` with a loss at all 12 steps | dense targets with recurrence |
| `gru2-lr3` | `gru1-lr3` with both blocks recurrent | more of what helped |
| `gru1-lr10` | `gru1-lr3` at lr 1e-3, the GRU's own | |
| `gru1-lr3-drop1` | `gru1-lr3` with dropout 0.1 | the GRU and T1 use 0.1 |
| `dense-lr3-drop1` | `dense-lr3` with dropout 0.1 | overfitting; no recurrence |
| `rate-lr3-bs32` | `rate-lr3` with batch 32, 48,000 steps (the same samples) | T1's recipe; no recurrence |

### Round 2 results and round 3 (registered 2026-12-26 08:58 EST)

Seed-0 holdout, whole-trial (per-bin), MPS: `gru2-lr3` 0.9037 (0.9085), `gru1-dense-lr3` 0.9006
(0.9063), `gru1-lr10` 0.8989 (0.9045), `gru1-lr3-drop1` 0.8967 (0.9022), `rate-latents` 0.8958
(0.9006), `dense-lr3-drop1` 0.8915 (0.8980), `rate-lr3-bs32` 0.8885 (0.8935).

A second recurrent block helps most. A loss at every step helps the recurrent model a little and
peaks early. Without recurrence, keeping the learned latents beside the rate latents is
best, and it was only tried at lr 1e-4. Six arms:

| Arm | Changes from C1 | Why |
|---|---|---|
| `gru3-lr3` | `gru2-lr3` with a third recurrent block | more of what helped |
| `gru2-dense-lr3` | `gru2-lr3` with a loss at all 12 steps | the two best changes together |
| `gru2-dense-lr3-drop1` | that with dropout 0.1 | its early peak |
| `gru2-lr3-sqrt` | `gru2-lr3` with square-root counts in the sum | count scaling |
| `latents-lr3` | `rate-latents` at lr 3e-4 | no recurrence |
| `latents3-lr3` | that with 3 self-attention blocks (3.1 M params) | no recurrence |

**Addition to stage 2.** The best setting without a recurrent block is also trained on CPU on
seeds 0, 1 and 2, so that a reader can see what the recurrence adds. It is logged only: it can become C2
only if it is one of the two best seed-0 settings.

### Round 3 results and round 4, the last (registered 2026-12-26 09:24 EST)

Seed-0 holdout, whole-trial (per-bin), MPS: `gru3-lr3` 0.9066 (0.9103), `gru2-dense-lr3` 0.9036
(0.9080), `gru2-dense-lr3-drop1` 0.9025 (0.9090), `gru2-lr3-sqrt` 0.9022 (0.9061), `latents-lr3`
0.8858 (0.8903), `latents3-lr3` 0.8843 (0.8895).

One, two and three recurrent blocks give 0.8986, 0.9037 and 0.9066. With two, neither a loss at every step
nor square-root counts adds anything. Without recurrence nothing beats `rate-latents` (0.8958).
Six arms, which use up the 24 settings:

| Arm | Changes from C1 | Why |
|---|---|---|
| `gru3-lr3-drop1` | `gru3-lr3` with dropout 0.1 | a larger model may need it |
| `gru3-dense-lr3-drop1` | that with a loss at all 12 steps | |
| `gru3-lr3-bs32` | `gru3-lr3` with batch 32, 48,000 steps | the GRU's and T1's batch size |
| `gru4-lr3-mlp2` | four recurrent blocks, MLP width 2 × 256 to stay under 3.2 M | depth |
| `gru2-att1-lr3` | two recurrent blocks, then one causal attention block | is the third block's gain recurrence or depth? |
| `rate3-lr3-bs32-drop1` | `rate-lr3-bs32` with 3 attention blocks and dropout 0.1 | T1's recipe; no recurrence |

### Round 4 results and the finalists (registered 2026-12-26 09:42 EST)

Seed-0 holdout, whole-trial (per-bin), MPS: `gru4-lr3-mlp2` 0.9091 (0.9132), `gru3-dense-lr3-drop1`
0.9085 (0.9134), `gru2-att1-lr3` 0.9063 (0.9106), `gru3-lr3-drop1` 0.9046 (0.9091),
`gru3-lr3-bs32` 0.9039 (0.9081), `rate3-lr3-bs32-drop1` 0.8855 (0.8921).

All 24 settings are used. The two best, `gru4-lr3-mlp2` and `gru3-dense-lr3-drop1`, go to stage 2:
CPU, seeds 0, 1 and 2, 3 threads per fit. `rate-latents`, the best setting without
recurrence, is trained the same way and logged only.

### Stage 2 results and the decision (2026-12-26 13:58 EST, before val was read)

Whole-trial holdout R², CPU, 3 threads per fit; holdouts paired by seed. Raw numbers, including every screen:
[`rate_path_holdout.json`](rate_path_holdout.json).

| Model | Params | Seeds 0, 1, 2 | Mean | − C1 [95% CI] | − GRU [95% CI] | − T1 [95% CI] |
|---|---|---|---|---|---|---|
| **`gru3-dense-lr3-drop1` (C2)** | 2.90 M | 0.9083, 0.9107, 0.9123 | **0.9104** | +0.0221 [+0.0167, +0.0274] | +0.0093 [+0.0040, +0.0144] | +0.0133 [+0.0083, +0.0182] |
| `gru4-lr3-mlp2` | 2.77 M | 0.9093, 0.9065, 0.9113 | 0.9090 | +0.0207 [+0.0158, +0.0259] | +0.0080 [+0.0031, +0.0130] | +0.0119 [+0.0078, +0.0162] |
| `rate-latents` (no recurrence, logged only) | 2.32 M | 0.8958, 0.8925, 0.9014 | 0.8966 | +0.0083 [+0.0037, +0.0130] | −0.0045 [−0.0100, +0.0007] | −0.0006 [−0.0050, +0.0040] |
| C1 | 2.44 M | 0.8842, 0.8898, 0.8909 | 0.8883 | — | | |
| GRU | 0.50 M | 0.9010, 0.9012, 0.9011 | 0.9011 | | — | |
| T1, tuned Transformer | 3.20 M | 0.8943, 0.8946, 0.9026 | 0.8972 | | | — |

`gru3-dense-lr3-drop1` has the best mean, beats C1 on every seed (+0.0241, +0.0209, +0.0214) and its
interval excludes 0: **it passes and is C2.** Per-bin (logged): 0.9152 against the GRU's 0.9054,
+0.0098 [+0.0046, +0.0150]. Val is now scored once, for C2 only; `rate-latents` was
registered as logged only and gets no val row.

The val command was started three times, unchanged. The first run was stopped before any scoring because it was about to hit
a time limit. The second stopped with an error, a missing checkpoint file of the committed
trial-aligned rows, after it had scored the models in memory. It printed and saved no val score.
Only the third wrote results.

### A second recording: MC_Maze_Large (registered 2026-12-26 13:58 EST, before any fit on it)

DANDI 000138: the same monkey and task on 2009-10-06, 375 train and 125 val trials. No sliding recipe was
chosen on it. It appears in this log once, in "Multi-session pretraining": its train
trials were part of a pretraining mix, and those models were scored on MC_Maze.

- **Models**, trained from scratch, seeds 0, 1 and 2, CPU, 3 threads: C1, C2, the GRU and
  T1, all with their MC_Maze hyperparameters. Script: `scripts/eval_second_session.py`.
- **One extra row.** The GRU's recipe is 10 epochs, which on a recording this short is far fewer
  samples than the 1.536 M steps give the other three. `GRU-long` is the GRU with those 1.536 M samples
  and 24 holdout evals. C2 counts as ahead of the GRU here only if it is ahead of both.
- **Selection**: the epoch or step with the best whole-trial holdout R² on Large (seed s, draw s). Nothing else
  is chosen on Large.
- **Val** is scored once, after all 15 fits, in both protocols, with paired 95% intervals (2,000 resamples
  of whole trials). A difference counts only if its interval excludes 0. With 125 val trials the intervals will be
  wider than on MC_Maze. The result is reported whichever way it goes.

### Val on MC_Maze (scored once, 2026-12-26)

574 trials, mean of 3 seeds, 10 threads. Every committed row reproduced exactly. Report:
[`rate_path_val.md`](../rate_path_val.md), `make eval-rate-path`. C2 is trained by `make train-rate-path`.

| Model | Params | Sliding | Per-bin | C2 − model, sliding [95% CI] | C2 − model, per-bin [95% CI] |
|---|---|---|---|---|---|
| **Cortex C2** | 2.90 M | **0.914** (0.9136, 0.9130, 0.9141) | **0.918** (0.919, 0.918, 0.919) | — | — |
| GRU | 0.50 M | 0.899 | 0.903 | +0.015 [+0.011, +0.019] | +0.015 [+0.011, +0.019] |
| Transformer, tuned | 3.20 M | 0.895 | 0.900 | +0.019 [+0.015, +0.022] | +0.018 [+0.015, +0.022] |
| Cortex C1 | 2.44 M | 0.892 | 0.897 | +0.022 [+0.018, +0.026] | +0.021 [+0.017, +0.025] |

### Val on MC_Maze_Large (scored once, 2026-12-26)

122 units, 125 trials, mean of 3 seeds, 3 threads. Raw numbers:
[`second_session_val.json`](../second_session_val.json), `make eval-second-session`.

| Model | Holdout, seeds 0, 1, 2 | Sliding | Per-bin | C2 − model, sliding [95% CI] | C2 − model, per-bin [95% CI] |
|---|---|---|---|---|---|
| **Cortex C2** | 0.9248, 0.9007, 0.9100 | **0.909** | **0.909** | — | — |
| GRU, 1.536 M samples | 0.9102, 0.8992, 0.8887 | 0.899 | 0.900 | +0.010 [+0.001, +0.020] | +0.009 [+0.002, +0.018] |
| Transformer, tuned | 0.9057, 0.8953, 0.8647 | 0.882 | 0.887 | +0.027 [+0.018, +0.037] | +0.022 [+0.014, +0.031] |
| GRU, committed recipe (10 epochs) | 0.9040, 0.8946, 0.8660 | 0.881 | 0.882 | +0.028 [+0.018, +0.041] | +0.027 [+0.017, +0.039] |
| Cortex C1 | 0.8568, 0.8647, 0.8398 | 0.864 | 0.865 | +0.045 [+0.032, +0.060] | +0.044 [+0.031, +0.059] |

C2 is ahead of both GRU rows, so the registered condition holds. Against the GRU with equal samples the
lead is only just resolved. C1 is last here: −0.017 [−0.030, −0.003] against the GRU's
committed recipe, −0.035 [−0.049, −0.023] against the longer one.

### Closing the trial edges

A review after val was scored found that the split leaks a little. Trial edges are rounded to
5 ms bins, so up to 2.5 ms at the edge of a val trial can fall in a bin that belongs to a train
trial. On MC_Maze (seed 0) that puts 215 val spikes in C2's training windows, 0.009% of the 2.46 M
spikes it trains on, and 28 in the GRU's, whose windows are ten times sparser. Also, 485 of
the 10,197 holdout windows look back into a val trial, so val spikes, never val velocities, took
part in choosing steps. Both apply to every model on this page.

To see whether this explains the lead, C2 and the GRU were retrained from scratch with no bin
touching a val trial in any training or holdout window (0 val spikes, counted by exact spike
time), and scored on the same 574 val trials. Nothing was chosen from it. The GRU was
also given C2's 1.536 M samples. Raw numbers: [`strict_edges_val.json`](strict_edges_val.json);
the change to the split: [`strict_edges.patch`](strict_edges.patch).

| Model, 3 seeds | Sliding | Per-bin | C2 − model, sliding [95% CI] | C2 − model, per-bin [95% CI] |
|---|---|---|---|---|
| **Cortex C2** | **0.914** | **0.919** | — | — |
| GRU, 1.536 M samples | 0.901 | 0.907 | +0.013 [+0.010, +0.017] | +0.012 [+0.009, +0.016] |
| GRU, committed recipe | 0.897 | 0.903 | +0.017 [+0.013, +0.021] | +0.016 [+0.012, +0.020] |

The lead stays. The committed split is unchanged, because every report on this page uses it.

### What C2 is, and what is left of Cortex in it

- **Kept:** the input. C2 takes a variable-length set of (neuron, bin, count) events, has one learned vector per
  neuron and no fixed neuron count (512 slots), and uses the same checkpoints and serving worker as C1.
- **Gone:** everything that made Cortex a Perceiver. C2 has no attention at all: no cross-attention, no learned
  latents, no self-attention and no query readout. Each 50 ms bin is the sum of its spikes' vectors, which
  is the GRU baseline's linear input layer computed from events. Three residual blocks follow,
  each a one-way GRU and an MLP, and a linear layer reads the last bin.
- **Size and cost.** One window of 208 tokens, the MC_Maze mean, takes 33.0 M multiply-adds (66 MFLOPs) in C2, 90.6 M in
  C1, 41.7 M in T1 and 6.0 M in the GRU.
- **Speed.** On 2 threads of an Apple M4 Pro, C2 (seed 0) serves 20 people at once with p99 at or under
  7.9 ms ([report](../../serving/cpu/latency_xs_rate_path.md)). C1's published figure is 18.
- **Served equals offline** on all three seeds: 0.9136, 0.9130, 0.9141, difference 0
  (`scripts/verify_serving.py`).

### Where the gain comes from

- **Mostly recurrence.** The best design without it, `rate-latents`, beats C1 by +0.0083 on the holdout and is level with T1.
  Against the GRU it is −0.0045 [−0.0100, +0.0007]. C2 is +0.0138 [+0.0089, +0.0185] above it.
  On seed 0, one, two and three recurrent blocks give 0.8986, 0.9037 and 0.9066.
- **A loss at every bin plus dropout** adds about 0.002 to three blocks on seed 0 (0.9085), which is inside the noise.
- Attention in place of the third recurrent block costs nothing measurable (0.9063), so depth matters as well as
  recurrence.
- Square-root counts, tokens read by each bin's latent, a third attention block without recurrence, and batch 32 did not help.

### Limits

- **Cortex was searched more than its rivals.** With these 24 settings it has had 47 on sliding windows, the
  Transformer 19 and the GRU 20, each count including the first recipe and the dense-training
  designs. Counted as in the tuning sections, it is about 17 + 24 for Cortex, 18 for the Transformer and 17 for the GRU.
- The GRU was tuned as a plain stack. It was never given residual blocks, an MLP or 2.9 M parameters together, so
  this does not show that C2 beats every recurrent network of its size. Tested on 2026-12-28: it does not. A plain GRU
  of its size ties with it ([log](#a-gru-of-cortexs-size-2026-12-28)).
- The seed-0 scores of the 24 settings share one holdout and are optimistic. Seeds 1 and 2 only decided between
  the two finalists, and nothing was chosen on either val set.
- The intervals cover which trials were drawn, not which seeds were trained. Both recordings are the same monkey and
  task, 11 days apart.

## A Kalman filter (2026-12-28, CPU)

The Wiener filter is one of the two classic decoders. This section adds the other. Script:
`scripts/eval_kalman.py`, model: `KalmanFilter` in `cortex/training/baselines.py`. Apple M4 Pro CPU, 4 threads, torch 2.16.0.

**Conclusion.** The Kalman filter scores 0.471 sliding and 0.612 per-bin on val. That is 0.10 and 0.08 below the Wiener
filter, and 0.44 and 0.31 below Cortex. Running it from the start of the trial instead of on 600 ms does not help (0.470 and
0.612). Report: [`kalman_val.md`](../kalman_val.md).

### Rules (written 2026-12-28 20:03 EST, before any fit on MC_Maze)

Only synthetic data had been used at this point: the filter matches a textbook recursion and the
exact conditional mean of a known linear-Gaussian model (`tests/unit/test_baseline_kalman.py`).

**Model** (Wu et al. 2006). State: hand kinematics at the end of each step, i.e. in its last 5 ms bin.
Observation: the spike counts of the step, all 137 units. Both the state transition and the observation are linear with
an intercept and Gaussian noise, fitted by least squares on the train trials, with steps starting
at every 5 ms phase. The state before the first step is drawn from the mean and covariance of the training
states. Hand position, where used, comes from the same file and enters only the fit.

**Main row: 600 ms.** The filter starts from that prior at the start of each 600 ms window and is read at its last
step, so its inputs, windows and targets are those of every other model.
**Logged: from the trial's start.** One run per trial, started 600 ms before the trial begins, so that no target has less
history than the 600 ms of the others. Most have much more. It uses the same fit and setting as the main row and is not a
like-for-like comparison.

**Hypothesis.** The gain of a Kalman filter does not depend on the data, so on a fixed window it is an affine map of the
counts. That is the family the Wiener filter searches directly for the smallest error. With raw
counts and steps of 50 ms or longer the Kalman filter should therefore not beat the Wiener filter (0.572 on val) by more than noise. Shorter steps,
square-root counts or more history could. It should stay far below the GRU and Cortex.

**Settings, at most 17.** Each is fitted without holdout draw s and scored on it, s = 0, 1, 2 (the fit has no randomness
of its own).
1. Nine: state (velocity; velocity and position; velocity, position and acceleration) × step (20, 50, 100 ms), with raw counts, no lag, and the
   full noise covariance. Acceleration is the change of velocity over one step.
2. Up to three: the best of stage 1 with counts leading the kinematics by 40, 100 or 160 ms (20 ms steps), 50, 100 or 150 ms
   (50 ms steps), 100 or 200 ms (100 ms steps). The estimate still uses every spike up to the target bin.
3. Five: the best so far with raw or square-root counts × the observation noise covariance shrunk to its diagonal by 0, 0.5 or 1.

**Selection.** The highest mean whole-trial holdout R² over the three draws, 600 ms version. Per-bin holdout R² and the scores of
the version from the trial's start are logged only.

**Val.** The chosen setting is refitted on all train trials, holdout included, as the Wiener filter is, so it is one row
without seeds. It is scored once in both protocols, beside the committed Wiener (12 × 50 ms), GRU and Cortex C2 rows,
which must reproduce exactly. Paired intervals: 2,000 resamples of whole trials.

### Addition after the choice (2026-12-28 20:28 EST, val not read)

The rules chose velocity, position and acceleration, 100 ms steps, a 100 ms lag, raw counts and no shrinkage (holdout 0.4748).
100 ms is the longest step tried, so longer ones might do better. Two more settings, 150 and 200 ms steps with a lag of
one step, are run on the holdout to see how much the choice may miss. They are logged only and cannot be chosen.
That makes 18 settings.

### Results

Holdout, mean of draws 0, 1 and 2, 600 ms version. All 18 settings, with the per-bin scores and those from the trial's start,
are in the report.

| Step | v | v, p | v, p, a |
|---|---|---|---|
| 20 ms | −0.041 | 0.002 | 0.336 |
| 50 ms | 0.199 | 0.215 | 0.364 |
| 100 ms | 0.315 | 0.321 | 0.371 |

From velocity, position and acceleration at 100 ms, a lag of 100 ms gives **0.4748, the choice**, and 200 ms gives 0.4627. Shrinking the
noise covariance by 0.5 and 1 gives 0.4652 and 0.3432. Square-root counts give 0.4284, 0.4184 and 0.2884 at a shrinkage of 0, 0.5
and 1. The two logged settings are not better: 0.4737 at 150 ms and 0.4439 at 200 ms.

Val, 574 trials, scored once on 2026-12-28. The three committed rows reproduced exactly.

| Model | Sliding | Per-bin | Kalman (600 ms) − model, sliding [95% CI] | Kalman (600 ms) − model, per-bin [95% CI] |
|---|---|---|---|---|
| **Kalman filter, 600 ms** | **0.471** | **0.612** | — | — |
| Kalman filter, from the trial's start (more history than the others) | 0.470 | 0.612 | +0.001 [+0.001, +0.002] | −0.000 [−0.000, +0.000] |
| Wiener filter, 12 × 50 ms | 0.572 | 0.697 | −0.101 [−0.108, −0.094] | −0.084 [−0.091, −0.078] |
| GRU | 0.899 | 0.903 | −0.428 [−0.440, −0.416] | −0.291 [−0.302, −0.280] |
| Cortex C2 | 0.914 | 0.918 | −0.442 [−0.456, −0.430] | −0.306 [−0.318, −0.295] |

- **As predicted, it does not beat the Wiener filter.** On a fixed window both are affine maps of the counts, and the Wiener
  filter picks its map for the smallest error. The Kalman filter's map follows from a model of how
  velocity drives spikes, and that model is not right here.
- **Short steps are where the model fails most.** It takes the noise in the counts to be independent from step to step. Checked
  on holdout draw 0, it is not: along the two directions that carry velocity, the noise of consecutive 50 ms steps correlates at 0.16 to 0.20.
  With velocity alone and 50 ms steps, the filter therefore claims an error variance of 0.58 and 0.71 (x, y) when the real one is
  0.77 and 0.88. The chosen setting is close to calibrated: 0.50 and 0.51 against 0.51 and 0.55.
- **More history adds nothing**, because the filter has forgotten its starting point well before 600 ms.
- The low scores are not an implementation error as far as I can tell: on the same holdout windows a second, textbook
  implementation gives the same outputs to 3e-7.

### Limits

- One shared linear model with one lag for all units. Variants from the literature that go further (a lag per unit, a tuned scale on the process
  noise, nonlinear observations) were not tried, so this is the standard filter, not the best possible one.
- 18 settings scored on the same three holdout draws, so the chosen score is slightly optimistic there. Val is not affected.
- The intervals cover which trials were drawn. The fit has no seeds.

## Lost electrodes (2026-12-28, CPU)

Electrodes in a real implant stop working. How far does each trained decoder fall when some go silent and
nothing is retrained? Script: `scripts/eval_lost_electrodes.py`. Apple M4 Pro CPU, 1 thread per model, torch 2.16.0.

**Conclusion.** With many electrodes gone, Cortex C2 falls faster than the GRU. Its lead of 0.015 holds up to 20% silent, is gone at 30%
(0.764 against 0.765) and is a deficit at 50%: 0.475 against 0.527, −0.052 [−0.077, −0.027]. At 50% the older Cortex C1 is
the best of all (0.551). The tuned Transformer falls faster than C2 at every share. Report:
[`lost_electrodes.md`](../lost_electrodes.md).

### Rules (written 2026-12-28 20:03 EST, before any model was run with a silent electrode)

**What goes silent.** Whole electrodes. The file's units table gives one electrode for each unit, and the 137 units the models read sit on
80 electrodes (one to four each). A silent electrode sends no spikes from any of its units: Cortex gets no events from
them, the other models get zero counts.

**Draws.** 20 random orders of the 80 electrodes, seed 0. At a share of 5, 10, 20, 30 or 50%, draw j silences the first 4, 8, 16, 24 or 40
of order j, so within a draw the losses add up. Every model and seed gets the same draws. They are stored in the report's JSON.

**Models.** Cortex C2, the GRU, the tuned Transformer and Cortex C1, three seeds each, from their committed checkpoints. The Wiener filter
(12 × 50 ms) and the Kalman filter's 600 ms row, one closed-form fit each. Nothing is trained or chosen, and no model
is told what is silent.

**Protocol.** Sliding windows, the 33,650 val windows of 574 trials. The per-bin protocol is not run. With nothing silent each model must
reproduce its committed val R² exactly, or the script stops.

**Report.** Mean R² over draws and seeds, and its spread over the 20 draws. C2 minus each model, and the change of that lead from
nothing silent. Intervals are 95%, 2,000 resamples that draw whole trials and, independently, the 20 orders, the same
for every model and share. They do not cover the training seeds.

**Reading.** C2 falls faster than a model at a share if the interval of the change of its lead lies wholly below 0, and
slower if wholly above. If C2 falls faster than any other model, that is the headline. R² falls are compared in absolute terms, so
a model that starts low has less to lose; the share of its own R² that each model keeps is logged too.

### Results (2026-12-28)

With nothing silent every model reproduced its committed val R² exactly. Mean of 20 draws and all seeds, ± SD over draws:

| Electrodes silent (units, mean) | 0 | 5% (6%) | 10% (11%) | 20% (21%) | 30% (31%) | 50% (50%) |
|---|---|---|---|---|---|---|
| **Cortex C2** | **0.914** | **0.903** ± 0.006 | **0.889** ± 0.013 | **0.846** ± 0.032 | 0.764 ± 0.065 | 0.475 ± 0.164 |
| GRU | 0.899 | 0.887 ± 0.008 | 0.871 ± 0.015 | 0.829 ± 0.041 | **0.765** ± 0.065 | 0.527 ± 0.171 |
| Transformer, tuned | 0.895 | 0.882 ± 0.009 | 0.862 ± 0.020 | 0.799 ± 0.052 | 0.697 ± 0.087 | 0.366 ± 0.162 |
| Cortex C1 | 0.892 | 0.875 ± 0.009 | 0.855 ± 0.017 | 0.810 ± 0.032 | 0.744 ± 0.060 | **0.551** ± 0.133 |
| Wiener filter | 0.572 | 0.552 ± 0.013 | 0.527 ± 0.031 | 0.479 ± 0.040 | 0.430 ± 0.044 | 0.335 ± 0.063 |
| Kalman filter | 0.471 | 0.451 ± 0.017 | 0.425 ± 0.036 | 0.383 ± 0.048 | 0.332 ± 0.062 | 0.265 ± 0.067 |

C2 − model, with intervals over trials and draws:

| Silent | GRU | Transformer, tuned | Cortex C1 | Wiener filter | Kalman filter |
|---|---|---|---|---|---|
| 0 | +0.015 [+0.011, +0.019] | +0.019 [+0.015, +0.022] | +0.022 [+0.018, +0.026] | +0.341 [+0.330, +0.353] | +0.442 [+0.430, +0.456] |
| 5% | +0.016 [+0.013, +0.021] | +0.022 [+0.018, +0.026] | +0.028 [+0.024, +0.032] | +0.351 [+0.340, +0.363] | +0.453 [+0.440, +0.467] |
| 10% | +0.018 [+0.013, +0.023] | +0.027 [+0.021, +0.033] | +0.033 [+0.028, +0.039] | +0.362 [+0.349, +0.376] | +0.463 [+0.447, +0.481] |
| 20% | +0.018 [+0.009, +0.026] | +0.047 [+0.036, +0.061] | +0.036 [+0.027, +0.045] | +0.368 [+0.352, +0.383] | +0.463 [+0.443, +0.483] |
| 30% | −0.001 [−0.011, +0.010] | +0.068 [+0.053, +0.083] | +0.021 [+0.005, +0.038] | +0.335 [+0.310, +0.356] | +0.432 [+0.400, +0.459] |
| 50% | **−0.052 [−0.077, −0.027]** | +0.109 [+0.080, +0.138] | **−0.076 [−0.110, −0.042]** | +0.141 [+0.085, +0.192] | +0.211 [+0.151, +0.264] |

By the registered reading:
- **C2 falls faster than the GRU at 30% and 50%.** Its lead changes by −0.015 [−0.025, −0.006] and −0.066 [−0.092, −0.042]. At 5% and
  10% it falls very slightly slower (+0.002 and +0.004, both intervals just above 0), and at 20% there is no resolved
  difference. C2 is ahead in 20, 20, 19, 12 and 2 of the 20 draws. At 50% every GRU seed (0.516 to 0.533) beats every C2 seed (0.468
  to 0.483).
- **C2 falls faster than C1, the Wiener filter and the Kalman filter at 50%**, and slower than them up to 20%. It stays far ahead of the two
  classic filters. C1 passes it at 50%.
- **C2 falls slower than the tuned Transformer at every share.**
- In share of its own R² kept at 50%: C1 62%, GRU 59%, Wiener 58%, Kalman 56%, C2 52%, Transformer 41%.
- Which electrodes go matters a lot. At 50% C2 ranges from 0.031 upwards over the 20 draws, and the GRU from 0.053.

### Limits

- Why C2 falls faster is not tested. No model was trained with missing units, which would be the obvious
  thing to try, and no model is told what is silent. A real system would notice a dead electrode and could refit the two filters without it.
- Electrodes go silent at random and completely. Real ones also get noisy, drift, or fail in groups.
- One recording and the sliding protocol only. The intervals do not cover the training seeds. At 50% the three seeds span 0.0149
  for C2, 0.0179 for the GRU, 0.0355 for C1 and 0.0649 for the Transformer (table in the report).

## Why POYO finds the opposite order (2026-12-28, CPU)

POYO ([Azabou et al. 2023](https://arxiv.org/abs/2310.16046)), Table 3, reports a transformer at
0.947 and a GRU at 0.889 on MC_Maze. Here the GRU is ahead of the Transformer. Script:
`scripts/screen_poyo_order.py`. Only the holdout is used.

**Conclusion.** The time step is enough to turn the order around here. On the 5 ms bins that POYO gives its GRU, the
GRU of this repo falls from 0.901 to 0.876 and is 0.021 [0.015, 0.029] behind the Transformer. Seeing spikes from
after the target, as POYO's transformer does, does not turn it around: both networks gain, and a GRU read at the
right step stays ahead. This shows what can produce POYO's order on this data. It is not a rerun of POYO, whose GRU
is described in one paragraph.

### What the paper does differently (from its text, read before any run)

| | POYO's comparison | This repo |
|---|---|---|
| Spikes the transformer sees | a 1 s window, every time point of it predicted at once, overlapping windows averaged (§2.4, A.2): most outputs also use spikes from **after** them | only spikes up to the target |
| Spikes its GRU sees | the past only: "a history window of neural activity [t − T, t]" (C.1) | only spikes up to the target |
| Time resolution | 5 ms bins for the baselines (C.1), exact spike times for POYO | 50 ms bins for the baselines and Cortex |
| Units | 182 (Table 1), which is every unit in the file | the 137 that the benchmark lets a decoder see |
| Search | POYO's settings from a random search with 300 runs on each of two example sessions (C.3); no search is described for the baselines | about as many settings for each network |
| Other | 1 s context, unit dropout as augmentation, a loss weighted 5 times higher during reaches (A.4) | 600 ms, no augmentation |

### Hypotheses and rules (registered 2026-12-28 20:06 EST, before any fit)

Two of these differences can be tested on the models here, with their committed recipes frozen:

1. **Fine bins hurt the GRU.** The committed GRU (G0) retrained on 5 ms bins: 120 steps per window in place of 12.
2. **Seeing the future helps the Transformer more.** Every window also gets the 400 ms of spikes after
   its target, 1 s in total as in POYO, for G0, for G0 with 1.536 M samples (K in "Tuning the GRU") and for
   the tuned Transformer (T1), which also has 1.536 M. K is trained a second time with its output read at the target's step,
   where its two directions meet, in case reading the last step holds it back.

Seeds 0, 1 and 2, each on its own holdout draw. The targets are the same windows as in every other
section, so each arm is paired with the same model without the change. Train windows whose added 400 ms touch a holdout or
val trial are dropped. Nothing is selected and val is not read.

**Reading.** A difference counts if its paired 95% interval (2,000 resamples of whole trials) excludes 0.
Bins explain the order if T1 is ahead of the GRU on 5 ms bins. The future explains it if T1 with the
future is ahead of the better of the two K arms with the future. Otherwise the reversal stays unexplained by
these two and the text says so. T1 is not run on 5 ms bins: 120 tokens cost about
ten times as much per window.

### Results (2026-12-28)

Whole-trial holdout R², Apple M4 Pro, torch 2.16.0, one thread per fit. Raw numbers, with the per-bin scores:
[`poyo_order_holdout.json`](poyo_order_holdout.json).

| Model | Windows | Seeds 0, 1, 2 | Mean | − the same model on 600 ms of 50 ms bins [95% CI] |
|---|---|---|---|---|
| GRU (G0) | 600 ms, 50 ms bins | 0.9010, 0.9012, 0.9011 | 0.9011 | — |
| GRU (G0) | 600 ms, **5 ms bins** | 0.8724, 0.8782, 0.8764 | 0.8757 | −0.025 [−0.033, −0.019] |
| GRU (G0) | and 400 ms after the target | 0.8923, 0.8949, 0.8938 | 0.8937 | −0.007 [−0.014, −0.000] |
| GRU, 1.536 M samples (K) | 600 ms, 50 ms bins | 0.9018, 0.9008, 0.9035 | 0.9021 | — |
| K | and 400 ms after the target | 0.9020, 0.9010, 0.9013 | 0.9015 | −0.001 [−0.007, +0.006] |
| K, read at the target's step | and 400 ms after the target | 0.9194, 0.9203, 0.9184 | **0.9194** | +0.017 [+0.012, +0.022] |
| Transformer, tuned (T1) | 600 ms, 50 ms bins | 0.8943, 0.8946, 0.9026 | 0.8972 | — |
| T1 | and 400 ms after the target | 0.9121, 0.9103, 0.9092 | 0.9105 | +0.013 [+0.009, +0.018] |

| Transformer − GRU | Difference [95% CI] |
|---|---|
| Both on 50 ms bins, past only (T1 − K) | −0.005 [−0.010, −0.000] |
| GRU on 5 ms bins (T1 − G0) | **+0.021 [+0.015, +0.029]** |
| Both with the future, GRU read at the last step | +0.009 [+0.003, +0.015] |
| Both with the future, GRU read at the target's step | −0.009 [−0.013, −0.005] |

- **Bins: yes.** By the rule above they explain the order. A GRU takes one step per bin, so 5 ms bins mean 120 steps of
  almost empty input, and it has to carry what it learns through all of them.
- **Future: no**, but how the GRU is read matters. Read at the end of the window, 400 ms after its target, it gains
  nothing from the future and the Transformer passes it. Read at the target's step it gains more than the Transformer does.
- **The size of POYO's gap is not reproduced.** It is 0.058 there and 0.021 here. The other differences in the table above
  (units, search, augmentation, weighted loss) were not tested.
- The Transformer was not trained on 5 ms bins, so this does not show that it would cope with them. The 5 ms GRU keeps
  settings chosen on 50 ms bins, and with more tuning it might lose less.
- No val velocity was read, but some holdout windows reach into a val trial and so contain its spikes: 480, 376 and 344 of
  about 10,000 per seed, and 753, 663 and 594 with the added 400 ms. Scored without those windows, no difference
  above moves by more than 0.0003. The steps were still selected with them.
- The three holdout draws share 8 to 19 of their 172 trials, which the intervals treat as independent, so they are
  slightly too narrow. The 5 ms result is far from 0 and does not depend on that.

## A GRU of Cortex's size (2026-12-28)

Does C2's lead over the GRU come from its design, or from its size (2.90 M parameters against
0.50 M) and its training recipe? Script: `scripts/size_matched_gru.py`.

**Conclusion.** Not from its design. A plain three-layer GRU with C2's parameter count, trained on C2's sample budget,
scores 0.913 sliding and 0.918 per-bin on val against C2's 0.914 and 0.918. C2 − GRU is +0.0005 [−0.0026, +0.0037] sliding and
+0.0007 [−0.0023, +0.0036] per-bin. On MC_Maze_Large the two cannot be told apart either. C2's lead over the committed GRU is real,
but a plain GRU of its size gets the same lead.

The rules come next as they were written before the first fit, then the results.

### Question, arms and rules (written 2026-12-28 20:01 EST, before any fit)

**What this can show.** C2's rate path is a linear map of each bin's count vector plus a position
vector. That is the plain GRU's input layer, computed from events. A GRU given every extra of C2
is therefore almost the same network, and a tie there is expected and says little about size.
The informative arm is a plain stack of C2's size.

**Arms.** All read binned counts (12 bins of 50 ms), like the committed GRU (G0), and all run forward
in time only. All use C2's recipe unless an arm says otherwise: AdamW (weight decay 0.01, betas 0.9 and 0.95),
batch 128, 12,000 steps (1.536 M samples), 5 ms train stride, 100 warmup steps, cosine to 0, gradient
clip 1.0, 24 holdout evals, lr 3e-4, dropout 0.1, a loss at all 12 steps.

| Arm | Network | Params on MC_Maze | Search |
|---|---|---|---|
| `big` | plain stacked GRU, dropout between layers, linear readout; no residuals, LayerNorm or MLP | 2.89 M (C2: 2.90 M) | 16 settings, below |
| `small` | the same with hidden 214, 2 layers | 0.50 M (G0: 0.50 M) | none |
| `blocks` | a linear layer, C2's three residual GRU+MLP blocks (width 256), LayerNorm, linear readout; no position vector | 2.80 M | none |

`small` is not G0's own network. G0 is bidirectional, so a loss at every step would let a step read later
bins of its window. `small` is a one-way GRU of the same size instead, so it differs from G0
in direction and width as well as in recipe.

**Search for `big`**, seed 0, on the Apple GPU (MPS), at most 16 settings in two rounds:
- Round 1, 12 settings, dropout 0.1: 2, 3 or 4 layers (hidden 544, 425, 361) × lr 3e-4 or 1e-3 × a loss at
  the last step or at all 12.
- Round 2, 4 settings: the four best of round 1 with dropout 0.3.
- The two best of the 16 are trained on CPU, seeds 0, 1 and 2, 3 threads per fit. The better three-seed mean is `big`.

`small` and `blocks` are trained on CPU the same way.

**Selection** uses the whole-trial holdout R² only; the per-bin one is logged. Seed s trains and is
scored on holdout draw s. C2 and G0 are the committed models and are not retrained.

**Second recording.** The chosen `big`, frozen (same width, lr, dropout and loss), is trained from scratch on
MC_Maze_Large, seeds 0, 1 and 2, before any val score is read. C2, the GRU and the GRU with 1.536 M samples are
the fits already scored in "A second recording".

**Val** is read once, by one command, after every fit above and after the choice of `big` is written here.
Both protocols, both recordings, paired 95% intervals over 2,000 resamples of whole val trials: C2 minus each arm, and
each arm minus G0.

**Reading, fixed now.**
- If the interval of C2 − `big` on MC_Maze contains 0 in either protocol, or `big` is ahead, C2's lead is explained by size
  and training, and the README must say so.
- If C2 is ahead with an interval that excludes 0 in both, size and recipe do not explain all of the lead.
  `big` − G0 then says how much they do explain.
- `small` − G0 is the effect of the recipe (with the change of direction). C2 − `blocks` is expected to contain 0.
- MC_Maze_Large is reported beside it. If C2 − `big` contains 0 there, the README may not claim a lead over a GRU of
  equal size on both recordings.

### Screens and the finalists (written 2026-12-28 21:19 EST, before any finalist was trained on CPU)

Seed-0 holdout, MPS (Apple M4 Pro), torch 2.16.0. C2 seed 0 scores 0.9083 on this holdout, G0 0.9010.

| Layers × hidden | lr | Loss | Dropout | Round | Whole-trial R² | Per-bin (logged) | Selected step |
|---|---|---|---|---|---|---|---|
| 3 × 425 | 1e-3 | last step | 0.1 | 1 | 0.9143 | 0.9187 | 12,000 |
| 2 × 544 | 1e-3 | last step | 0.1 | 1 | 0.9120 | 0.9175 | 11,500 |
| 3 × 425 | 1e-3 | all 12 steps | 0.3 | 2 | 0.9114 | 0.9160 | 12,000 |
| 4 × 361 | 1e-3 | last step | 0.1 | 1 | 0.9113 | 0.9166 | 10,000 |
| 3 × 425 | 1e-3 | last step | 0.3 | 2 | 0.9109 | 0.9163 | 12,000 |
| 2 × 544 | 1e-3 | last step | 0.3 | 2 | 0.9108 | 0.9168 | 11,000 |
| 3 × 425 | 1e-3 | all 12 steps | 0.1 | 1 | 0.9101 | 0.9147 | 9,000 |
| 4 × 361 | 1e-3 | last step | 0.3 | 2 | 0.9081 | 0.9144 | 12,000 |
| 4 × 361 | 1e-3 | all 12 steps | 0.1 | 1 | 0.9068 | 0.9117 | 8,000 |
| 4 × 361 | 3e-4 | all 12 steps | 0.1 | 1 | 0.9061 | 0.9093 | 9,500 |
| 3 × 425 | 3e-4 | all 12 steps | 0.1 | 1 | 0.9039 | 0.9089 | 10,500 |
| 3 × 425 | 3e-4 | last step | 0.1 | 1 | 0.9023 | 0.9067 | 10,500 |
| 2 × 544 | 1e-3 | all 12 steps | 0.1 | 1 | 0.9016 | 0.9075 | 2,000 |
| 4 × 361 | 3e-4 | last step | 0.1 | 1 | 0.9010 | 0.9035 | 12,000 |
| 2 × 544 | 3e-4 | all 12 steps | 0.1 | 1 | 0.8994 | 0.9050 | 4,000 |
| 2 × 544 | 3e-4 | last step | 0.1 | 1 | 0.8994 | 0.9044 | 10,500 |

lr 1e-3 beats 3e-4 at every depth and loss. At lr 1e-3 and dropout 0.1 a loss at the last step beats one at all
12 steps, the choice C2 uses. Dropout 0.3 helps one of its four settings. The two best, 3 × 425 and 2 × 544, both at lr 1e-3 with a last-step
loss and dropout 0.1, go to CPU on seeds 0, 1 and 2.

### Three seeds and the choice of `big` (written 2026-12-28 22:31 EST, before any fit on MC_Maze_Large and before val was read)

Whole-trial holdout R², CPU (Apple M4 Pro), 3 threads per fit, torch 2.16.0. Holdouts are paired by seed. Raw numbers, with every
screen and eval curve: [`size_matched_gru_holdout.json`](size_matched_gru_holdout.json).

| Model | Params | Seeds 0, 1, 2 | Mean | C2 − model [95% CI] | Model − G0 [95% CI] | Per-bin (logged) | Selected step of 12,000 |
|---|---|---|---|---|---|---|---|
| C2 (committed) | 2.90 M | 0.9083, 0.9107, 0.9123 | 0.9104 | — | +0.0093 [+0.0040, +0.0144] | 0.9152 | — |
| G0 (committed) | 0.50 M | 0.9010, 0.9012, 0.9011 | 0.9011 | +0.0093 [+0.0040, +0.0144] | — | 0.9054 | — |
| **3 × 425 (`big`)** | 2.89 M | 0.9131, 0.9133, 0.9178 | 0.9147 | −0.0043 [−0.0088, −0.0001] | +0.0136 [+0.0090, +0.0183] | 0.9185 | 10,500, 9,000, 10,000 |
| 2 × 544 | 2.89 M | 0.9093, 0.9126, 0.9166 | 0.9128 | −0.0024 [−0.0073, +0.0019] | +0.0117 [+0.0073, +0.0164] | 0.9174 | 10,000, 10,500, 11,000 |
| `small` | 0.50 M | 0.8961, 0.9051, 0.9054 | 0.9022 | +0.0082 [+0.0044, +0.0121] | +0.0011 [−0.0037, +0.0059] | 0.9067 | 5,000, 12,000, 7,000 |
| `blocks` | 2.80 M | 0.9022, 0.9099, 0.9087 | 0.9070 | +0.0035 [−0.0004, +0.0074] | +0.0059 [−0.0001, +0.0113] | 0.9113 | 10,500, 10,500, 9,000 |

**`big` is the 3 × 425 stack** (lr 1e-3, loss at the last step, dropout 0.1), the better three-seed mean. It is
trained next on MC_Maze_Large with these settings. Then val is read once.

### Val on both recordings (read once, 2026-12-28 22:53 EST)

Mean of 3 seeds, Apple M4 Pro CPU, 3 threads, torch 2.16.0, 2,000 resamples of whole val trials. The committed C2 and GRU rows
reproduced their committed val scores to 1e-5. Raw numbers: [`size_matched_gru_val.json`](../size_matched_gru_val.json).

MC_Maze, 574 trials:

| Model | Params | Sliding (seeds 0, 1, 2) | Per-bin (seeds) | C2 − model, sliding | C2 − model, per-bin | Model − G0, sliding | Model − G0, per-bin |
|---|---|---|---|---|---|---|---|
| Cortex C2 | 2.90 M | 0.914 (0.9136, 0.9130, 0.9141) | 0.918 (0.9185, 0.9177, 0.9189) | — | — | +0.015 [+0.011, +0.019] | +0.015 [+0.011, +0.019] |
| **Plain GRU, 3 × 425 (`big`)** | 2.89 M | 0.913 (0.9124, 0.9140, 0.9128) | 0.918 (0.9182, 0.9180, 0.9168) | +0.000 [−0.003, +0.004] | +0.001 [−0.002, +0.004] | +0.014 [+0.011, +0.017] | +0.014 [+0.011, +0.017] |
| GRU with C2's blocks (`blocks`) | 2.80 M | 0.914 (0.9146, 0.9134, 0.9145) | 0.917 (0.9176, 0.9171, 0.9178) | −0.001 [−0.003, +0.002] | +0.001 [−0.001, +0.003] | +0.015 [+0.011, +0.019] | +0.014 [+0.011, +0.018] |
| One-way GRU, 2 × 214, C2's recipe (`small`) | 0.50 M | 0.907 (0.9060, 0.9064, 0.9084) | 0.912 (0.9122, 0.9116, 0.9130) | +0.007 [+0.004, +0.010] | +0.006 [+0.004, +0.009] | +0.008 [+0.004, +0.012] | +0.009 [+0.005, +0.012] |
| GRU, committed (G0) | 0.50 M | 0.899 (0.8972, 0.9022, 0.8975) | 0.903 (0.9021, 0.9055, 0.9027) | +0.015 [+0.011, +0.019] | +0.015 [+0.011, +0.019] | — | — |

MC_Maze_Large, 125 trials:

| Model | Params | Sliding (seeds 0, 1, 2) | Per-bin (seeds) | C2 − model, sliding | C2 − model, per-bin | Model − GRU-long, sliding | Model − GRU-long, per-bin |
|---|---|---|---|---|---|---|---|
| Cortex C2 | 2.90 M | 0.909 (0.9049, 0.9166, 0.9060) | 0.909 (0.9047, 0.9167, 0.9065) | — | — | +0.010 [+0.001, +0.020] | +0.009 [+0.002, +0.018] |
| **Plain GRU, 3 × 425 (`big`)** | 2.87 M | 0.912 (0.9132, 0.9105, 0.9111) | 0.908 (0.9095, 0.9047, 0.9092) | −0.002 [−0.011, +0.007] | +0.001 [−0.009, +0.013] | +0.012 [+0.002, +0.023] | +0.008 [−0.003, +0.018] |
| GRU, 1.536 M samples | 0.49 M | 0.899 (0.8964, 0.9031, 0.8982) | 0.900 (0.8998, 0.9041, 0.8960) | +0.010 [+0.001, +0.020] | +0.009 [+0.002, +0.018] | — | — |
| GRU, committed recipe | 0.49 M | 0.881 (0.8802, 0.8820, 0.8797) | 0.882 (0.8810, 0.8827, 0.8823) | +0.028 [+0.018, +0.041] | +0.027 [+0.017, +0.039] | — | — |

**By the registered reading, size and training explain C2's lead over the GRU.** C2 − `big` contains 0 in both protocols
on both recordings. What that shows is that C2's design is not needed for the lead. It does not split the lead into a
part for size and a part for training, because the arms differ in several things at once.

- On MC_Maze the interval is about ±0.003, so a real difference from the plain stack, either way, is unlikely to be larger than
  0.004. On Large it is about ±0.01, which only rules out a large one.
- A plain stack reaches C2's score without residual connections, LayerNorm, an MLP or a position vector. C2 − `blocks` also contains
  0, as expected of nearly the same network.
- A one-way GRU of G0's size on C2's recipe already gains +0.008 over G0. The searched stack of
  C2's size is about 0.006 higher still (0.9069 to 0.9131, no interval computed for this pair), but it also has another lr, loss and
  depth, so that step is not size alone.

### Limits

- `big` had 16 settings and C2 had 24. C2's three-block design was never tried at lr 1e-3, which was the better value for the plain stack at
  every depth, so this does not show the best score C2's design can reach.
- The two finalists were picked on seed 0's holdout, and the holdout put `big` ahead of C2 (−0.0043 [−0.0088, −0.0001]). Val
  does not confirm that, so `big` is level with C2, not better. The three holdout draws share 8 to 19 of their 172 trials, which
  the holdout intervals treat as independent, so they are slightly too narrow. The val intervals are not affected.
- `small` differs from G0 in direction and width as well as in recipe.
- C2 caps a neuron's count at 7 spikes per 50 ms bin and the GRUs do not.
- The intervals cover which trials were drawn, not which seeds were trained. Both recordings are the same monkey and task.

Reproduce with the commands at the top of `scripts/size_matched_gru.py`; `score` refuses to run twice into the same file.

## Beating a GRU of Cortex's size (2026-12-29)

A plain three-layer GRU of Cortex's size ties with it ([log](#a-gru-of-cortexs-size-2026-12-28)). Can any
idea from the literature or from similar projects put Cortex ahead? Scripts: `scripts/beat_gru.py`,
`scripts/fetch_other_days.py`.

### Where the ideas come from

| Idea | Seen in | What they report |
|---|---|---|
| Hide random neurons in training | [POYO and POSSM](https://github.com/neuro-galaxy/torch_brain) (`UnitDropout`), [BACT](https://arxiv.org/abs/2612.36515) | BACT on MC_Maze: R² falls by 1.3 to 2.1 points without it |
| Keep spike times inside a 50 ms step | [POSSM](https://proceedings.neurips.cc/paper_files/paper/2025/file/4a40f444c3b0e6486586dabd86fbede4-Paper-Conference.pdf), table 11 | 0.769 with spike times, 0.721 without, on one monkey's random-target task |
| Average several networks | [Brain-to-Text 2024](https://arxiv.org/abs/2412.17227), all three top entries | the largest gain of the competition |
| Learn from other recordings first | POSSM, table 1 | +0.6 points on other days of a known monkey, more where data is short |
| Learning rate 1e-3 | the plain GRU here | better than 3e-4 at every depth, and never tried on Cortex's three-block design |
| A running average of the weights | BACT, on two other datasets | not reported on its own |

### Rules (written 2026-12-29 09:38 EST, before any fit)

**Bench.** One script trains both backbones with the same loop, on the Apple GPU (MPS): `cortex` is C2 on
dense counts (with C2's committed weights it scores 0.90827 on the seed-0 holdout, as the model itself does), `gru` is
the plain 3 × 425 stack. Every idea is a switch that both have. Train windows keep one 5 ms bin of distance
from every trial they must not see, which closes the edge described in "Closing the trial edges".

**Selection.** Whole-trial holdout R², mean of seeds 0, 1 and 2, for every arm from the first round on; seed s trains and is
scored on holdout draw s. Per-bin R² is logged only. At most 24 Cortex settings, run in rounds, each written here
before it starts. The best one is **C3**. It may have at most 3.2 M parameters, has to take any set of neurons as
spike events, and is served like C2.

**The control.** Every extra that C3 uses is also given to the plain GRU, alone and together, with at most 12
settings. The best of those, or the plain GRU as it is if none is better, is **GRU+**.

**Val** is read once, by one command, after C3 and GRU+ are fixed and written here: both protocols, 2,000 resamples of whole
trials, C3 minus the committed plain GRU and C3 minus GRU+. The same goes for MC_Maze_Medium, a recording that no
model here has been scored on in this protocol, where the frozen recipes are trained from scratch.

**Reading, fixed now.**
- C3 minus the committed plain GRU excludes 0 in both protocols: Cortex is ahead of the GRU it tied with.
- C3 minus GRU+ also excludes 0 in both: the design is part of the reason. If it contains 0, the extras are the
  reason, and the README must say that a plain GRU gains as much from them.
- If C3 minus the committed plain GRU contains 0, the tie stands and nothing in the README changes except the count of settings.

**Limits known now.** MC_Maze's val trials have scored several earlier models of this repo. No setting was chosen on them, but they
are not untouched. Seeds share holdout trials (8 to 19 of 172 between two draws).

### Round 1 (registered 2026-12-29 09:38 EST)

C2 with one change each, and both references retrained on the bench.

| Arm | Changes from C2 |
|---|---|
| `gru` | the plain 3 × 425 stack: lr 1e-3, loss at the last step |
| `cortex` | none |
| `cortex-lr10` | lr 1e-3 |
| `cortex-lr10-last` | lr 1e-3, loss at the last step only |
| `cortex-units1` | 10% of the neurons hidden from each training window |
| `cortex-units3` | 30% hidden |
| `cortex-timing` | a spike keeps its 10 ms phase: one matrix per phase before the sum, starting as the identity |
| `cortex-ema` | a running average of the weights (decay 0.999) is scored |
| `cortex-four` | four stacks of width 128 in place of one of 256, the same parameter count; each has its own loss, and the answer is their mean |

### Round 1 results and round 2 (registered 2026-12-29 10:39 EST)

Whole-trial holdout R², mean of seeds 0, 1 and 2, MPS (Apple M4 Pro). Intervals resample whole trials, each seed's
holdout on its own.

| Arm | R² | Seeds 0, 1, 2 | − `gru` [95% CI] | Per-bin (logged) |
|---|---|---|---|---|
| `cortex-units3` | 0.9186 | 0.9162, 0.9218, 0.9178 | +0.0056 [+0.0016, +0.0098] | 0.9233 |
| `cortex-units1` | 0.9163 | 0.9147, 0.9182, 0.9159 | +0.0033 [−0.0008, +0.0072] | 0.9211 |
| `cortex-four` | 0.9145 | 0.9092, 0.9181, 0.9162 | +0.0015 [−0.0018, +0.0049] | 0.9187 |
| `cortex-ema` | 0.9130 | 0.9091, 0.9144, 0.9155 | +0.0000 [−0.0040, +0.0037] | 0.9171 |
| `gru` | 0.9130 | 0.9136, 0.9108, 0.9146 | — | 0.9176 |
| `cortex-lr10` | 0.9111 | 0.9098, 0.9061, 0.9173 | −0.0019 [−0.0061, +0.0021] | 0.9147 |
| `cortex-timing` | 0.9108 | 0.9083, 0.9123, 0.9119 | −0.0022 [−0.0063, +0.0017] | 0.9138 |
| `cortex` | 0.9102 | 0.9083, 0.9105, 0.9118 | −0.0028 [−0.0072, +0.0012] | 0.9143 |
| `cortex-lr10-last` | 0.9009 | 0.9024, 0.8992, 0.9012 | −0.0121 [−0.0158, −0.0084] | 0.9053 |

Hiding neurons helps on every seed, and 30% helps more than 10%. Four small stacks beat `cortex` on all three seeds, by less. Spike
times inside a step do not help by themselves: that arm peaks at half its training. The GRU's learning
rate makes no clear difference to Cortex, and with a loss at the last step only it is worse. Round 2 builds on 30% hidden (`cortex-units3`) and starts the control:

| Arm | Changes from C2, or from the plain GRU | Why |
|---|---|---|
| `cortex-units5` | 50% hidden | more of what helped |
| `cortex-units3-four` | 30% hidden, four stacks of width 128 | the two best changes; each stack hides its own neurons |
| `cortex-units3-ema` | 30% hidden, running average | |
| `cortex-units3-timing` | 30% hidden, 10 ms phases | its early peak looked like overfitting |
| `cortex-units3-long` | 30% hidden, 24,000 steps | a harder task may need longer |
| `cortex-units3-days` | 30% hidden, after 24,000 steps on four earlier days | 5.2 M labelled bins against 0.9 M |
| `gru-units1`, `gru-units3` | 10% and 30% hidden | control |
| `gru-units3-days` | 30% hidden, after the same earlier days | control |

The earlier days are 2009-09-12, -16, -18 and -23 from [DANDI 000070](https://dandiarchive.org/dandiset/000070): the same monkey and
task, two weeks to two days before MC_Maze, 8,682 successful trials. They hold threshold crossings of 192 electrodes, not
sorted neurons, so no input is shared: a model trained on them keeps everything but its per-neuron weights and learns
those from MC_Maze's train trials. For the plain GRU these are the input weights of its first layer.

### Round 2 results and round 3 (registered 2026-12-29 12:15 EST)

| Arm | R² | Seeds 0, 1, 2 | − `gru` [95% CI] | Per-bin (logged) |
|---|---|---|---|---|
| `cortex-units3-long` | 0.9210 | 0.9194, 0.9232, 0.9205 | +0.0080 [+0.0036, +0.0127] | 0.9256 |
| `gru-units3` | 0.9193 | 0.9208, 0.9187, 0.9184 | +0.0063 [+0.0026, +0.0102] | 0.9242 |
| `cortex-units3-days` | 0.9191 | 0.9168, 0.9218, 0.9188 | +0.0061 [+0.0018, +0.0106] | 0.9242 |
| `cortex-units3-timing` | 0.9190 | 0.9178, 0.9221, 0.9171 | +0.0060 [+0.0020, +0.0101] | 0.9237 |
| `gru-units1` | 0.9181 | 0.9179, 0.9173, 0.9192 | +0.0051 [+0.0024, +0.0080] | 0.9234 |
| `cortex-units3-ema` | 0.9180 | 0.9157, 0.9213, 0.9169 | +0.0050 [+0.0009, +0.0094] | 0.9229 |
| `cortex-units3-four` | 0.9143 | 0.9110, 0.9175, 0.9144 | +0.0013 [−0.0027, +0.0054] | 0.9189 |
| `cortex-units5` | 0.9112 | 0.9100, 0.9132, 0.9102 | −0.0018 [−0.0065, +0.0031] | 0.9166 |
| `gru-units3-days` | 0.9106 | 0.9116, 0.9113, 0.9089 | −0.0024 [−0.0066, +0.0019] | 0.9159 |

- **Hiding neurons helps the plain GRU too**, by 0.006 against 0.008 for Cortex. So far the two backbones are level at equal treatment.
- Twice the training helps Cortex a little more, and the best step is near the end, so the GRU gets the same.
- **The earlier days do nothing for Cortex on all of MC_Maze and hurt the plain GRU** (0.9193 to 0.9106).
- Averaging the saved holdout predictions of two arms with the same seed: Cortex and the GRU (`cortex-units3-long`, `gru-units3`)
  0.9247, two GRUs (`gru-units3`, `gru-units1`) 0.9225, two Cortexes (`cortex-units3-long`, `cortex-units3-timing`) 0.9231. The errors
  of the two backbones correlate a little less (0.89) than those of two of one kind (0.91 and 0.92). That average is twice the size, so
  round 3 tests whether one network can learn it.

| Arm | Changes from C2, or from the plain GRU | Why |
|---|---|---|
| `cortex-units3-long-days` | 30% hidden, 24,000 steps, after the earlier days | |
| `cortex-units3-taught` | 30% hidden; half of the target is the mean answer of `cortex-units3-long`, `cortex-units3-timing` and `gru-units3` | one network that learns from the mix |
| `cortex-units3-long-taught` | the same with 24,000 steps | |
| `gru-units3-long`, `gru-units3-taught` | the same for the plain GRU | control |
| `gru-units3-days-lr3` | earlier days, lr 3e-4 | the earlier days may only have hurt the GRU because 1e-3 is a high rate for weights already trained |
| `gru-units3-days-every` | that with a loss at all 12 steps | |

Teachers only see the train trials of their own seed.

### How many reaches does a new day need? (registered 2026-12-29 12:15 EST)

An implant has to be recalibrated on new days, so the useful question for the earlier days is how well a decoder does with few
labelled reaches. MC_Maze is the new day. Its first 50, 100, 200 or 400 labelled train trials (drawn with the seed; larger draws hold the
smaller ones) are all a model gets, against 1,549 in the other tables.

- **Arms:** `cortex-units3` and `gru-units3` from scratch, `gru` as published, `cortex-units3-days`, and three ways to give the plain GRU
  the earlier days: `gru-units3-days`, `gru-units3-days-lr3`, `gru-units3-days-every`.
- **Training:** 6,000 steps for every arm and size. The last step is kept, since a new day has no trials to spare for choosing one. The
  score is the whole-trial R² on all 172 holdout trials of the seed, seeds 0, 1 and 2.
- **Reading.** At each size, `cortex-units3-days` is compared with the best of the five GRU arms at that size on the same trials, which favours the
  GRU. If the interval excludes 0 at two sizes or more, it goes to val: once on MC_Maze, and once on MC_Maze_Medium (2009-09-29), where every
  arm is trained on the same numbers of trials with nothing changed. The README may claim an advantage only for sizes where it holds on both.
- **Known simplification.** Velocity is scaled by the mean and spread of all train trials, for every arm.

### Round 3 and few-reach results (holdout), and what they still need (registered 2026-12-29 15:42 EST)

All train trials:

| Arm | R² | Seeds 0, 1, 2 | − `gru` [95% CI] | Per-bin (logged) |
|---|---|---|---|---|
| `gru-units3-days-every` | 0.9222 | 0.9181, 0.9265, 0.9221 | +0.0092 [+0.0050, +0.0135] | 0.9272 |
| `cortex-units3-long-days` | 0.9216 | 0.9209, 0.9236, 0.9203 | +0.0086 [+0.0041, +0.0131] | 0.9259 |
| `cortex-units3-long-taught` | 0.9198 | 0.9185, 0.9215, 0.9194 | +0.0068 [+0.0024, +0.0114] | 0.9248 |
| `gru-units3-long` | 0.9181 | 0.9166, 0.9167, 0.9211 | +0.0051 [+0.0011, +0.0094] | 0.9219 |
| `gru-units3-taught` | 0.9181 | 0.9188, 0.9157, 0.9198 | +0.0051 [+0.0007, +0.0095] | 0.9229 |
| `gru-units3-days-lr3` | 0.9172 | 0.9171, 0.9177, 0.9166 | +0.0041 [+0.0001, +0.0081] | 0.9220 |
| `cortex-units3-taught` | 0.9161 | 0.9138, 0.9188, 0.9157 | +0.0031 [−0.0013, +0.0075] | 0.9211 |

The earlier days had hurt the plain GRU because of its recipe: with a loss at every step they help it. With the best recipe tried so
far for each, the two backbones are level on all of MC_Maze, `cortex-units3-long-days` (24,000 steps) − `gru-units3-days-every` (12,000) −0.0006 [−0.0031, +0.0018]. Learning from the
mix of teachers does not help either of them.

Few labelled reaches, 6,000 steps, whole-trial R² on the holdout:

| Arm | 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| `cortex-units3` | **0.782** | **0.843** | **0.881** | 0.898 |
| `cortex-units3-days` | 0.766 | 0.842 | 0.876 | 0.899 |
| `gru-units3-days-every` | 0.748 | 0.833 | 0.878 | **0.902** |
| `gru-units3-days` | 0.719 | 0.819 | 0.864 | 0.889 |
| `gru` | 0.712 | 0.815 | 0.858 | 0.887 |
| `gru-units3` | 0.694 | 0.823 | 0.873 | 0.900 |
| `gru-units3-days-lr3` | 0.688 | 0.822 | 0.871 | 0.893 |
| `cortex-units3-days` − best GRU [95% CI] | +0.017 [+0.006, +0.029] | +0.009 [+0.002, +0.015] | −0.001 [−0.007, +0.004] | −0.003 [−0.007, +0.002] |

The registered comparison excludes 0 at 50 and 100 reaches, so it goes to val. Two things have to be settled first.

- **The earlier days are not the reason.** Cortex from scratch does as well as or better than Cortex with them.
- **The control is incomplete.** Cortex has a loss at every step. No plain GRU from scratch had one, and the arm that did, with the earlier days, was
  the best GRU. A smaller GRU may also suit few reaches better.

So these are added, prompted by the results above. They use up the control's 12 settings.

| Arm | Changes from C2, or from the plain GRU | Why |
|---|---|---|
| `gru-units3-every` | 30% hidden, lr 3e-4, a loss at all 12 steps | control, also with few reaches |
| `gru-units3-every-lr10` | the same at lr 1e-3 | control, also with few reaches |
| `gru-units3-long-days-every` | the best GRU with 24,000 steps | control |
| `gru-small-units3-every` | 2 × 214, 0.50 M parameters | control with few reaches only; not of Cortex's size |
| `cortex-units3-attend` | each step also reads its active neurons by attention, with a query that depends on the population's sum | POSSM reads single spikes this way |
| `cortex-units3-mixed` | a Cortex stack of width 180 beside a plain stack of width 295, each with its own loss; the answer is their mean | the two backbones' errors differ most |

### The few-reach lead with a complete control, and a repeat with new draws (registered 2026-12-30 19:01 EST)

The added controls with few reaches, same training and scoring as above:

| Arm | 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| `gru-units3-every` | 0.763 | 0.839 | 0.879 | **0.903** |
| `gru-units3-every-lr10` | 0.712 | 0.829 | 0.870 | 0.902 |
| `gru-small-units3-every` | 0.731 | 0.821 | 0.870 | 0.892 |
| `cortex-units3-days` − `gru-units3-every` [95% CI] | +0.003 [−0.009, +0.015] | +0.003 [−0.004, +0.010] | −0.002 [−0.007, +0.003] | −0.003 [−0.007, +0.000] |
| `cortex-units3` − `gru-units3-every` [95% CI] | +0.019 [+0.009, +0.030] | +0.004 [−0.002, +0.010] | +0.003 [−0.001, +0.007] | −0.004 [−0.008, −0.001] |

**The registered advantage is gone.** The control lacked a plain GRU from scratch with a loss at every step, and with few reaches that one
does better than the one that starts from the earlier days. What is left is Cortex from scratch at 50 reaches,
a comparison that was not registered, and there the GRU wins one draw of three (−0.008, +0.018, +0.048). The intervals above
resample holdout trials only, so they leave out how much the 50 reaches themselves matter.

So that one comparison is repeated on 20 draws that nothing above has used:

- **Arms:** `cortex-units3` and `gru-units3-every`, 50 reaches, 6,000 steps, seeds 3 to 22. Seed s draws the reaches, the holdout and the
  starting weights, the same draw for both arms. Command: `scripts/beat_gru.py stage fifty`.
- **Interval:** 2,000 resamples of the 20 draws, and of whole holdout trials inside each.
- **Reading.** If the interval of the mean difference is above 0, the same 20 pairs go to val once, and once more to MC_Maze_Medium, trained from
  scratch there. The README may claim an advantage only if it holds on both. If it contains 0, there is no advantage with
  few reaches, and the README says so if it mentions the test at all. No further draws are added either way.

Round 4 is finished as registered. A restart of the laptop cut it off, and its fits now run one at a time, with their memory
logged. Predictions are made 256 windows at a time, not 2,048, which changes no result beyond rounding.

### Round 4, the repeat with 50 reaches, and what goes to val (registered 2026-12-30 21:59 EST)

| Arm | R² | Seeds 0, 1, 2 | − `gru` [95% CI] | Per-bin (logged) |
|---|---|---|---|---|
| `gru-units3-long-days-every` | 0.9226 | 0.9187, 0.9251, 0.9240 | +0.0096 [+0.0048, +0.0145] | 0.9279 |
| `gru-units3-every` | 0.9213 | 0.9161, 0.9247, 0.9230 | +0.0083 [+0.0040, +0.0126] | 0.9253 |
| `cortex-units3-mixed` | 0.9201 | 0.9164, 0.9230, 0.9210 | +0.0071 [+0.0032, +0.0113] | 0.9244 |
| `gru-units3-every-lr10` | 0.9201 | 0.9167, 0.9228, 0.9206 | +0.0070 [+0.0022, +0.0118] | 0.9251 |
| `cortex-units3-attend` | 0.9183 | 0.9154, 0.9221, 0.9174 | +0.0053 [+0.0014, +0.0093] | 0.9233 |

Neither new design helps: reading the neurons by attention is level with the plain sum (`cortex-units3`, 0.9186), and the two stacks side by side
stay below `cortex-units3-long`. That is 19 Cortex settings and 11 for the plain GRU, counting the two references, plus the small GRU that
was only tried with few reaches. The search ends here.

- **C3** is `cortex-units3-long-days`, the best Cortex (0.9216). **GRU+** is `gru-units3-long-days-every`, the best plain GRU (0.9226). C3 − GRU+ on the
  holdout is −0.0010 [−0.0039, +0.0018].
- **50 reaches, 20 new draws:** Cortex 0.765, the plain GRU 0.755, difference **+0.010 [+0.001, +0.020]**, Cortex ahead on 14 draws of 20. The interval is above 0,
  so by the rule above the same pairs go to val on MC_Maze and on MC_Maze_Medium. The first three draws had shown +0.019.

Val is read once by `scripts/eval_beat_gru.py val`: C3 − the committed plain GRU, C3 − GRU+, GRU+ − the committed plain GRU, and the 50-reach
difference. On MC_Maze_Medium all recipes are trained from scratch there without any change, and the bench's `gru` stands in for the
committed one. It is a small recording (250 trials in all, against 2,295), so its intervals will be wide.

### Val on two recordings (read once, 2026-12-31)

`scripts/eval_beat_gru.py val`, raw numbers in [`beat_gru_val.json`](../beat_gru_val.json). R² is the mean of 3 seeds. The committed plain GRU reproduces
its published 0.913 and 0.918.

| MC_Maze, 574 trials | Sliding windows | Every 5 ms bin |
|---|---|---|
| C3 (`cortex-units3-long-days`) | 0.925 | 0.929 |
| GRU+ (`gru-units3-long-days-every`) | 0.927 | 0.929 |
| Committed plain GRU | 0.913 | 0.918 |
| C3 − committed plain GRU [95% CI] | +0.012 [+0.009, +0.015] | +0.011 [+0.008, +0.014] |
| **C3 − GRU+** [95% CI] | −0.002 [−0.004, +0.000] | −0.001 [−0.003, +0.001] |
| GRU+ − committed plain GRU [95% CI] | +0.014 [+0.010, +0.017] | +0.012 [+0.008, +0.015] |

| MC_Maze_Medium, 62 trials, trained from scratch | Sliding windows | Every 5 ms bin |
|---|---|---|
| C3 | 0.827 | 0.828 |
| GRU+ | 0.846 | 0.849 |
| `gru` (bench) | 0.800 | 0.806 |
| C3 − `gru` [95% CI] | +0.027 [−0.007, +0.064] | +0.022 [−0.013, +0.059] |
| **C3 − GRU+** [95% CI] | −0.019 [−0.032, −0.005] | −0.022 [−0.038, −0.006] |

| 50 reaches, 20 draws, sliding | Cortex | Plain GRU | Difference [95% CI] | Cortex ahead |
|---|---|---|---|---|
| MC_Maze | 0.773 | 0.761 | +0.012 [+0.006, +0.019] | 18 of 20 |
| MC_Maze_Medium | 0.750 | 0.743 | +0.007 [−0.009, +0.024] | 13 of 20 |

Read by the rules above:

- **C3 is ahead of the plain GRU that Cortex tied with**, in both protocols on MC_Maze. On MC_Maze_Medium the interval contains 0.
- **No advantage of the design shows.** A plain GRU with the same training gains as much on MC_Maze, and on the small recording it is ahead of C3.
- **No claim about few reaches.** The lead holds on MC_Maze and not on MC_Maze_Medium, where the interval contains 0. The networks learned
  from 50 reaches, but the scale of the velocity came from all train trials, so a real first day would be a little harder.

C3 replaces C2 as the Cortex that is served, because it is more accurate at the same size and with the same calculations.

**Limits found in review, after val was read.** The networks never trained on a bin of a val trial (checked bin by bin on all three
recordings). The holdout windows that chose them can look back over the end of the trial before, and 344 to 480 of about 10,100 per seed
reach into the spikes, not the velocity, of a val trial. Without those windows the best eight scores rise by 0.0001 to 0.0002 and the same C3 and GRU+
win. The holdout intervals above are for exploring: the step kept in each fit was chosen on the same trials, and the three draws
share some. The val comparison has neither problem.

### Two reports on C3 (registered 2026-12-31 00:46 EST)

Nothing is chosen from either.

- **MC_Maze_Large**, the recording the README quotes for every other model: C3 and GRU+ trained from scratch, seeds 0 to 2, and scored
  on its 125 val trials next to C2 and the committed plain GRU.
- **Lost electrodes**: C3, GRU+, C2, the 0.5 M GRU and the tuned Transformer, with the 20 orders of silent electrodes of
  [the first report](../lost_electrodes.md), whose numbers the last three must reproduce. Hiding neurons in training was
  that report's open question. C3 − GRU+ says whether the design adds anything.

| MC_Maze_Large, 125 val trials | Sliding windows | Every 5 ms bin |
|---|---|---|
| C3 | 0.923 | 0.921 |
| GRU+ | 0.923 | 0.923 |
| C2 | 0.909 | 0.909 |
| Committed plain GRU | 0.912 | 0.908 |
| C3 − GRU+ [95% CI] | +0.000 [−0.004, +0.004] | −0.002 [−0.006, +0.002] |
| C3 − committed plain GRU [95% CI] | +0.011 [+0.001, +0.022] | +0.013 [+0.002, +0.026] |

The gain over the earlier models holds on this recording and the tie with GRU+ does too. C2 and the committed plain GRU
reproduce their published scores. Raw numbers: [`beat_gru_large.json`](../beat_gru_large.json).

| Electrodes silent, sliding val R² | 0% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| C3 | 0.925 | 0.918 | 0.906 | 0.881 | 0.660 |
| GRU+ | 0.927 | 0.920 | 0.910 | 0.890 | 0.694 |
| C2 | 0.914 | 0.889 | 0.846 | 0.764 | 0.475 |
| C3 − GRU+ [95% CI] | −0.002 [−0.004, +0.000] | −0.003 [−0.005, −0.001] | −0.005 [−0.007, −0.002] | −0.009 [−0.012, −0.006] | −0.034 [−0.045, −0.024] |

C3 loses far less than C2 did. Hiding neurons is the change aimed at this, but C3 differs from C2 in three ways and they were not tested apart
here. The plain GRU keeps slightly more at every share from
5% on ([report](../lost_electrodes_cortex.md)). C2, the 0.5 M GRU and the Transformer reproduce the first report on
all 20 orders.

## Selected recipe (since 2026-12-14: e20)

Cortex-XS cut to 32 latents and 2 self-attention layers (2.44 M params), one
readout per velocity dimension, 50 ms tokens, 1,000 steps with 100 warmup,
holdout selection every 250 steps. It is `make train-xs SEED={0,1,2}`, about
two minutes per seed on a 4-core CPU, and reproduces e20 exactly.

Why it replaced e6: it has the best holdout R² of any recipe (0.744 vs
0.719), which is the selection rule. On val it is level with e6, 0.702 ±
0.007 vs 0.705 ± 0.019 (the difference is well inside e6's seed spread), with
a third of the seed spread, half the parameters and about 6.5× less training
time (115 s per run against e6's median of 753 s).
It does not close the gap to the GRU.

Checkpoints `../cortex_xs_l32l2_tok50_seed{0,1,2}_final.pt` (9.8 MB each) are
stored with git-lfs (`make checkpoints` fetches them) and scored officially in
`../trial_aligned_causal.md`: 0.7069, 0.7077, 0.6927. INT8 on seed 0:
weight-only 0.7071 and W8A8 0.7072 vs bf16 0.7067, in 3.7 MB
(`../../quantization/results_causal_xs_l32l2_tok50.md`).

**Training loop (2026-12-19).** `scripts/train_benchmark.py` now trains through
the FSDP loop (`cortex.training.train.run_training_loop`) instead of its own
copy. Checked on one machine (Apple M4 Pro, torch 2.16, CPU, 10 threads): e20
seed 0 before and after the change gives the same loss log, eval log, selected
step and checkpoint, bit for bit. That machine does not reproduce the committed
e20 log itself (val 0.7039 at the selected step vs 0.7069; the logs differ from
step 100), with the old code or the new: the committed runs came from a 4-core
x86_64 CPU, and floating-point results depend on the CPU and thread count. A
two-process `torchrun` run (FSDP2 over gloo) trains, selects on the holdout and
writes a checkpoint that loads into a bare model.

**Same code, other CPUs (2026-12-19).** e20 seed 0, retrained with the same code
and torch 2.16 on GitHub-hosted x86_64 runners (`.github/workflows/repro.yml`):

| Machine | Threads | Selected step | Holdout-selected val R² |
|---|---|---|---|
| Committed run (4-core x86_64 container) | — | 500 | 0.7069 |
| Apple M4 Pro | 10 | 500 | 0.7039 |
| Intel Xeon Platinum 8370C (GitHub runner) | 2 | 500 | 0.7325 |
| AMD EPYC 9V74 (GitHub runner) | 2 | 500 | 0.7165 |
| AMD EPYC 9V45 (GitHub runner) | 2 | 500 | 0.7165 |

No machine reproduces the committed log bit for bit; every log first differs at
step 100. The selected step is the same everywhere, but val R² spans 0.704 to
0.733 from floating-point differences alone. That spread is as large as the
Cortex − GRU gap (−0.022), and it is one more reason to judge models by seeds
and paired intervals, not single runs. Exact reproduction holds only on the
same CPU and thread count (checked on the M4 Pro, above).

The previous recipe (e6, the full XS preset, 2,000 steps) stays in the repo
because the profiling, streaming-cache and quantization reports were measured
on it: `../cortex_xs_tok50_seed{0,1,2}_final.pt` (19 MB each, val 0.7095,
0.6803, 0.7254; INT8 in `../../quantization/results_causal_xs_tok50.md`).
Cortex-S, `../cortex_s_tok50_seed0_final.pt` (99 MB), scores 0.631.
