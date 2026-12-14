# Overfitting experiments (causal protocol, MC_Maze)

Goal: close the gap between Cortex and the baselines (Wiener 0.671, GRU 0.704,
Transformer 0.700 val R²) without touching val during model selection.

All runs: `scripts/train_benchmark.py --device cpu`, 600 ms causal window,
target = hand velocity at movement onset, 2,000 steps, batch 32, lr 3e-4.
10% of the training trials (split by trial) are held out; the checkpoint with
the best **holdout** R² is kept and only then scored on val (574 trials). Each
`*_train.json` here holds the full config, loss curve and eval log.

## Results (Cortex-XS, 4.83 M params)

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
  objective is meant to pay off across sessions, which this repo does not
  have yet.

## Multi-session pretraining, Tier A (2026-12)

Design: [`docs/multi_session_pretraining.md`](../../../docs/multi_session_pretraining.md).
Pretraining mix: the five NLB sessions with hand or finger velocity (MC_Maze,
MC_Maze L/M/S, MC_RTT; 412 units in total). MC_Maze val and test trials and the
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
| A2′ | A2 without MC_Maze; 500 steps fitting MC_Maze's new neuron rows first | 0.685 ± 0.011 (0.689 / 0.670 / 0.695) | 0.705 |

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
- Tier A is small: the four extra sessions add ~64 k windows from 275 units,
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
| All labels, 3 seeds | 0.695 ± 0.023 | 0.685 ± 0.011 | 0.651 ± 0.016 |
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
not used to choose.

| Setting | Holdout R² (picks) | Val R² | Per-seed val |
|---|---|---|---|
| Default (A0 rerun) | 0.692 | **0.695 ± 0.023** | 0.690 / 0.669 / 0.726 |
| lr 1e-4 | **0.699 ± 0.049** | 0.673 ± 0.025 | 0.700 / 0.669 / 0.651 |
| lr 1e-3 | 0.667 ± 0.080 | 0.662 ± 0.046 | 0.706 / 0.614 / 0.665 |
| 4,000 steps | 0.667 ± 0.040 | 0.666 ± 0.008 | 0.662 / 0.662 / 0.675 |
| 32 latents | 0.678 ± 0.044 | 0.677 ± 0.014 | 0.682 / 0.662 / 0.688 |
| 64 latents | 0.686 ± 0.050 | 0.664 ± 0.006 | 0.660 / 0.671 / 0.662 |
| 3 layers | 0.685 ± 0.048 | 0.682 ± 0.026 | 0.684 / 0.655 / 0.708 |

**Verdict: not adopted; the default stays.** The holdout pick (lr 1e-4) is
0.007 above the default, far inside its seed spread (0.049), and its val score
is lower. No setting beats the default on val. The holdout is 172 trials and
swings by ±0.05 between seeds, so it cannot separate settings this close.
Results: `../sweep_tok50/cortex_xs_sweep_{setting}_seed{0,1,2}_train.json`.
Because Cortex did not improve, the GRU did not get a matching tuning pass.

## Selected recipe

Cortex-XS, 50 ms tokens, no extra regularisation:
`python scripts/train_benchmark.py --model xs --token-bin-ms 50 --seed {0,1,2}`.
Checkpoints `../cortex_xs_tok50_seed{0,1,2}_final.pt` (19 MB each) and
`../cortex_s_tok50_seed0_final.pt` (99 MB) are stored with git-lfs: after
cloning, `make checkpoints` fetches them (SHA-256 is the LFS object id). They are
scored officially in `../trial_aligned_causal.md`. INT8 on seed 0:
weight-only 0.7096 and W8A8 0.7100 vs bf16 0.7096
(`../../quantization/results_causal_xs_tok50.md`).
