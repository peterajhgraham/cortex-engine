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

## Second sweep: averaging, size, learning rate, schedule (2026-12-06)

Starting point: e6_tok50 (holdout 0.719, val 0.705 ± 0.019 over 3 seeds). The
training curves showed val peaking near step 1,000 and decaying after, and a
seed std almost three times the GRU's. Each row is 3 seeds (0, 1, 2), 50 ms
tokens, everything else as e6. Flags: `--ema-decay`, `--num-latents`,
`--num-layers`, `--lr`, `--max-steps`, `--holdout-frac` (all opt-in; the
defaults reproduce e6 exactly, checked on seed 0 at every eval step).

| Run | Change vs e6 | Params | Holdout R² (selects) | Val R² | CPU s/run |
|---|---|---|---|---|---|
| e6_tok50 | none | 4.83 M | 0.719 | 0.705 ± 0.019 | ~1,000 |
| e12_ema999 | weight EMA, decay 0.999 | 4.83 M | 0.621 | 0.627 ± 0.062 | 750 |
| e13_lat32 | 32 latents (from 128) | 4.80 M | 0.722 | 0.701 ± 0.007 | 258 |
| e14_lat32l2 | 32 latents, 2 layers (from 5) | 2.44 M | 0.726 | 0.702 ± 0.016 | 166 |
| e15_lr1e4 | lr 1e-4 | 4.83 M | 0.706 | 0.687 ± 0.017 | 673 |
| e16_lr1e3 | lr 1e-3 | 4.83 M | 0.684 | 0.653 ± 0.021 | 798 |
| **e17_lat32l2_s1000** | **e14, 1,000 steps (warmup 100)** | **2.44 M** | **0.728** | **0.704 ± 0.007** | **90** |
| e18_lat32l2_s1500 | e14, 1,500 steps (warmup 150) | 2.44 M | 0.727 | 0.693 ± 0.008 | 122 |
| e19_refit_all | e17 refit on all 1,721 train trials, last step kept | 2.44 M | — | 0.674 ± 0.065 | 78 |

None of it closes the gap to the GRU (0.725 ± 0.007). What it does show:

- **Smaller is as good.** A quarter of the latents and two of five layers
  lose nothing (holdout 0.726 vs 0.719). With the cosine schedule cut to the
  step where val used to peak, e17 has the best holdout of any recipe, val
  equal to e6 (0.704 vs 0.705) at a third of e6's seed std, half the
  parameters and about 11× less CPU training time. By the selection rule it
  is the new holdout winner; it is not yet the shipped recipe (that needs
  retrained checkpoints and the official eval in `../trial_aligned_causal.md`).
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

## Selected recipe

Cortex-XS, 50 ms tokens, no extra regularisation:
`python scripts/train_benchmark.py --model xs --token-bin-ms 50 --seed {0,1,2}`.
Checkpoints `../cortex_xs_tok50_seed{0,1,2}_final.pt` (19 MB each) and
`../cortex_s_tok50_seed0_final.pt` (99 MB) are stored with git-lfs: after
cloning, `make checkpoints` fetches them (SHA-256 is the LFS object id). They are
scored officially in `../trial_aligned_causal.md`. INT8 on seed 0:
weight-only 0.7096 and W8A8 0.7100 vs bf16 0.7096
(`../../quantization/results_causal_xs_tok50.md`).
