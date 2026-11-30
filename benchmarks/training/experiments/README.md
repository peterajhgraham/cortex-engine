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
- **Masked-spike pretraining, first attempt.** Loss sat at the marginal
  entropy. Root cause was an architecture bug, not the objective: the head
  had no query residual, so its output could not depend on the queried neuron
  (fixed in the commit that adds the residual; see the pretraining section of
  `../results.md` for the rerun).
