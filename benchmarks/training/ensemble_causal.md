# Seed ensembles (MC_Maze, causal protocol)

Measured 2026-12-14 on cpu. Raw numbers: `ensemble_causal.json`.

Each model's val predictions are averaged over its 3 seeds and the average is
scored once. Per-seed R² reproduce `trial_aligned_causal.json` exactly
(checked by the script), so the averaged predictions are the committed models'.
Reproduce: `python scripts/eval_ensemble.py` with the arguments in its docstring.

| Model (50 ms input bins) | Mean of seeds (± std) | Ensemble of 3 | Gain | Ensemble minus GRU ensemble, 95% CI |
|---|---|---|---|---|
| Cortex-XS (2.44 M, selected) | 0.7024 ± 0.0069 | **0.7330** | +0.0306 | -0.0358 to +0.0202 |
| Cortex-XS (4.83 M) | 0.7050 ± 0.0187 | **0.7492** | +0.0442 | -0.0163 to +0.0322 |
| GRU | 0.7247 ± 0.0065 | **0.7407** | +0.0161 | reference |
| Transformer | 0.7109 ± 0.0116 | **0.7408** | +0.0298 | -0.0195 to +0.0198 |

Intervals: paired bootstrap over the 574 val trials (2000 resamples): every model is scored on the same resampled
trials, so trial difficulty cancels. They cover val-set sampling only; seed
sampling (which 3 seeds) is not in them.
