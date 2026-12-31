# Lost electrodes (MC_Maze val)

> This is the first report. "Cortex C2" is Cortex before 2026-12-31. The current one, trained with neurons hidden at random,
> is in [lost_electrodes_cortex.md](lost_electrodes_cortex.md).

Measured 2026-12-28 22:01 EST on **cpu (Apple M4 Pro, 4 threads)** (torch 2.16.0, 1 thread per model).
Script: `scripts/eval_lost_electrodes.py`; raw numbers and every list of silent electrodes:
`lost_electrodes.json`. Rules, registered before the first run:
[experiments/README.md](experiments/README.md#lost-electrodes-2026-12-28-cpu).

Whole electrodes go silent and no model is retrained or told. The 137 units sit on 80 electrodes.
Cortex gets no events from a silent electrode, the other models zero counts. 20 random
orders of the electrodes, the same for every model and seed; within an order the losses add up.
Sliding windows: 33,650 val windows of 574 trials. With nothing silent every model reproduces
its committed val R² exactly (checked by the script).

| Electrodes silent | Number | Units silent, mean |
|---|---|---|
| 0% | 0 | 0.0 (0%) |
| 5% | 4 | 7.7 (6%) |
| 10% | 8 | 14.4 (11%) |
| 20% | 16 | 28.1 (21%) |
| 30% | 24 | 41.9 (31%) |
| 50% | 40 | 69.0 (50%) |

## Val R² (mean of draws and seeds, ± SD over draws)

| Model | 0% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Cortex C2 | 0.914 | 0.903 ± 0.006 | 0.889 ± 0.013 | 0.846 ± 0.032 | 0.764 ± 0.065 | 0.475 ± 0.164 |
| GRU | 0.899 | 0.887 ± 0.008 | 0.871 ± 0.015 | 0.829 ± 0.041 | 0.765 ± 0.065 | 0.527 ± 0.171 |
| Transformer, tuned | 0.895 | 0.882 ± 0.009 | 0.862 ± 0.020 | 0.799 ± 0.052 | 0.697 ± 0.087 | 0.366 ± 0.162 |
| Cortex C1 | 0.892 | 0.875 ± 0.009 | 0.855 ± 0.017 | 0.810 ± 0.032 | 0.744 ± 0.060 | 0.551 ± 0.133 |
| Wiener filter | 0.572 | 0.552 ± 0.013 | 0.527 ± 0.031 | 0.479 ± 0.040 | 0.430 ± 0.044 | 0.335 ± 0.063 |
| Kalman filter | 0.471 | 0.451 ± 0.017 | 0.425 ± 0.036 | 0.383 ± 0.048 | 0.332 ± 0.062 | 0.265 ± 0.067 |

Each training seed, mean of draws:

| Model | 0% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| Cortex C2 | 0.914, 0.913, 0.914 | 0.904, 0.903, 0.903 | 0.890, 0.889, 0.887 | 0.847, 0.848, 0.843 | 0.764, 0.771, 0.758 | 0.468, 0.483, 0.475 |
| GRU | 0.897, 0.902, 0.898 | 0.885, 0.890, 0.886 | 0.867, 0.873, 0.871 | 0.826, 0.830, 0.829 | 0.765, 0.761, 0.769 | 0.533, 0.516, 0.533 |
| Transformer, tuned | 0.896, 0.894, 0.895 | 0.884, 0.880, 0.881 | 0.865, 0.859, 0.861 | 0.801, 0.799, 0.796 | 0.692, 0.703, 0.694 | 0.332, 0.370, 0.396 |
| Cortex C1 | 0.890, 0.893, 0.892 | 0.873, 0.878, 0.876 | 0.851, 0.859, 0.856 | 0.805, 0.818, 0.807 | 0.732, 0.757, 0.742 | 0.529, 0.561, 0.564 |

Lowest of the 20 draws:

| Model | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| Cortex C2 | 0.888 | 0.853 | 0.764 | 0.587 | 0.031 |
| GRU | 0.866 | 0.836 | 0.708 | 0.613 | 0.053 |
| Transformer, tuned | 0.853 | 0.827 | 0.681 | 0.489 | 0.010 |
| Cortex C1 | 0.853 | 0.815 | 0.729 | 0.641 | 0.168 |
| Wiener filter | 0.511 | 0.456 | 0.381 | 0.311 | 0.192 |
| Kalman filter | 0.394 | 0.344 | 0.244 | 0.169 | 0.150 |

## Cortex C2 − model

95% intervals from 2,000 resamples that draw whole trials and, independently, the 20 orders. They do not
cover the training seeds.

| Model | 0% | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|---|
| GRU | +0.015 [+0.011, +0.019] | +0.016 [+0.013, +0.021] | +0.018 [+0.013, +0.023] | +0.018 [+0.009, +0.026] | -0.001 [-0.011, +0.010] | -0.052 [-0.077, -0.027] |
| Transformer, tuned | +0.019 [+0.015, +0.022] | +0.022 [+0.018, +0.026] | +0.027 [+0.021, +0.033] | +0.047 [+0.036, +0.061] | +0.068 [+0.053, +0.083] | +0.109 [+0.080, +0.138] |
| Cortex C1 | +0.022 [+0.018, +0.026] | +0.028 [+0.024, +0.032] | +0.033 [+0.028, +0.039] | +0.036 [+0.027, +0.045] | +0.021 [+0.005, +0.038] | -0.076 [-0.110, -0.042] |
| Wiener filter | +0.341 [+0.330, +0.353] | +0.351 [+0.340, +0.363] | +0.362 [+0.349, +0.376] | +0.368 [+0.352, +0.383] | +0.335 [+0.310, +0.356] | +0.141 [+0.085, +0.192] |
| Kalman filter | +0.442 [+0.430, +0.456] | +0.453 [+0.440, +0.467] | +0.463 [+0.447, +0.481] | +0.463 [+0.443, +0.483] | +0.432 [+0.400, +0.459] | +0.211 [+0.151, +0.264] |

## Change of that lead from nothing silent

Below 0: Cortex C2 falls faster than the model. Above 0: it falls slower.

| Model | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| GRU | +0.002 [+0.000, +0.003] | +0.004 [+0.000, +0.007] | +0.003 [-0.005, +0.011] | -0.015 [-0.025, -0.006] | -0.066 [-0.092, -0.042] |
| Transformer, tuned | +0.003 [+0.001, +0.006] | +0.008 [+0.004, +0.013] | +0.029 [+0.018, +0.041] | +0.049 [+0.034, +0.065] | +0.091 [+0.061, +0.119] |
| Cortex C1 | +0.006 [+0.004, +0.008] | +0.011 [+0.007, +0.015] | +0.014 [+0.006, +0.022] | -0.001 [-0.017, +0.016] | -0.098 [-0.132, -0.064] |
| Wiener filter | +0.010 [+0.006, +0.015] | +0.021 [+0.012, +0.030] | +0.026 [+0.013, +0.040] | -0.007 [-0.031, +0.013] | -0.200 [-0.257, -0.150] |
| Kalman filter | +0.010 [+0.005, +0.017] | +0.021 [+0.010, +0.034] | +0.021 [+0.001, +0.039] | -0.010 [-0.041, +0.016] | -0.232 [-0.292, -0.179] |

## Share of its own R² each model keeps

| Model | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| Cortex C2 | 99% | 97% | 93% | 84% | 52% |
| GRU | 99% | 97% | 92% | 85% | 59% |
| Transformer, tuned | 99% | 96% | 89% | 78% | 41% |
| Cortex C1 | 98% | 96% | 91% | 83% | 62% |
| Wiener filter | 96% | 92% | 84% | 75% | 58% |
| Kalman filter | 96% | 90% | 81% | 71% | 56% |
