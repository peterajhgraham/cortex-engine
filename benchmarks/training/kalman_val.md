# Kalman filter (MC_Maze val)

Measured 2026-12-28 21:00 EST on **cpu (Apple M4 Pro, 4 threads)** (torch 2.16.0, 4 threads).
Script: `scripts/eval_kalman.py`; raw numbers: `kalman_val.json`. Rules, registered before
the first fit: [experiments/README.md](experiments/README.md#a-kalman-filter-2026-12-28-cpu).

The linear-Gaussian decoder of Wu et al. (2006), fitted in closed form on all train trials. The state is the
hand's kinematics (v velocity, p position, a acceleration), the observation the spike counts of one step.

- **Kalman filter, 600 ms** starts from the training prior at the start of each 600 ms window and is read at its last step. It
  sees exactly the spikes the other models see, for the same targets.
- **Kalman filter, from the trial's start** is the same fit run once per trial from 600 ms before the trial begins. **It has more
  history than every other row**, so it is not a like-for-like comparison.

## Val, scored once

574 trials, 33,650 sliding windows, 80,360 per-bin windows. Differences are paired, with 95% intervals over
2,000 resamples of whole trials. The Kalman and Wiener rows are single closed-form fits, the others means of 3 seeds.
The committed rows reproduce `rate_path_val.json` exactly (checked by the script).

| Model | Sliding R² | Per-bin R² | Kalman filter, 600 ms − model, sliding | Kalman filter, 600 ms − model, per-bin |
|---|---|---|---|---|
| Kalman filter, 600 ms | 0.471 | 0.612 | — | — |
| Kalman filter, from the trial's start | 0.470 | 0.612 | +0.001 [+0.001, +0.002] | -0.000 [-0.000, +0.000] |
| Wiener, 12×50 ms history | 0.572 | 0.697 | -0.101 [-0.108, -0.094] | -0.084 [-0.091, -0.078] |
| GRU | 0.899 | 0.903 | -0.428 [-0.440, -0.416] | -0.291 [-0.302, -0.280] |
| Cortex, rate path (2.90 M) | 0.914 | 0.918 | -0.442 [-0.456, -0.430] | -0.306 [-0.318, -0.295] |

| Model | Kalman filter, from the trial's start − model, sliding | Kalman filter, from the trial's start − model, per-bin |
|---|---|---|
| Wiener, 12×50 ms history | -0.103 [-0.109, -0.096] | -0.084 [-0.091, -0.078] |
| GRU | -0.429 [-0.442, -0.417] | -0.291 [-0.302, -0.280] |
| Cortex, rate path (2.90 M) | -0.444 [-0.457, -0.431] | -0.306 [-0.318, -0.295] |

## Choice of the setting, on the holdout

Mean R² of holdout draws 0, 1 and 2 (10% of the train trials each). The first score column decides, the others are
logged. 18 settings; the chosen one is bold. The last two were added after the choice, because it fell on the
longest step tried. They could not be chosen.

| Stage | Setting | 600 ms, sliding | 600 ms, per-bin | From the trial's start, sliding | From the trial's start, per-bin |
|---|---|---|---|---|---|
| 1 | v, 20 ms, lag 0, raw, shrink 0 | -0.0412 | 0.2275 | -0.0337 | 0.2308 |
| 1 | vp, 20 ms, lag 0, raw, shrink 0 | 0.0016 | 0.2779 | -0.0156 | 0.2840 |
| 1 | vpa, 20 ms, lag 0, raw, shrink 0 | 0.3360 | 0.4554 | 0.3341 | 0.4549 |
| 1 | v, 50 ms, lag 0, raw, shrink 0 | 0.1992 | 0.3581 | 0.1993 | 0.3582 |
| 1 | vp, 50 ms, lag 0, raw, shrink 0 | 0.2148 | 0.3832 | 0.2054 | 0.3838 |
| 1 | vpa, 50 ms, lag 0, raw, shrink 0 | 0.3642 | 0.4766 | 0.3632 | 0.4762 |
| 1 | v, 100 ms, lag 0, raw, shrink 0 | 0.3152 | 0.4390 | 0.3152 | 0.4390 |
| 1 | vp, 100 ms, lag 0, raw, shrink 0 | 0.3210 | 0.4500 | 0.3164 | 0.4496 |
| 1 | vpa, 100 ms, lag 0, raw, shrink 0 | 0.3706 | 0.4805 | 0.3694 | 0.4801 |
| 2 | **vpa, 100 ms, lag 100, raw, shrink 0** | 0.4748 | 0.6138 | 0.4731 | 0.6137 |
| 2 | vpa, 100 ms, lag 200, raw, shrink 0 | 0.4627 | 0.6099 | 0.4591 | 0.6097 |
| 3 | vpa, 100 ms, lag 100, raw, shrink 0.5 | 0.4652 | 0.6017 | 0.4630 | 0.6014 |
| 3 | vpa, 100 ms, lag 100, raw, shrink 1 | 0.3432 | 0.5248 | 0.3385 | 0.5226 |
| 3 | vpa, 100 ms, lag 100, sqrt, shrink 0 | 0.4284 | 0.5851 | 0.4266 | 0.5849 |
| 3 | vpa, 100 ms, lag 100, sqrt, shrink 0.5 | 0.4184 | 0.5722 | 0.4161 | 0.5718 |
| 3 | vpa, 100 ms, lag 100, sqrt, shrink 1 | 0.2884 | 0.4938 | 0.2829 | 0.4911 |
| logged | vpa, 150 ms, lag 150, raw, shrink 0 | 0.4737 | 0.6104 | 0.4714 | 0.6102 |
| logged | vpa, 200 ms, lag 200, raw, shrink 0 | 0.4439 | 0.5799 | 0.4402 | 0.5793 |
