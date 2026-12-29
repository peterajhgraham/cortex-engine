# INT8 Quantization: Cortex on real MC_Maze trials

Measured 2026-12-28 on cpu (Apple M4 Pro, 4 threads). Checkpoint `benchmarks/training/sliding/cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed0_final.pt`, protocol {'protocol': 'sliding_window', 'window_ms': 600, 'stride_ms': 50, 'bin_size_ms': 5, 'token_bin_ms': 50, 'holdout_frac': 0.1, 'seed': 0, 'train_stride_ms': 5, 'train_step_targets': True}.
Calibration: 256 train windows. Evaluation: 33650 val windows.
Quantized 7/7 `nn.Linear` layers, 54% of the parameters (embeddings, norms and GRU layers stay fp32).

| Mode | Val R² | Δ R² vs bf16 | Relative Δ | Weight + buffer memory |
|---|---|---|---|---|
| fp32 | 0.9136 | -0.0000 | -0.00% | 11.6 MB |
| bf16 (autocast) | 0.9137 | +0.0000 | +0.00% | 5.8 MB |
| INT8 weight-only | 0.9136 | -0.0001 | -0.01% | 6.9 MB |
| INT8 W8A8 (fake-quant) | 0.9134 | -0.0003 | -0.03% | 6.9 MB |
| INT8 W8A8 (int8 GEMM) | 0.9134 | -0.0003 | -0.03% | 6.9 MB |

bf16 memory is computed (half of fp32), not measured: autocast keeps fp32 master
weights. Weight-only INT8 dequantizes to fp32 on every forward pass, so it saves
storage but not peak memory or time. W8A8 is simulated (fake-quant) to measure the
accuracy a true INT8 GEMM would have; it gives no speedup on its own.
The int8 GEMM row runs the same W8A8 numerics as a real int8 x int8 -> int32
matmul (`torch._int_mm`); per layer it differs from fake-quant only by float
rounding, which can flip an activation's int8 rounding in a later layer.

Reproduce:

```bash
python scripts/eval_quantization.py --checkpoint benchmarks/training/sliding/cortex_xs_gru3_dense_lr3_drop1_tok50_stride5_sliding_seed0_final.pt --out benchmarks/quantization/results_rate_path.md --int8-gemm
```
