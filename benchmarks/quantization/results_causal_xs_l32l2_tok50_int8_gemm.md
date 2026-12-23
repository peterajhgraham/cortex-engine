# INT8 Quantization: Cortex-XS on real MC_Maze trials

Measured 2026-12-23 on cpu (Apple M4 Pro, 10 threads). Checkpoint `benchmarks/training/cortex_xs_l32l2_tok50_seed0_final.pt`, protocol {'window_ms': 600, 'target_offset_ms': 0, 'post_target_ms': 0, 'token_bin_ms': 50, 'causal': True}.
Calibration: 256 train trials. Evaluation: 574 val trials.
Quantized 13/13 `nn.Linear` layers (embeddings and norms stay fp32).

| Mode | Val R² | Δ R² vs bf16 | Relative Δ | Weight + buffer memory |
|---|---|---|---|---|
| fp32 | 0.7069 | +0.0002 | +0.03% | 9.8 MB |
| bf16 (autocast) | 0.7067 | +0.0000 | +0.00% | 4.9 MB |
| INT8 weight-only | 0.7071 | +0.0004 | +0.06% | 3.7 MB |
| INT8 W8A8 (fake-quant) | 0.7072 | +0.0005 | +0.07% | 3.7 MB |
| INT8 W8A8 (int8 GEMM) | 0.7072 | +0.0005 | +0.07% | 3.7 MB |

bf16 memory is computed (half of fp32), not measured: autocast keeps fp32 master
weights. Weight-only INT8 dequantizes to fp32 on every forward pass, so it saves
storage but not peak memory or time. W8A8 is simulated (fake-quant) to measure the
accuracy a true INT8 GEMM would have; it gives no speedup on its own.
The int8 GEMM row runs the same W8A8 numerics as a real int8 x int8 -> int32
matmul (`torch._int_mm`); per layer it differs from fake-quant only by float
rounding, which can flip an activation's int8 rounding in a later layer.

Reproduce:

```bash
python scripts/eval_quantization.py --checkpoint benchmarks/training/cortex_xs_l32l2_tok50_seed0_final.pt --out benchmarks/quantization/results_causal_xs_l32l2_tok50_int8_gemm.md --int8-gemm
```
