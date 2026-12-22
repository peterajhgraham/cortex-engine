# INT8 Quantization: Cortex-XS on real MC_Maze trials

Measured 2026-12-21 on cpu (Apple M4 Pro, 4 threads). Checkpoint `benchmarks/training/cortex_xs_tok50_seed0_final.pt`, protocol {'window_ms': 600, 'target_offset_ms': 0, 'post_target_ms': 0, 'token_bin_ms': 50, 'causal': True}.
Calibration: 256 train trials. Evaluation: 574 val trials.
Quantized 26/26 `nn.Linear` layers (embeddings and norms stay fp32).

| Mode | Val R² | Δ R² vs bf16 | Relative Δ | Weight + buffer memory |
|---|---|---|---|---|
| fp32 | 0.7095 | -0.0001 | -0.01% | 19.3 MB |
| bf16 (autocast) | 0.7096 | +0.0000 | +0.00% | 9.7 MB |
| INT8 weight-only | 0.7096 | +0.0001 | +0.01% | 6.2 MB |
| INT8 W8A8 (fake-quant) | 0.7100 | +0.0004 | +0.06% | 6.2 MB |

bf16 memory is computed (half of fp32), not measured: autocast keeps fp32 master
weights. Weight-only INT8 dequantizes to fp32 on every forward pass, so it saves
storage but not peak memory or time. W8A8 is simulated (fake-quant) to measure the
accuracy a true INT8 GEMM would have; it gives no speedup on its own.

Reproduce:

```bash
python scripts/eval_quantization.py --checkpoint benchmarks/training/cortex_xs_tok50_seed0_final.pt --out benchmarks/quantization/results_causal_xs_tok50.md
```
