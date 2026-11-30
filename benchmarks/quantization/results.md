# INT8 Quantization: Cortex-S on real MC_Maze trials

Measured 2026-11-29 on x86_64 CPU. Checkpoint `cortex_s_final.pt` (git 5150c7a), protocol {'window_ms': 600, 'target_offset_ms': 0, 'post_target_ms': 500}.
Calibration: 256 train trials. Evaluation: 574 val trials.
Quantized 34/35 `nn.Linear` layers (embeddings and norms stay fp32).

| Mode | Val R² | Δ R² vs bf16 | Relative Δ | Weight + buffer memory |
|---|---|---|---|---|
| fp32 | 0.5972 | +0.0000 | +0.00% | 99.2 MB |
| bf16 (autocast) | 0.5972 | +0.0000 | +0.00% | 49.6 MB |
| INT8 weight-only | 0.5973 | +0.0000 | +0.01% | 27.8 MB |
| INT8 W8A8 (fake-quant) | 0.5973 | +0.0001 | +0.02% | 27.8 MB |

bf16 memory is computed (half of fp32), not measured: autocast keeps fp32 master
weights. Weight-only INT8 dequantizes to fp32 on every forward pass, so it saves
storage but not peak memory or time. W8A8 is simulated (fake-quant) to measure the
accuracy a true INT8 GEMM would have; it gives no speedup on its own.

Reproduce:

```bash
python scripts/eval_quantization.py --checkpoint cortex_s_final.pt --legacy-acausal
```
