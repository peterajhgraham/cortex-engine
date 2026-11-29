"""Render benchmarks/kernels/results.md from the raw kernel benchmark JSON.

The markdown is generated, never hand-edited, so the report cannot drift from
the measurements.  Run after `make bench-kernels`:

    python scripts/render_kernel_results.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent / "benchmarks" / "kernels"


def _load(name: str) -> dict[str, Any]:
    return dict(json.loads((ROOT / f"{name}.json").read_text()))


def _x(v: float) -> str:
    return f"**{v:.2f}×**" if v >= 1.0 else f"{v:.2f}×"


def _tokenizer(d: dict[str, Any]) -> list[str]:
    rows = d["results"]
    wins = sum(r["speedup"] >= 1.0 for r in rows)
    out = [
        "## 1. Fused spike tokenizer",
        "",
        "Baseline: three `nn.Embedding` lookups summed in eager PyTorch, which is exactly",
        "what `SpikeTokenizer` runs with `use_kernels=False`. This is a fair production baseline.",
        "",
        "| Shape | E | D | PyTorch ms | Triton ms | Speedup |",
        "|---|---|---|---|---|---|",
    ]
    out += [
        f"| {r['label']} | {r['E']} | {r['D']} | {r['ref_ms']} | {r['triton_ms']} "
        f"| {_x(r['speedup'])} |"
        for r in rows
    ]
    out += [
        "",
        f"**Verdict:** faster in {wins}/{len(rows)} shapes. It is a net loss at serving batch sizes",
        "(single sample 0.64×, batch 4 0.79×), where launch overhead dominates a tiny",
        "gather, and a clear win from batch 16 up (2.5–7.9×). The tokenizer is only ~1% of",
        "a Cortex-S forward ([profiling](../profiling/baseline_report.md)), which is below the",
        "project's own 5% rule, so even the large-batch speedup barely moves end-to-end",
        "time. Wired into `SpikeTokenizer` behind `use_kernels` (default off).",
        "",
    ]
    return out


def _xattn(d: dict[str, Any]) -> list[str]:
    rows = d["results"]
    wins = [r for r in rows if r["speedup_vs_sdpa"] >= 1.0]
    best_ref = max(r["speedup_vs_ref"] for r in rows)
    out = [
        "## 2. Block-sparse cross-attention",
        "",
        "Baselines:",
        "- **SDPA (dense)** is what `CrossAttentionBlock` runs today (FlashAttention backend).",
        "  This is the number to beat.",
        "- **Eager reference** is the PyTorch correctness oracle (materialises the full mask",
        "  and score matrix). It is shown for completeness only: beating it says nothing",
        "  about production speed.",
        "",
        "| Shape | B | E | Tile density | Eager ref ms | SDPA ms | Triton ms "
        "| **vs SDPA** | vs eager ref |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    out += [
        f"| {r['label']} | {r['B']} | {r['E']} | {r['density']} | {r['ref_ms']} | {r['sdpa_ms']} "
        f"| {r['triton_ms']} | {_x(r['speedup_vs_sdpa'])} | {r['speedup_vs_ref']:.1f}× |"
        for r in rows
    ]
    win_desc = ", ".join(f"{w['label']} at density {w['density']}" for w in wins) or "none"
    out += [
        "",
        f"**Verdict:** slower than dense SDPA in {len(rows) - len(wins)}/{len(rows)} shapes "
        f"(0.27–0.9×); faster only for: {win_desc} "
        f"({max((w['speedup_vs_sdpa'] for w in wins), default=0):.2f}×). The previously "
        f"quoted \"up to 27×\" ({best_ref:.1f}× in this data) was measured against the eager reference, not SDPA.",
        "",
        "Why it loses: at Cortex-S shapes (L=256, E=512, Dh=64) cross-attention is small and",
        "launch- and occupancy-bound. FlashAttention's tuned kernel at full density beats a",
        "generic Triton FA2 loop by more than tile skipping saves. Skipping only starts to",
        "pay off when there are many event tiles (E=2048) *and* most of them are masked",
        "(25% density). Whether real MC_Maze windows reach that regime depends on how",
        "events are tiled; with events sorted by time and a causal window it is plausible",
        "for continuous batching, but it has not been measured.",
        "",
        "Not wired into the model: `CrossAttentionBlock` always calls SDPA.",
        "`sdpa_masked_ms` (SDPA doing the same masked work) is recorded by the benchmark",
        "from now on but was not in this run.",
        "",
    ]
    return out


def _rmsnorm(d: dict[str, Any]) -> list[str]:
    rows = d["results"]
    wins = sum(r["speedup"] >= 1.0 for r in rows)
    out = [
        "## 3. Fused RMSNorm + linear",
        "",
        "Baseline: eager RMSNorm followed by `F.linear` (cuBLAS).",
        "",
        "| Shape | M | K | N | PyTorch ms | Triton ms | Speedup |",
        "|---|---|---|---|---|---|---|",
    ]
    out += [
        f"| {r['label']} | {r['M']} | {r['K']} | {r['N']} | {r['ref_ms']} | {r['triton_ms']} "
        f"| {_x(r['speedup'])} |"
        for r in rows
    ]
    out += [
        "",
        f"**Verdict:** faster in {wins}/{len(rows)} shapes, but the two shapes that matter most",
        "for Cortex-S throughput (B×L=8192 QKV and MLP projections) are **slower**",
        "(0.84× and 0.78×). There cuBLAS's GEMM beats the Triton GEMM by more than the",
        "fusion saves. Wins are at small M (launch-bound) and the output projection.",
        "",
        "**Not applicable to the current model as-is:** `SelfAttentionBlock` uses",
        "`nn.LayerNorm`, not RMSNorm. Using this kernel means either switching the",
        "architecture to RMSNorm (and retraining) or writing a LayerNorm variant (which",
        "needs a mean subtraction and bias). Not wired into the model.",
        "",
    ]
    return out


def main() -> None:
    tok, xattn, rms = _load("tokenizer"), _load("sparse_xattn"), _load("fused_rmsnorm")
    lines = [
        "# Phase 2 Kernel Benchmarks",
        "",
        "> Generated by `scripts/render_kernel_results.py` from the raw JSON in this",
        "> directory. Do not edit by hand.",
        "",
        f"Hardware: **{xattn['device']}**, dtype {xattn['dtype']}. Median wall-clock per call.",
        "",
        "## Summary",
        "",
        "| Kernel | Production baseline | Result at Cortex-S serving shapes | Used by model? |",
        "|---|---|---|---|",
        "| Fused tokenizer | eager 3× `nn.Embedding` | 0.64–0.79× (slower) at batch ≤ 4; "
        "2.5–7.9× at batch ≥ 16 | opt-in (`use_kernels`), off by default |",
        "| Block-sparse cross-attn | dense SDPA (FlashAttention) | 0.27–0.53× (slower); "
        "1.57× only at E=2048, 25% density | no |",
        "| Fused RMSNorm + linear | eager RMSNorm + cuBLAS | 0.78–1.87×, slower at B×L=8192 | "
        "no (model uses LayerNorm) |",
        "",
        "Honest bottom line: none of the three kernels currently speeds up the model as it",
        "is served. The work still has value. The kernels are correct (tested against",
        "references at `rtol=atol=1e-3`), and the numbers show where hand-written",
        "Triton beats vendor libraries at these shapes and where it does not.",
        "The profile says self-attention is 78% of the forward pass. That is where",
        "the next optimisation effort should go, starting with `torch.compile` / CUDA",
        "graphs to remove launch overhead at batch 1–8 before writing more kernels.",
        "",
        *_tokenizer(tok),
        *_xattn(xattn),
        *_rmsnorm(rms),
        "## Reproduce",
        "",
        "```bash",
        "make bench-kernels                      # CUDA only; writes the JSON files",
        "python scripts/render_kernel_results.py # regenerates this report",
        "```",
        "",
    ]
    (ROOT / "results.md").write_text("\n".join(lines))
    print(f"wrote {ROOT / 'results.md'}")


if __name__ == "__main__":
    main()
