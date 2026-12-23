"""scripts/bench_int8_gemm.py: a tiny CPU run writes both reports with every mode."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from tests.unit._scripts import load_script


def test_cpu_smoke_run_writes_reports(tmp_path: Path) -> None:
    script = load_script("bench_int8_gemm")
    out = tmp_path / "int8_gemm.md"
    torch.manual_seed(0)
    script.main(
        [
            "--device=cpu",
            "--models=xs",
            "--whole-model=xs",
            "--batch-sizes",
            "1",
            "3",
            "--events=8",
            "--warmup=0",
            "--repeats=1",
            "--min-repeat-ms=0",
            f"--out={out}",
        ]
    )
    report = json.loads(out.with_suffix(".json").read_text())
    assert report["device"].startswith("cpu (") and report["torch"] == torch.__version__
    modes = set(script.MODES)
    assert [r["batch"] for r in report["whole_model"]] == [1, 3]
    assert {(r["model"], r["batch"]) for r in report["per_forward"]} == {
        ("Cortex-XS", 1),
        ("Cortex-XS", 3),
    }
    # every linear call of the forward is covered: 1 cross-attn block x 3 + 5 blocks x 4 + head 3
    for batch in (1, 3):
        rows = [r for r in report["layers"] if r["batch"] == batch]
        assert sum(r["calls_per_forward"] for r in rows) == 3 + 5 * 4 + 3
    for r in report["layers"]:
        assert set(r["ms"]) == modes and all(t > 0 for t in r["ms"].values())
        assert (
            r["weight_bytes"]["int8_gemm"] < r["weight_bytes"]["bf16"] < r["weight_bytes"]["fp32"]
        )
        # per layer the int8 GEMM differs from fake-quant by float rounding only
        assert r["gemm_vs_fake_max_abs"] <= 1e-5 * max(r["fake_max_abs"], 1.0)
    whole = report["whole_model"][0]
    assert set(whole["ms"]) == modes
    assert whole["weight_bytes"]["int8_gemm"] == whole["weight_bytes"]["w8a8_fake"]
    md = out.read_text()
    assert report["device"] in md and "W8A8 int8 GEMM" in md
