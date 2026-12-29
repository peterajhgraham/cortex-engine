"""Draw decoded hand paths beside the real ones, from benchmarks/training/hand_paths.json.

    make figures

Five val reaches, at fixed ranks of the distance between the two paths, best to worst.
Every number comes from the JSON (scripts/eval_hand_paths.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON = ROOT / "benchmarks" / "training" / "hand_paths.json"
DEFAULT_OUT = ROOT / "docs" / "figures" / "hand_paths.png"
REAL, DECODED = "#191919", "#f47230"  # DECODED is Cortex's colour in the results chart
TEXT, TEXT_2 = "#191919", "#666666"
SCALE_BAR_MM = 50


def title(percentile: int) -> str:
    if percentile == 50:
        return "Typical reach"
    if percentile < 50:
        return f"Better than {100 - percentile} of 100"
    return f"Worse than {percentile} of 100"


def render(d: dict[str, Any], out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    drawn = d["drawn"]
    fig, axes = plt.subplots(1, len(drawn), figsize=(10, 3.3), dpi=150)
    fig.patch.set_facecolor("white")
    pairs = [(np.array(t["real_mm"]), np.array(t["decoded_mm"])) for t in drawn]
    # One scale for every panel, so distances compare.
    span = max(np.ptp(np.concatenate(p), axis=0).max() for p in pairs) * 1.12
    for ax, t, (real, decoded) in zip(axes, drawn, pairs, strict=True):
        ax.plot(*real.T, color=REAL, lw=2.2, label="real", zorder=2, solid_capstyle="round")
        ax.plot(*decoded.T, color=DECODED, lw=2.2, label="decoded", zorder=3)
        ax.plot(0, 0, "o", ms=6, mfc="white", mec=REAL, mew=1.5, zorder=4)
        for path, color in ((real, REAL), (decoded, DECODED)):
            ax.plot(*path[-1], "o", ms=6, color=color, zorder=5)
        both = np.concatenate([real, decoded])
        x, y = (both.min(axis=0) + both.max(axis=0)) / 2
        ax.set_xlim(x - span / 2, x + span / 2)
        ax.set_ylim(y - span / 2, y + span / 2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title(t["percentile"]), fontsize=10, color=TEXT, pad=8)
        ax.text(
            0.5,
            -0.02,
            f"{t['mean_gap_mm']:.0f} mm apart on average",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color=TEXT_2,
        )
    left = axes[0]
    x0, y0 = left.get_xlim()[0] + span * 0.03, left.get_ylim()[0] + span * 0.03
    left.plot([x0, x0 + SCALE_BAR_MM], [y0, y0], color=TEXT_2, lw=2)
    left.text(x0, y0 + span * 0.03, f"{SCALE_BAR_MM} mm", fontsize=8, color=TEXT_2, va="bottom")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=10)
    fig.text(
        0.012,
        0.955,
        "Hand paths decoded from spikes alone",
        fontsize=13,
        weight="bold",
        color=TEXT,
        va="center",
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.78, bottom=0.09, wspace=0.04)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, default=DEFAULT_JSON)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    render(json.loads(args.json.read_text()), args.out)


if __name__ == "__main__":
    main()
