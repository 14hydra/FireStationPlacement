#!/usr/bin/env python3
"""Promote beyond-average (over-6-min) figure into the final board pack as fig 24.

Reads frozen placement/beyond_average artifacts; restyles to match final pack.
Not a pass mark — appendix / interview distribution check (docs/results.md §5.9).

Run:  PYTHONPATH=src .venv/bin/python scripts/plot_beyond_average_final.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "figures" / "placement" / "beyond_average"
FIN = ROOT / "data" / "figures" / "final"
SRC_PNG = SRC / "beyond_average.png"

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": SURF,
    "axes.facecolor": SURF,
    "savefig.facecolor": SURF,
})


def redraw() -> Path:
    stats = pd.read_csv(SRC / "stats.csv")
    # Focus: today vs rule_b_target_10 under three scorers, target boroughs + London over-6-min share
    focus_layouts = ["today (recorded)", "rule_b_target_10"]
    groups = ["5 target boroughs", "London"]
    scorers = [("lgbm", "LightGBM"), ("road", "Road"), ("kolesar", "Kolesar")]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=False)
    for ax, group in zip(axes, groups):
        today = stats[(stats["layout"] == "today (recorded)") & (stats["group"] == group)].iloc[0]
        x = np.arange(len(scorers))
        ax.axhline(float(today["over_6min_pct"]), color=MUTED, lw=1.4, ls=(0, (4, 3)), label="Today (recorded)")
        vals = []
        for sc, _ in scorers:
            row = stats[(stats["layout"] == "rule_b_target_10") & (stats["scorer"] == sc) & (stats["group"] == group)]
            vals.append(float(row.iloc[0]["over_6min_pct"]) if len(row) else np.nan)
        bars = ax.bar(x, vals, color=BLUE, edgecolor=SURF, linewidth=2, label="Rule B Move-10")
        for b, v, t in zip(bars, vals, [float(today["over_6min_pct"])] * len(vals)):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%\n({v - t:+.1f})",
                    ha="center", va="bottom", fontsize=9, color=INK2)
        ax.set_xticks(x, [n for _, n in scorers])
        ax.set_title(group, loc="left", color=INK)
        ax.set_ylabel("Share of calls with first engine > 6 min (%)")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="upper right", fontsize=9)

    fig.suptitle(
        "Beyond the average: fewer over-6-minute calls in target boroughs (not a pass mark)",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=13.5,
    )
    fig.text(
        0.01,
        0.01,
        "Each call's changed time = recorded today + modelled cell Δ. Mean Δ reproduces 2026 PASS "
        "(−13.7/−16.1/−13.0). Source: placement/beyond_average/.",
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    FIN.mkdir(parents=True, exist_ok=True)
    out = FIN / "24_beyond_average.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    if not (SRC / "stats.csv").exists():
        if SRC_PNG.exists():
            FIN.mkdir(parents=True, exist_ok=True)
            out = FIN / "24_beyond_average.png"
            shutil.copy2(SRC_PNG, out)
            print(f"copied {SRC_PNG} -> {out}")
            return 0
        raise SystemExit("missing beyond_average/stats.csv and beyond_average.png")
    out = redraw()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
