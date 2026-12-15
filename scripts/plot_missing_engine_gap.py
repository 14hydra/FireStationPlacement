#!/usr/bin/env python3
"""Board figure for the recorded missing-local-engine gap (docs/results.md §2b).

Reads only frozen artifacts under data/figures/validation/first_engine_gap/.
Writes data/figures/final/22_missing_engine_gap.png.

Run:  PYTHONPATH=src .venv/bin/python scripts/plot_missing_engine_gap.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "figures" / "validation" / "first_engine_gap"
FIN = ROOT / "data" / "figures" / "final"

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"

# Plain labels for the 2024 group panel (order matches narrative in results.md §2b).
GROUPS_2024 = [
    ("empty", "Local engines all out"),
    ("other_own_same", "Other first; local also sent"),
    ("other_own_later", "Other first; local sent later"),
    ("other_closer", "Other first; other closer by road"),
    ("real_gap", "Other first; local looks free + closer"),
    ("other_unknown", "Other first; road distance unknown"),
]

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


def main() -> int:
    by = pd.read_csv(SRC / "by_year.csv")
    y24 = by[by["year"] == 2024].set_index("group")
    if "real_gap" not in y24.index:
        raise SystemExit("first_engine_gap/by_year.csv missing 2024 real_gap row")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- left: 2024 group extras with CI
    labels, extras, los, his, shares, colors = [], [], [], [], [], []
    for key, lab in GROUPS_2024:
        if key not in y24.index:
            continue
        r = y24.loc[key]
        labels.append(lab)
        extras.append(float(r["extra_s"]))
        los.append(float(r["extra_lo"]))
        his.append(float(r["extra_hi"]))
        shares.append(float(r["share_pct"]))
        colors.append(ORANGE if key == "real_gap" else BLUE)

    y = np.arange(len(labels))[::-1]
    for yi, extra, lo, hi, col in zip(y, extras, los, his, colors):
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.4, solid_capstyle="round", zorder=2)
        ax.scatter(extra, yi, s=70, color=col, edgecolor=SURF, linewidth=1.5, zorder=3)
    ax.set_yticks(y, [f"{lab}\n({sh:.1f}% of calls)" for lab, sh in zip(labels, shares)], fontsize=9.5)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Extra attendance time vs local-first baseline (s)", color=INK2)
    ax.set_title("2024: which dispatch patterns cost time?", loc="left", color=INK, fontsize=12.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    rg = y24.loc["real_gap"]
    gap_lab = "Other first; local looks free + closer"
    if gap_lab in labels:
        yi_gap = y[labels.index(gap_lab)]
        ax.annotate(
            f"real gap: +{float(rg['extra_s']):.0f} s\n[{float(rg['extra_lo']):.0f}, {float(rg['extra_hi']):.0f}]",
            xy=(float(rg["extra_s"]), yi_gap),
            xytext=(max(float(rg["extra_s"]) - 70, 20), yi_gap + 0.65),
            fontsize=9,
            color=ORANGE,
            arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1},
        )

    # ---- right: real_gap year stability
    gap = by[by["group"] == "real_gap"].sort_values("year")
    years = gap["year"].to_numpy()
    share = gap["share_pct"].to_numpy(float)
    extra = gap["extra_s"].to_numpy(float)
    elo = gap["extra_lo"].to_numpy(float)
    ehi = gap["extra_hi"].to_numpy(float)

    bx2 = bx.twinx()
    bx.bar(years - 0.18, share, width=0.36, color=BLUE, label="Share of calls (%)", zorder=2)
    bx2.errorbar(
        years + 0.18,
        extra,
        yerr=[extra - elo, ehi - extra],
        fmt="o",
        color=ORANGE,
        ms=7,
        lw=1.4,
        capsize=3,
        label="Extra seconds",
        zorder=3,
    )
    # highlight 2024
    bx.axvspan(2023.55, 2024.45, color="#f7e6d9", alpha=0.7, zorder=0)
    bx.set_xlabel("Year", color=INK2)
    bx.set_ylabel("Share of calls (%)", color=BLUE)
    bx2.set_ylabel("Extra attendance time (s)", color=ORANGE)
    bx.set_title("real_gap holds across years", loc="left", color=INK, fontsize=12.5)
    bx.set_xticks(years)
    bx.grid(axis="y", color=GRID, lw=0.8)
    bx.set_axisbelow(True)
    h1, l1 = bx.get_legend_handles_labels()
    h2, l2 = bx2.get_legend_handles_labels()
    bx.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=9)

    fig.suptitle(
        "Missing-local-engine gap (recorded, no travel model): 13.2% of 2024 calls, +148 s",
        x=0.01,
        ha="left",
        color=INK,
        fontsize=14,
    )
    fig.text(
        0.01,
        0.01,
        "Fixed-effects extra time vs own_first in the same square and time of day; whiskers = 95% CI "
        "(resampling squares). Source: data/figures/validation/first_engine_gap/.",
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    FIN.mkdir(parents=True, exist_ok=True)
    out = FIN / "22_missing_engine_gap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
