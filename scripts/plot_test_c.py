#!/usr/bin/env python3
"""Board figure for Test C (Old Kent Road unlogged move) — FAILED 2 of 3 marks.

Reads only data/figures/validation/relocations/okr_test/result.json.
Writes data/figures/final/23_test_c.png.

Run:  PYTHONPATH=src .venv/bin/python scripts/plot_test_c.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "figures" / "validation" / "relocations" / "okr_test" / "result.json"
FIN = ROOT / "data" / "figures" / "final"

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREEN, BAD = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"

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
    d = json.loads(SRC.read_text())
    prim = d["primary"]
    recorded = float(d["recorded_s"])
    lo, hi = float(d["lo"]), float(d["hi"])
    pred = float(prim["predicted_s"])
    marks = [
        ("1. Direction", bool(prim["1_direction"]), "Recorded range entirely above 0"),
        ("2. Size", bool(prim["2_in_range"]), "Prediction inside recorded 95% range"),
        ("3. Error ≤20 s", bool(prim["3_error_20s"]), f"|error| = {abs(float(prim['error_s'])):.1f} s"),
    ]
    n_pass = sum(1 for _, ok, _ in marks if ok)

    fig = plt.figure(figsize=(11.5, 5.4))
    ax = fig.add_axes([0.08, 0.18, 0.52, 0.62])
    bx = fig.add_axes([0.66, 0.18, 0.30, 0.62])

    # ---- left: predicted vs recorded
    ax.plot([lo, hi], [0, 0], color=INK, lw=4, solid_capstyle="round", zorder=2)
    ax.scatter([recorded], [0], s=120, color=INK, zorder=3, label="Recorded change")
    ax.scatter([pred], [0], s=140, marker="D", color=BAD if not prim["2_in_range"] else BLUE,
               edgecolor="white", linewidth=1.5, zorder=4, label="Primary prediction")
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks([])
    ax.set_xlabel("Change in area attendance while engine worked from Deptford (s)", color=INK2)
    ax.set_xlim(-5, max(hi, pred, recorded) + 25)
    ax.set_ylim(-1.2, 1.2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(
        f"Predicted +{pred:.1f} s vs recorded +{recorded:.1f} s [{lo:.1f}, {hi:.1f}]",
        loc="left",
        color=INK,
        fontsize=12,
    )
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.text(
        0.02,
        -0.95,
        "Primary: LightGBM, busy engines. Prediction fixed in docs/prediction_old_kent_road.md before scoring.",
        transform=ax.transData,
        fontsize=8,
        color=MUTED,
        clip_on=False,
    )

    # ---- right: three marks
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.axis("off")
    bx.set_title(f"Test C — FAILED ({n_pass} of 3 marks)", loc="left", color=BAD, fontsize=12.5, fontweight="bold")
    for i, (name, ok, detail) in enumerate(marks):
        y = 0.78 - i * 0.28
        color = GREEN if ok else BAD
        box = FancyBboxPatch(
            (0.02, y - 0.08),
            0.96,
            0.22,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            linewidth=1.2,
            edgecolor=color,
            facecolor="#eef8f1" if ok else "#fdeeee",
            transform=bx.transAxes,
        )
        bx.add_patch(box)
        bx.text(0.06, y + 0.06, f"{'PASS' if ok else 'FAIL'}  {name}", transform=bx.transAxes,
                fontsize=11, fontweight="bold", color=color, va="center")
        bx.text(0.06, y - 0.02, detail, transform=bx.transAxes, fontsize=9, color=INK2, va="center")

    fig.suptitle(
        "Test C: Old Kent Road's unlogged move (fixed prediction, run once)",
        x=0.08,
        ha="left",
        color=INK,
        fontsize=14,
    )
    fig.text(
        0.08,
        0.04,
        "Supports that moving an engine matters (right direction) but size was ~20% too small. "
        "Part 2 stays modelled. Source: okr_test/result.json.",
        color=MUTED,
        fontsize=8.5,
    )
    FIN.mkdir(parents=True, exist_ok=True)
    out = FIN / "23_test_c.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
