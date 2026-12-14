"""Figure: Test A's misses, before and after correcting two engines' positions (after the fact, not a pass)."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

D = Path("data/figures/validation/relocations/diagnosis")
t = pd.read_csv(D / "corrected_positions.csv")
t = t[t["set"] == "scored"].iloc[::-1].reset_index(drop=True)
a, b = t["as tested: lightgbm / busy"], t["corrected: lightgbm / busy"]
INK, INK2, GRID, RED, BLUE = "#191919", "#666666", "#e6e6e6", "#ec4647", "#257de0"


def draw(path, size, board=False):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    for i in t.index:
        ax.axhline(i, color=GRID, lw=0.8, zorder=0)
        if abs(a[i] - b[i]) > 5:
            ax.annotate("", (b[i], i - 0.17), (a[i], i + 0.17), arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1.2, "shrinkA": 6, "shrinkB": 6})
    ax.axvline(0, color=INK2, lw=1)
    ax.hlines(t.index, t["lo"], t["hi"], color=INK, lw=2.4, label="Real change, 95% range")
    ax.scatter(t["recorded_s"], t.index, s=55, color=INK, zorder=3)
    ax.scatter(a, t.index + 0.17, s=75, marker="D", color=RED, edgecolor="white", zorder=4, label="Predicted, log's locations (official)" if board else "Predicted, engine positions as logged (official test)")
    ax.scatter(b, t.index - 0.17, s=75, marker="o", color=BLUE, edgecolor="white", zorder=4, label="Predicted, true locations (after the fact)" if board else "Predicted, true engine positions (after the fact)")
    ax.set_yticks(t.index, t["station"].str.title(), fontsize=11)
    ax.set_xlabel("Change in attendance time in the area (s)" if board else "Change in average attendance time in the area (seconds)", color=INK2)
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Wrong engine locations explain the two big misses\n" if board else "The two big misses came from wrong engine positions in the log\n", loc="left", fontsize=13.5, fontweight="bold", color=INK)
    ax.text(0, 1.02, "Test A is still a fail: corrected after seeing the results" if board else "Test A's official result is still a fail: this correction was made after seeing the results", transform=ax.transAxes, fontsize=10, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.2) if board else (0.45, -0.13), ncol=2 if board else 1, frameon=False, fontsize=9 if board else 10, columnspacing=1.2)
    fig.savefig(path, dpi=300 if board else 200)
    plt.close(fig)


draw(D / "diagnosis.png", (10, 5.2))
draw(Path("data/figures/final/21_relocation_diagnosis.png"), (6.7, 3.7), board=True)
