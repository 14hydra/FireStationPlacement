"""Figure for Test A (relocation test): recorded vs predicted per event, and error per model."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("data/figures/validation/relocations")
df = pd.read_csv(OUT / "relocation_test.csv")
sc = df[df["set"] == "scored"].reset_index(drop=True)
main = "pred: lightgbm / busy"

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REC, PRED, BAD = "#191919", "#257de0", "#ec4647"

fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw={"width_ratios": [1.45, 1]},
                             layout="constrained")

# ---- left: per event
labels = [f"{s.title()} → {m.title()}" for s, m in zip(sc.station, sc.moved_to)]
labels.append("Overall (all areas pooled)")
rec = list(sc.recorded_s)
lo = list(sc.lo)
hi = list(sc.hi)
pred = list(sc[main])
# average row: recorded CI for the overall effect from result.json
res = json.loads((OUT / "result.json").read_text())
rec.append(res["overall_recorded_s"]); lo.append(res["overall_lo"]); hi.append(res["overall_hi"])
pred.append(res["models"]["lightgbm / busy"]["overall_pred_s"])
y = np.arange(len(labels))[::-1]
for yi in y:
    ax.axhline(yi, color=GRID, lw=0.8, zorder=0)
ax.axvline(0, color=INK2, lw=1, zorder=1)
for i, yi in enumerate(y):
    miss = not (lo[i] <= pred[i] <= hi[i])
    ax.plot([lo[i], hi[i]], [yi, yi], color=REC, lw=2.2, solid_capstyle="round", zorder=2)
    ax.plot([rec[i], pred[i]], [yi, yi], color=BAD if miss else PRED, lw=1, ls=":", zorder=2)
    ax.scatter(rec[i], yi, s=60, color=REC, zorder=3)
    ax.scatter(pred[i], yi, s=80, marker="D", color=BAD if miss else PRED,
               edgecolor="white", linewidth=1.5, zorder=4)
    err = pred[i] - rec[i]
    ax.text(max(hi[i], pred[i], rec[i]) + 6, yi, f"{err:+.0f} s", va="center",
            fontsize=10, color=BAD if abs(err) > 20 else INK2)
ax.axhline(0.5, color=INK2, lw=0.8)
ax.set_yticks(y, labels, fontsize=10.5)
ax.set_xlabel("Change in average travel time in the area (seconds)", color=INK2)
ax.set_xlim(-50, 215)
ax.tick_params(colors=INK2, length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Each event: real change vs model prediction", loc="left", fontsize=12.5, color=INK)
from matplotlib.lines import Line2D
ax.legend(handles=[
    Line2D([], [], color=REC, marker="o", lw=2.2, label="Real change, with 95% range"),
    Line2D([], [], color=PRED, marker="D", lw=0, ms=8, label="Prediction inside the range"),
    Line2D([], [], color=BAD, marker="D", lw=0, ms=8, label="Prediction outside the range"),
], loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False, fontsize=9.5)

# ---- right: error per event by model vs 20 s mark
models = {
    "LightGBM, busy (main)": "pred: lightgbm / busy",
    "LightGBM, free": "pred: lightgbm / free",
    "LightGBM, dispatch": "pred: lightgbm / dispatch",
    "Road-distance, busy": "pred: kolesar(road_km) / busy",
    "Road-distance, free": "pred: kolesar(road_km) / free",
    "Straight-line, busy": "pred: kolesar(crow_km) / busy",
    "Straight-line, free": "pred: kolesar(crow_km) / free",
}
four = sc.station.isin(["DOCKHEAD", "DEPTFORD"])
rows = []
for name, col in models.items():
    e = (sc[col] - sc.recorded_s).abs()
    rows.append((name, e.mean(), e[~four].mean()))
yy = np.arange(len(rows))[::-1]
for (name, all6, other4), yi in zip(rows, yy):
    bx.barh(yi + 0.18, all6, height=0.34, color=BAD, zorder=2)
    bx.barh(yi - 0.18, other4, height=0.34, color="#a6a6a6", zorder=2)
    bx.text(all6 + 0.8, yi + 0.18, f"{all6:.1f}", va="center", fontsize=9, color=INK)
    bx.text(other4 + 0.8, yi - 0.18, f"{other4:.1f}", va="center", fontsize=9, color=INK2)
bx.axvline(20, color=INK, lw=1.4, ls="--", zorder=3)
bx.text(20.5, yy[0] + 0.75, "pass mark: 20 s", fontsize=9.5, color=INK, va="bottom")
bx.set_yticks(yy, [r[0] for r in rows], fontsize=10)
bx.set_xlabel("Average error per event (seconds)", color=INK2)
bx.set_xlim(0, 42)
bx.set_ylim(yy[-1] - 0.7, yy[0] + 1.1)
bx.tick_params(colors=INK2, length=0)
bx.xaxis.grid(True, color=GRID, zorder=0)
for s in bx.spines.values():
    s.set_visible(False)
bx.set_title("No travel model meets the 20 s mark", loc="left", fontsize=12.5, color=INK)
bx.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, color=BAD, label="All 6 scored events (the official result)"),
    plt.Rectangle((0, 0), 1, 1, color="#a6a6a6", label="Without Dockhead + Deptford (after-the-fact, not a pass)"),
], loc="upper center", bbox_to_anchor=(0.4, -0.11), ncol=1, frameon=False, fontsize=9)

fig.suptitle("Test A, real engine relocations 2014–16: FAILED all 3 pre-registered pass marks",
             x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
fig.savefig(OUT / "relocation_test.png", dpi=200)
print("saved")
for r in rows:
    print(r)
