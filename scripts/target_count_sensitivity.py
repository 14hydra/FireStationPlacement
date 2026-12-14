#!/usr/bin/env python3
"""After-the-fact sensitivity: how fragile is the Part 2 headline to choosing 5 targets?

Rebuilds 2026 cell call weights the same way as ``final_test_2026.py``, then averages
borough deltas from ``final_test_2026/boroughs.csv`` for k in {3, 5, 7}.

Does **not** re-search layouts. Pre-registered test stays k=5.

Writes ``data/figures/placement/target_count_sensitivity/``.

Run:  PYTHONPATH=src .venv/bin/python scripts/target_count_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from firestation.cities import get_city, load_fire_stations, load_incidents  # noqa: E402
from firestation.facility import build_demand_grid  # noqa: E402
from firestation.fire_station_location import drop_far_incidents, snap_to_cells  # noqa: E402
from firestation.ml_scorer import cell_boroughs  # noqa: E402
from final_test_2026 import LAST_DAY, up_to  # noqa: E402

TARGETS_CSV = ROOT / "data" / "figures" / "placement" / "targeted" / "targets.csv"
BOROUGHS = ROOT / "data" / "figures" / "placement" / "final_test_2026" / "boroughs.csv"
SCORES = ROOT / "data" / "figures" / "placement" / "final_test_2026" / "scores.csv"
OUT = ROOT / "data" / "figures" / "placement" / "target_count_sensitivity"

LAYOUT = "rule_b_target_10"
SCORERS = ("lgbm", "road", "kolesar")
SCORER_LABEL = {"lgbm": "LightGBM", "road": "Road Kolesar", "kolesar": "Straight Kolesar"}
KS = (3, 5, 7)


def borough_call_weights_2026() -> dict[str, float]:
    """Call counts per borough on the Jan–Jul 2026 window (same filter as final_test_2026)."""
    spec = get_city("london")
    houses = load_fire_stations(spec)
    incidents = drop_far_incidents(load_incidents(spec, max_rows=None, years=[2024, 2026]), houses)
    demand = incidents[incidents["cal_year"] == 2024].reset_index(drop=True)
    ev = up_to(incidents[incidents["cal_year"] == 2026].reset_index(drop=True), 2026)
    cells = build_demand_grid(demand, lat_col="dest_lat", lon_col="dest_lon", cell_km=0.9)
    boroughs = np.asarray(cell_boroughs(cells, demand)).astype(str)
    cidx, _ = snap_to_cells(ev, cells)
    n = np.bincount(cidx, minlength=len(cells)).astype(float)
    out: dict[str, float] = {}
    for b in sorted(set(boroughs) - {""}):
        out[b.upper()] = float(n[boroughs == b].sum())
    return out


def main() -> int:
    rank = pd.read_csv(TARGETS_CSV).sort_values("recorded_mean_s", ascending=False).reset_index(drop=True)
    print("Building 2026 borough call weights…", flush=True)
    weight = borough_call_weights_2026()
    bdf = pd.read_csv(BOROUGHS)
    bdf = bdf[bdf["layout"] == LAYOUT].copy()
    bdf["borough"] = bdf["borough"].astype(str).str.upper()
    official = pd.read_csv(SCORES)
    official = official[official["layout"] == LAYOUT].set_index("scorer")["d_target_s"]

    rows = []
    for k in KS:
        names = [b.upper() for b in rank["b"].head(k).tolist()]
        for sc in SCORERS:
            sub = bdf[bdf["scorer"] == sc]
            t = sub[sub["borough"].isin(names)].copy()
            w = np.array([weight.get(b, 0.0) for b in t["borough"]])
            d = t["d_s"].to_numpy(float)
            target_mean = float(np.average(d, weights=w)) if w.sum() else float("nan")
            worst = float(sub["d_s"].max())
            n_worse = int((sub["d_s"] >= 1.0).sum())
            rows.append(
                {
                    "k": k,
                    "scorer": sc,
                    "scorer_label": SCORER_LABEL[sc],
                    "targets": ", ".join(names),
                    "target_calls_2026": int(w.sum()),
                    "target_mean_d_s": round(target_mean, 2),
                    "official_k5_d_s": float(official[sc]) if k == 5 else None,
                    "meets_10s": target_mean <= -10.0,
                    "worst_borough_d_s": round(worst, 2),
                    "n_boroughs_1s_worse": n_worse,
                    "protects_all": n_worse == 0,
                    "pre_registered": k == 5,
                }
            )

    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(KS))
    width = 0.25
    colors = ["#1d5bbf", "#0f766e", "#c2410c"]
    for i, sc in enumerate(SCORERS):
        vals = [-float(out[(out["k"] == k) & (out["scorer"] == sc)]["target_mean_d_s"].iloc[0]) for k in KS]
        ax.bar(x + (i - 1) * width, vals, width, label=SCORER_LABEL[sc], color=colors[i], edgecolor="white")
    ax.axhline(10, color="#15803d", ls="--", lw=1.4, label="Pass mark (10 s)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" + (" (pre-reg)" if k == 5 else " (after fact)") for k in KS])
    ax.set_ylabel("Target-borough mean saving (s)")
    ax.set_title("Target-count sensitivity — same Rule B Move-10 layout on 2026 calls")
    ax.legend(frameon=False, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "target_count_sensitivity.png", dpi=160)
    plt.close(fig)

    summary = {
        "doc": __doc__,
        "layout": LAYOUT,
        "last_day_2026": str(LAST_DAY[2026]),
        "note": "After-the-fact; pre-registered test remains k=5. Same layout rescored on alternate target sets.",
        "rows": rows,
        "passes_10s_and_protect_all": {
            f"k={k}": all(r["meets_10s"] and r["protects_all"] for r in rows if r["k"] == k) for k in KS
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(out.to_string(index=False))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
