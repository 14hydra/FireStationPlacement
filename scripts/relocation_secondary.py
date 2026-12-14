#!/usr/bin/env python3
"""Secondary checks on Test A (after the fixed FAIL) — docs/prediction_relocations_and_late_2026.md.

Does **not** change pass/fail. Uses ``relocation_test.csv`` only (no new attendance reads).

1. Events 1–3, 5, 6 (without Dockhead) — promised secondary in the prediction.
2. Events 1–3, 5 only (drop Dockhead and Deptford) — exploratory isolation.

The two large misses trace mainly to wrong engine locations in the log, not to overlapping rebuilds (docs/results.md 3.5).

Pass marks applied the same way as the primary test, for reporting only.

Writes ``data/figures/validation/relocations/secondary/``.

Run:  PYTHONPATH=src .venv/bin/python scripts/relocation_secondary.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "figures" / "validation" / "relocations" / "relocation_test.csv"
OUT = ROOT / "data" / "figures" / "validation" / "relocations" / "secondary"
PRIMARY = "pred: lightgbm / busy"
PASS_MAE = 20.0


def _score(df: pd.DataFrame) -> dict:
    w = df["area_calls_during"].to_numpy(float)
    rec = df["recorded_s"].to_numpy(float)
    pred = df[PRIMARY].to_numpy(float)
    lo = df["lo"].to_numpy(float)
    hi = df["hi"].to_numpy(float)
    # direction: only events whose recorded 95% range excludes 0
    clear = (lo > 0) | (hi < 0)
    direction_ok = bool(np.all(np.sign(pred[clear]) == np.sign(rec[clear]))) if clear.any() else True
    overall_rec = float(np.average(rec, weights=w))
    # approximate overall CI by call-weighted average of lo/hi (conservative reporting aid)
    overall_lo = float(np.average(lo, weights=w))
    overall_hi = float(np.average(hi, weights=w))
    overall_pred = float(np.average(pred, weights=w))
    mae = float(np.mean(np.abs(pred - rec)))
    return {
        "n_events": int(len(df)),
        "events": df["station"].tolist(),
        "clear_recorded_events": df.loc[clear, "station"].tolist(),
        "direction_ok": direction_ok,
        "overall_recorded_s": round(overall_rec, 2),
        "overall_recorded_lo_s": round(overall_lo, 2),
        "overall_recorded_hi_s": round(overall_hi, 2),
        "overall_pred_s": round(overall_pred, 2),
        "overall_in_range": bool(overall_lo <= overall_pred <= overall_hi),
        "mae_s": round(mae, 2),
        "mae_ok": mae <= PASS_MAE,
        "errors_s": {s: round(float(p - r), 1) for s, p, r in zip(df["station"], pred, rec)},
    }


def main() -> int:
    df = pd.read_csv(CSV)
    scored = df[df["set"] == "scored"].copy()
    analyses = {
        "primary_events_1_to_6": _score(scored),
        "secondary_without_dockhead": _score(scored[scored["station"] != "DOCKHEAD"]),
        "exploratory_without_dockhead_deptford_pair": _score(
            scored[~scored["station"].isin(["DOCKHEAD", "DEPTFORD"])]
        ),
    }
    # mark which would "pass" if they were the primary (they are not)
    for v in analyses.values():
        v["would_pass_all_three_if_primary"] = bool(
            v["direction_ok"] and v["overall_in_range"] and v["mae_ok"]
        )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "doc": __doc__,
                "primary_model": PRIMARY,
                "note": (
                    "Secondary/exploratory only. Fixed Test A on events 1–6 FAILED. "
                    "Dropping events after seeing results does not create a pass."
                ),
                "analyses": analyses,
            },
            indent=2,
        )
        + "\n"
    )

    # Figure: recorded vs predicted for primary + highlight pair
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    colors = []
    for s in scored["station"]:
        if s in {"DOCKHEAD", "DEPTFORD"}:
            colors.append("#c2410c")
        else:
            colors.append("#1d5bbf")
    ax.scatter(scored["recorded_s"], scored[PRIMARY], c=colors, s=70, zorder=3)
    for _, r in scored.iterrows():
        ax.annotate(r["station"].title(), (r["recorded_s"], r[PRIMARY]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    lim = [
        min(scored["recorded_s"].min(), scored[PRIMARY].min()) - 20,
        max(scored["recorded_s"].max(), scored[PRIMARY].max()) + 20,
    ]
    ax.plot(lim, lim, color="#94a3b8", ls="--", lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Recorded DiD effect (s)")
    ax.set_ylabel("Predicted LightGBM busy (s)")
    ax.set_title("Test A: real relocations — FAIL, mostly from two events")
    ax.scatter([], [], c="#1d5bbf", label="Other scored events")
    ax.scatter([], [], c="#c2410c", label="Large miss: wrong engine locations in the log")
    ax.legend(frameon=False, loc="upper left")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(OUT / "recorded_vs_predicted.png", dpi=160)
    plt.close(fig)

    print(json.dumps(analyses, indent=2))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
