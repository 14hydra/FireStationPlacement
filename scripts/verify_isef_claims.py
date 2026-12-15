#!/usr/bin/env python3
"""Frozen-artifact checksum for ISEF board / notebook claims.

Exits 0 if key published numbers still match committed JSON/CSV; non-zero on drift.
Does not re-run models or overwrite gates.

Run:  PYTHONPATH=src .venv/bin/python scripts/verify_isef_claims.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "data" / "figures"
TOL = 0.05  # seconds


class Check:
    def __init__(self) -> None:
        self.failed: list[str] = []
        self.passed = 0

    def ok(self, name: str, cond: bool, detail: str = "") -> None:
        if cond:
            self.passed += 1
            print(f"OK   {name}" + (f" — {detail}" if detail else ""))
        else:
            self.failed.append(f"{name}" + (f": {detail}" if detail else ""))
            print(f"FAIL {name}" + (f" — {detail}" if detail else ""))

    def close(self, name: str, got: float, expect: float, tol: float = TOL) -> None:
        self.ok(name, abs(got - expect) <= tol, f"got {got:.3f}, expect {expect:.3f} ±{tol}")


def main() -> int:
    c = Check()

    # --- 2026 PASS ---
    res = json.loads((FIG / "placement/final_test_2026/result.json").read_text())
    ps = res["primary_scores"]
    c.close("2026 LightGBM target Δ", float(ps["lgbm"]["d_target_s"]), -13.69)
    c.close("2026 road target Δ", float(ps["road"]["d_target_s"]), -16.13)
    c.close("2026 Kolesar target Δ", float(ps["kolesar"]["d_target_s"]), -12.97)
    v = res["verdict"]
    c.ok("2026 verdict p1 (≥10 s all models)", bool(v["p1_targets_10s_faster_all_models"]))
    c.ok("2026 verdict p2 (no borough ≥1 s worse)", bool(v["p2_no_borough_1s_worse_any_model"]))
    c.ok("2026 verdict p3 (slope in [0.9, 1.1])", bool(v["p3_drive_slope_0.9_to_1.1"]))
    slope = float(res["drive_check"]["slope"])
    c.ok("2026 slope in [0.9, 1.1]", 0.9 <= slope <= 1.1, f"slope={slope:.3f}")
    c.ok("2026 all_pass", bool(res["all_pass"]))

    # --- Gap 2024 ---
    by = pd.read_csv(FIG / "validation/first_engine_gap/by_year.csv")
    rg = by[(by["year"] == 2024) & (by["group"] == "real_gap")].iloc[0]
    c.close("gap 2024 share %", float(rg["share_pct"]), 13.19, tol=0.15)
    c.close("gap 2024 extra s", float(rg["extra_s"]), 148.2, tol=1.0)

    # --- Test A FAIL ---
    ta = json.loads((FIG / "validation/relocations/result.json").read_text())
    c.ok("Test A all_pass is False", ta.get("all_pass") is False)
    mae = float(ta["models"]["lightgbm / busy"]["mae_s"])
    c.close("Test A busy LightGBM MAE", mae, 31.69, tol=0.2)
    for mark, ok in ta["verdict"].items():
        c.ok(f"Test A mark {mark} is False", ok is False)

    # --- Test C FAIL ---
    tc = json.loads((FIG / "validation/relocations/okr_test/result.json").read_text())
    c.ok("Test C all_pass is False", tc.get("all_pass") is False)
    c.close("Test C predicted s", float(tc["primary"]["predicted_s"]), 70.94, tol=0.2)
    c.ok("Test C size mark fails", tc["primary"]["2_in_range"] is False)
    c.ok("Test C direction passes", tc["primary"]["1_direction"] is True)
    c.ok("Test C error≤20s passes", tc["primary"]["3_error_20s"] is True)

    # --- Target-count sensitivity: only k=5 clears all three ---
    sens = pd.read_csv(FIG / "placement/target_count_sensitivity/sensitivity.csv")
    for k, g in sens.groupby("k"):
        clears = bool(g["meets_10s"].all())
        if int(k) == 5:
            c.ok("sensitivity k=5 clears all 3 models", clears)
            c.ok("sensitivity k=5 is pre-registered", bool(g["pre_registered"].all()))
        else:
            c.ok(f"sensitivity k={k} does NOT clear all 3", not clears)

    print()
    if c.failed:
        print(f"{len(c.failed)} failed, {c.passed} passed")
        for f in c.failed:
            print(" -", f)
        return 1
    print(f"All {c.passed} checks passed — claims match frozen artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
