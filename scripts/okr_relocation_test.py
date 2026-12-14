#!/usr/bin/env python3
"""Test C of docs/prediction_old_kent_road.md: do the models predict what happened when Old Kent Road's engine moved?

Old Kent Road's engine worked from Deptford from 14 October 2013 to 24 March 2015 but was logged as "Old Kent Road", so
Test A (scripts/relocation_test.py) did not know about it. Found on 2026-12-13 (scripts/diagnose_relocation_misses.py).

Method: Test A's, with the corrected engine positions. Everything here is fixed in the prediction file.

  (no flag)   code checks and the models' predictions. Reads calls per cell, turnout, engine counts and busy rates in Old
              Kent Road's area, never its attendance times. Writes okr_test/predicted.json. Commit it before --run.
  --run       the real test, once only. Refuses to run if the prediction file, predicted.json or any script it uses has
              uncommitted changes, if the predictions do not reproduce, or if okr_test/result.json exists.

Run:  PYTHONPATH=src .venv/bin/python scripts/okr_relocation_test.py
      PYTHONPATH=src .venv/bin/python scripts/okr_relocation_test.py --run     # once only
"""
from __future__ import annotations

import relocation_test as rt
from diagnose_relocation_misses import DIAG, ERAS, TS, busy_rates_true
from relocation_test import *  # noqa: F401,F403

OKR = "OLD KENT ROAD"
TEST = OUT / "okr_test"
DOC = ROOT / "docs" / "prediction_old_kent_road.md"
PASS_ERR_S = 20.0
W_AREA = (TS("2012-10-14"), TS("2013-10-13"))  # 365 days before the move
W_DURING = (TS("2014-01-09"), TS("2015-03-23"))  # from the 2014 closures to the day before Old Kent Road reopened
W_AFTER = {"soon after": (TS("2015-04-24"), TS("2015-10-20")),  # 180 days, from 30 days after the engine returned
           "all home": (TS("2016-06-09"), TS("2016-12-05"))}  # 180 days, from 30 days after the last rebuild ended
# True engine positions (results.md 3.5). Test A's events, with three corrections: Deptford's end, Dockhead's start, OKR.
CORRECT = {"DEPTFORD": {"to": TS("2016-05-09")}, "DOCKHEAD": {"from": TS("2015-03-21")}}
OKR_MOVE = {"st": OKR, "at": "DEPTFORD", "from": TS("2013-10-14"), "to": TS("2015-03-24"), "n": 1}


class Setup:
    def __init__(self):
        ev = pd.read_csv(EVENTS)
        self.ev = ev[ev["station"].isin(EVENT_SET)].reset_index(drop=True)
        self.wins = {r.station: event_windows(r._asdict()) for r in self.ev.itertuples()}
        self.logged = [{"st": r.station, "at": r.moved_to, "from": TS(r.start), "to": TS(r.end), "n": len(str(r.own_engines).split())}
                       for r in self.ev.itertuples()]
        self.true = [{**p, **CORRECT.get(p["st"], {})} for p in self.logged] + [OKR_MOVE]
        self.sites = site_table()
        self.row = {k: i for i, k in enumerate(self.sites["key"])}
        self.inc = pd.concat([load_incidents(*v) for v in ERAS.values()], ignore_index=True)
        self.mob = pd.concat([load_mobilisations(*v) for v in ERAS.values()], ignore_index=True)
        self.trips = engine_trips(self.mob, self.inc, self.sites)
        self.cells = build_demand_grid(self.inc, lat_col="dest_lat", lon_col="dest_lon", cell_km=0.9)  # Test A's grid
        owner = lambda w: cell_owners(in_window(self.trips, w), self.cells)  # noqa: E731
        self.areas = {s: owner(self.wins[s]["area"]) == s for s in self.wins}
        self.control_a = ~np.logical_or.reduce(list(self.areas.values()))
        self.area = owner(W_AREA) == OKR
        self.control = self.control_a & ~self.area
        self.T = travel_matrices(self.sites, self.cells, in_window(self.inc, tuple(map(TS, ERAS["2013-16"]))), joblib.load(PRE2014_MODEL))

    def predict(self, places, cmp, during, area, control, own):
        """Predicted difference in differences, with every engine in `places` at its temporary base when its stay covers
        more than half of the window (Test A's rule)."""
        base, n0 = self.row, len(self.sites)
        dest = [base[p["at"]] for p in places]
        moved = pd.DataFrame([{"site_name": f"{p['st']} at {p['at']}", "lat": self.sites["lat"][d], "lon": self.sites["lon"][d],
                               "is_existing": True, "key": f"MOVED:{p['st']}"} for p, d in zip(places, dest)])
        sites = pd.concat([self.sites, moved], ignore_index=True)
        mrow = {p["st"]: n0 + i for i, p in enumerate(places)}
        info, spans = {p["st"]: p for p in places}, {p["st"]: (p["from"], p["to"]) for p in places}
        gone = {"cmp": in_place(cmp, spans), "during": in_place(during, spans)}

        def layout(win, g):
            return np.r_[np.setdiff1d(open_rows(self.sites, win), [base[x] for x in g]), [mrow[x] for x in g]].astype(int)

        def pre_turnout(p):
            return float(turnout_in(self.trips, (p["from"] - pd.Timedelta(days=365), p["from"] - pd.Timedelta(days=1))).get(p["st"], np.nan))

        mv = [{"row": mrow[g], "from": base[g], "n": info[g]["n"], "turnout": None if g == own else pre_turnout(info[g])}
              for g in sorted(set(gone["cmp"]) | set(gone["during"]))]
        h = Half(cmp=cmp, during=during, open_cmp=layout(cmp, gone["cmp"]), open_during=layout(during, gone["during"]), moved=mv)
        T = {k: np.vstack([M, M[dest]]) for k, M in self.T.items()}
        return predicted_half(T, sites, self.inc, self.mob, self.trips, h, self.cells, area, control, None), gone

    def recorded(self, during, cmps, area, control, draws, seed=0):
        """Recorded effect per comparison window and their average. The "during" calls are resampled once per draw and
        shared by the windows, so the range of the average is not too narrow."""
        rng = np.random.default_rng(seed)

        def split(w):
            c, a, _ = calls_cells(self.inc, w, self.cells)
            return a[area[c]], a[control[c]]

        g = {"during": split(during), **{k: split(w) for k, w in cmps.items()}}
        assert all(len(v) >= 100 for v in g["during"])

        def did(m):
            return np.array([(m["during"][0] - m[k][0]) - (m["during"][1] - m[k][1]) for k in cmps])

        est = did({k: [x.mean() for x in v] for k, v in g.items()})
        b = np.array([did({k: [x[rng.integers(0, len(x), len(x))].mean() for x in v] for k, v in g.items()}) for _ in range(draws)])
        return est, b


def code_checks(s: Setup) -> dict:
    """1. Test A's events (already seen): positions as logged give Test A's predictions, true positions give results.md 3.5's.
    2. The recorded-effect code gives Test A's recorded Plaistow and Purley effects."""
    a = pd.read_csv(OUT / "relocation_test.csv").set_index("station")
    d = pd.read_csv(DIAG / "corrected_positions.csv").set_index("station")
    gaps = {}
    for name, places, ref in (("as logged", s.logged, a[f"pred: {PRIMARY}"]), ("true positions", s.true, d[f"corrected: {PRIMARY}"])):
        rt.busy_rates = busy_rates_true
        g = []
        for st in ("SHADWELL", "DOCKHEAD", "PLAISTOW", "DEPTFORD"):
            w = s.wins[st]
            p = [s.predict(places, w[c], w["during"], s.areas[st], s.control_a, st)[0][PRIMARY] for c in ("before", "after") if c in w]
            g.append(abs(float(np.mean(p)) - ref[st]))
        gaps[f"predicted, {name}"] = round(max(g), 3)
    g = []
    for st in ("PLAISTOW", "PURLEY"):
        w = s.wins[st]
        est, _ = s.recorded(w["during"], {c: w[c] for c in ("before", "after") if c in w}, s.areas[st], s.control_a, 0)
        g.append(abs(float(est.mean()) - a.loc[st, "recorded_s"]))
    gaps["recorded"] = round(max(g), 3)
    assert max(gaps.values()) <= 0.06, f"code check failed: {gaps}"
    return gaps


def predictions(s: Setup) -> dict:
    rt.busy_rates = busy_rates_true
    out = {}
    for name, places in (("true positions", s.true), ("positions as logged", s.logged)):
        per, nets = {}, {}
        for k, w in W_AFTER.items():
            per[k], g = s.predict(places, w, W_DURING, s.area, s.control, OKR)
            nets[k] = g
        out[name] = {"average": {m: round(float(np.mean([per[k][m] for k in per])), 2) for m in per["all home"]},
                     "per_window": {k: {m: round(v, 2) for m, v in per[k].items()} for k in per}, "engines_away": nets}
    n = lambda w: int(s.area[calls_cells(s.inc, w, s.cells)[0]].sum())  # noqa: E731  (counts only)
    return {"primary": PRIMARY, "area_cells": int(s.area.sum()), "control_cells": int(s.control.sum()),
            "area_cells_shared_with_test_a": {k: int((v & s.area).sum()) for k, v in s.areas.items() if (v & s.area).any()},
            "calls": {"during": n(W_DURING), **{k: n(w) for k, w in W_AFTER.items()}}, **out}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="The real test. Once only.")
    args = ap.parse_args()
    TEST.mkdir(parents=True, exist_ok=True)
    pred_f, res_f = TEST / "predicted.json", TEST / "result.json"
    if res_f.exists():
        raise SystemExit("Already run: okr_test/result.json exists. It is not run twice.")
    if args.run:
        need = [DOC, pred_f, Path(__file__).resolve(), *(ROOT / "scripts" / f for f in ("diagnose_relocation_misses.py", "relocation_test.py", "closure_2014_test.py"))]
        bad = [str(f.relative_to(ROOT)) for f in need if not f.exists() or not committed_clean(f)]
        if bad:
            raise SystemExit("Commit these first: " + ", ".join(bad))
    s = Setup()
    gaps = code_checks(s)
    print("code checks, largest gap (s):", gaps, flush=True)
    p = predictions(s)
    if not args.run:
        pred_f.write_text(json.dumps(p, indent=1))
        print(json.dumps(p, indent=1))
        return 0
    fixed = json.loads(pred_f.read_text())
    off = max(abs(p["true positions"]["average"][k] - v) for k, v in fixed["true positions"]["average"].items())
    if off > 0.05:
        raise SystemExit(f"Predictions do not reproduce the committed ones (gap {off:.3f} s). Not run.")
    est, b = s.recorded(W_DURING, W_AFTER, s.area, s.control, BOOT)
    rec, lo, hi = float(est.mean()), *np.percentile(b.mean(axis=1), [2.5, 97.5])

    def score(x):
        return {"predicted_s": x, "1_direction": bool((lo > 0 and x > 0) or (hi < 0 and x < 0)), "2_in_range": bool(lo <= x <= hi),
                "error_s": round(x - rec, 1), "3_error_20s": bool(abs(x - rec) <= PASS_ERR_S)}

    sc = {k: score(v) for k, v in fixed["true positions"]["average"].items()}
    m = sc[PRIMARY]
    r = {"recorded_s": round(rec, 1), "lo": round(float(lo), 1), "hi": round(float(hi), 1),
         "recorded_per_window": {k: [round(float(est[i]), 1), *np.round(np.percentile(b[:, i], [2.5, 97.5]), 1).tolist()] for i, k in enumerate(W_AFTER)},
         "primary": m, "all_pass": bool(m["1_direction"] and m["2_in_range"] and m["3_error_20s"]), "other_models": sc,
         "positions_as_logged_error_s": round(fixed["positions as logged"]["average"][PRIMARY] - rec, 1), "code_checks": gaps}
    res_f.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
