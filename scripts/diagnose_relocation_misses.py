#!/usr/bin/env python3
"""Why did Test A (scripts/relocation_test.py) miss Dockhead and Deptford? AFTER-THE-FACT analysis, not a test.

Written 2026-12-13, after Test A was run and failed. Test A's official result stays a fail. Nothing here overwrites its files.

  1. Label check. For every station and half-year, October 2012 - July 2026: do the trip times of engines logged as leaving
     station X fit X's site, or another station's site better? (travel = a + b*sqrt(straight-line km); mean absolute error.)
  2. Dates of the two wrong labels found, from the same trip times (the interval that best fits Deptford's site).
  3. The same method as Test A (areas, windows, travel models, recorded effects) with only the engine positions corrected,
     for all 8 events. First it checks that this code with Test A's positions gives Test A's committed predictions.

Writes data/figures/validation/relocations/diagnosis/. Run:  PYTHONPATH=src .venv/bin/python scripts/diagnose_relocation_misses.py
"""
from __future__ import annotations

import relocation_test as rt
from relocation_test import *  # noqa: F401,F403

DIAG = OUT / "diagnosis"
ERAS = {"2013-16": ("2012-10-01", "2016-12-31"), "2023": ("2022-01-01", "2024-06-30")}
TS = pd.Timestamp
BUSY_LOG: list = []


def busy_rates_true(trips, sites, open_idx):
    """As rt.busy_rates, but an engine at its temporary base is that ground's own engine, not a visitor. The log names such
    an engine either by its crew's station (Dockhead's until Nov 2015) or by the base (Dockhead's after), so both count."""
    t = trips[trips["PumpOrder"] == 1]
    s = sites.iloc[np.asarray(open_idx)]
    d = haversine_km(t["dest_lon"].to_numpy()[:, None], t["dest_lat"].to_numpy()[:, None],
                     s["lon"].to_numpy()[None, :], s["lat"].to_numpy()[None, :])
    ground = d.argmin(axis=1)
    crew = s["key"].str.replace("MOVED:", "", regex=False).to_numpy()
    base = sites.drop_duplicates(["lat", "lon"]).set_index(["lat", "lon"])["key"]
    here = np.array([base[(la, lo)] for la, lo in zip(s["lat"], s["lon"])])
    st = t["st"].to_numpy()
    r = pd.Series(((st != crew[ground]) & (st != here[ground])).astype(float)).groupby(s["key"].to_numpy()[ground]).mean()
    BUSY_LOG.append({k: round(float(v), 2) for k, v in r.items() if k.startswith("MOVED:")})
    return r


def label_check(t, sites):
    s = sites.reset_index(drop=True)
    pos = {k: i for i, k in enumerate(s["key"])}
    t = t.reset_index(drop=True)
    X = np.sqrt(haversine_km(t["dest_lon"].to_numpy()[:, None], t["dest_lat"].to_numpy()[:, None], s["lon"].to_numpy()[None],
                             s["lat"].to_numpy()[None]))
    half = t["date"].dt.year.astype(str) + "H" + ((t["date"].dt.month > 6) + 1).astype(str)
    rows = []
    for (st, h), g in t.groupby(["st", half]):
        if len(g) < 80:
            continue
        w = g["travel_s"].to_numpy(float).clip(0, 700)
        mae, slope = np.zeros(len(s)), np.zeros(len(s))
        for j in range(len(s)):
            A = np.c_[np.ones(len(w)), X[g.index, j]]
            b = np.linalg.lstsq(A, w, rcond=None)[0]
            mae[j], slope[j] = np.abs(w - A @ b).mean(), b[1]
        ok = np.where(slope > 0, mae, np.inf)  # a true origin must have longer trips take longer
        j, o = int(ok.argmin()), pos[st]
        rows.append({"label": st, "half": h, "trips": len(g), "best_site": s["key"][j],
                     "km_apart": round(float(haversine_km(s["lon"][j], s["lat"][j], s["lon"][o], s["lat"][o])), 1),
                     "mae_at_label_s": round(mae[o], 1), "slope_at_label": round(slope[o], 1),
                     "mae_at_best_s": round(mae[j], 1), "slope_at_best": round(slope[j], 1)})
    return pd.DataFrame(rows)


def stay_at(t, st, other, sites):
    """First and last day of the interval in which station st's trips fit site `other` better than its own."""
    s = sites.set_index("key")

    def km(x, k):
        return haversine_km(x["dest_lon"].to_numpy(), x["dest_lat"].to_numpy(), np.full(len(x), s.loc[k, "lon"]), np.full(len(x), s.loc[k, "lat"]))

    ref = t[(t["date"] < TS("2013-10-01")) & (t["st"].isin([st, other]))]
    d = np.where(ref["st"] == st, km(ref, st), km(ref, other))
    b = np.polyfit(np.sqrt(d), ref["travel_s"].clip(0, 700), 1)
    y = t[t["st"] == st].sort_values("date")
    w = y["travel_s"].clip(0, 700).to_numpy()
    gain = np.abs(w - np.polyval(b, np.sqrt(km(y, st)))) - np.abs(w - np.polyval(b, np.sqrt(km(y, other))))
    best, cur, i0, span = -1.0, 0.0, 0, (0, 0)
    for i, g in enumerate(gain):  # maximum-sum interval
        if cur <= 0:
            cur, i0 = 0.0, i
        cur += g
        if cur > best:
            best, span = cur, (i0, i)
    return y["date"].iloc[span[0]], y["date"].iloc[span[1]]


def main() -> int:
    DIAG.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(EVENTS)
    ev = ev[ev["station"].isin(EVENT_SET)].copy()
    ev["event"] = ev["station"].map(lambda s: EVENT_SET[s][0])
    ev = ev.sort_values("event").reset_index(drop=True)
    wins = {r.station: event_windows(r._asdict()) for r in ev.itertuples()}
    sites0 = site_table()
    inc = pd.concat([load_incidents(*v) for v in ERAS.values()], ignore_index=True)
    mob = pd.concat([load_mobilisations(*v) for v in ERAS.values()], ignore_index=True)
    trips = engine_trips(mob, inc, sites0)
    old = in_window(trips, (TS("2012-10-01"), TS("2016-12-31")))

    late = engine_trips(load_mobilisations("2017-01-01", "2026-07-31"), load_incidents("2017-01-01", "2026-07-31"), sites0)
    lc = pd.concat([label_check(old, sites0), label_check(late, sites0)], ignore_index=True)
    del late
    lc.to_csv(DIAG / "label_check.csv", index=False)
    print(f"label check: {len(lc)} station-half-years; best site is not the label:\n"
          + lc[lc["best_site"] != lc["label"]].to_string(index=False), flush=True)

    okr, dock = stay_at(old, "OLD KENT ROAD", "DEPTFORD", sites0), stay_at(old, "DOCKHEAD", "DEPTFORD", sites0)
    print("Old Kent Road engine at Deptford:", okr, "\nDockhead engine at Deptford (label still Dockhead):", dock, flush=True)

    original = [{"st": r.station, "at": r.moved_to, "from": TS(r.start), "to": TS(r.end), "n": len(str(r.own_engines).split())} for r in ev.itertuples()]
    # Corrected positions. Deptford's own engine is logged at New Cross until 9 May 2016 (the event list ended it on
    # 15 Nov 2015 because Dockhead's engine began to be logged as "Deptford").
    corrected = [dict(p) for p in original]
    for p in corrected:
        if p["st"] == "DEPTFORD":
            p["to"] = TS("2016-05-09")
        if p["st"] == "DOCKHEAD":
            p["from"] = dock[0]
    corrected.append({"st": "OLD KENT ROAD", "at": "DEPTFORD", "from": okr[0], "to": okr[1], "n": 1})

    cells = build_demand_grid(inc, lat_col="dest_lat", lon_col="dest_lon", cell_km=0.9)
    areas = {s: cell_owners(in_window(trips, wins[s]["area"]), cells) == s for s in wins}
    control = ~np.logical_or.reduce(list(areas.values()))
    inc_old = in_window(inc, tuple(map(TS, ERAS["2013-16"])))
    T_old = travel_matrices(sites0, cells, inc_old, joblib.load(PRE2014_MODEL))
    T_new = current_matrices(sites0, cells, in_window(inc, tuple(map(TS, ERAS["2023"]))))
    base = {k: i for i, k in enumerate(sites0["key"])}

    def predict(places):
        mrow = {p["st"]: len(sites0) + i for i, p in enumerate(places)}
        dest = [base[p["at"]] for p in places]
        sites = pd.concat([sites0, pd.DataFrame([{"site_name": f"{p['st']} at {p['at']}", "lat": sites0["lat"][d], "lon": sites0["lon"][d],
                                                  "is_existing": True, "key": f"MOVED:{p['st']}"} for p, d in zip(places, dest)])], ignore_index=True)
        n = {p["st"]: p["n"] for p in places}
        turn = {p["st"]: float(turnout_in(trips, (p["from"] - pd.Timedelta(days=365), p["from"] - pd.Timedelta(days=1))).get(p["st"], np.nan)) for p in places}
        res, nets = {}, {}
        for r in ev.itertuples():
            w = wins[r.station]
            T = {k: np.vstack([M, M[dest]]) for k, M in (T_new if r.station in CURRENT_MODEL else T_old).items()}
            spans = {p["st"]: (p["from"], p["to"]) for p in places}
            gone_d = in_place(w["during"], spans)
            assert r.station in gone_d
            preds = []
            for c in ("before", "after"):
                if c not in w:
                    continue
                gone_c = in_place(w[c], spans)

                def layout(win, gone):
                    return np.r_[np.setdiff1d(open_rows(sites0, win), [base[g] for g in gone]), [mrow[g] for g in gone]].astype(int)

                mv = [{"row": mrow[g], "from": base[g], "n": n[g], "turnout": None if g == r.station else turn[g]} for g in sorted(set(gone_c) | set(gone_d))]
                h = Half(cmp=w[c], during=w["during"], open_cmp=layout(w[c], gone_c), open_during=layout(w["during"], gone_d), moved=mv)
                preds.append(predicted_half(T, sites, inc, mob, trips, h, cells, areas[r.station], control, None))
                nets[f"{r.station} {c}"] = {"comparison": gone_c, "during": gone_d, "predicted": {k: round(v, 1) for k, v in preds[-1].items()}}
            res[r.station] = {k: float(np.mean([p[k] for p in preds])) for k in preds[0]}
        return pd.DataFrame(res).T, nets

    official = pd.read_csv(OUT / "relocation_test.csv").set_index("station")
    p0, _ = predict(original)
    gap = max(float((p0[k] - official[f"pred: {k}"]).abs().max()) for k in p0)
    print(f"code check: largest gap to Test A's predictions {gap:.3f} s", flush=True)
    assert gap < 0.05, "does not reproduce Test A"
    rt.busy_rates = busy_rates_true
    p_flag, _ = predict(original)  # the busy-flag change alone
    p1, nets = predict(corrected)

    halves = {}
    for s in ("DOCKHEAD",):  # recorded effect per comparison window
        for c in ("before", "after"):
            h = Half(cmp=wins[s][c], during=wins[s]["during"], open_cmp=np.array([]), open_during=np.array([]))
            halves[f"{s} {c}"] = round(recorded_half(inc, h, cells, areas[s], control, np.random.default_rng(0), 0)[0], 1)

    sc = official.index[official["set"] == "scored"]
    wt = official.loc[sc, "area_calls_during"].to_numpy(float)
    res = json.loads((OUT / "result.json").read_text())
    rec = official.loc[sc, "recorded_s"]
    clear = (official.loc[sc, "lo"] > 0) | (official.loc[sc, "hi"] < 0)
    score = {}
    for name, P in (("as tested", p0), ("busy flag only", p_flag), ("positions corrected", p1)):
        score[name] = {}
        for k in P:
            x = P.loc[sc, k]
            score[name][k] = {"signs_ok": bool((np.sign(x[clear]) == np.sign(rec[clear])).all()), "overall_pred_s": round(float(x @ wt / wt.sum()), 1),
                              "mae_s": round(float((x - rec).abs().mean()), 1)}
    t = official[["event", "set", "recorded_s", "lo", "hi"]].copy()
    for k in p0:
        t[f"as tested: {k}"], t[f"corrected: {k}"] = p0[k].round(1), p1[k].round(1)
    t.to_csv(DIAG / "corrected_positions.csv")
    out = {"status": "after-the-fact diagnosis; Test A's official result stays FAILED", "okr_engine_at_deptford": [str(d.date()) for d in okr],
           "dockhead_engine_at_deptford": [str(dock[0].date()), "2016-05-10"], "deptford_engine_at_new_cross_until": "2016-05-09",
           "code_check_gap_s": round(gap, 3), "overall_recorded": [res["overall_recorded_s"], res["overall_lo"], res["overall_hi"]],
           "dockhead_recorded_per_window": halves, "scores": score, "networks": nets}
    (DIAG / "diagnosis.json").write_text(json.dumps(out, indent=1))
    pd.set_option("display.width", 220)
    show = t[["recorded_s", "lo", "hi"]].assign(tested=p0[PRIMARY].round(1), flag=p_flag[PRIMARY].round(1), corrected=p1[PRIMARY].round(1))
    print(show.to_string())
    print(json.dumps({k: out[k] for k in out if k != "networks"}, indent=1))
    print("busy rates at temporary bases:", BUSY_LOG[-14:])
    for k in nets:
        print(k, nets[k]["comparison"], "->", nets[k]["during"], nets[k]["predicted"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
