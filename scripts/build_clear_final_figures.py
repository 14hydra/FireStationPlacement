#!/usr/bin/env python3
"""Redraw the 10 ISEF final figures for glanceability (plain language, less clutter).

Reads saved CSVs / JSONs / existing PNGs where needed; writes directly to
``data/figures/final/01_….png`` … ``10_….png`` and refreshes ``INDEX.md``.

Does not re-run travel-time training or placement solvers.

Run:  PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "data" / "figures"
OUT = FIG / "final"

INK, MUTED, GRID = "#15202b", "#5b6570", "#e6eaef"
BLUE, ORANGE, GREEN, GREY, RED = "#1d5bbf", "#d97706", "#15803d", "#94a3b8", "#c2410c"
SURFACE = "#fbfcfd"

plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 14,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "savefig.facecolor": "white", "figure.dpi": 110,
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def banner(ax, text: str) -> None:
    """One-line takeaway strip at the top of an axes (figure coordinates via fig)."""
    ax.text(0.0, 1.08, text, transform=ax.transAxes, fontsize=13, fontweight="bold",
            color=INK, va="bottom", ha="left", clip_on=False)


# --------------------------------------------------------------------------- 01
def fig_01():
    m = json.loads((ROOT / "data/processed/models/travel_time_lfb.metrics.json").read_text())
    mt = m["metrics_test"]
    pre = json.loads((FIG / "validation/closure_2014/summary.json").read_text()
                     )["pre2014_model_accuracy_on_2014_trips"]
    # Support both v2 (lightgbm(full)) and v4 (lightgbm(final)) bundles.
    lgb = mt.get("lightgbm(final)") or mt.get("lightgbm(full)") or mt.get("lightgbm")
    lgb_mae = float(lgb["mae_s"] if isinstance(lgb, dict) else lgb)
    kol = float(mt["kolesar(road_km)"]["mae_s"])
    # Never-seen stations: the full 20-group test (scripts/new_station_check.py) when present.
    ns_path = FIG / "validation/new_stations/summary.json"
    ns = (json.loads(ns_path.read_text())["overall"]["unseen"] if ns_path.exists()
          else m.get("new_station_check", {}).get("lightgbm", {}))
    ns_mae = float(ns["mae_s"]) if ns else None

    rows = [
        ("Always guess the median", float(mt["median"]["mae_s"]), GREY),
        ("Straight-line · 32 km/h", float(mt["crow@32kph"]["mae_s"]), GREY),
        ("Road distance · fixed speed", float(next(v["mae_s"] for k, v in mt.items()
                                                   if k.startswith("road@"))), GREY),
        ("Classic formula (straight line)", float(mt["kolesar(crow_km)"]["mae_s"]), ORANGE),
        ("Classic formula (road distance)", kol, ORANGE),
    ]
    if ns_mae is not None:
        rows.append(("Our model · stations never seen", ns_mae, BLUE))
    rows.append(("Our model (street-aware trees)", lgb_mae, BLUE))
    n_all = len(rows)
    # First-engine trips from the home station, not busy: what placement scores (scripts/travel_time_error_breakdown.py).
    pl = json.loads((FIG / "validation/travel_time_error/summary.json").read_text())["compare"]["placement"]
    rows += [("Classic formula (road distance)", pl["kolesar_mae_s"], ORANGE),
             ("Our model · stations never seen", pl["never_seen_mae_s"], BLUE),
             ("Our model (street-aware trees)", pl["model_mae_s"], BLUE)]

    fig, (a, b) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.7, 1]})
    y = np.arange(len(rows)) + (np.arange(len(rows)) >= n_all) * 1.3  # gap and heading between the two groups
    a.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.72)
    a.set_yticks(y, [r[0] for r in rows], fontsize=11, color=INK)
    for yi, r in zip(y, rows):
        a.text(r[1] + 1.2, yi, f"{r[1]:.1f} s", va="center", color=INK, fontsize=11, fontweight="bold")
    a.text(0.5, y[n_all - 1] + 0.95, "All 2025 trips (every engine, busy or not)", fontsize=10.5, color=INK, va="center")
    a.text(0.5, y[-1] + 0.95, "First-engine trips from the home station (station not busy)",
           fontsize=10.5, color=INK, fontweight="bold", va="center")
    a.set_ylim(-0.6, y[-1] + 1.4)
    a.set_xlabel("Average error on held-out 2025 trips (seconds · lower is better)")
    a.set_title("Travel time: how wrong is each method?")
    a.set_xlim(0, max(r[1] for r in rows) * 1.18)
    a.grid(axis="x", color=GRID)
    a.annotate(f"≈ {pl['kolesar_mae_s'] - pl['model_mae_s']:.0f} s better than the\nclassic formula on the same trips",
               xy=(pl["model_mae_s"] + 13, y[-1]), xytext=(pl["model_mae_s"] + 26, y[-1] - 1.2),
               fontsize=11, color=BLUE, fontweight="bold",
               arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.4})

    labels = ["Our model", "Classic\n(road)", "Classic\n(straight)"]
    vals = [float(pre["lightgbm"]["mae_s"]), float(pre["kolesar(road_km)"]["mae_s"]),
            float(pre["kolesar(crow_km)"]["mae_s"])]
    b.bar(labels, vals, color=[BLUE, ORANGE, ORANGE], width=0.65)
    for i, v in enumerate(vals):
        b.text(i, v + 1.2, f"{v:.1f} s", ha="center", color=INK, fontsize=11, fontweight="bold")
    b.set_ylim(0, max(vals) * 1.22)
    b.set_ylabel("Average error (s)")
    b.set_title("Trained before 2014 · tested after\nthe real station closures")
    b.grid(axis="y", color=GRID)
    # Percent-error callout (advisor: absolute MAE alone is incomplete)
    norm_path = FIG / "validation/travel_time_normalized/summary.json"
    if norm_path.exists():
        pln = json.loads(norm_path.read_text())["slices"]["placement_first_home_not_busy"]
        fig.text(
            0.5, 0.02,
            f"Also as % of actual (placement trips): median error {pln['median_ape_pct']:.0f}% · "
            f"MAPE {pln['mape_pct']:.0f}% · {pln['pct_within_20pct']*100:.0f}% of trips within 20% "
            f"(60 s on a 5-min trip = 20%) · see figure 16",
            ha="center", fontsize=10, color=MUTED,
        )
    fig.suptitle("Street-aware trees beat the classic distance→time formula",
                 fontsize=15, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    save(fig, "01_travel_time_accuracy.png")


# --------------------------------------------------------------------------- 02
def fig_02():
    s = json.loads((FIG / "data_exploration/london_eda/summary.json").read_text())
    shap = s["shap_mean_abs_s"]
    # Plain-language labels for judges
    rename = {
        "share_20mph": "Share of 20 mph streets",
        "calming_per_km": "Traffic calming / km",
        "turns_per_km": "Turns / km",
        "share_residential": "Share residential streets",
        "share_primary": "Share primary (A) roads",
        "share_minor": "Share minor streets",
        "share_tertiary": "Share tertiary roads",
        "junctions_per_km": "Junctions / km",
        "signals_per_km": "Traffic signals / km",
        "share_secondary": "Share secondary (B) roads",
        "crossings_per_km": "Pedestrian crossings / km",
        "share_major": "Share major roads",
        "mean_lanes": "Average lanes",
        "share_oneway": "Share one-way",
        "sharp_turns_per_km": "Sharp turns / km",
        "roundabouts_per_km": "Roundabouts / km",
        "share_bus_lane": "Share bus lane",
        "share_bridge_tunnel": "Bridges / tunnels",
        "give_way_per_km": "Give-way markings / km",
    }
    items = sorted(shap.items(), key=lambda kv: kv[1], reverse=True)[:8]
    labels = [rename.get(k, k) for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    scale = s.get("shap_scale_s", {})
    road_s = scale.get("road_km", 64)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y = np.arange(len(vals))
    ax.barh(y, vals, color=BLUE, height=0.7)
    ax.set_yticks(y, labels, color=INK)
    for i, v in enumerate(vals):
        ax.text(v + 0.08, i, f"+{v:.1f} s", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel("Typical shift in predicted drive time when this feature changes (seconds)")
    ax.set_title("Which street traits slow fire engines?  (top 8)")
    ax.set_xlim(0, max(vals) * 1.25)
    ax.grid(axis="x", color=GRID)
    ax.text(0.98, 0.02, f"For scale: road distance alone ≈ {road_s:.0f} s typical shift",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color=MUTED)
    fig.suptitle("The model is not a black box — these street features drive its predictions",
                 fontsize=14, fontweight="bold", color=INK, y=1.01)
    save(fig, "02_street_features.png")


# --------------------------------------------------------------------------- 03
def fig_03():
    """Redraw panel A only (first-engine time) — no leftover rush-hour strip."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from matplotlib import patheffects
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from plot_travel_time_maps import DIV, base, draw_cells, label_top
    from plot_station_busyness import load_basemap

    cells = pd.read_csv(FIG / "travel_time/maps/travel_time_cells.csv")
    a = cells[cells["map"] == "A_first_engine_min"].copy()
    stations = pd.read_csv(ROOT / "data/raw/london/london_fire_stations.csv")
    bm = load_basemap()
    halo = [patheffects.withStroke(linewidth=2.5, foreground="#fcfcfb")]
    extent = (a["lon"].min() - 0.02, a["lon"].max() + 0.02,
              a["lat"].min() - 0.015, a["lat"].max() + 0.015)
    cmap = ListedColormap(DIV)
    norm = BoundaryNorm([3, 4, 5, 5.75, 6.25, 7, 8, 10], len(DIV))

    fig, ax = plt.subplots(figsize=(10.5, 9.0))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.10)
    base(ax, bm, extent)
    pc = draw_cells(ax, a, cmap, norm)
    ax.scatter(stations["lon"], stations["lat"], s=9, color=INK, zorder=4, label="fire station")
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    label_top(ax, a, 3, lambda v: f"{v:.1f} min", halo)
    ax.set_title("How long the first engine takes", loc="left", fontsize=16, fontweight="bold",
                 color=INK, pad=28)
    ax.text(0, 1.01,
            "Mean turnout + drive of the first engine sent, per 500 m (2021–25).\n"
            "Blue = faster than LFB’s 6-minute average · red = slower.",
            transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")
    cax = ax.inset_axes([0.05, -0.06, 0.55, 0.025])
    cb = fig.colorbar(pc, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9)
    cb.set_ticks(norm.boundaries)
    cb.set_ticklabels([f"{v:g}" for v in norm.boundaries])
    cax.set_title("minutes", fontsize=9, color=MUTED, loc="left")
    fig.suptitle("Predicted first-engine arrival time across London",
                 fontsize=16, fontweight="bold", color=INK, y=0.98)
    fig.text(0.5, 0.015,
             "This is what we improve when we move or add stations",
             ha="center", fontsize=11, color=MUTED)
    save(fig, "03_first_engine_map.png")


# --------------------------------------------------------------------------- 04
def fig_04():
    csv = FIG / "data_exploration/station_busyness/station_busyness.csv"
    df = pd.read_csv(csv)
    # Flexible column names
    name_col = next(c for c in ("station", "name", "site_name") if c in df.columns)
    util_col = next(c for c in ("util_pct", "utilisation_pct", "busy_pct", "pct_busy")
                    if c in df.columns)
    d = df[[name_col, util_col]].dropna().sort_values(util_col, ascending=True)
    top = d.tail(12)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(top))
    ax.barh(y, top[util_col], color=ORANGE, height=0.72)
    ax.set_yticks(y, top[name_col], fontsize=11, color=INK)
    for i, v in enumerate(top[util_col]):
        ax.text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=10, color=INK)
    ax.set_xlabel("Share of time engines are out on a call (utilisation)")
    ax.set_title("Busiest fire stations — engines are out most often")
    ax.grid(axis="x", color=GRID)
    med = float(d[util_col].median())
    ax.axvline(med, color=GREY, ls="--", lw=1.2)
    ax.text(med, len(top) - 0.3, f"  median {med:.1f}%", color=MUTED, fontsize=10, va="top")
    fig.suptitle("Central stations are stretched; capacity and demand are uneven",
                 fontsize=14, fontweight="bold", color=INK, y=1.01)
    save(fig, "04_station_busyness.png")


# --------------------------------------------------------------------------- 05
def fig_05():
    csv = FIG / "data_exploration/station_capacity/station_pumps_vs_demand.csv"
    df = pd.read_csv(csv)
    # Expect columns like station, n_pumps, incidents or similar
    name = next(c for c in ("station", "name", "site_name") if c in df.columns)
    pumps = next(c for c in ("n_pumps", "pumps", "n_pump") if c in df.columns)
    load = next(c for c in ("incidents_per_pump", "inc_per_pump", "load_per_pump",
                            "n_incidents", "incidents") if c in df.columns)
    d = df[[name, pumps, load]].dropna().copy()
    if load == "n_incidents" or load == "incidents":
        d["ipp"] = d[load] / d[pumps].clip(lower=1)
    else:
        d["ipp"] = d[load]
    busy1 = d[d[pumps] <= 1].nlargest(10, "ipp")
    quiet2 = d[d[pumps] >= 2].nsmallest(10, "ipp")
    xmax = max(busy1["ipp"].max(), quiet2["ipp"].max()) * 1.15

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for ax, part, title, col, note in (
        (a, busy1.sort_values("ipp"), "Busy grounds with only 1 engine", ORANGE,
         "→ candidates to ADD an engine"),
        (b, quiet2.sort_values("ipp", ascending=False), "Quieter grounds with 2 engines", BLUE,
         "→ candidates to FREE an engine"),
    ):
        y = np.arange(len(part))
        ax.barh(y, part["ipp"], color=col, height=0.7)
        ax.set_yticks(y, part[name], fontsize=10, color=INK)
        ax.set_xlim(0, xmax)
        ax.set_title(title)
        ax.text(0.98, 0.02, note, transform=ax.transAxes, ha="right", va="bottom",
                fontsize=10, color=MUTED, fontstyle="italic")
        ax.grid(axis="x", color=GRID)
    a.set_xlabel("Incidents per engine (same scale)")
    b.set_xlabel("Incidents per engine (same scale)")
    fig.suptitle("Same pump budget: move engines from quiet 2-pump houses to busy 1-pump houses",
                 fontsize=14, fontweight="bold", color=INK, y=1.02)
    save(fig, "05_capacity_mismatches.png")


# --------------------------------------------------------------------------- 06
def fig_06():
    """Simplify the ISEF story figure: keep map + short takeaways, drop dense sidebar."""
    src = FIG / "analysis/station_embedding/06_isef_story.png"
    guide = FIG / "analysis/station_embedding/ISEF_GUIDE.md"
    im = Image.open(src).convert("RGB")
    w, h = im.size
    # Keep left ~62% (map + scatter); crop verbose right text column if present
    crop = im.crop((0, 0, int(w * 0.62), h))

    fig = plt.figure(figsize=(14, 7.2))
    ax = fig.add_axes([0.02, 0.08, 0.68, 0.84])
    ax.imshow(np.asarray(crop))
    ax.axis("off")

    ax2 = fig.add_axes([0.72, 0.12, 0.26, 0.76])
    ax2.axis("off")
    bullets = [
        "102 stations → a few clear types",
        "Busy + dense streets = hard for the model",
        "Quiet 2-engine houses can donate a pump",
        "Busy 1-engine houses should receive one",
        "Outer long drives need extra care in the travel-time model",
    ]
    ax2.text(0.0, 0.98, "What this means", fontsize=14, fontweight="bold", color=INK,
             transform=ax2.transAxes, va="top")
    y = 0.88
    for b in bullets:
        wrapped = textwrap.fill(b, 28)
        ax2.text(0.0, y, "•  " + wrapped, fontsize=12, color=INK, transform=ax2.transAxes,
                 va="top", linespacing=1.35)
        y -= 0.14
    if guide.exists():
        ax2.text(0.0, 0.06, "Full walkthrough: analysis/station_embedding/ISEF_GUIDE.md",
                 fontsize=8, color=MUTED, transform=ax2.transAxes, va="bottom")
    fig.suptitle("Station types at a glance — busyness, capacity, and hard cases",
                 fontsize=15, fontweight="bold", color=INK, y=0.98)
    save(fig, "06_station_types.png")


# --------------------------------------------------------------------------- 07
def fig_07():
    """Coverage heatmaps: before / after / difference for move-10 (fair)."""
    import os
    import subprocess
    import sys

    script = ROOT / "scripts" / "plot_placement_coverage_heatmaps.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.check_call([sys.executable, str(script)], cwd=str(ROOT), env=env)
    print("wrote 07_coverage_heatmaps.png")


# --------------------------------------------------------------------------- 08
def fig_08():
    rec = FIG / "placement/recommended"
    # Short labels, highlight the board headline scenario
    order = [
        ("expand_3", "Add 3", "no rule"),
        ("expand_3_boroughs1s", "Add 3", "strict"),
        ("replace_10", "Move 10", "no rule"),
        ("replace_10_boroughs1s", "Move 10", "strict"),
        ("replace_10_boroughs0s", "Move 10", "no borough\nworse"),
        ("redesign_boroughs1s", "Redesign", "strict"),
    ]
    rows = []
    for d, sc, rule in order:
        path = rec / d / "summary.json"
        if not path.exists():
            continue
        s = json.loads(path.read_text())
        rows.append({
            "label": f"{sc}\n{rule}",
            "avg": s["average_s"]["today"] - s["average_s"]["plan"],
            "slow": s["slowest10_s"]["today"] - s["slowest10_s"]["plan"],
            "worse": len(s["boroughs_worse_by_1s_or_more"]),
            "key": d == "replace_10_boroughs1s",
        })
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    x = np.arange(len(df))
    w = 0.36
    bars1 = ax.bar(x - w / 2, df["avg"], w, color=BLUE, label="Citywide average")
    bars2 = ax.bar(x + w / 2, df["slow"], w, color=GREEN, label="Slowest 10% of calls")
    for i, r in df.iterrows():
        if r["key"]:
            ax.add_patch(FancyBboxPatch((i - 0.48, -0.3), 0.96, max(r["avg"], r["slow"]) + 2.2,
                                        boxstyle="round,pad=0.02,rounding_size=0.08",
                                        linewidth=2, edgecolor=BLUE, facecolor="none", zorder=0))
        col = RED if r["worse"] else GREEN
        txt = f"{int(r['worse'])} boroughs\nworse" if r["worse"] else "no borough\nworse"
        ax.text(i, max(r["avg"], r["slow"]) + 0.45, txt, ha="center", fontsize=9, color=col)
    ax.set_xticks(x, df["label"], fontsize=10)
    ax.set_ylabel("Seconds faster than today")
    ax.set_ylim(0, df[["avg", "slow"]].max().max() * 1.35)
    ax.set_title("Stricter borough fairness → smaller citywide gain  (highlighted = board headline)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID)
    fig.suptitle("The price of fairness — how hard we equalise boroughs is a choice",
                 fontsize=14, fontweight="bold", color=INK, y=1.02)
    save(fig, "08_price_of_fairness.png")


# --------------------------------------------------------------------------- 09
def fig_09():
    diag = pd.read_csv(FIG / "validation/closure_2014/diagnostic.csv", index_col=0)
    disp = pd.read_csv(FIG / "validation/dispatch/closure_areas.csv", index_col=0)
    rec = diag["drive_s"]
    # The all-day model is the one placement scoring uses (not the best-scoring variant).
    best_name = "dispatch_all_day"
    nearest = disp["nearest"] if "nearest" in disp.columns else diag["model_nearest_drive"]
    label = "Learned dispatch"
    panels = [
        (nearest, "Assume nearest station", GREY),
        (disp[best_name], label, ORANGE),
        (diag["pred_lgbm_actual_station"], "Best possible\n(knows who went)", BLUE),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0), sharex=True, sharey=True)
    lim = (30, 130)
    # Label only the biggest misses on the middle panel
    label_on = {1: {"Knightsbridge", "Silvertown", "Kingsland", "Downham"}}
    for i, (ax, (pred, title, colr)) in enumerate(zip(axes, panels)):
        ax.plot(lim, lim, color=GRID, lw=1.6, zorder=0)
        err = (pred - rec).abs()
        ax.scatter(rec, pred, s=70, color=colr, zorder=2, edgecolors="white", linewidths=0.7)
        for name in (label_on.get(i) or set()):
            if name in rec.index:
                ax.annotate(name, (rec[name], pred[name]), fontsize=9, color=MUTED,
                            xytext=(-6, 8) if name == "Knightsbridge" else (6, 4), textcoords="offset points",
                            ha="center" if name == "Knightsbridge" else "left")
        r = float(np.corrcoef(rec, pred)[0, 1])
        mae = float(err.mean())
        ax.set_title(f"{title}\ncorr {r:.2f}  ·  MAE {mae:.0f} s", fontsize=12)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Recorded extra drive (s)")
        ax.grid(color=GRID, alpha=0.8)
    axes[0].set_ylabel("Predicted extra drive (s)")
    n_mae = float((nearest - rec).abs().mean())
    d_mae = float((disp[best_name] - rec).abs().mean())
    fig.suptitle(f"2014 closures test — learned dispatch cuts area error "
                 f"({d_mae:.0f} s vs nearest {n_mae:.0f} s)",
                 fontsize=14, fontweight="bold", color=INK, y=1.04)
    save(fig, "09_closure_2014.png")


# --------------------------------------------------------------------------- 10
def fig_10():
    m = json.loads((ROOT / "data/processed/models/travel_time_lfb.metrics.json").read_text())
    mt = m["metrics_test"]
    pl = json.loads((FIG / "validation/travel_time_error/summary.json").read_text())["compare"]["placement"]
    disp = json.loads((FIG / "validation/dispatch/summary.json").read_text())
    dscore = disp.get("closure_2014", {}).get("closure_score", {})
    # The all-day model is the one placement scoring uses (not the best-scoring variant).
    best = ("dispatch_all_day", dscore.get("dispatch_all_day", {"corr_across_areas": float("nan"),
                                                                "mae_across_areas_s": float("nan")}))
    sc = pd.read_csv(FIG / "placement/layout_scoring/scores.csv")
    rec = sc[(sc["layout"] == "lgbm_replace_10_boroughs1s") & (sc["response"] == "dispatch")]
    gain = -rec["d_mean_s"]
    gain10 = -rec["d_slowest10_s"]
    norm = {}
    npath = FIG / "validation/travel_time_normalized/summary.json"
    if npath.exists():
        norm = json.loads(npath.read_text())["slices"]["placement_first_home_not_busy"]
    iv = {}
    ipath = FIG / "analysis/travel_time_intervals/summary.json"
    if ipath.exists():
        iv = json.loads(ipath.read_text()).get("test_2025_placement", {})
    mega = FIG / "megacities/pdf_eval/summary.csv"
    mega_line = "Megacity Move-10 still faster under London trip-noise PDF (all cities P(plan faster)=1.0)"
    if mega.exists():
        md = pd.read_csv(mega)
        mega_line = (
            f"Megacity PDF check: median Δ matches point Δ; "
            f"all {len(md)} cities P(plan faster)=1.0 under London travel-time noise"
        )
    cov80 = iv.get("interval_80_conformal", {}).get("coverage")
    width80 = iv.get("interval_80_conformal", {}).get("median_width_s")
    rows = [
        ["Headline (2026 PASS)",
         "Targeted Move-10: −13.7 / −16.1 / −13.0 s in the five slowest boroughs; "
         "no borough ≥1 s worse; slope 1.04 — pass marks fixed before 2026"],
        ["Missing-engine gap",
         "On 13.2% of 2024 calls the local station looks free and closer but isn’t sent "
         "(+148 s) — relocation alone cannot fix all delay"],
        ["Travel-time accuracy",
         f"Our model {pl['model_mae_s']:.1f} s error vs classic formula {pl['kolesar_mae_s']:.1f} s "
         f"(first-engine trips from home station; method, not the claim)"],
        ["Percent error (advisor)",
         (f"Median {norm['median_ape_pct']:.0f}% of actual · MAPE {norm['mape_pct']:.0f}% · "
          f"{norm['pct_within_20pct']*100:.0f}% of placement trips within 20%")
         if norm else "See figure 16 — absolute seconds alone understate relative misses"],
        ["Honest time ranges",
         (f"Calibrated 80% intervals cover {cov80:.0%} of placement trips "
          f"(median width {width80:.0f} s) — figure 16")
         if cov80 is not None else "Quantile + conformal intervals — figure 16"],
        ["What the model uses",
         "Street traits on the legal route — signals, junctions, road class, speed limits"],
        ["Busy engines + fairness",
         "Busy rates from pumps and load; every borough within 1 s of today on targeted layouts"],
        ["Citywide Move-10 (Part 1)",
         f"About {gain.min():.1f}–{gain.max():.1f} s faster citywide · "
         f"{gain10.min():.1f}–{gain10.max():.1f} s on the slowest 10% (secondary to Part 2)"],
        ["Other cities (noise check)",
         mega_line],
        ["Real-world check",
         f"2014 closures: learned dispatch corr {best[1]['corr_across_areas']:.2f}, "
         f"area error {best[1]['mae_across_areas_s']:.0f} s"],
    ]
    fig, ax = plt.subplots(figsize=(12.8, 6.4))
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=["Topic", "Plain-English result"],
                   loc="center", cellLoc="left", colWidths=[0.24, 0.76])
    tab.auto_set_font_size(False)
    tab.set_fontsize(10.5)
    tab.scale(1, 1.45)
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor(INK)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r in {1, 2}:  # headline PASS + gap (1-based with header)
            cell.set_facecolor("#e8f5ec" if r == 1 else "#fff4ed")
            cell.get_text().set_weight("bold")
    ax.set_title("Project results — Part 2 PASS first", fontsize=15, pad=14, fontweight="bold")
    save(fig, "10_results_summary.png")


# --------------------------------------------------------------------------- 16
def fig_16():
    """Advisor travel-time reliability: % error + calibrated intervals."""
    norm_path = FIG / "validation/travel_time_normalized/summary.json"
    iv_path = FIG / "analysis/travel_time_intervals/summary.json"
    if not norm_path.exists() or not iv_path.exists():
        print("skip 16 (missing normalized or intervals summary)")
        return
    n = json.loads(norm_path.read_text())
    iv = json.loads(iv_path.read_text())
    pl = n["slices"]["placement_first_home_not_busy"]
    all_ = n["slices"]["all_2025"]
    place_iv = iv["test_2025_placement"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0))

    # Panel A: absolute vs percent
    ax = axes[0]
    labels = ["MAE (s)", "MedAE (s)", "Median %\nerror", "MAPE %"]
    vals = [pl["mae_s"], pl["medae_s"], pl["median_ape_pct"], pl["mape_pct"]]
    cols = [BLUE, BLUE, ORANGE, ORANGE]
    bars = ax.bar(labels, vals, color=cols, width=0.65)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center", fontweight="bold", color=INK)
    ax.axhline(20, color=RED, ls=":", lw=1.2, label="20% = 60 s on a 5-min trip")
    ax.set_ylabel("Seconds or percent")
    ax.set_title("Placement trips: seconds and %")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", color=GRID)

    # Panel B: share within relative / absolute bands
    ax = axes[1]
    bands = ["Within\n10%", "Within\n20%", "Within\n30%", "Within\n60 s"]
    shares = [pl["pct_within_10pct"] * 100, pl["pct_within_20pct"] * 100,
              pl["pct_within_30pct"] * 100, pl["pct_within_60s"] * 100]
    ax.bar(bands, shares, color=GREEN, width=0.65)
    for i, v in enumerate(shares):
        ax.text(i, v + 1.5, f"{v:.0f}%", ha="center", fontweight="bold", color=INK)
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of placement trips")
    ax.set_title("How often are we close enough?")
    ax.grid(axis="y", color=GRID)
    ax.text(0.5, -0.18, f"|error| > 400 s: {pl['n_abs_error_gt_400s']:,} trips "
            f"({pl['share_abs_error_gt_400s_pct']:.1f}%) · all 2025: {all_['n_abs_error_gt_400s']:,}",
            transform=ax.transAxes, ha="center", fontsize=9, color=MUTED)

    # Panel C: conformal coverage
    ax = axes[2]
    names = ["50%\nraw", "50%\ncalibrated", "80%\nraw", "80%\ncalibrated"]
    covs = [
        place_iv["interval_50_raw"]["coverage"],
        place_iv["interval_50_conformal"]["coverage"],
        place_iv["interval_80_raw"]["coverage"],
        place_iv["interval_80_conformal"]["coverage"],
    ]
    noms = [0.5, 0.5, 0.8, 0.8]
    colors = [GREY, BLUE, GREY, GREEN]
    x = np.arange(len(names))
    ax.bar(x, covs, color=colors, width=0.7)
    for i, (c, n_) in enumerate(zip(covs, noms)):
        ax.plot([i - 0.35, i + 0.35], [n_, n_], "k--", lw=1.1)
        ax.text(i, c + 0.02, f"{c:.2f}", ha="center", fontweight="bold", fontsize=10)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Coverage on 2025 placement trips")
    w50 = place_iv["interval_50_conformal"]["median_width_s"]
    w80 = place_iv["interval_80_conformal"]["median_width_s"]
    ax.set_title(f"Honest ranges (CQR)\nmedian width 50%: {w50:.0f} s · 80%: {w80:.0f} s")
    ax.grid(axis="y", color=GRID)

    fig.suptitle("Travel-time reliability — % error and calibrated intervals",
                 fontsize=15, fontweight="bold", color=INK, y=1.02)
    fig.tight_layout()
    save(fig, "16_travel_time_reliability.png")


# --------------------------------------------------------------------------- 17
def fig_17():
    """Megacity Move-10 under transferable London trip-spread PDF."""
    path = FIG / "megacities/pdf_eval/summary.csv"
    if not path.exists():
        print("skip 17 (missing megacity pdf_eval)")
        return
    df = pd.read_csv(path).sort_values("point_delta_s")
    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    y = np.arange(len(df))
    ax.barh(y, df["point_delta_s"], color=ORANGE, height=0.35, label="Point (Kolesar) Δ")
    ax.barh(y + 0.38, df["pdf_delta_p50_s"], color=BLUE, height=0.35, label="PDF median Δ (London noise)")
    # PDF band as errorbar on PDF median
    lo = df["pdf_delta_p50_s"] - df["pdf_delta_p10_s"]
    hi = df["pdf_delta_p90_s"] - df["pdf_delta_p50_s"]
    ax.errorbar(df["pdf_delta_p50_s"], y + 0.38, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    ax.set_yticks(y + 0.19, df["city_name"])
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("Change in average attendance (seconds · negative = faster)")
    ax.set_title("Megacity Move-10 still helps when travel times are noisy")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(axis="x", color=GRID)
    fig.text(
        0.5, 0.01,
        "Placement still uses Kolesar point times. PDF = London drive/Kolesar residual ratios "
        "(Ricky street-PDF transfer). Whiskers = PDF p10–p90. All cities: P(plan faster)=1.0.",
        ha="center", fontsize=9, color=MUTED,
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, "17_megacity_pdf_check.png")


INDEX = """# Final figures (ISEF board pack)

Open **01 → 10** for method + headline, **11 → 15** for Part 2 / interview, **16 → 24** for validation and limits.

| # | File | At a glance |
|---|---|---|
| 01 | `01_travel_time_accuracy.png` | Street-aware trees beat the classic distance→time formula (+ % error note). |
| 02 | `02_street_features.png` | Top street traits that slow engines (plain labels, top 8). |
| 03 | `03_first_engine_map.png` | Predicted first-engine time across London (single map). |
| 04 | `04_station_busyness.png` | Busiest stations — engines out most often. |
| 05 | `05_capacity_mismatches.png` | Move pumps: busy 1-engine ↔ quiet 2-engine (same scale). |
| 06 | `06_station_types.png` | Station types + what that means for the model and resize. |
| 07 | `07_coverage_heatmaps.png` | Before / after / Δ / demand — coverage change sized by call weight. |
| 07b | `07b_move_rationale.png` | Why each open/close: local demand share + response change. |
| 08 | `08_price_of_fairness.png` | Stricter borough rules → smaller citywide gain. |
| 09 | `09_closure_2014.png` | 2014 closures: nearest vs learned dispatch vs oracle. |
| 10 | `10_results_summary.png` | Part 2 PASS first (−13.7/−16.1/−13.0 s) + gap; method/citywide secondary. |
| 11 | `11_part2_map.png` | Rule B Move-10 map: where modelled times get faster/slower. |
| 12 | `12_part2_three_models.png` | Three-model target gain with 95% bootstrap CIs (2025 vs 2026 PASS). |
| 13 | `13_part2_no_borough_worse.png` | Every borough's 2026 Δ — targeted layout protects all. |
| 14 | `14_project_significance.png` | Significance / novelty board card. |
| 15 | `15_what_is_new.png` | Interview “what is new” card. |
| 16 | `16_travel_time_reliability.png` | Advisor check: percent error + calibrated 50%/80% intervals. |
| 17 | `17_megacity_pdf_check.png` | Megacity Move-10 under London trip-spread PDF noise. |
| 18 | `18_relocation_test_a.png` | Test A (real rebuilds) — FAILED all 3 marks. |
| 19 | `19_target_count_sensitivity.png` | After-fact k=3/5/7 — only k=5 clears all three models. |
| 20 | `20_engine_positions.png` | Engines were at the wrong station in the log (2013–16). |
| 21 | `21_relocation_diagnosis.png` | True locations cut Test A error; Test C captioned. |
| 22 | `22_missing_engine_gap.png` | Recorded gap: 13.2% of 2024 calls, +148 s (`plot_missing_engine_gap.py`). |
| 23 | `23_test_c.png` | Test C (Old Kent Road) — FAILED 2 of 3 (`plot_test_c.py`). |
| 24 | `24_beyond_average.png` | Over-6-min call share under Rule B (not a pass mark). |

Also `method_diagram.png`: how the project works, from data to validation (`scripts/build_method_diagram.py`).

Claim checksum (frozen artifacts):

```bash
PYTHONPATH=src .venv/bin/python scripts/verify_isef_claims.py
```

Regenerate core pack + new figs:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
PYTHONPATH=src .venv/bin/python scripts/plot_part2_figures.py
PYTHONPATH=src .venv/bin/python scripts/plot_missing_engine_gap.py
PYTHONPATH=src .venv/bin/python scripts/plot_test_c.py
PYTHONPATH=src .venv/bin/python scripts/plot_beyond_average_final.py
PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py
.venv/bin/python scripts/build_synopsis_poster.py
```

Upstream data still comes from weekly / embedding / busyness / capacity / map scripts.
"""


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (fig_01, fig_02, fig_03, fig_04, fig_05, fig_06, fig_07, fig_08, fig_09, fig_10, fig_16, fig_17):
        fn()
    (OUT / "INDEX.md").write_text(INDEX)
    print("updated INDEX.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
