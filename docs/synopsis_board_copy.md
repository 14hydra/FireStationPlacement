# Synopsis board copy (source of truth)

Filled text for `scripts/build_synopsis_poster.py`. Numbers from `docs/results.md` §5.8 and §2b.
Do not invent metrics here — change results.md first.

## Header

- **Title:** Faster Help for London's Slowest Boroughs: Relocating Fire Stations with Street-Learned Travel Times
- **Authors:** Ricky Zhao and Sarp Akalin (ASI) · Synopsys / CSEF / ISEF

## Question (hero right)

Can relocating a few fire stations make London's five slowest boroughs clearly faster without making any borough slower?

## Pass marks (fixed before 2026)

Written and committed in `docs/prediction_2026.md` before scoring Jan–Jul 2026 calls.

1. Target boroughs ≥10 s faster under LightGBM, road Kolesar, and straight-line Kolesar
2. No borough ≥1 s worse under any of the three models
3. Outer-London drive slope of recorded on modelled time in [0.9, 1.1]

**Targets (recorded 2024 slowest):** Hillingdon, Havering, Enfield, Bromley, Redbridge  
**Layout:** Rule B targeted Move 10 (new sites within 300 m of commercial/industrial land)

## 2026 result — PASS

| Model | Target Δ (s) | London Δ (s) | Worst borough |
|---|---:|---:|---:|
| LightGBM | −13.7 | −2.4 | 0.0 |
| Road Kolesar | −16.1 | −2.8 | +0.1 |
| Straight-line Kolesar | −13.0 | −2.2 | +0.4 |

- Slope check: **1.04** [1.01, 1.07] — PASS
- Concentration: ~25–36 s in Havering and Redbridge; Havering under the 6-minute borough average under every model
- Citywide Move 10 gives these boroughs about half as much (−7.1 / −9.8 / −7.5)

## Gap (limit of relocation alone)

On **13.2%** of 2024 calls the local station looks free and closer, but another arrives first — about **+148 s** slower. Moving stations alone cannot fix all of that.

## Figure captions

| Figure | Caption |
|---|---|
| `11_part2_map.png` | Main layout on 2026 calls (LightGBM): where first-engine times get faster or slower after 10 Rule B moves. |
| `12_part2_three_models.png` | Target-borough gain under three travel models — 2025 background vs fixed 2026 test (PASS). |
| `13_part2_no_borough_worse.png` | Every London borough's 2026 change: targeted Move 10 protects all; citywide/planner do not under Kolesar. |
| `01_travel_time_accuracy.png` | Method: street-learned travel time — placement MAE 45.5 s vs classic formula 53.8 s (not the headline claim). |
| `09_closure_2014.png` | Reality check: 2014 station closures — learned dispatch corr 0.59 vs nearest 0.42. |
| `14_project_significance.png` | What is new: promise-first PASS + recorded missing-engine gap + streets checked on a real closure. |

## Small type / caveats (footer)

- Results are **modelled** on new calls — no station has actually moved.
- **Test A (real 2013–16 rebuilds) FAILED** the fixed marks — Part 2 is not yet validated by physical moves; the miss
  clusters in overlapping concurrent rebuilds (Dockhead–Deptford).
- Protection is for **borough averages**; about 1.5–2% of calls are still 30+ s slower.
- Rule B layout was chosen after seeing 2025; **2026 is the confirmatory test** fixed in advance.
- Travel MAE ~21% of a typical drive; ML vs formulas changes siting by &lt;1 s (Part 1).
- Megacity / PDF / intervals are noise and reliability checks — not external proof of savings.
- Target-count check (after fact): k=3 and k=7 miss the 10 s bar under straight-line Kolesar; k=5 holds.

## 60–90 s interview pitch

We asked whether moving a few fire stations can speed up London's five slowest boroughs without making any borough worse. Before looking at 2026, we wrote the targets and pass marks. On January–July 2026 the layout passed under three travel models: 13 to 16 seconds faster in those boroughs, no borough one second or more worse. We also found that on about 13% of calls the local engine looks free but isn't sent — those calls are about two and a half minutes slower, so relocation alone has a ceiling. We pre-registered a second test on real station rebuilds; that test failed, mostly where two rebuilds overlapped, so Part 2 stays a modelled result until physical moves are checked cleanly.

## What not to lead with

- Citywide Move-10 gains of ~2–6 s
- MAE a few seconds better than Kolesar as the whole story
- Megacity maps as transfer proof
- “We invented fire-station placement”
