# What is new? (board / interview card)

Use plain words. Do **not** lead with “we invented fire-station placement.”

**Primary board:** `data/figures/synopsis_poster/synopsis_poster.png`  
(filled Part-2 story; copy in `docs/synopsis_board_copy.md`)

## One-sentence novelty

We learn how London’s streets slow fire engines, check that on a real station closure, write a pass/fail promise *before* seeing 2026, and also show a recorded delay when the local engine looks free but isn’t sent.

## Three easy points to say

1. **Promise first, then test**  
   Targets and pass marks were fixed before 2026. Targeted Move-10 PASSed: about **13–16 s** faster in the five slowest boroughs, **no borough ≥1 s worse**.

2. **Hidden delay in the records**  
   On about **13%** of calls the local station looks free and closer, but another arrives first — about **+148 s** slower. Moving stations alone cannot fix all of that.

3. **Streets + a real closure**  
   Travel times use street traits from real LFB trips (not distance alone), and we check against the **2014** closures with a learned dispatch model.

## 60–90 s interview pitch

We asked whether moving a few fire stations can speed up London's five slowest boroughs without making any borough worse. Before looking at 2026, we wrote the targets and pass marks. On January–July 2026 the layout passed under three travel models: 13 to 16 seconds faster in those boroughs, no borough one second or more worse. We also found that on about 13% of calls the local engine looks free but isn't sent — those calls are about two and a half minutes slower, so relocation alone has a ceiling. The main limit: these gains are modelled; no station has moved. We also ran two fixed tests on real engine moves during rebuilds, and both failed: one mostly because the log had engines at the wrong station, the other with the right direction but about 20% too small.

## Limits to say out loud (interview strength)

- **Test A (real rebuilds) FAILED** on the fixed marks (`docs/results.md` §3.4). Part 2 stays modelled. The two big
  misses (Dockhead, Deptford) trace mainly to wrong engine locations in the log (§3.5). With true locations the error per
  event falls from 31.7 s to 10.2 s, but we found that after the result, so it does **not** create a pass.
- **Test C (Old Kent Road's unlogged move) FAILED**, 2 of 3 marks (§3.6). Predicted +71 s before looking; recorded +89 s
  [77, 102]. Right direction, about 20% too small. One event only.
- Results are modelled on new calls; no station has moved for Part 2.
- Borough averages are protected; ~1.5–2% of calls are still 30+ s slower.

## What not to claim as the new part

- “Putting stations on a map” (old OR literature)
- “Our MAE is a few seconds better” as the whole story
- Citywide Move-10 (~2–6 s) as the headline
- NYC / megacity open data as full proof of transfer
- PDF or conformal intervals as the main result
- That Test A or Test C passed, or that dropping or correcting Dockhead/Deptford after the fact makes Test A a pass
- That overlapping rebuilds caused Test A's misses (the test modelled the overlaps)

## Figures

- `data/figures/synopsis_poster/synopsis_poster.png` — **competition board** (filled)
- `data/figures/final/14_project_significance.png` — promise + gap + results  
- `data/figures/final/15_what_is_new.png` — interview one-pager (includes 60–90 s pitch)  
- `data/figures/final/11_part2_map.png` / `12` / `13` — Part 2 evidence on the board  
- `data/figures/final/16_travel_time_reliability.png` — % error + calibrated intervals (method)  
- `data/figures/final/17_megacity_pdf_check.png` — other cities under travel-time noise (check only)  
- `data/figures/final/18_relocation_test_a.png` — Test A FAIL (recorded vs predicted)  
- `data/figures/final/19_target_count_sensitivity.png` — after-fact k=3/5/7 check  
- `data/figures/final/20_engine_positions.png` / `21_relocation_diagnosis.png` — real engine moves, on the board  

Regenerate:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py
.venv/bin/python scripts/plot_engine_positions.py
.venv/bin/python scripts/plot_relocation_diagnosis.py
.venv/bin/python scripts/build_synopsis_poster.py
```
