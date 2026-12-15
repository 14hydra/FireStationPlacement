# Final figures (ISEF board pack)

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
