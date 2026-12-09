# Final figures (ISEF board pack)

Ten figures that tell the whole project. Open **01 → 10** in order, then **16–17** for new validation.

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
| 16 | `16_travel_time_reliability.png` | Advisor check: percent error + calibrated 50%/80% intervals. |
| 17 | `17_megacity_pdf_check.png` | Megacity Move-10 under London trip-spread PDF noise. |

Also `method_diagram.png`: how the project works, from data to validation (`scripts/build_method_diagram.py`).
| 14 | `14_project_significance.png` | Significance / novelty board card. |
| 15 | `15_what_is_new.png` | Interview “what is new” card. |

Regenerate:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py
```

Upstream data still comes from weekly / embedding / busyness / capacity / map scripts.
