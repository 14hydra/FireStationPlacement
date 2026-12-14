# Synopsis poster — image sources

**Competition board = Part-2 story with filled copy** (not the empty Part-1 shell).

Poster files (this folder):

| File | What |
|---|---|
| `synopsis_poster.png` | High-res composite (~36×24 in @ 150 dpi) |
| `synopsis_poster.html` | Same layout, print/edit in a browser |

Copy source of truth: [`docs/synopsis_board_copy.md`](../../../docs/synopsis_board_copy.md).

Refresh figures, then rebuild:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py
.venv/bin/python scripts/build_synopsis_poster.py
```

## Figures used

| Position | File in `data/figures/final/` | Role |
|---|---|---|
| Hero left | `11_part2_map.png` | Where calls get faster/slower |
| Hero right | *(text)* | Question + pass marks + 2026 PASS |
| Hero right, left | `20_engine_positions.png` | Where engines really were (`scripts/plot_engine_positions.py`) |
| Hero right, right | `21_relocation_diagnosis.png` | Why Test A missed (`scripts/plot_relocation_diagnosis.py`) |
| Mid left | `12_part2_three_models.png` | Three-model target gain |
| Mid right | `13_part2_no_borough_worse.png` | Every borough protected |
| Bottom 1 | `01_travel_time_accuracy.png` | Method (MAE) |
| Bottom 2 | `09_closure_2014.png` | 2014 reality check |
| Bottom 3 | `14_project_significance.png` | Novelty / significance card |

Part-1 exploratory figures (02–08, citywide Move-10) stay in the notebook / appendix pack — not on this board.
