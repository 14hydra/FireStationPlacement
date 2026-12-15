# Final figures

See [INDEX.md](INDEX.md). Start with **00_roadmap.png**, then **01…10**, Part 2 **11–15**, validation **16–24**.

**14_project_significance.png** and **15_what_is_new.png** are the significance / novelty board cards (pre-registered 2026 promise + missing-engine gap). Regenerate with `scripts/build_project_infographic.py`. See also `docs/novelty_board.md`.

Claim checksum (frozen artifacts must still match board numbers):

```bash
PYTHONPATH=src .venv/bin/python scripts/verify_isef_claims.py
```

```bash
PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
PYTHONPATH=src .venv/bin/python scripts/plot_part2_figures.py
PYTHONPATH=src .venv/bin/python scripts/plot_missing_engine_gap.py
PYTHONPATH=src .venv/bin/python scripts/plot_test_c.py
PYTHONPATH=src .venv/bin/python scripts/plot_beyond_average_final.py
PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py
.venv/bin/python scripts/build_synopsis_poster.py
```
