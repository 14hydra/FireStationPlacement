# Final figures

See [INDEX.md](INDEX.md). Start with **00_roadmap.png**, then **01…10**, then **16–17** for the newer travel-time reliability and megacity PDF checks.

**14_project_significance.png** and **15_what_is_new.png** are the significance / novelty board cards (pre-registered 2026 promise + missing-engine gap). Regenerate with `scripts/build_project_infographic.py`. See also `docs/novelty_board.md`.

```bash
PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py
```
