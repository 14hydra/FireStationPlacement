# Part 2 poster

This folder mirrors the filled competition synopsis board.

- Layout + copy: `scripts/build_synopsis_poster.py`
- Copy source of truth: `docs/synopsis_board_copy.md`
- Canonical outputs: `data/figures/synopsis_poster/`

Rebuild:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py
PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py
.venv/bin/python scripts/build_part2_poster.py
```
