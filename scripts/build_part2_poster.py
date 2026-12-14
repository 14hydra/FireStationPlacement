#!/usr/bin/env python3
"""Part 2 / competition poster — thin wrapper around the filled synopsis board.

The Synopsys / ISEF board is the Part-2 story (promise-first 2026 PASS).
`build_synopsis_poster.py` is the single source of layout + copy; this script
rebuilds that board and also copies the PNG into ``data/figures/part2_poster/``
so older links keep working.

Run:  .venv/bin/python scripts/build_part2_poster.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_synopsis_poster as bp  # noqa: E402

OUT = bp.ROOT / "data" / "figures" / "part2_poster"


def main() -> int:
    code = bp.main()
    if code != 0:
        return code

    OUT.mkdir(parents=True, exist_ok=True)
    src_png = bp.OUT / "synopsis_poster.png"
    src_html = bp.OUT / "synopsis_poster.html"
    shutil.copy2(src_png, OUT / "part2_poster.png")
    shutil.copy2(src_html, OUT / "part2_poster.html")

    (OUT / "IMAGE_SOURCES.md").write_text(
        "# Part 2 poster\n\n"
        "This folder mirrors the filled competition synopsis board.\n\n"
        "- Layout + copy: `scripts/build_synopsis_poster.py`\n"
        "- Copy source of truth: `docs/synopsis_board_copy.md`\n"
        "- Canonical outputs: `data/figures/synopsis_poster/`\n\n"
        "Rebuild:\n\n"
        "```bash\n"
        "PYTHONPATH=src .venv/bin/python scripts/build_clear_final_figures.py\n"
        "PYTHONPATH=src .venv/bin/python scripts/build_project_infographic.py\n"
        ".venv/bin/python scripts/build_part2_poster.py\n"
        "```\n"
    )
    print("wrote", (OUT / "part2_poster.png").relative_to(bp.ROOT))
    print("wrote", (OUT / "part2_poster.html").relative_to(bp.ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
