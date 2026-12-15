#!/usr/bin/env python3
"""ISEF / Synopsys competition synopsis board — Part-2 story with filled copy.

Hierarchy (judges read this in <10 s):
  Header  title + authors
  Hero    11 map | question + pass marks + 2026 PASS strip + real engine moves (20, 21)
  Mid     12 three-model chart | 13 no-borough-worse
  Bottom  01 travel accuracy | 09 2014 closure | 14 significance
  Footer  honest caveats

Copy source of truth: docs/synopsis_board_copy.md
Figures: data/figures/final/ (run build_clear_final_figures.py + build_project_infographic.py first)

Writes:
  data/figures/synopsis_poster/synopsis_poster.html
  data/figures/synopsis_poster/synopsis_poster.png
  data/figures/synopsis_poster/IMAGE_SOURCES.md

Run:  .venv/bin/python scripts/build_synopsis_poster.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "data" / "figures" / "final"
OUT = ROOT / "data" / "figures" / "synopsis_poster"

# Soft slate atmosphere (avoid purple / cream-terracotta / broadsheet defaults).
BG = (244, 247, 250)
PANEL = (255, 255, 255)
INK = (26, 35, 48)
MUTED = (91, 101, 112)
RULE = (210, 218, 226)
BLUE = (29, 91, 191)
GREEN = (21, 128, 61)
ORANGE = (194, 65, 12)
PASS_BG = (232, 245, 236)
PASS_EDGE = (21, 128, 61)
FOOTER_BG = (21, 32, 43)

W, H, DPI = 5400, 3600, 150  # ~36×24 in at 150 dpi

# --- Board copy (mirrors docs/synopsis_board_copy.md) ---
TITLE = (
    "Faster Help for London's Slowest Boroughs: "
    "Relocating Fire Stations with Street-Learned Travel Times"
)
AUTHORS = "Ricky Zhao and Sarp Akalin (ASI)  ·  Synopsys / CSEF / ISEF"
QUESTION = (
    "Can relocating a few fire stations make London's five slowest boroughs "
    "clearly faster without making any borough slower?"
)
PASS_MARKS = [
    "1. Targets ≥10 s faster under LightGBM, road Kolesar, and straight-line Kolesar",
    "2. No borough ≥1 s worse under any of the three models",
    "3. Outer-London drive slope of recorded on modelled time in [0.9, 1.1]",
]
TARGETS_LINE = (
    "Targets (2024 recorded slowest): Hillingdon, Havering, Enfield, Bromley, Redbridge"
)
LAYOUT_LINE = "Layout: Rule B targeted Move 10  ·  pass marks fixed before scoring 2026"
PASS_STRIP = [
    ("−13.7 s", "LightGBM", BLUE),
    ("−16.1 s", "Road Kolesar", BLUE),
    ("−13.0 s", "Straight Kolesar", BLUE),
    ("+0.4 s", "Worst borough", GREEN),
    ("1.04", "Slope check PASS", GREEN),
]
GAP_LINE = (
    "Limit: on 13.2% of 2024 calls the local station looks free and closer, "
    "but another arrives first — about +148 s slower. Relocation alone cannot fix all of that."
)
CAPTIONS = {
    "11": "Main layout on 2026 calls: where first-engine times get faster or slower after 10 Rule B moves.",
    "12": "Target-borough gain under three travel models with 95% bootstrap CIs — 2025 vs fixed 2026 test (PASS).",
    "13": "Every borough's 2026 change: targeted Move 10 protects all; citywide/planner do not under Kolesar.",
    "20": "The log had engines at the wrong station during 2013–16 rebuilds. We found this from trip times; local news supports it.",
    "21": "True locations cut Test A's error from 31.7 to 10.2 s per move. Test C (hidden move): predicted +71 s, recorded +89 s.",
    "22": "Recorded missing-local-engine gap: 13.2% of 2024 calls, +148 s — relocation alone cannot fix all of that.",
    "01": "Method: street-learned travel time — placement MAE 45.5 s vs classic 53.8 s (not the headline).",
    "09": "Reality check: 2014 station closures — learned dispatch corr 0.59 vs nearest 0.42.",
    "14": "What is new: promise-first PASS + recorded missing-engine gap + streets checked on a real closure.",
}
FOOTER = (
    "Caveats: results are modelled on new calls — no station has moved. "
    "Two fixed tests on real engine moves FAILED, so Part 2 is not yet validated by physical moves: "
    "Test A (6 moves; its two big misses trace mainly to wrong engine locations in the log, found afterwards) and "
    "Test C (1 move; right direction, about 20% too small). "
    "Protection is for borough averages (~1.5–2% of calls still 30+ s slower). "
    "Rule B layout chosen after 2025; 2026 is the confirmatory test. "
    "Travel MAE ~21% of a typical drive; ML vs formulas changes siting by <1 s."
)

REAL_HEAD = "Checked on real engine moves: two fixed tests, both FAILED"

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = ("b" if bold else "r", size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for path in candidates:
        try:
            f = ImageFont.truetype(path, size=size)
            _FONT_CACHE[key] = f
            return f
        except OSError:
            continue
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _load(name: str) -> Image.Image:
    path = FINAL / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}; run scripts/build_clear_final_figures.py "
            "and scripts/build_project_infographic.py first"
        )
    return Image.open(path).convert("RGB")


def _fit(img: Image.Image, box: tuple[int, int, int, int], *, cover: bool = False) -> None:
    """Paste ``img`` into ``box`` (l,t,r,b) on the global canvas, letterbox or cover."""
    global canvas, draw
    l, t, r, b = box
    bw, bh = r - l, b - t
    iw, ih = img.size
    scale = max(bw / iw, bh / ih) if cover else min(bw / iw, bh / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    if cover:
        x0 = (nw - bw) // 2
        y0 = (nh - bh) // 2
        resized = resized.crop((x0, y0, x0 + bw, y0 + bh))
        canvas.paste(resized, (l, t))
    else:
        x = l + (bw - nw) // 2
        y = t + (bh - nh) // 2
        draw.rectangle([l, t, r, b], fill=PANEL, outline=RULE, width=2)
        canvas.paste(resized, (x, y))


def _panel(box: tuple[int, int, int, int], *, fill=PANEL, outline=RULE, width: int = 2) -> None:
    l, t, r, b = box
    draw.rectangle([l, t, r, b], fill=fill, outline=outline, width=width)


def _wrap(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        trial = f"{cur} {w}"
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _text(
    xy: tuple[int, int],
    text: str,
    *,
    font: ImageFont.ImageFont,
    fill=INK,
    max_width: int | None = None,
    line_gap: int = 8,
    anchor: str = "la",
) -> int:
    """Draw text; optional wrap. Returns bottom y of last line (approx)."""
    x, y = xy
    if max_width is None:
        draw.text((x, y), text, font=font, fill=fill, anchor=anchor)
        bbox = font.getbbox(text)
        return y + (bbox[3] - bbox[1]) + line_gap
    lines = _wrap(text, font, max_width)
    for i, line in enumerate(lines):
        draw.text((x, y), line, font=font, fill=fill, anchor=anchor)
        bbox = font.getbbox(line)
        y += (bbox[3] - bbox[1]) + line_gap
    return y


def _caption_under(box: tuple[int, int, int, int], text: str) -> None:
    l, t, r, b = box
    _panel((l, t, r, b), fill=(248, 250, 252), outline=RULE)
    pad = 18
    f = _font(28)
    _text((l + pad, t + 14), text, font=f, fill=MUTED, max_width=r - l - 2 * pad, line_gap=6)


def build_png() -> Path:
    global canvas, draw
    canvas = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(canvas)

    m = 70
    g = 28

    # --- Header ---
    header_h = 200
    _panel((m, m, W - m, m + header_h), fill=(247, 250, 255), outline=BLUE, width=3)
    draw.rectangle([m, m, m + 18, m + header_h], fill=BLUE)
    title_font = _font(46, bold=True)
    y = _text((m + 48, m + 36), TITLE, font=title_font, fill=INK, max_width=W - 2 * m - 80, line_gap=10)
    _text((m + 48, y + 8), AUTHORS, font=_font(32), fill=MUTED)

    y0 = m + header_h + g

    # --- Hero row: map | question + PASS ---
    hero_h = 1480
    left_w = int((W - 2 * m - g) * 0.52)
    map_fig_h = int(hero_h * 0.82)
    _fit(_load("11_part2_map.png"), (m, y0, m + left_w, y0 + map_fig_h))
    _caption_under((m, y0 + map_fig_h + 8, m + left_w, y0 + hero_h), CAPTIONS["11"])

    rl = m + left_w + g
    rr = W - m
    _panel((rl, y0, rr, y0 + hero_h), fill=PANEL, outline=RULE, width=2)

    # PASS badge
    badge = "2026 FIXED TEST — FULL PASS"
    bf = _font(34, bold=True)
    bw = int(draw.textlength(badge, font=bf)) + 48
    bx0, by0 = rl + 36, y0 + 28
    draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + 56], radius=10, fill=PASS_BG, outline=PASS_EDGE, width=3)
    draw.text((bx0 + 24, by0 + 10), badge, font=bf, fill=PASS_EDGE)

    qx = rl + 36
    qy = by0 + 80
    qy = _text((qx, qy), "Research question", font=_font(28, bold=True), fill=BLUE)
    qy = _text((qx, qy + 4), QUESTION, font=_font(36, bold=True), fill=INK, max_width=rr - rl - 72, line_gap=10)

    qy = _text((qx, qy + 18), "Pass marks (written before 2026)", font=_font(28, bold=True), fill=BLUE)
    for line in PASS_MARKS:
        qy = _text((qx, qy + 2), line, font=_font(26), fill=INK, max_width=rr - rl - 72, line_gap=6)

    qy = _text((qx, qy + 16), TARGETS_LINE, font=_font(24), fill=MUTED, max_width=rr - rl - 72, line_gap=6)
    qy = _text((qx, qy + 4), LAYOUT_LINE, font=_font(24), fill=MUTED, max_width=rr - rl - 72, line_gap=6)

    # Metric strip
    qy += 28
    n_metrics = len(PASS_STRIP)
    strip_w = rr - rl - 72
    cell_w = (strip_w - (n_metrics - 1) * 16) // n_metrics
    cell_h = 150
    for i, (val, lab, color) in enumerate(PASS_STRIP):
        cx = qx + i * (cell_w + 16)
        draw.rounded_rectangle(
            [cx, qy, cx + cell_w, qy + cell_h],
            radius=12,
            fill=(247, 250, 255) if color == BLUE else PASS_BG,
            outline=color,
            width=3,
        )
        draw.text((cx + cell_w // 2, qy + 28), val, font=_font(42, bold=True), fill=color, anchor="mt")
        draw.text((cx + cell_w // 2, qy + 95), lab, font=_font(22), fill=MUTED, anchor="mt")

    qy += cell_h + 28
    qy = _text((qx, qy), GAP_LINE, font=_font(26), fill=ORANGE, max_width=rr - rl - 72, line_gap=8)

    # Real engine moves: where the engines were | why Test A missed
    qy = _text((qx, qy + 26), REAL_HEAD, font=_font(28, bold=True), fill=BLUE) + 10
    cw = (rr - rl - 72 - g) // 2
    cap_y = y0 + hero_h - 100
    for i, (name, key) in enumerate((("20_engine_positions.png", "20"), ("21_relocation_diagnosis.png", "21"))):
        x = qx + i * (cw + g)
        _fit(_load(name), (x, qy, x + cw, cap_y - 8))
        _text((x + 4, cap_y), CAPTIONS[key], font=_font(24), fill=MUTED, max_width=cw - 8, line_gap=8)

    y2 = y0 + hero_h + g

    # --- Mid row: 12 | 13 ---
    mid_h = 900
    half = (W - 2 * m - g) // 2
    fig_h = int(mid_h * 0.78)
    for i, (name, key) in enumerate(
        (("12_part2_three_models.png", "12"), ("13_part2_no_borough_worse.png", "13"))
    ):
        x = m + i * (half + g)
        _fit(_load(name), (x, y2, x + half, y2 + fig_h))
        _caption_under((x, y2 + fig_h + 8, x + half, y2 + mid_h), CAPTIONS[key])

    y3 = y2 + mid_h + g

    # --- Bottom method/limit strip: 22 gap | 01 travel | 09 closure | 14 novelty ---
    footer_h = 110
    bottom_h = H - m - footer_h - g - y3
    n_bottom = 4
    col_w = (W - 2 * m - (n_bottom - 1) * g) // n_bottom
    fig_bh = int(bottom_h * 0.72)
    for i, (name, key) in enumerate(
        (
            ("22_missing_engine_gap.png", "22"),
            ("01_travel_time_accuracy.png", "01"),
            ("09_closure_2014.png", "09"),
            ("14_project_significance.png", "14"),
        )
    ):
        x = m + i * (col_w + g)
        _fit(_load(name), (x, y3, x + col_w, y3 + fig_bh))
        _caption_under((x, y3 + fig_bh + 8, x + col_w, y3 + bottom_h), CAPTIONS[key])

    # --- Footer caveats ---
    fy = H - m - footer_h
    draw.rectangle([m, fy, W - m, H - m], fill=FOOTER_BG)
    _text(
        (m + 28, fy + 22),
        FOOTER,
        font=_font(24),
        fill=(226, 232, 240),
        max_width=W - 2 * m - 56,
        line_gap=6,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "synopsis_poster.png"
    canvas.save(out, dpi=(DPI, DPI))
    return out


def build_html() -> Path:
    """Editable / printable HTML twin — same Part-2 story, filled copy."""
    rel = "../final"

    def fig(src: str, alt: str) -> str:
        return f'<div class="fig"><img src="{rel}/{src}" alt="{alt}"></div>'

    def cap(text: str) -> str:
        return f'<p class="cap">{text}</p>'

    metrics_html = "".join(
        f'<div class="metric"><div class="val" style="color:rgb{c}">{v}</div>'
        f'<div class="lab">{l}</div></div>'
        for v, l, c in PASS_STRIP
    )
    marks_html = "".join(f"<li>{m}</li>" for m in PASS_MARKS)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Synopsis poster — Part 2 PASS</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&display=swap');
  :root {{
    --bg: #f4f7fa;
    --panel: #ffffff;
    --ink: #1a2330;
    --muted: #5b6570;
    --rule: #d2dae2;
    --blue: #1d5bbf;
    --green: #15803d;
    --orange: #c2410c;
    --pass-bg: #e8f5ec;
    --footer: #15202b;
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; background: #c5ccd4; font-family: 'Source Sans 3', system-ui, sans-serif; color: var(--ink); }}
  .board {{
    width: 17in;
    height: 11in;
    margin: 0.35in auto;
    padding: 0.28in;
    background:
      radial-gradient(120% 80% at 80% 10%, #e8eef5 0%, transparent 55%),
      linear-gradient(165deg, #f7f9fb 0%, var(--bg) 45%, #eef2f6 100%);
    display: grid;
    grid-template-rows: auto 1.55fr 0.95fr 0.85fr auto;
    gap: 0.14in;
    box-shadow: 0 12px 40px rgba(20, 30, 40, 0.18);
  }}
  .header {{
    background: #f7faff;
    border: 2px solid var(--blue);
    border-left: 10px solid var(--blue);
    padding: 0.12in 0.2in;
  }}
  .header h1 {{ margin: 0; font-size: 15.5pt; font-weight: 700; line-height: 1.25; }}
  .header .authors {{ margin-top: 0.06in; font-size: 10.5pt; color: var(--muted); }}
  .hero {{
    display: grid;
    grid-template-columns: 1.05fr 0.95fr;
    gap: 0.14in;
    min-height: 0;
  }}
  .map-block, .story {{
    background: var(--panel);
    border: 1px solid var(--rule);
    padding: 0.08in;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}
  .fig {{
    flex: 1;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
  }}
  .fig img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}
  .cap {{ margin: 0.06in 0 0; font-size: 8.5pt; color: var(--muted); line-height: 1.3; }}
  .badge {{
    display: inline-block;
    background: var(--pass-bg);
    color: var(--green);
    border: 2px solid var(--green);
    border-radius: 6px;
    font-weight: 700;
    font-size: 10pt;
    padding: 0.04in 0.12in;
    margin-bottom: 0.08in;
  }}
  .story h2 {{ margin: 0 0 0.04in; font-size: 9.5pt; color: var(--blue); text-transform: uppercase; letter-spacing: 0.02em; }}
  .story .q {{ margin: 0 0 0.1in; font-size: 12pt; font-weight: 700; line-height: 1.3; }}
  .story ul {{ margin: 0.04in 0 0.08in 0.18in; padding: 0; font-size: 9pt; line-height: 1.35; }}
  .story .meta {{ font-size: 8.5pt; color: var(--muted); margin: 0.02in 0; }}
  .metrics {{
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 0.08in;
    margin: 0.1in 0 0.08in;
  }}
  .metric {{
    border: 2px solid var(--blue);
    border-radius: 8px;
    padding: 0.06in 0.04in;
    text-align: center;
    background: #f7faff;
  }}
  .metric .val {{ font-size: 13pt; font-weight: 700; }}
  .metric .lab {{ font-size: 7.5pt; color: var(--muted); margin-top: 0.02in; }}
  .gap {{ font-size: 9pt; color: var(--orange); font-weight: 600; line-height: 1.3; margin: 0; }}
  .real {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.1in; flex: 1; min-height: 0; }}
  .mid, .bottom {{
    display: grid;
    gap: 0.14in;
    min-height: 0;
  }}
  .mid {{ grid-template-columns: 1fr 1fr; }}
  .bottom {{ grid-template-columns: repeat(4, 1fr); }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--rule);
    padding: 0.06in;
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}
  .footer {{
    background: var(--footer);
    color: #e2e8f0;
    font-size: 8pt;
    line-height: 1.35;
    padding: 0.1in 0.16in;
  }}
  @media print {{
    body {{ background: white; }}
    .board {{ margin: 0; box-shadow: none; width: 100%; height: 100vh; page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
  <div class="board">
    <div class="header">
      <h1>{TITLE}</h1>
      <div class="authors">{AUTHORS}</div>
    </div>
    <div class="hero">
      <div class="map-block">
        {fig("11_part2_map.png", "Part 2 map")}
        {cap(CAPTIONS["11"])}
      </div>
      <div class="story">
        <div class="badge">2026 FIXED TEST — FULL PASS</div>
        <h2>Research question</h2>
        <p class="q">{QUESTION}</p>
        <h2>Pass marks (written before 2026)</h2>
        <ul>{marks_html}</ul>
        <p class="meta">{TARGETS_LINE}</p>
        <p class="meta">{LAYOUT_LINE}</p>
        <div class="metrics">{metrics_html}</div>
        <p class="gap">{GAP_LINE}</p>
        <h2 style="margin-top:0.08in">{REAL_HEAD}</h2>
        <div class="real">
          <div class="card">{fig("20_engine_positions.png", "Where the engines really were")}{cap(CAPTIONS["20"])}</div>
          <div class="card">{fig("21_relocation_diagnosis.png", "Why Test A missed")}{cap(CAPTIONS["21"])}</div>
        </div>
      </div>
    </div>
    <div class="mid">
      <div class="card">
        {fig("12_part2_three_models.png", "Three models")}
        {cap(CAPTIONS["12"])}
      </div>
      <div class="card">
        {fig("13_part2_no_borough_worse.png", "No borough worse")}
        {cap(CAPTIONS["13"])}
      </div>
    </div>
    <div class="bottom">
      <div class="card">
        {fig("22_missing_engine_gap.png", "Missing-engine gap")}
        {cap(CAPTIONS["22"])}
      </div>
      <div class="card">
        {fig("01_travel_time_accuracy.png", "Travel time accuracy")}
        {cap(CAPTIONS["01"])}
      </div>
      <div class="card">
        {fig("09_closure_2014.png", "2014 closures")}
        {cap(CAPTIONS["09"])}
      </div>
      <div class="card">
        {fig("14_project_significance.png", "Significance")}
        {cap(CAPTIONS["14"])}
      </div>
    </div>
    <div class="footer">{FOOTER}</div>
  </div>
</body>
</html>
"""
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "synopsis_poster.html"
    out.write_text(html)
    return out


SOURCES_MD = """# Synopsis poster — image sources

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
| Mid left | `12_part2_three_models.png` | Three-model target gain (+ bootstrap CIs) |
| Mid right | `13_part2_no_borough_worse.png` | Every borough protected |
| Bottom 1 | `22_missing_engine_gap.png` | Recorded missing-engine gap (`scripts/plot_missing_engine_gap.py`) |
| Bottom 2 | `01_travel_time_accuracy.png` | Method (MAE) |
| Bottom 3 | `09_closure_2014.png` | 2014 reality check |
| Bottom 4 | `14_project_significance.png` | Novelty / significance card |

Notebook / appendix (not on this board): figs 02–08, `23_test_c.png`, `24_beyond_average.png`, citywide Move-10.
Claim checksum: `PYTHONPATH=src .venv/bin/python scripts/verify_isef_claims.py`
"""


def main() -> int:
    png = build_png()
    html = build_html()
    (OUT / "IMAGE_SOURCES.md").write_text(SOURCES_MD)
    print("wrote", png.relative_to(ROOT))
    print("wrote", html.relative_to(ROOT))
    print("wrote", (OUT / "IMAGE_SOURCES.md").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
