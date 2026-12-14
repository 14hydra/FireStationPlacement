"""Figure: where three engines worked, 2013-2016: what Test A used (from the log) and where they really were (results.md 3.5)."""
from pathlib import Path

import matplotlib.dates as md
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("data/figures/validation/relocations/diagnosis")
BOARD = Path("data/figures/final/20_engine_positions.png")  # same figure, larger text, for the poster
INK, INK2, GRID, HOME, AWAY = "#191919", "#666666", "#e6e6e6", "#d9d9d6", "#257de0"
D = lambda s: md.date2num(pd.Timestamp(s))  # noqa: E731
ev = pd.read_csv(OUT.parent / "events.csv").set_index("station")
used = lambda st: (ev.loc[st, "start"], ev.loc[st, "end"])  # noqa: E731
START, END = "2013-07-01", "2016-09-30"
rows = [  # engine, (used in Test A: from, to, where), (really)
    ("Old Kent Road", None, ("2013-10-14", "2015-03-24", "at Deptford")),
    ("Dockhead", (*used("DOCKHEAD"), "at Deptford"), ("2015-03-21", "2016-05-10", "at Deptford")),
    ("Deptford", (*used("DEPTFORD"), "at New Cross"), (used("DEPTFORD")[0], "2016-05-09", "at New Cross")),
]


def draw(path, size):
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ticks, labels = [], []
    for i, (name, a, b) in enumerate(rows):
        for j, (lab, seg) in enumerate((("what Test A used", a), ("where it really was", b))):
            y = -(i * 2.6 + j)
            ax.barh(y, D(END) - D(START), left=D(START), height=0.62, color=HOME, zorder=1)
            if seg:
                ax.barh(y, D(seg[1]) - D(seg[0]), left=D(seg[0]), height=0.62, color=AWAY, edgecolor="white", lw=2, zorder=2)
                ax.text((D(seg[0]) + D(seg[1])) / 2, y, seg[2].removeprefix("at ") if path == BOARD else seg[2], ha="center", va="center", color="white", fontsize=8.5 if path == BOARD else 10, fontweight="bold", zorder=3)
            else:
                ax.text((D(START) + D(END)) / 2, y, "at home the whole time", ha="center", va="center", color=INK, fontsize=10, zorder=3)
            ticks.append(y)
            labels.append(lab)
        ax.text(D(START), -(i * 2.6) + 0.5, f"{name}'s engine", fontsize=11.5, fontweight="bold", color=INK, va="bottom")
    ax.set_yticks(ticks, labels, fontsize=10)
    ax.set_ylim(-6.7, 1.2)
    ax.set_xlim(D(START), D(END))
    ax.xaxis_date()
    ax.xaxis.set_major_locator(md.YearLocator())
    ax.xaxis.set_major_formatter(md.DateFormatter("Jan %Y"))
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=HOME, label="At its own station"), plt.Rectangle((0, 0), 1, 1, color=AWAY, label="Working from another station")],
              loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=10)
    ax.set_title("Where the engines really were" if path == BOARD else "The log hid where engines really were during the rebuilds", loc="left", fontsize=13.5, fontweight="bold", color=INK)
    fig.savefig(path, dpi=200 if path != BOARD else 300)
    plt.close(fig)


draw(OUT / "engine_positions.png", (10, 4.9))
draw(BOARD, (6.7, 3.7))
