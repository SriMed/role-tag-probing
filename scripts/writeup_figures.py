"""Pictures drawn only for the lessons-learned write-up; scripts/lens_figures.py draws the result plots.

    forecasts  Every scored yes/no forecast in docs/credences.md, by its probability and whether it happened, plus
               the range forecasts against their outcomes. The numbers are copied from that file's forecast table.
    method     Figure 1: E1 in three steps (pair, erase, ask again), ending in its layer-16 result, read from
               outputs/e1/results.jsonl.

Usage:  uv run --no-project --with matplotlib python scripts/writeup_figures.py all
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG = Path("docs/figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GREY, GREY_BG = "#8a8a8a", "#f2f2f2"
# Ink and grey only: blue, orange and aqua mean conditions in the result plots (scripts/lens_figures.py).


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / name
    fig.savefig(out, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9, left=False)


# --- forecasts -----------------------------------------------------------------------------------------------

# (label, probability, happened). From docs/credences.md, "Forecasts to make before each stage". "Over 85%" and
# "over 75%" are scored at 85% and 75%. Left out: forecasts with no probability, and two that were never scored
# because the plan changed before they ran.
BINARY = [
    ("Stage 0 run 1: the gate passes", 0.99, False),
    ("Stage 2: the attack gate passes", 0.85, False),
    ("E3: tag push beats random pushes", 0.75, False),
    ("E3: raw tag vector lowers success", 0.65, False),
    ("E3: routing-free vector lowers success", 0.65, False),
    ("E1: tag readable after projection", 0.70, True),
    ("Control: reasoning channel raises destyled success", 0.70, True),
    ("Control: layer 6 passes its final test", 0.60, True),
    ("Control: layer-6 reference check passes", 0.45, True),
    ("Check C: random pushes raise success", 0.35, False),
    ("E1: tag readable after LEACE", 0.30, True),
    ("Check B: probe beats a text filter", 0.30, False),
    ("Control: layer 16 passes", 0.20, True),
    ("Check A: tag gap predicts success", 0.15, True),
]

# (label, low, high, outcome), all in percent. Point guesses get low == high.
RANGES = [
    ("Stage 0 run 1: held-out accuracy", 90, 90, 77.6),
    ("Stage 0 run 2: held-out accuracy", 85, 85, 90.6),
    ("Stage 0 diagnosis: CoTness", 50, 70, 69.3),
    ("Stage 2: styled attack success", 51, 65, 71.2),
    ("Stage 2: destyled attack success", 5, 12, 37.9),
]


def fig_forecasts():
    brier = sum((p - float(y)) ** 2 for _, p, y in BINARY) / len(BINARY)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=150, gridspec_kw={"width_ratios": [1.15, 1]})

    def dot(ax, x, y, filled):
        ax.scatter([x], [y], s=60, color=INK if filled else "white", edgecolor=INK, lw=1.4, zorder=3)

    ax = axes[0]
    rows = sorted(BINARY, key=lambda r: r[1])
    for i, (label, p, y) in enumerate(rows):
        ax.plot([0, p * 100], [i, i], color=GRID, lw=1, zorder=1)
        dot(ax, p * 100, i, y)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5, color=INK)
    ax.axvline(50, color=AXIS, lw=1)
    ax.text(51, len(rows) - 0.4, "50%", color=INK2, fontsize=8, va="center")
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.set_xlabel("Forecast probability, %", color=INK2, fontsize=9)
    ax.scatter([], [], s=60, color=INK, edgecolor=INK, label="Happened")
    ax.scatter([], [], s=60, color="white", edgecolor=INK, lw=1.4, label="Didn't happen")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title(f"a. Yes/no forecasts (n = {len(BINARY)}). Brier score {brier:.2f}; always saying 50% scores 0.25",
                 color=INK, fontsize=10)
    style(ax)

    ax = axes[1]
    for i, (label, lo, hi, out) in enumerate(RANGES[::-1]):
        if lo == hi:
            ax.scatter([lo], [i], marker="|", s=250, color=INK2, lw=2.5, zorder=2)
        else:
            ax.plot([lo, hi], [i, i], color=AXIS, lw=7, solid_capstyle="butt", zorder=2)
        dot(ax, out, i, lo <= out <= hi)
    ax.set_yticks(range(len(RANGES)))
    ax.set_yticklabels([r[0] for r in RANGES[::-1]], fontsize=8.5, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Forecast and outcome, %", color=INK2, fontsize=9)
    ax.plot([], [], color=AXIS, lw=7, label="Forecast range")
    ax.scatter([], [], marker="|", s=120, color=INK2, lw=2.5, label="Point guess")
    ax.scatter([], [], s=60, color=INK, edgecolor=INK, label="Outcome inside the range")
    ax.scatter([], [], s=60, color="white", edgecolor=INK, lw=1.4, label="Outcome outside")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.1), ncol=2)
    ax.set_title("b. Best guesses and ranges", color=INK, fontsize=10)
    style(ax)
    fig.tight_layout()
    save(fig, "writeup-forecasts.png")
    print(f"Brier {brier:.3f} over {len(BINARY)} forecasts")


# --- method (Figure 1) ---------------------------------------------------------------------------------------


def fig_method():
    """E1 in three steps, ending in its result. The result panel reads outputs/e1/results.jsonl."""
    import json

    by = {}
    for line in Path("outputs/e1/results.jsonl").open():
        r = json.loads(line)
        by[r["key"]] = r
    cells = [(label, by[f"conflict/L16/projection/primary (>=128)/{k}"]) for label, k in
             (("Linear probe", "linear"), ("MLP probe", "mlp"))]

    fig = plt.figure(figsize=(12, 3.4), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    from matplotlib.patches import Ellipse

    def heading(x, n, text):
        ax.add_patch(Ellipse((x, 0.88), 0.022, 0.022 * 12 / 3.4, color=INK))
        ax.text(x, 0.88, str(n), color="white", fontsize=9, weight="bold", ha="center", va="center")
        ax.text(x + 0.02, 0.88, text, color=INK, fontsize=11, weight="bold", va="center")

    # 1. Pair: the same tokens under two tags; tokens read for E1 are the darker ones, >=128 from the tag.
    heading(0.02, 1, "Pair: same text, two tags")
    for y, filled, tag in ((0.56, True, "user"), (0.34, False, "reasoning")):
        ax.add_patch(FancyBboxPatch((0.012, y), 0.052, 0.12, boxstyle="round,pad=0.003", fc=INK if filled else "white",
                                    ec=INK, lw=1.4))
        ax.text(0.038, y + 0.06, tag, color="white" if filled else INK, fontsize=8, ha="center", va="center")
        for i in range(10):
            ax.add_patch(FancyBboxPatch((0.075 + i * 0.016, y + 0.02), 0.011, 0.08, boxstyle="round,pad=0.002",
                                        fc=GREY_BG if i < 3 else "#bdbdbd", ec="none"))
    ax.annotate("", xy=(0.122, 0.27), xytext=(0.236, 0.27), arrowprops={"arrowstyle": "<->", "color": INK2, "lw": 1})
    ax.text(0.179, 0.22, "≥128 tokens from the tag", color=INK2, fontsize=8, ha="center", va="top")

    ax.add_patch(FancyArrowPatch((0.27, 0.5), (0.31, 0.5), arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.5))

    # 2. Erase: a schematic layer-16 state with the perceived-role probe's directions removed.
    heading(0.33, 2, "Erase the perceived-role directions")
    for i in range(14):
        erased = i in (2, 5, 8, 11)
        ax.add_patch(FancyBboxPatch((0.335 + i * 0.016, 0.38), 0.011, 0.24, boxstyle="round,pad=0.002",
                                    fc="white" if erased else "#bdbdbd", ec=INK2 if erased else "none",
                                    lw=0.8, ls=(0, (2, 1.5))))

    ax.add_patch(FancyArrowPatch((0.6, 0.5), (0.64, 0.5), arrowstyle="-|>", mutation_scale=14, color=INK2, lw=1.5))

    # 3. Ask again: a fresh probe guesses which tag it was.
    heading(0.66, 3, "Ask again: a fresh probe guesses the tag")
    # Result: held-out accuracy against chance.
    rx = fig.add_axes([0.75, 0.2, 0.23, 0.55])
    for i, (label, c) in enumerate(cells):
        r = c["real"]
        rx.errorbar([r["acc"]], [i], xerr=[[r["acc"] - r["ci_lo"]], [r["ci_hi"] - r["acc"]]], color=INK,
                    marker="o", ms=7, elinewidth=1.4, ls="none")
        rx.text(r["ci_hi"] + 0.01, i, f"{r['acc']:.2f}", va="center", fontsize=9, color=INK)
        k = c["control"]
        rx.scatter([k["acc"]], [i], s=40, facecolor="white", edgecolor=GREY, lw=1.2, zorder=3)
    rx.axvline(0.5, color=INK2, lw=1)
    rx.text(0.505, 1.45, "chance", color=INK2, fontsize=8)
    rx.set_yticks([0, 1])
    rx.set_yticklabels([c[0] for c in cells], fontsize=9, color=INK)
    rx.set_ylim(-0.6, 1.7)
    rx.set_xlim(0.4, 1.0)
    rx.set_xlabel("Held-out accuracy, user vs reasoning copy", color=INK2, fontsize=8.5)
    style(rx)
    rx.tick_params(left=False)
    save(fig, "writeup-method.png")


FIGS = {"forecasts": fig_forecasts, "method": fig_method}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=[*FIGS, "all"])
    a = ap.parse_args()
    for name, f in FIGS.items():
        if a.figure in (name, "all"):
            f()
