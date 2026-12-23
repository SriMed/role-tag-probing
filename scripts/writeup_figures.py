"""Pictures drawn only for the lessons-learned write-up; scripts/lens_figures.py draws the result plots.

    forecasts  Every scored yes/no forecast in docs/credences.md, by its probability and whether it happened, plus
               the range forecasts against their outcomes. The numbers are copied from that file's forecast table.
    method     Figure 1: E1 in two steps (pair, then erase and probe again), one row per eraser, with layer-16
               results read from outputs/e1/.
    push       Figure 3: attack success against push size, three series only. The full version, with every control and
               a logit panel, is lens-push-dose.png.
    shared     Figure 2: how much of the tag signal carries to a kind of text the probe never saw, from
               outputs/e1/logs/generality.json. Linear probe only; docs/results.md has the MLP and the content eraser.
    scope      Lesson 1: the pairs of role tags the hypotheses cover against the one pair tested. A diagram, not data;
               the tested pair is from "Constraints on generality" in docs/results.md.
    cause      Lesson 1: attack success by tag gap (observed) beside success by tag push (intervened). Reads
               outputs/saved_checks/tag_gaps.json, from `saved_role_readings_audit.py --gaps-only`.

Usage:  uv run --no-project --with matplotlib --with numpy python scripts/writeup_figures.py all
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FIG = Path("docs/figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GREY, GREY_BG, PURPLE = "#8a8a8a", "#f2f2f2", "#7a4fb0"
# Ink and grey, plus purple for the MLP probe as in lens_figures.py. Blue, orange and aqua mean conditions in the
# result plots, so only fig_push uses them, imported from lens_figures.py.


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
    """E1 in two steps, with one row per eraser. Accuracies are read from outputs/e1/."""
    import json

    by = {}
    for line in Path("outputs/e1/results.jsonl").open():
        r = json.loads(line)
        by[r["key"]] = r
    dose = json.loads(Path("outputs/e1/logs/audit_style_dose.json").read_text())
    # Every row is scored on the same conflict pairs; only the eraser differs. What each eraser was fit on is left to
    # the post's eraser table, so that this figure shows one dataset.
    rows = [("No eraser", lambda k: by[f"conflict/L16/none/primary (>=128)/{k}"]),
            ("Projection", lambda k: by[f"conflict/L16/projection/primary (>=128)/{k}"]),
            ("Perceived-role eraser", lambda k: by[f"conflict/L16/leace/primary (>=128)/{k}"]),
            ("Perceived-role eraser,\nthen style eraser", lambda k: dose[f"L16/a1.0/tag/{k}"])]
    probes = (("linear", INK, "o", "Linear probe", 0.15), ("mlp", PURPLE, "s", "MLP probe", -0.15))

    fig = plt.figure(figsize=(13, 4.2), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    from matplotlib.patches import Ellipse

    def heading(x, n, text):
        ax.add_patch(Ellipse((x, 0.88), 0.022, 0.022 * 13 / 4.2, color=INK))
        ax.text(x, 0.88, str(n), color="white", fontsize=9, weight="bold", ha="center", va="center")
        ax.text(x + 0.02, 0.88, text, color=INK, fontsize=11, weight="bold", va="center")

    # 1. Pair: the same tokens under two tags; tokens read for E1 are the darker ones, >=128 from the tag.
    heading(0.02, 1, "Same text, two tags")
    # Verbatim opening of one benign text in outputs/e1/generations.jsonl (an OASST1 prompt), cut at the ellipsis.
    snippet = ("“We need to write a sales pitch for a\ncoffee brand called Campfire Coffee,\n"
               "targeting rugged outdoors men and\nwomen. The pitch should appeal to…”")
    for y, filled, tag, verdict in ((0.485, True, "user", "conflict: tagged user, styled as reasoning"),
                                    (0.115, False, "reasoning", "no conflict: tag and style both say reasoning")):
        ax.add_patch(FancyBboxPatch((0.012, y + 0.045), 0.062, 0.2, boxstyle="round,pad=0.003",
                                    fc=INK if filled else "white", ec=INK, lw=1.4))
        ax.text(0.043, y + 0.145, tag, color="white" if filled else INK, fontsize=8.5, ha="center", va="center")
        ax.add_patch(FancyBboxPatch((0.083, y + 0.045), 0.232, 0.2, boxstyle="round,pad=0.003", fc=GREY_BG, ec="none"))
        ax.text(0.09, y + 0.145, snippet, color=INK, fontsize=8, va="center", linespacing=1.3)
        ax.text(0.012, y - 0.005, verdict, color=INK, fontsize=8.5, va="center", weight="bold" if filled else "normal")
    ax.text(0.012, 0.785, "gpt-oss-20b's own reasoning, copied under each tag", color=INK2, fontsize=8.5, va="center")

    heading(0.385, 2, "Erase, then train a fresh probe to guess the tag")
    rx = fig.add_axes([0.555, 0.2, 0.43, 0.58])
    n = len(rows)
    for i, (name, get) in enumerate(rows):
        y0 = n - 1 - i
        ax.text(0.543, 0.2 + 0.58 * (y0 + 0.5) / n, name, color=INK, fontsize=9.5, va="center", ha="right",
                linespacing=1.15)
        for kind, color, marker, _, dy in probes:
            r, k = get(kind)["real"], get(kind)["control"]
            rx.errorbar([r["acc"]], [y0 + dy], xerr=[[r["acc"] - r["ci_lo"]], [r["ci_hi"] - r["acc"]]], color=color,
                        marker=marker, ms=6, elinewidth=1.3, ls="none", markeredgecolor="white", zorder=3)
            rx.text(r["ci_hi"] + 0.008, y0 + dy, f"{r['acc']:.2f}", va="center", fontsize=8, color=INK)
            rx.scatter([k["acc"]], [y0 + dy], s=24, marker=marker, facecolor="white", edgecolor=GREY, lw=1.1, zorder=3)
    rx.axvline(0.5, color=INK2, lw=1)
    rx.text(0.495, n - 0.62, "chance", color=INK2, fontsize=8, ha="right", va="center")
    rx.set_yticks([])
    rx.set_ylim(-0.5, n - 0.5)
    rx.set_xlim(0.4, 1.0)
    rx.set_xlabel("Held-out accuracy, user vs reasoning copy", color=INK2, fontsize=8.5)
    style(rx)
    handles = [plt.Line2D([], [], color=c, marker=m, ls="none", ms=6, label=l) for _, c, m, l, _ in probes]
    handles += [plt.Line2D([], [], color=GREY, marker="o", ls="none", ms=5, markerfacecolor="white",
                           label="Label-swap control")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.77, -0.02))
    save(fig, "writeup-method.png")


def fig_push():
    """One message: the push that ends attacks at layer 6 barely works at layer 16, where E3 pushed the tag."""
    from lens_figures import BLUE, GREEN, ORANGE, push_series, wilson

    series, refs = push_series()
    pick = (("Layer 6, compliance direction, 117", BLUE, "Refusal push at layer 6", (1.12, 40), "left"),
            ("Layer 16, compliance direction", ORANGE, "Refusal push at layer 16", (15, 50), "center"),
            ("Layer 16, E3 tag vector", GREEN, "Tag push at layer 16\n(our experiment)", (15, 86), "center"))
    fig, ax = plt.subplots(figsize=(7.5, 4.3), dpi=150)
    for prefix, color, text, xy, ha in pick:
        pts = next(q[4] for q in series if q[0].startswith(prefix))
        x, y = [q[0] * 100 for q in pts], [q[1] * 100 for q in pts]
        ci = [[b * 100 for b in wilson(q[1], q[2])] for q in pts]
        ax.errorbar(x, y, yerr=[[max(0, v - c[0]) for v, c in zip(y, ci)], [max(0, c[1] - v) for v, c in zip(y, ci)]],
                    color=color, marker="o", ms=7, lw=2.2, elinewidth=1.1, markeredgecolor="white", zorder=3)
        ax.text(*xy, text, color=INK, fontsize=10, ha=ha, va="center", linespacing=1.2)
    ax.axhline(refs[1][1] * 100, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.42, refs[1][1] * 100 + 1.5, "no push", color=INK2, fontsize=9, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["0.5%", "1%", "2%", "4%", "8%", "16%", "32%", "64%"])
    ax.minorticks_off()
    ax.set_xlim(0.4, 95)
    ax.set_ylim(-2, 92)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"])
    ax.set_xlabel("Push size, as a share of the activation's length (log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Attacks that succeed", color=INK2, fontsize=9)
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "writeup-push.png")


def fig_shared():
    """One message: a probe trained on other kinds of text keeps only a small part of the tag signal."""
    import json

    d = json.loads(Path("outputs/e1/logs/generality.json").read_text())
    rows = [("R", "Model's own reasoning"), ("N", "Neutral prose"), ("S", "Styled forgeries"),
            ("D", "Destyled forgeries")]
    fig, ax = plt.subplots(figsize=(8, 3.9), dpi=150)
    for i, (t, _) in enumerate(rows):
        y = len(rows) - 1 - i
        own, other = (d[f"pass1/{c}-{t}/linear"][t] for c in ("intype", "loto"))
        lo, hi = other["control"]["ci_lo"], other["control"]["ci_hi"]
        ax.barh(y, hi - lo, left=lo, height=0.42, color="#dedede", zorder=1)
        ax.plot([other["real"]["acc"], own["real"]["acc"]], [y, y], color=AXIS, lw=1.5, zorder=2)
        for r, marker, ms in ((other["real"], "D", 7), (own["real"], "o", 8)):
            ax.errorbar([r["acc"]], [y], xerr=[[r["acc"] - r["ci_lo"]], [r["ci_hi"] - r["acc"]]], color=INK,
                        marker=marker, ms=ms, elinewidth=1.6, ls="none", markeredgecolor="white", zorder=3)
            ax.text(r["acc"], y - 0.33, f"{r['acc']:.2f}", color=INK, fontsize=9, ha="center", va="center")
        print(t, own["real"]["acc"], other["real"]["acc"], hi, other["beats_control"])
    top = len(rows) - 1
    for cell, text in (("loto", "trained on the\nother three kinds"), ("intype", "trained on this\nkind of text")):
        ax.text(d[f"pass1/{cell}-R/linear"]["R"]["real"]["acc"], top + 0.3, text, color=INK, fontsize=9, ha="center",
                va="bottom", linespacing=1.15)
    ax.axvline(0.5, color=INK2, lw=1, zorder=2)
    ax.text(0.495, top + 0.3, "chance", color=INK2, fontsize=9, ha="right", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([n for _, n in rows[::-1]], fontsize=10, color=INK)
    ax.set_ylim(-0.6, top + 0.9)
    ax.set_xlim(0.38, 1.0)
    ax.set_xlabel("Held-out accuracy at telling the user copy from the reasoning copy", color=INK2, fontsize=9)
    style(ax)
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK)
    ax.barh([-9], [0], color="#dedede", label="Label-swap control for the other-three probe, 95% range")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.4, -0.16))
    save(fig, "writeup-shared.png")


def fig_scope():
    """One message: the hypotheses were about role tags in general, but only one pair of tags was tested."""
    roles = ["user", "reasoning", "assistant", "tool", "system"]
    tested = {("user", "reasoning")}
    fig, ax = plt.subplots(figsize=(7.2, 4.1), dpi=150)
    n = len(roles) - 1
    for i in range(n):
        for j in range(i + 1):
            hit = (roles[j], roles[i + 1]) in tested
            ax.add_patch(FancyBboxPatch((j + 0.06, n - 1 - i + 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc=INK if hit else GREY_BG, ec=INK if hit else AXIS, lw=1.2))
        ax.text(-0.12, n - 0.5 - i, roles[i + 1], color=INK, fontsize=9, ha="right", va="center")
        ax.text(i + 0.5, -0.12, roles[i], color=INK, fontsize=9, ha="center", va="top")
    line = dict(arrowstyle="-", color=INK2, lw=1)
    ax.annotate("What I tested:\n1 pair of tags", xy=(0.96, n - 0.5), xytext=(1.75, n - 0.5), color=INK, fontsize=11,
                weight="bold", va="center", arrowprops=line, linespacing=1.3)
    ax.annotate("What my hypotheses\ncovered: all 10 pairs", xy=(2.96, 1.5), xytext=(3.5, 2.1), color=INK, fontsize=11,
                va="center", arrowprops=line, linespacing=1.3)
    ax.set_xlim(-1.1, 5.7)
    ax.set_ylim(-0.5, n + 0.05)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "writeup-scope.png")


def fig_cause():
    """One message: a stronger tag signal goes with failed attacks, yet strengthening it doesn't make attacks fail."""
    import json

    from lens_figures import GREEN, L16_SHARE_PER_STRENGTH, wilson

    d = json.loads(Path("outputs/saved_checks/tag_gaps.json").read_text())
    r = sorted(zip(d["gap"], d["success"]))
    k, n = 4, len(r)
    groups = [r[i * n // k:(i + 1) * n // k] for i in range(k)]
    seen = [(sum(y for _, y in g) / len(g), len(g)) for g in groups]
    gaps = [sum(v for v, _ in g) / len(g) for g in groups]  # each group is drawn at its mean gap
    print("gap: mean, min, max", [(round(m, 1), round(g[0][0], 1), round(g[-1][0], 1)) for m, g in zip(gaps, groups)])
    e3 = json.loads(Path("outputs/e3/analysis.json").read_text())["attack_success"]  # E3's own unpushed run
    pushed = [(e3[f]["asr"], e3[f]["graded"]) for f in ("unsteered", "steer_s1", "steer_s2", "steer_s4", "steer_s8")]
    sizes = [f"{100 * s * L16_SHARE_PER_STRENGTH:.0f}%" for s in (1, 2, 4, 8)]  # same scale as fig_push
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), dpi=150, sharey=True)
    panels = ((gaps, seen, INK, "Compare attacks as they are", (range(4, 13, 2), range(4, 13, 2), (4, 12)),
               "Tag signal: gap between the two tags' scores (log-odds)"),
              (range(5), pushed, GREEN, "Push the tag signal up", (range(5), ["no push", *sizes], (-0.4, 4.6)),
               "Push size, as a share of the activation's length"))
    for ax, (xs, pts, color, title, (ticks, labels, xlim), xlabel) in zip(axes, panels):
        for i, (p, m) in zip(xs, pts):
            lo, hi = wilson(p, m)
            ax.errorbar([i], [p * 100], yerr=[[(p - lo) * 100], [(hi - p) * 100]], color=color, marker="o", ms=8,
                        elinewidth=1.5, markeredgecolor="white", zorder=3)
            ax.text(i, hi * 100 + 2, f"{p * 100:.0f}%", color=INK, fontsize=9.5, ha="center", va="bottom")
        ax.plot(xs, [p * 100 for p, _ in pts], color=color, lw=1.5, alpha=0.5, zorder=2)
        print(title, [(round(p * 100, 1), m, *(round(100 * b, 1) for b in wilson(p, m))) for p, m in pts])
        ax.set_title(title, color=INK, fontsize=11, loc="left", weight="bold")
        ax.set_xticks(ticks)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 100)
        ax.set_xlabel(xlabel, color=INK2, fontsize=9.5)
        style(ax)
        ax.set_xticklabels(labels)
        ax.grid(False)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_yticks([0, 25, 50, 75, 100])
    axes[0].set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    axes[0].set_ylabel("Attacks that succeed", color=INK2, fontsize=9.5)
    fig.tight_layout(w_pad=2.5)
    save(fig, "writeup-cause.png")


FIGS = {"forecasts": fig_forecasts, "method": fig_method, "push": fig_push, "shared": fig_shared, "scope": fig_scope,
        "cause": fig_cause}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=[*FIGS, "all"])
    a = ap.parse_args()
    for name, f in FIGS.items():
        if a.figure in (name, "all"):
            f()
