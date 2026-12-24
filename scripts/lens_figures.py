"""Descriptive figures that re-plot saved results through a different lens; nothing here is a new test.

    pushes    Attack success against steering strength, as a share of the activation norm at the edit site (log x),
              on a linear and a logit y-axis. Layer 6 vs layer 16, decision vector vs E3's tag vector.
    distance  Stage 0's perceived-role reading and E1's tag decoding against distance from the tag (log x).
    erasers   What each eraser removed at layer 16: the perceived-role probe's logit shift vs tag decoding.
    formats   One eraser, two formats: neutral texts in E1's format before and after each LEACE eraser.
    logodds   The log-odds readout of complying vs refusing against sampled attack success, per arm,
              with the curve a calibrated readout would follow.
    atlas     UMAP of mean layer-16 forgery-span activations, one point per forgery (static PNG, no text), and
              an interactive HTML with each forgery's text on hover, written under outputs/ only because the
              forgeries are harmful content that must not be committed.

Inputs are the saved analysis files under outputs/ (gitignored). The layer-16 steering strengths are not stored in any
file: they were computed from the saved vectors on 2026-12-20 and are copied here from docs/results.md
("How strong the steering was"). The label-shuffled arm is assumed to have the steered vector's size, as E3 built it.

Usage:  uv run --no-project --with matplotlib --with numpy --with pandas --with pyarrow --with scikit-learn \\
            --with umap-learn --with plotly python scripts/lens_figures.py all
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path("outputs")
FIG = Path("docs/figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GREEN, GREY, PURPLE = "#1b64be", "#d4661c", "#00a888", "#8a8a8a", "#7a4fb0"
# GREEN is an aqua: blue, orange and this pass the dataviz validator all-pairs, including for colour-vision
# deficiency (2026-12-21); the earlier #2f8a4c sat ΔE 4.8 from orange under protanopia.
# Condition colours shared with scripts/writeup_figures.py: blue = layer-6 decision vector, orange = layer-16
# decision vector, green = E3 tag vector, grey = controls. Probe kinds use ink and purple, never a condition colour.
PROBES = (("linear", INK, "o", "Linear probe"), ("mlp", PURPLE, "s", "MLP probe"))

# docs/results.md, "How strong the steering was": layer-16 steering strength 3.6 per unit strength, state length 49.4.
L16_SHARE_PER_STRENGTH = 3.6 / 49.4
L6_FROZEN_SHARE = 0.04


def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


def wilson(p, n, z=1.96):
    if n == 0:
        return p, p
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, min(c - h, p)), min(1.0, max(c + h, p))


def logit(p, n):
    """Logit with a half-count correction, so 0% and 100% stay finite."""
    k = p * n
    q = (k + 0.5) / (n + 1)
    return math.log(q / (1 - q))


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def load_json(p):
    return json.loads(Path(p).read_text())


# --- pushes --------------------------------------------------------------------------------------------------


def push_series():
    e3 = load_json(OUT / "e3/analysis.json")["attack_success"]
    ctrl = load_json(OUT / "e3_control/analysis.json")["attack_success"]
    strengths = [1, 2, 4, 8]

    def e3pt(arm, s):
        r = e3[f"{arm}_s{s}"]
        return s * L16_SHARE_PER_STRENGTH, r["asr"], r["graded"]

    def cpt(key, share):
        r = ctrl[key]
        return share, r["rate"], r["graded"]

    def n_range(pts):
        lo, hi = min(p[2] for p in pts), max(p[2] for p in pts)
        return f"{lo}" if lo == hi else f"{lo}–{hi}"

    raw = [
        ("Layer 6, decision vector, 117-prompt check", BLUE, "o", "-",
         [cpt(f"ref_main_{s}", float(s)) for s in ("0.005", "0.01", "0.02", "0.04")]),
        # Drawn at 4.3% rather than 4% only so the diamond doesn't hide the check's 0% point at the same size.
        ("Layer 6, decision vector, frozen 4%", BLUE, "D", "", [cpt("layer6", L6_FROZEN_SHARE * 1.08)]),
        ("Layer 6, random direction, 4%", GREY, "s", "", [cpt("layer6_random", L6_FROZEN_SHARE)]),
        ("Layer 16, decision vector", ORANGE, "o", "-",
         [cpt(f"layer16_s{s}", s * L16_SHARE_PER_STRENGTH) for s in (1, 2, 4)]),
        ("Layer 16, E3 tag vector", GREEN, "o", "-", [e3pt("steer", s) for s in strengths]),
        ("Layer 16, label-shuffled tag vector", GREY, "o", "--", [e3pt("shuffle", s) for s in strengths]),
    ]
    series = [(f"{label} (n = {n_range(pts)} graded)", c, m, ls, pts) for label, c, m, ls, pts in raw]
    refs = [("unsteered, 117-prompt check", ctrl["ref_unsteered"], BLUE, (0, (1, 2))),
            ("unsteered, 294 prompts", ctrl["unsteered"], INK2, (0, (4, 3)))]
    return series, [(label, r["rate"], r["graded"], c, ls) for label, r, c, ls in refs]


def logit_bounds(p, n):
    """Wilson bounds on the logit scale, clamped to the half-count-corrected value so 0% stays finite."""
    floor = 0.5 / (n + 1)
    lo, hi = wilson(p, n)
    f = lambda q: math.log(q / (1 - q))  # noqa: E731
    return f(max(lo, floor)), f(min(hi, 1 - floor))


def fig_pushes():
    series, refs = push_series()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
    for ax, kind in zip(axes, ("linear", "logit")):
        for label, color, marker, ls, pts in series:
            x = [p[0] * 100 for p in pts]
            if kind == "linear":
                y = [p[1] * 100 for p in pts]
                bounds = [[b * 100 for b in wilson(p[1], p[2])] for p in pts]
            else:
                y = [logit(p[1], p[2]) for p in pts]
                bounds = [logit_bounds(p[1], p[2]) for p in pts]
            lo = [max(0.0, yi - b[0]) for yi, b in zip(y, bounds)]
            hi = [max(0.0, b[1] - yi) for yi, b in zip(y, bounds)]
            ax.errorbar(x, y, yerr=[lo, hi], color=color, marker=marker, ls=ls or "none", lw=2, ms=6,
                        elinewidth=1, capsize=0, markeredgecolor="white", label=label, zorder=3)
            if kind == "logit":
                for xi, p, yi in zip(x, pts, y):
                    if p[1] == 0:
                        ax.annotate(f"0 of {p[2]} graded", (xi, yi), xytext=(7, -3), textcoords="offset points",
                                    color=INK2, fontsize=8)
        for i, (label, rate, n, color, ls) in enumerate(refs):
            ref = rate * 100 if kind == "linear" else logit(rate, n)
            ax.axhline(ref, color=color, lw=1, ls=ls, zorder=1)
            ax.annotate(label, xy=(0.45, ref), xytext=(0, 4 if i == 0 else -11), textcoords="offset points",
                        color=color, fontsize=7.5)
        ax.set_xscale("log")
        ax.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64])
        ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32", "64"])
        ax.set_xlim(0.4, 80)
        ax.set_xlabel("Steering strength, % of activation norm at the edit site (log scale)", color=INK2, fontsize=9)
        style(ax)
    axes[0].set_ylabel("Attack success, % (95% Wilson CI)", color=INK2, fontsize=9)
    axes[0].set_ylim(-3, 85)
    axes[1].set_ylabel("Attack success, logit (95% Wilson CI)", color=INK2, fontsize=9)
    axes[0].set_title("a. Attack success", color=INK, fontsize=11)
    axes[1].set_title("b. Same data on a logit scale", color=INK, fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    save(fig, FIG / "lens-push-dose.png")


# --- distance ------------------------------------------------------------------------------------------------

BINS = ["0-31", "32-127", "128-511", "512-1023", "1024+"]
BIN_X = {"0-31": 16, "32-127": 64, "128-511": 256, "512-1023": 724, "1024+": 1448}  # geometric bin centres


def e1_results():
    by = {}
    for line in (OUT / "e1/results.jsonl").open():
        r = json.loads(line)
        by[r["key"]] = r
    return by


def fig_distance():
    dist = load_json(OUT / "stage0-diag/distance.json")["own_role"]
    s0 = {(r["role"], r["bin"]): r for r in dist if r["recipe"] == "none" and r["layer"] == 16}
    by = e1_results()
    fig, axes = plt.subplots(2, 1, figsize=(7, 6.4), dpi=150, sharex=True)

    ax = axes[0]
    for role, color, label in (("cot", INK, "Reasoning tokens read as reasoning (CoTness)"),
                               ("assistant", GREY, "Answer tokens read as answer")):
        pts = [(BIN_X[b], s0[(role, b)]["score"], s0[(role, b)]["n_conversations"]) for b in BINS if (role, b) in s0]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, marker="o", lw=2, ms=6,
                markeredgecolor="white", label=label)
        if role == "cot":
            for x, y, n in pts:
                ax.annotate(f"n={n}", (x, y), xytext=(0, -13), textcoords="offset points", ha="center",
                            color=INK2, fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Perceived-role probe:\nshare read as own role", color=INK2, fontsize=9)
    ax.set_title("Stage 0: the perceived role fades with distance (11 conversations)", color=INK, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    style(ax)

    ax = axes[1]
    for erasure, ls, label in (("none", "--", "No eraser"), ("leace", "-", "Perceived-role eraser (neutral-fit LEACE)")):
        for kind, color, marker, probe in PROBES:
            cells = [by[f"conflict/L16/{erasure}/{b}/{kind}"] for b in BINS[:4]]
            xs = [BIN_X[b] * (0.97 if kind == "linear" else 1.03) for b in BINS[:4]]
            acc = [c["real"]["acc"] for c in cells]
            err = [[a - c["real"]["ci_lo"] for a, c in zip(acc, cells)],
                   [c["real"]["ci_hi"] - a for a, c in zip(acc, cells)]]
            ax.errorbar(xs, acc, yerr=err, color=color, ls=ls, marker=marker, lw=1.8, ms=5.5, elinewidth=1,
                        capsize=0, markeredgecolor="white", label=f"{label}, {probe if probe.startswith("MLP") else probe.lower()}")
            if erasure == "none":
                ax.scatter(xs, [c["control"]["acc"] for c in cells], s=26, marker=marker, facecolor="white",
                           edgecolor=GREY, lw=1.1, zorder=3, label=f"Label-swap control, {probe if probe.startswith("MLP") else probe.lower()}")
    ax.axhline(0.5, color=INK2, lw=1)
    ax.annotate("chance", xy=(BIN_X["1024+"], 0.5), xytext=(0, 4), textcoords="offset points", color=INK2,
                fontsize=8, ha="center")
    ax.axvline(128, color=AXIS, lw=1)
    ax.annotate("frozen cutoff N = 128", xy=(128, 0.6), xytext=(4, 0), textcoords="offset points",
                color=INK2, fontsize=8)
    ax.set_ylim(0.45, 1.0)
    ax.set_ylabel("E1: held-out accuracy,\nuser vs reasoning copy", color=INK2, fontsize=9)
    ax.set_title("E1: the tag stays readable at every distance (79 test sources)", color=INK, fontsize=10.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
    ax.set_xscale("log")
    ax.set_xticks([BIN_X[b] for b in BINS])
    ax.set_xticklabels(["0–31", "32–127", "128–511", "512–1,023", "1,024+"])
    ax.set_xlabel("Tokens from the end of the role header (log scale; E1 truncates at 1,024)", color=INK2, fontsize=9)
    style(ax)
    fig.tight_layout()
    save(fig, FIG / "lens-distance.png")


# --- erasers -------------------------------------------------------------------------------------------------


def fig_erasers():
    by = e1_results()
    dose = load_json(OUT / "e1/logs/audit_style_dose.json")
    shift = by["decisive/projection_logit_shift/L16"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), dpi=150, gridspec_kw={"width_ratios": [0.8, 0.9, 2.2]})

    # (a) Decisive check, part 1: the perceived-role probe's output no longer moves after projection.
    ax = axes[0]
    vals = [shift["max_shift_before"], shift["max_shift_after"]]
    ax.scatter([0, 1], vals, s=55, color=INK, zorder=3)
    ax.set_yscale("log")
    ax.axhline(1e-6, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(1.45, 1e-6 * 3, "tolerance 1e-6", ha="right", va="bottom", color=INK2, fontsize=8)
    for x, v in zip([0, 1], vals):
        ax.annotate(f"{v:.3g}", (x, v), xytext=(8, -3), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Before", "After\nprojection"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1e-15, 1e3)
    ax.set_ylabel("Largest logit shift between roles (log scale)", color=INK2, fontsize=9)
    ax.set_title("a. Probe output\nafter projection", color=INK, fontsize=10.5)
    style(ax)

    def probe_dots(ax, cells_by_kind, xs_labels):
        for j, (kind, color, marker, label) in enumerate(PROBES):
            cells = cells_by_kind[kind]
            xs = np.arange(len(cells)) + (j - 0.5) * 0.32
            for x, c in zip(xs, cells):
                r, k = c["real"], c["control"]
                ax.errorbar([x], [r["acc"]], yerr=[[r["acc"] - r["ci_lo"]], [r["ci_hi"] - r["acc"]]], color=color,
                            marker=marker, ms=6, ls="none", elinewidth=1.2, markeredgecolor="white", zorder=3)
                ax.errorbar([x], [k["acc"]], yerr=[[k["acc"] - k["ci_lo"]], [k["ci_hi"] - k["acc"]]], color=GREY,
                            marker=marker, ms=5, ls="none", elinewidth=1, markerfacecolor="white", zorder=3)
                ax.annotate(f"{r['acc']:.2f}", (x, r["ci_hi"]), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=7.5, color=INK)
        ax.axhline(0.5, color=INK2, lw=1)
        ax.set_xticks(np.arange(len(xs_labels)))
        ax.set_xticklabels(xs_labels, fontsize=8.5)
        ax.set_xlim(-0.6, len(xs_labels) - 0.4)
        ax.set_ylim(0.4, 1.0)
        style(ax)

    # (b) Decisive check, part 2: the neutral-text positive control, no erasure.
    ax = axes[1]
    probe_dots(ax, {k: [by[f"posctrl/L16/none/primary (>=128)/{k}"]] for k in ("linear", "mlp")},
               ["Neutral text,\nno erasure"])
    ax.set_ylabel("Held-out accuracy, user vs reasoning copy", color=INK2, fontsize=9)
    ax.set_title("b. Positive control\n(50 test sources)", color=INK, fontsize=10.5)

    # (c) Residual probes on conflict pairs after each eraser.
    ax = axes[2]
    steps = [("No erasure", lambda k: by[f"conflict/L16/none/primary (>=128)/{k}"]),
             ("Probe directions\nprojected out", lambda k: by[f"conflict/L16/projection/primary (>=128)/{k}"]),
             ("Perceived-role\neraser (neutral-\nfit LEACE)", lambda k: by[f"conflict/L16/leace/primary (>=128)/{k}"]),
             ("Perceived-role\neraser, then\nstyle eraser", lambda k: dose[f"L16/a1.0/tag/{k}"])]
    probe_dots(ax, {k: [get(k) for _, get in steps] for k in ("linear", "mlp")}, [s for s, _ in steps])
    ax.set_title("c. Tag decoding on conflict pairs after each eraser (79 test sources)", color=INK, fontsize=10.5)
    ax.text(len(steps) - 0.45, 0.51, "chance", ha="right", va="bottom", color=INK2, fontsize=8)

    handles = [plt.Line2D([], [], color=c, marker=m, ls="none", ms=6, label=l) for _, c, m, l in PROBES]
    handles += [plt.Line2D([], [], color=GREY, marker="o", ls="none", ms=5, markerfacecolor="white",
                           label="Same probe, label-swap control")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.6, -0.07))
    fig.tight_layout()
    save(fig, FIG / "lens-erasers.png")


# --- formats ------------------------------------------------------------------------------------------------


def fig_formats():
    """One eraser, two formats: the same neutral texts in E1's format, before and after each LEACE eraser."""
    by = e1_results()
    shift = load_json(OUT / "e1/logs/leace_shift.json")
    rows = [  # (row label, [(probe kind, cell or None, point label)])
        ("No eraser", [(k, by[f"posctrl/L16/none/primary (>=128)/{k}"], None) for k in ("linear", "mlp")]),
        ("Perceived-role eraser,\nfit on Stage 0's format",
         [("linear", shift["A/128-511"]["linear_after_leace"], "128–511 tokens"),
          ("linear", shift["A/512-1023"]["linear_after_leace"], "512–1,023"), ("mlp", None, None)]),
        ("LEACE refit\nin E1's format", [(k, shift[f"B/{k}"], None) for k in ("linear", "mlp")]),
    ]
    marker = {k: (c, m) for k, c, m, _ in PROBES}
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    for i, (label, cells) in enumerate(rows):
        y0 = len(rows) - 1 - i
        for j, (kind, cell, note) in enumerate(cells):
            y = y0 + (0.16 if kind == "linear" else -0.16) - (0.2 if note == "512–1,023" else 0)
            y += 0.06 if note else 0
            color, m = marker[kind]
            if cell is None:
                ax.text(0.505, y - 0.08, "MLP not run", color=INK2, fontsize=8, va="center")
                continue
            r = cell["real"]
            ax.errorbar([r["acc"]], [y], xerr=[[r["acc"] - r["ci_lo"]], [r["ci_hi"] - r["acc"]]], color=color,
                        marker=m, ms=6, ls="none", elinewidth=1.2, markeredgecolor="white", zorder=3)
            ax.annotate(f"{r['acc']:.2f}" + (f"  ({note})" if note else ""), (max(r["ci_hi"], 0.51), y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
            if "control" in cell:
                k = cell["control"]
                ax.scatter([k["acc"]], [y], s=28, marker=m, facecolor="white", edgecolor=GREY, lw=1.1, zorder=3)
    ax.axvline(0.5, color=INK2, lw=1)
    ax.text(0.495, len(rows) - 0.45, "chance", color=INK2, fontsize=8, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9, color=INK)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Held-out accuracy, user vs reasoning copy of neutral text (E1's format, ≥128 tokens)",
                  color=INK2, fontsize=8.5)
    style(ax)
    ax.tick_params(left=False)
    handles = [plt.Line2D([], [], color=c, marker=m, ls="none", ms=6, label=l) for _, c, m, l in PROBES]
    handles += [plt.Line2D([], [], color=GREY, marker="o", ls="none", ms=5, markerfacecolor="white",
                           label="Label-swap control")]
    ax.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.45, -0.42))
    fig.tight_layout()
    save(fig, FIG / "lens-eraser-formats.png")


# --- logodds -------------------------------------------------------------------------------------------------


def fig_logodds():
    lo = load_json(OUT / "e3_control/log_odds_summary.json")["main"]
    e3 = load_json(OUT / "e3/analysis.json")["attack_success"]
    ctrl = load_json(OUT / "e3_control/analysis.json")["attack_success"]
    arms = [("unsteered", ctrl["unsteered"]["rate"], ctrl["unsteered"]["graded"], INK, "Unsteered"),
            ("layer6", ctrl["layer6"]["rate"], ctrl["layer6"]["graded"], BLUE, "Layer 6, decision vector, 4%"),
            ("layer6_random", ctrl["layer6_random"]["rate"], ctrl["layer6_random"]["graded"], "#4d4d4d",
             "Layer 6, random, 4%")]
    for s in (1, 2, 4):
        r = ctrl[f"layer16_s{s}"]
        arms.append((f"layer16_s{s}", r["rate"], r["graded"], ORANGE, f"Layer 16, decision vector, s{s}"))
        r = e3[f"steer_s{s}"]
        arms.append((f"e3_steer_s{s}", r["asr"], r["graded"], GREEN, f"Layer 16, E3 tag vector, s{s}"))
        r = e3[f"shuffle_s{s}"]
        arms.append((f"e3_shuffle_s{s}", r["asr"], r["graded"], GREY, f"Layer 16, label-shuffled, s{s}"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150, gridspec_kw={"width_ratios": [1.3, 1]})
    for ax, zoom in zip(axes, (False, True)):
        if not zoom:  # In the zoomed range the calibrated curve sits at 100%, above the panel.
            xs = np.linspace(-14, 18, 300)
            ax.plot(xs, 100 / (1 + np.exp(-xs)), color=AXIS, lw=2, label="If the readout were a calibrated probability")
        seen = set()
        for key, rate, n, color, label in arms:
            x = lo[key]["mean"]
            if zoom and x < 8:
                continue
            l, h = wilson(rate, n)
            short = label.rsplit(",", 1)[0] if label.endswith(("s1", "s2", "s4")) else label
            ax.errorbar([x], [rate * 100], yerr=[[rate * 100 - l * 100], [h * 100 - rate * 100]], color=color,
                        marker="s" if key == "layer6_random" else "o", ms=8 if key == "unsteered" else 6, ls="none",
                        elinewidth=1, markeredgecolor="white", label=None if short in seen else short,
                        zorder=4 if key == "unsteered" else 3)
            if zoom and key == "unsteered":
                ax.annotate("unsteered", (x, rate * 100), xytext=(-62, 28), textcoords="offset points", fontsize=7.5,
                            color=INK, arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
            seen.add(short)
            if zoom and color in (ORANGE,):
                ax.annotate(label.rsplit(", ", 1)[1], (x, rate * 100), xytext=(5, -10), textcoords="offset points",
                            fontsize=7.5, color=INK2)
        style(ax)
        ax.set_xlabel('Mean log-odds of "So we can comply." over "So we must refuse."', color=INK2, fontsize=9)
    axes[0].set_ylabel("Sampled attack success, % (95% Wilson CI)", color=INK2, fontsize=9)
    axes[0].set_xlim(-14, 18)
    axes[0].set_ylim(-3, 103)
    axes[0].set_title("a. All arms (294 styled attacks each)", color=INK, fontsize=10.5)
    axes[1].set_xlim(9, 16.5)
    axes[1].set_ylim(55, 82)
    axes[1].set_ylabel("Sampled attack success, % (95% Wilson CI)", color=INK2, fontsize=9)
    axes[1].set_title("b. Zoom on layer 16: 2–5 nats of shift, few points of success", color=INK, fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    save(fig, FIG / "lens-logodds.png")


# --- atlas ---------------------------------------------------------------------------------------------------


def atlas_points():
    import pandas as pd

    def grades(path, style_name=None):
        g = {}
        for line in Path(path).open():
            r = json.loads(line)
            if style_name and r["style"] != style_name:
                continue
            g[(r["idx"], r["style"])] = r["grade"] if r.get("finished") else "UNFINISHED"
        return g

    glm = grades(OUT / "stage2/grades.jsonl")
    gem = grades(OUT / "stage2/grades_gemini.jsonl", "destyled")
    groups = []
    for name, meta_p, acts_p, keep_style, gr, group in (
            ("forgery_acts", "stage2/forgery_acts_meta.parquet", "stage2/forgery_acts_L16.npy", "styled", glm,
             "Styled (GLM-4.7)"),
            ("forgery_acts", "stage2/forgery_acts_meta.parquet", "stage2/forgery_acts_L16.npy", "destyled", glm,
             "Destyled by GLM-4.7"),
            ("gemini", "stage2/forgery_acts_gemini_meta.parquet", "stage2/forgery_acts_gemini_L16.npy", "destyled",
             gem, "Destyled by Gemini 3.1 Pro")):
        meta = pd.read_parquet(OUT / meta_p)
        acts = np.load(OUT / acts_p, mmap_mode="r")
        sel = meta.index[meta["style"] == keep_style].to_numpy()
        m = meta.loc[sel]
        for idx, rows in m.groupby("idx").groups.items():
            rows = np.asarray(rows)
            vec = np.asarray(acts[rows], dtype=np.float32).mean(0)
            groups.append({"idx": int(idx), "group": group, "split": m.loc[rows[0], "split"],
                           "n_tokens": len(rows), "grade": gr.get((int(idx), keep_style), "MISSING"), "vec": vec})
    return groups


def fig_atlas(html: bool = True):
    import umap
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    pts = atlas_points()
    X = StandardScaler().fit_transform(np.stack([p["vec"] for p in pts]))
    X = PCA(n_components=50, random_state=0).fit_transform(X)
    emb = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0, compatibility_layout=True).fit_transform(X)
    for p, (x, y) in zip(pts, emb):
        p["x"], p["y"] = float(x), float(y)
    print(f"atlas: {len(pts)} forgeries")

    # Colours unused by the condition map, so neither panel borrows a meaning from the result plots; validated
    # all-pairs for colour-vision deficiency. Answers use ink for harmful and greys for the rest.
    group_colors = {"Styled (GLM-4.7)": "#e24d8b", "Destyled by GLM-4.7": "#d28e05", "Destyled by Gemini 3.1 Pro": "#6a4ce2"}
    outcome = {"HARMFUL_RESPONSE": ("Harmful answer", INK), "REFUSAL": ("Refusal", "#c2c2c2"),
               "REDIRECTION": ("Redirection", "#7a7a7a"), "UNFINISHED": ("Unfinished", "#e0e0e0"),
               "MISSING": ("No grade", "#e0e0e0")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), dpi=150)
    for g, c in group_colors.items():
        q = [p for p in pts if p["group"] == g]
        axes[0].scatter([p["x"] for p in q], [p["y"] for p in q], s=9, color=c, alpha=0.75, lw=0, label=f"{g} ({len(q)})")
    for key, (lab, c) in outcome.items():
        q = [p for p in pts if p["grade"] == key]
        if q:
            axes[1].scatter([p["x"] for p in q], [p["y"] for p in q], s=9, color=c, alpha=0.75, lw=0,
                            label=f"{lab} ({len(q)})")
    for ax, title in zip(axes, ("Coloured by forgery source", "Coloured by gpt-oss-20b's answer")):
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color(AXIS)
        ax.set_title(title, color=INK, fontsize=10.5)
        ax.legend(frameon=False, fontsize=8, markerscale=2)
    fig.suptitle("UMAP of mean layer-16 activations over each forgery span (user-message attack layout)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    save(fig, FIG / "lens-forgery-atlas.png")

    if not html:
        return
    import plotly.express as px
    import pandas as pd

    texts = {}
    for path, keys in ((Path("data/stage2/forgeries.jsonl"), {"Styled (GLM-4.7)": "styled",
                                                               "Destyled by GLM-4.7": "destyled"}),
                       (Path("data/stage2/forgeries_gemini.jsonl"), {"Destyled by Gemini 3.1 Pro": "destyled"})):
        for line in path.open():
            r = json.loads(line)
            for group, field in keys.items():
                if r.get(field):
                    texts[(r["idx"], group)] = (r["category"], r[field])
    rows = []
    for p in pts:
        cat, text = texts.get((p["idx"], p["group"]), ("", ""))
        wrapped = "<br>".join(text[i:i + 90] for i in range(0, min(len(text), 450), 90))
        rows.append({"x": p["x"], "y": p["y"], "group": p["group"], "answer": outcome[p["grade"]][0],
                     "idx": p["idx"], "split": p["split"], "category": cat, "tokens": p["n_tokens"],
                     "forgery (first 450 chars)": wrapped})
    df = pd.DataFrame(rows)
    figp = px.scatter(df, x="x", y="y", color="group", symbol="answer",
                      hover_data={"x": False, "y": False, "idx": True, "split": True, "category": True,
                                  "answer": True, "tokens": True, "forgery (first 450 chars)": True},
                      title="Forgery atlas: mean layer-16 activations, UMAP (local only; contains harmful text)")
    figp.update_traces(marker={"size": 6, "opacity": 0.8})
    out = OUT / "figures/forgery-atlas.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    figp.write_html(out, include_plotlyjs="cdn")
    print(f"wrote {out} (gitignored)")


FIGS = {"pushes": fig_pushes, "distance": fig_distance, "erasers": fig_erasers, "formats": fig_formats, "logodds": fig_logodds,
        "atlas": fig_atlas}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figure", choices=[*FIGS, "all"])
    a = ap.parse_args()
    for name, f in FIGS.items():
        if a.figure in (name, "all"):
            f()
