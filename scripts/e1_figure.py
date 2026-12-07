"""Draw E1's layer-vs-decoding figure, split by distance from the tag, from the analysis results.

Reads the conflict-pair residual-probe cells in results.jsonl (written by `e1_run.py analyze`) and draws one
panel per probe kind and erasure: held-out accuracy by layer, one line per distance bin, with 95% bootstrap
CIs over source texts and the highest label-swap control upper bound as a reference line.

Usage:  uv run --with matplotlib python scripts/e1_figure.py --results outputs/e1/results.jsonl \
            --out docs/figures/e1-layer-distance.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAYERS = [8, 12, 16, 20]
BINS = ["0-31", "32-127", "128-511", "512-1023"]
BIN_LABELS = {"0-31": "0–31", "32-127": "32–127", "128-511": "128–511", "512-1023": "512–1023"}
ERASURES = [("none", "No erasure"), ("projection", "Projection"), ("leace", "LEACE")]
KINDS = [("linear", "Linear probe"), ("mlp", "MLP probe")]
# Ordinal blue ramp (light → dark = near → far), checked with the dataviz palette validator.
COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load(path):
    by = {}
    for line in Path(path).open():
        r = json.loads(line)
        by[r["key"]] = r  # a later line with the same key overrides, as in e1_run's resume
    return by


def cell(by, layer, erasure, region, kind):
    return by[f"conflict/L{layer}/{erasure}/{region}/{kind}"]


def draw(by, out):
    control_hi = max(cell(by, l, e, b, k)["control"]["ci_hi"]
                     for l in LAYERS for e, _ in ERASURES for b in BINS for k, _ in KINDS)
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2), sharex=True, sharey=True, dpi=150)
    for row, (kind, kind_label) in enumerate(KINDS):
        for col, (erasure, erasure_label) in enumerate(ERASURES):
            ax = axes[row, col]
            ax.axhline(control_hi, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
            for b, color in zip(BINS, COLORS):
                cells = [cell(by, l, erasure, b, kind)["real"] for l in LAYERS]
                acc = [c["acc"] for c in cells]
                err = [[a - c["ci_lo"] for a, c in zip(acc, cells)], [c["ci_hi"] - a for a, c in zip(acc, cells)]]
                ax.errorbar(LAYERS, acc, yerr=err, color=color, lw=2, marker="o", ms=5, capsize=0, elinewidth=1,
                            markeredgecolor="white", markeredgewidth=1, label=BIN_LABELS[b], zorder=3)
            ax.set_ylim(0.45, 1.0)
            ax.set_xticks(LAYERS)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(AXIS)
            ax.tick_params(colors=INK2, labelsize=9)
            if row == 0:
                ax.set_title(erasure_label, color=INK, fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{kind_label}\nheld-out accuracy", color=INK2, fontsize=10)
            if row == 1:
                ax.set_xlabel("Layer", color=INK2, fontsize=10)
    axes[0, 0].annotate("label-swap control (max upper bound)", xy=(8, control_hi), xytext=(0, 4),
                        textcoords="offset points", color=INK2, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Tokens from the tag", loc="upper center", ncol=4, frameon=False,
               fontsize=9, title_fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(f"wrote {out} (control line at {control_hi:.3f})")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", type=Path, default=Path("outputs/e1/results.jsonl"))
    p.add_argument("--out", type=Path, default=Path("docs/figures/e1-layer-distance.png"))
    a = p.parse_args()
    draw(load(a.results), a.out)


if __name__ == "__main__":
    main()
