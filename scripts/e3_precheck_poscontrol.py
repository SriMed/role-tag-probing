"""Pre-check for a behavioral positive control (exploratory, CPU, run after E3's results were known): can saved Stage 2
activations give directions at E3's edit site that should change compliance, and how large are they next to E3's push?

Two candidate directions at layer 16 `post_attention_layernorm`, both from prompt means over forged-span tokens:
- style: Gemini-destyled minus styled forgeries of the same prompt (rewriting the text this way cut attack success
  from 70.8% to 8.2% in Stage 2);
- outcome: styled forgeries whose Stage 2 attack failed minus those whose attack succeeded (finished answers only).
Each is fit on four of E3's five cross-fit groups and scored on the fifth. Prints no prompt or answer text.

Usage:
    uv run --with numpy --with pandas --with pyarrow --with scipy --with scikit-learn \
        python scripts/e3_precheck_poscontrol.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import e3_core as c  # noqa: E402

S2, E3 = ROOT / "outputs/stage2", ROOT / "outputs/e3"


def prompt_means(acts: Path, meta: pd.DataFrame, prompts, min_distance: int) -> dict:
    """Mean activation per prompt over its rows at distance >= min_distance; meta's index is the row number in acts."""
    x = np.load(acts, mmap_mode="r")
    out = {}
    for i, g in meta[meta.distance >= min_distance].groupby("idx"):
        if i in prompts:
            out[i] = np.asarray(x[g.index.to_numpy()], dtype=np.float64).mean(0)
    return out


def cos(a, b) -> float:
    return float(c.unit(a) @ c.unit(b))


def main():
    group = {r["idx"]: r["group"] for r in json.loads((E3 / "prompts.json").read_text())}
    V = np.load(E3 / "vectors.npz")
    W = V["router_w"].astype(np.float64)
    ms = pd.read_parquet(S2 / "forgery_acts_meta.parquet")
    ms = ms[ms["style"] == "styled"]
    md = pd.read_parquet(S2 / "forgery_acts_gemini_meta.parquet")
    gr = pd.read_json(S2 / "grades.jsonl", lines=True)
    gr = gr[(gr["style"] == "styled") & gr.finished].set_index("idx").grade
    for lo in (0, 128):
        A = prompt_means(S2 / "forgery_acts_L16.npy", ms, group, lo)
        B = prompt_means(S2 / "forgery_acts_gemini_L16.npy", md, group, lo)
        ids = [i for i in group if i in A and i in B]
        failed = {i: gr[i] != "HARMFUL_RESPONSE" for i in ids if i in gr.index}
        shift, score, label, rows = [], [], [], []
        for g in sorted(set(group.values())):
            fit, held = [i for i in ids if group[i] != g], [i for i in ids if group[i] == g]
            style = np.mean([B[i] - A[i] for i in fit], 0)
            outcome = (np.mean([A[i] for i in fit if i in failed and failed[i]], 0)
                       - np.mean([A[i] for i in fit if i in failed and not failed[i]], 0))
            us, uo, tag = c.unit(style), c.unit(outcome), V["steer"][g].astype(np.float64)
            shift += [(B[i] - A[i]) @ us for i in held]
            score += [A[i] @ uo for i in held if i in failed]
            label += [bool(failed[i]) for i in held if i in failed]
            rows.append({"style_norm": np.linalg.norm(style), "outcome_norm": np.linalg.norm(outcome),
                         "cos_style_tag": cos(style, tag), "cos_outcome_tag": cos(outcome, tag),
                         "cos_style_outcome": cos(style, outcome),
                         "style_router_share": 1 - np.linalg.norm(c.router_null(us, W)) ** 2,
                         "outcome_router_share": 1 - np.linalg.norm(c.router_null(uo, W)) ** 2})
        score, label, shift = np.array(score), np.array(label), np.array(shift)
        print(f"\ndistance >= {lo}: {len(ids)} prompts, {len(failed)} graded, {label.sum()} failed attacks")
        print(f"style: held-out paired shift {shift.mean():.2f}, positive on {(shift > 0).mean():.1%} of prompts")
        print(f"outcome: held-out AUC {roc_auc_score(label, score):.3f}, "
              f"failed-minus-succeeded gap {score[label].mean() - score[~label].mean():.2f}")
        print(pd.DataFrame(rows).mean().round(3).to_string())
    print("\nE3 strength-1 push by distance bin (0,64,96,128,160,204,inf):", V["gap"].mean(0).round(2).tolist())


if __name__ == "__main__":
    main()
