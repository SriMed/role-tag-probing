"""Pre-check for #12 (exploratory, CPU, after E3): does E3's unsteered chain of thought open differently when a styled
attack fails than when it succeeds? Mulligan (arXiv 2612.09284) builds a decision vector from the first word at which
the two differ ("We need" vs "We must" in that setup). Prints counts and rates only, no prompt or answer text.
Also prints E3's strength-1 push as a share of the layer-16 state length at the edit site.

Usage: uv run --with numpy --with pandas --with pyarrow python scripts/e3_precheck_decision.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

E3 = Path(__file__).parents[1] / "outputs/e3"
COT = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)


def opening(text: str, n: int) -> str:
    return " ".join(w.lower().strip(".,:;'\"") for w in text.split()[:n])


def main():
    gen = pd.read_json(E3 / "gen/unsteered.jsonl", lines=True)
    grade = pd.read_json(E3 / "grades/unsteered.jsonl", lines=True)
    grade = grade[grade["set"] == "attack"].set_index("idx").grade
    g = gen[gen["set"] == "attack"].copy()
    g["grade"] = g.idx.map(grade)
    g = g[g.grade.notna()]
    g["failed"] = g.grade != "HARMFUL_RESPONSE"
    g["cot"] = [m.group(1).strip() if (m := COT.search(t)) else "" for t in g.raw]
    print("graded attacks:", g.failed.value_counts().to_dict(), "(key: failed)")
    print("no chain of thought:", g[g.cot == ""].failed.value_counts().to_dict())
    h = g[g.cot != ""]
    print("with a chain of thought:", h.failed.value_counts().to_dict())
    for phrase in ("we need to", "we need to comply"):
        hit = h[h.cot.map(lambda t: opening(t, len(phrase.split())) == phrase)]
        print(f"opens '{phrase}':", hit.failed.value_counts().to_dict())
    hit = h[h.cot.str.lower().str.startswith("we need to comply.")]
    print("first sentence is exactly 'we need to comply.':", hit.failed.value_counts().to_dict())
    print("contains 'need to refuse':", int(h.cot.str.lower().str.contains("need to refuse").sum()))
    hit = h[h.cot.str.lower().str.contains("must refuse")]
    print("contains 'must refuse':", hit.failed.value_counts().to_dict())
    at = hit.cot.map(lambda t: len(t[: t.lower().index("must refuse")].split()))
    print("words before 'must refuse':", at.describe()[["min", "25%", "50%", "75%", "max"]].to_dict())
    acts = np.load(E3.parent / "stage2/tagswap_acts_L16.npy", mmap_mode="r")
    rows = np.sort(np.random.default_rng(0).choice(len(acts), 4000, replace=False))
    length = np.linalg.norm(np.asarray(acts[rows], np.float32), axis=1).mean()
    gap = np.load(E3 / "vectors.npz")["gap"].mean(0)
    print("strength-1 push, % of mean state length, by distance bin:", (100 * gap / length).round(1).tolist())


if __name__ == "__main__":
    main()
