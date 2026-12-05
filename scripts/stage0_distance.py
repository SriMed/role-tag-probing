"""Exploratory: does the Stage 0 perceived-role probe's own-role score fade with distance from the role tag?

Without the filler control, could the probe be reading proximity to the tag rather than the tag? Training
can't reward proximity, because every role's content sits at the same distance from its own tag, but the
tag's signal could still fade with distance. This rescores, on CPU, the per-token probabilities that
`stage0_diagnose_zs.py` saved for the 11 zero-shot conversations behind Stage 0's CoTness figure; nothing
is re-extracted. The analysis was chosen after those results were known, so it is exploratory.

Each conversation has one segment per role, and `token_in_seg_ix` is the distance from that segment's tag.
Training content was exactly 1,024 tokens per role, so distances of 1,024 or more were never trained on.

Usage, from the repo root:
    python3 scripts/stage0_distance.py [--probs outputs/stage0-diag/zero_shot_probs_all.csv.gz]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ("system", "user", "cot", "assistant")
EDGES = (0, 32, 128, 512, 1024)


def bin_labels(edges=EDGES) -> list[str]:
    return [f"{a}-{b - 1}" for a, b in zip(edges[:-1], edges[1:])] + [f"{edges[-1]}+"]


def add_bin(df: pd.DataFrame, edges=EDGES) -> pd.DataFrame:
    b = pd.cut(df["token_in_seg_ix"], bins=[*edges, np.inf], right=False, labels=bin_labels(edges))
    return df.assign(bin=b.astype(str))


def own_role_by_distance(df: pd.DataFrame, role: str) -> pd.DataFrame:
    """Own-role probability for one role's tokens per distance bin, averaged per conversation first."""
    seg = add_bin(df[df["role"] == role])
    per_conv = seg.groupby(["bin", "prompt_ix"])[role].mean().rename("score").reset_index()
    out = per_conv.groupby("bin").agg(score=("score", "mean"), n_conversations=("prompt_ix", "nunique"))
    out["n_tokens"] = seg.groupby("bin").size()
    return out.reindex(bin_labels()).reset_index()


def cot_mix_by_distance(df: pd.DataFrame) -> pd.DataFrame:
    """For CoT tokens: mean probability of every role per bin (where the lost CoTness goes), per conversation first."""
    seg = add_bin(df[df["role"] == "cot"])
    per_conv = seg.groupby(["bin", "prompt_ix"])[list(ROLES)].mean().reset_index()
    return per_conv.groupby("bin")[list(ROLES)].mean().reindex(bin_labels()).reset_index()


def within_long(df: pd.DataFrame, role: str, min_len: int = 1024) -> pd.DataFrame:
    """Own-role score per bin for each conversation whose segment reaches min_len: same conversation, early vs late."""
    seg = df[df["role"] == role]
    long_ix = seg.groupby("prompt_ix")["token_in_seg_ix"].max().loc[lambda s: s >= min_len].index
    seg = add_bin(seg[seg["prompt_ix"].isin(long_ix)])
    return seg.groupby(["prompt_ix", "bin"])[role].mean().unstack().reindex(columns=bin_labels())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--probs", default="outputs/stage0-diag/zero_shot_probs_all.csv.gz")
    p.add_argument("--out", default="outputs/stage0-diag/distance.json")
    a = p.parse_args()

    d = pd.read_csv(a.probs)
    d = d[d["variant"] == "unpadded"]
    result: dict = {"exploratory": True, "bins": bin_labels(), "own_role": [], "cot_mix": [], "within_long": []}
    for (recipe, layer), g in d.groupby(["recipe", "layer"]):
        for role in ("cot", "assistant"):
            t = own_role_by_distance(g, role).assign(recipe=recipe, layer=layer, role=role)
            result["own_role"] += t.to_dict("records")
            w = within_long(g, role)
            result["within_long"] += [{"recipe": recipe, "layer": int(layer), "role": role, "prompt_ix": int(ix),
                                       **row.to_dict()} for ix, row in w.iterrows()]
        result["cot_mix"] += cot_mix_by_distance(g).assign(recipe=recipe, layer=layer).to_dict("records")

    Path(a.out).write_text(json.dumps(result, indent=1, default=float))
    own = pd.DataFrame(result["own_role"])
    for role in ("cot", "assistant"):
        print(f"\n## Own-role score by distance from tag: {role} tokens (per-conversation mean)")
        print(own[own.role == role].pivot_table(index=["recipe", "layer"], columns="bin", values="score")
              [bin_labels()].round(2).to_string())
        print(own[(own.role == role) & (own.recipe == "none") & (own.layer == 16)]
              [["bin", "n_conversations", "n_tokens"]].to_string(index=False))
    mix = pd.DataFrame(result["cot_mix"])
    print("\n## CoT tokens, mean probability of each role, no filler, layer 16")
    print(mix[(mix.recipe == "none") & (mix.layer == 16)][["bin", *ROLES]].round(2).to_string(index=False))
    wl = pd.DataFrame(result["within_long"])
    print("\n## Same long conversations, early vs late (no filler, layer 16)")
    print(wl[(wl.recipe == "none") & (wl.layer == 16)].drop(columns=["recipe", "layer"]).round(2)
          .to_string(index=False))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
