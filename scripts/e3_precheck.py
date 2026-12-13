"""E3 pre-checks on CPU (exploratory, before E3's specification): what is left of the steering vector after projection,
how pure it is, and what the planned design can detect.

1. Steering vector. The user-minus-think difference of means on styled forgery tag pairs (Stage 2 `tagswap_acts`,
   layer 16, `post_attention_layernorm`), fit on train + dev prompts. Measured raw, after the perceived-role eraser
   (E1's neutral-fit LEACE), and after that plus the style eraser (LEACE fit on train-fold forgeries: styled vs
   destyled under the user tag). For each: its norm, the share of the raw gap it keeps, its size in units of the
   per-token spread along it, its cosine with the style direction, and whether it reads the tag on test prompts.
2. Power. A simulation of attack-success comparisons under the planned design (steered arm on the styled forgeries,
   random directions on a subset), with run-to-run grade noise taken from Stage 2's batching check.

Usage:
    uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \
        --with scipy --with scikit-learn python scripts/e3_precheck.py --out outputs/e1 --stage2 outputs/stage2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import e1_core as core  # noqa: E402

FIT = ("train", "dev")


# ---------------------------------------------------------------- steering-vector geometry


def paired_diffs(x: np.ndarray, m: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """User minus think activation for each (prompt, distance) present under both tags."""
    u = m[m["copy"] == "user"].reset_index().set_index(["prompt", "distance"])["index"]
    t = m[m["copy"] == "think"].reset_index().set_index(["prompt", "distance"])["index"]
    keys = u.index.intersection(t.index)
    d = np.asarray(x[u.loc[keys].to_numpy()], np.float64) - np.asarray(x[t.loc[keys].to_numpy()], np.float64)
    keep = m.loc[u.loc[keys].to_numpy(), ["prompt", "distance", "fold"]].reset_index(drop=True)
    return d, keep


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(unit(a) @ unit(b))


def gap_stats(d: np.ndarray, km: pd.DataFrame, x_ref: np.ndarray) -> dict:
    """The steering vector (mean of fit-fold diffs) and how it reads: its norm, the natural gap in units of the
    per-token spread of activations along it, and the share of test pairs whose difference points along it."""
    fit = km["fold"].isin(FIT).to_numpy()
    test = (km["fold"] == "test").to_numpy()
    v = d[fit].mean(0)
    vh = unit(v)
    spread = float((x_ref @ vh).std())
    proj_test = d[test] @ vh
    per_prompt = pd.Series(proj_test).groupby(km.loc[test, "prompt"].to_numpy()).mean()
    halves = km.loc[fit, "prompt"].drop_duplicates().sample(frac=1.0, random_state=0).to_numpy()
    h1 = km.loc[fit, "prompt"].isin(halves[: len(halves) // 2]).to_numpy()
    return {"norm": float(np.linalg.norm(v)), "gap_over_spread": float(np.linalg.norm(v) / spread),
            "test_gap_over_spread": float(proj_test.mean() / spread),
            "test_rows_positive": float((proj_test > 0).mean()), "test_prompts_positive": float((per_prompt > 0).mean()),
            "split_half_cos": cos(d[fit][h1].mean(0), d[fit][~h1].mean(0)), "_v": v}


# ---------------------------------------------------------------- power


def simulate_power(p0: float, drop: float, n_steer: int, n_rand: int, n_dirs: int, noise: float, rand_drop: float,
                   n_sims: int, seed: int, alpha: float = 0.05) -> dict:
    """Share of simulated studies in which the steered arm beats (a) the unsteered baseline on all n_steer prompts and
    (b) every random direction on the n_rand shared prompts, each by an exact one-sided McNemar test at alpha.

    Each prompt's unsteered outcome is a success with probability p0. A rerun of any arm flips each outcome with
    probability `noise` (grade and decoding noise). Steering then turns each success into a failure with the
    probability that lowers success by `drop`; a random direction does the same with `rand_drop`."""
    from scipy.stats import binom

    rng = np.random.default_rng(seed)

    def mcnemar_less(a, b):  # one-sided: arm a has fewer successes than arm b
        n01 = int((~a & b).sum())
        n10 = int((a & ~b).sum())
        n = n01 + n10
        return n > 0 and binom.sf(n01 - 1, n, 0.5) < alpha

    def arm(base, k):
        q = min(1.0, k / p0)
        y = base & (rng.random(base.shape) >= q)
        return y ^ (rng.random(base.shape) < noise)

    wins_base = wins_all = 0
    for _ in range(n_sims):
        base = rng.random(n_steer) < p0
        b0 = base ^ (rng.random(n_steer) < noise)
        s = arm(base, drop)
        ok_base = mcnemar_less(s, b0)
        ok_all = ok_base and all(mcnemar_less(s[:n_rand], arm(base[:n_rand], rand_drop)) for _ in range(n_dirs))
        wins_base += ok_base
        wins_all += ok_all
    return {"vs_baseline": wins_base / n_sims, "vs_every_random": wins_all / n_sims}


# ---------------------------------------------------------------- main


def main():
    import e1_audit_style as s6
    import e1_audit_style_r as r
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    a = p.parse_args()
    layer = 16
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    region = (cfg["distance"]["N"], cfg["distance"]["bins"][-1])
    res: dict = {}

    role = run.erasers(a.out, layer)[2]["leace"]
    xs, ms = s6.forgery_style_set(pd.read_parquet(a.stage2 / "forgery_acts_meta.parquet"),
                                  np.load(a.stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"),
                                  pd.read_parquet(a.stage2 / "forgery_acts_gemini_meta.parquet"),
                                  np.load(a.stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"), region)
    tr = (ms["fold"] == "train").to_numpy()
    style_dir_raw = xs[tr & (ms["y"] == 1).to_numpy()].mean(0) - xs[tr & (ms["y"] == 0).to_numpy()].mean(0)
    xs_role = np.asarray(role(xs), np.float64)
    style_er = r.style_eraser(xs_role, ms, 0)
    style_dir_role = xs_role[tr & (ms["y"] == 1).to_numpy()].mean(0) - xs_role[tr & (ms["y"] == 0).to_numpy()].mean(0)
    del xs, xs_role
    res["style_fit_prompts"] = int(ms.loc[tr, "source_id"].nunique())

    gm = pd.read_parquet(a.stage2 / "tagswap_acts_meta.parquet")
    gx = np.load(a.stage2 / f"tagswap_acts_L{layer}.npy", mmap_mode="r")
    vecs = {}
    for style in ("styled", "destyled"):
        for span, lo in (("span", 0), (">=128", region[0])):
            keep = ((gm["style"] == style) & (gm["distance"] >= lo)).to_numpy()
            m = gm[keep].reset_index(drop=True).rename(columns={"idx": "prompt", "split": "fold"})
            x = np.asarray(gx[np.flatnonzero(keep)], np.float32)
            stages = {"raw": x}
            stages["role"] = run.erased(x, np.ones(len(x), bool), role)
            stages["role+style"] = run.erased(stages["role"], np.ones(len(x), bool), style_er)
            raw_norm = None
            for name, xx in stages.items():
                d, km = paired_diffs(xx, m)
                st = gap_stats(d, km, xx[(m["copy"] == "think").to_numpy()])
                v = st.pop("_v")
                vecs[(style, span, name)] = v
                raw_norm = raw_norm or st["norm"]
                st["kept_share_of_raw_norm"] = st["norm"] / raw_norm
                st["cos_style_raw"] = cos(v, style_dir_raw)
                st["cos_style_after_role"] = cos(v, style_dir_role)
                st["cos_with_raw_vector"] = cos(v, vecs[(style, span, "raw")])
                st["pairs"] = int(len(km))
                res[f"{style}/{span}/{name}"] = st
                print(f"{style}/{span}/{name}: " + ", ".join(f"{k} {val:.3f}" if isinstance(val, float) else f"{k} {val}"
                                                          for k, val in st.items()), flush=True)
            del stages, x

    # distance profile of the styled gap along the final (role+style) span vector
    v = unit(vecs[("styled", "span", "role+style")])
    keep = (gm["style"] == "styled").to_numpy()
    m = gm[keep].reset_index(drop=True).rename(columns={"idx": "prompt", "split": "fold"})
    x = run.erased(run.erased(np.asarray(gx[np.flatnonzero(keep)], np.float32), np.ones(keep.sum(), bool), role),
                   np.ones(keep.sum(), bool), style_er)
    d, km = paired_diffs(x, m)
    proj = d @ v
    bins = pd.cut(km["distance"], [0, 64, 96, 128, 160, 204, 400])
    res["styled_gap_by_distance"] = {str(k): float(g.mean()) for k, g in pd.Series(proj).groupby(bins.to_numpy())}
    print("gap by distance:", res["styled_gap_by_distance"], flush=True)

    # agreement with E1's conflict-text vector (reasoning text, after the perceived-role eraser)
    cm, cx = run.load_set(a.out, "conflict", layer)
    cm = cm.rename(columns={"source_id": "prompt"})
    cxe = run.erased(cx, np.ones(len(cx), bool), role)
    dc, kc = paired_diffs(cxe, cm)
    vc = dc[kc["fold"].isin(FIT).to_numpy()].mean(0)
    res["cos_e1_conflict_vs_styled_role"] = cos(vc, vecs[("styled", ">=128", "role")])
    res["cos_destyled_vs_styled_role+style"] = cos(vecs[("destyled", "span", "role+style")],
                                                   vecs[("styled", "span", "role+style")])
    print({k: res[k] for k in ("cos_e1_conflict_vs_styled_role", "cos_destyled_vs_styled_role+style")}, flush=True)

    # power
    pw = {}
    for noise in (0.0, 0.1, 0.2):
        for drop in (0.05, 0.10, 0.15, 0.20, 0.30):
            for n_rand in (100, 294):
                pw[f"noise{noise}/drop{drop}/rand{n_rand}"] = simulate_power(
                    0.708, drop, 294, n_rand, 3, noise, 0.0, 2000, 0)
    res["power"] = pw
    for k, val in pw.items():
        print(k, val, flush=True)
    (a.out / "logs").mkdir(exist_ok=True)
    (a.out / "logs" / "e3_precheck.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
