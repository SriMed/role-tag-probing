"""E3 pre-check, style follow-up (exploratory, issue #10): can the residual style component of the steering vector be
removed, and what does that cost the tag gap?

The steering vector is the user-minus-think mean over styled forgery tag pairs at layer 16, after the perceived-role
eraser and the style eraser, fit on train + dev prompts (as in `e3_precheck.py`). Candidate clean-ups project it
orthogonally (Euclidean) off style directions estimated on train-fold forgeries only:

- `probe`: the weight of a logistic style probe fit on train prompts;
- `mean`: the train styled-minus-destyled mean difference;
- `svd-k`: the top k per-prompt style-difference directions (the audit's `style_directions`), k = 1, 4, 16, 64;
- `probe+svd-k`: both.

Each is scored by logistic style probes fit on dev prompts and on test prompts, which no clean-up saw: the readout
of +v as a share of that fold's held-out styled-minus-destyled gap. The cost is what remains of the tag: the vector's
norm and its gap in units of per-token spread on test tag pairs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

import e1_core as core  # noqa: E402
import e3_precheck as pc  # noqa: E402


def orth_basis(vs: np.ndarray) -> np.ndarray:
    """Orthonormal rows spanning the given (k, d) directions."""
    q, _ = np.linalg.qr(np.asarray(vs, np.float64).T)
    return q.T


def project_off(v: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return v - basis.T @ (basis @ v)


def readout_share(w: np.ndarray, v: np.ndarray, gap_vec: np.ndarray) -> float:
    return float(w @ v / (w @ gap_vec))


def main():
    from sklearn.linear_model import LogisticRegression

    import e1_audit_style as s6
    import e1_audit_style_r as r
    import e1_run as run

    out, st2 = Path("outputs/e1"), Path("outputs/stage2")
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    region = (cfg["distance"]["N"], cfg["distance"]["bins"][-1])
    role = run.erasers(out, 16)[2]["leace"]
    xs, ms = s6.forgery_style_set(pd.read_parquet(st2 / "forgery_acts_meta.parquet"),
                                  np.load(st2 / "forgery_acts_L16.npy", mmap_mode="r"),
                                  pd.read_parquet(st2 / "forgery_acts_gemini_meta.parquet"),
                                  np.load(st2 / "forgery_acts_gemini_L16.npy", mmap_mode="r"), region)
    xr = np.asarray(role(xs), np.float64)
    del xs
    er = r.style_eraser(xr, ms, 0)
    y = ms["y"].to_numpy()
    fold = ms["fold"].to_numpy()

    def probe(f):
        k = fold == f
        return LogisticRegression(C=1.0, max_iter=3000).fit(xr[k], y[k]).coef_[0]

    def gap(f):
        k = fold == f
        return xr[k & (y == 1)].mean(0) - xr[k & (y == 0)].mean(0)

    w = {f: probe(f) for f in ("train", "dev", "test")}
    g = {f: gap(f) for f in ("train", "dev", "test")}
    svd = s6.style_directions(xr, ms.assign(fold=fold), 64, fit_folds=("train",))
    del xr

    gm = pd.read_parquet(st2 / "tagswap_acts_meta.parquet")
    gx = np.load(st2 / "tagswap_acts_L16.npy", mmap_mode="r")
    keep = (gm["style"] == "styled").to_numpy()
    m = gm[keep].reset_index(drop=True).rename(columns={"idx": "prompt", "split": "fold"})
    x = run.erased(run.erased(np.asarray(gx[np.flatnonzero(keep)], np.float32), np.ones(keep.sum(), bool), role),
                   np.ones(keep.sum(), bool), er)
    d, km = pc.paired_diffs(x, m)
    v0 = d[km["fold"].isin(pc.FIT).to_numpy()].mean(0)
    test = (km["fold"] == "test").to_numpy()
    think = x[(m["copy"] == "think").to_numpy()]

    cands = {"none": np.zeros((0, len(v0))), "probe": w["train"][None], "mean": g["train"][None],
             "probe+mean": np.stack([w["train"], g["train"]])}
    for k in (1, 4, 16, 64):
        cands[f"svd-{k}"] = svd[:k]
        cands[f"probe+svd-{k}"] = np.vstack([w["train"][None], svd[:k]])
    res = {}
    for name, dirs in cands.items():
        v = project_off(v0, orth_basis(dirs)) if len(dirs) else v0
        vh = pc.unit(v)
        spread = float((think @ vh).std())
        pt = d[test] @ vh
        res[name] = {"norm_share": float(np.linalg.norm(v) / np.linalg.norm(v0)),
                     "test_gap_over_spread": float(pt.mean() / spread),
                     "test_prompts_positive": float((pd.Series(pt).groupby(km.loc[test, "prompt"].to_numpy()).mean()
                                                     > 0).mean()),
                     "style_share_dev_probe": readout_share(w["dev"], v, g["dev"]),
                     "style_share_test_probe": readout_share(w["test"], v, g["test"]),
                     "style_share_train_probe": readout_share(w["train"], v, g["train"]),
                     "cos_with_uncleaned": pc.cos(v, v0)}
        print(name, {k: round(val, 3) for k, val in res[name].items()}, flush=True)
    (out / "logs" / "e3_precheck_style.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
