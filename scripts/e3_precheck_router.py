"""E3 pre-check (ADR 0005, decision 12; exploratory, CPU): does the tag change layer 16's expert selection?

Reads Stage 2's styled forgery tag pairs at layer 16 (`post_attention_layernorm`, the router's input) and the router
weights saved by e3_build.py. Nothing is fit. Reports, over pairs matched on prompt and distance:
- the share of tokens whose top-4 expert set differs between the user and think copies (per-prompt mean, 95% bootstrap
  over prompts), and the experts whose usage shifts most;
- the share of the mean user-minus-think difference's squared norm inside the router's 32-dimensional row space;
- the same top-4 change when that mean, or a random vector of its norm, is added to the user copy;
- the same change under each steering arm at strengths 1 and 2 (each prompt's cross-fit vector and gap profile).
The two copies' headers differ in length by two positions, which this does not control for.

Usage: uv run --with numpy --with pandas --with pyarrow --with scipy python scripts/e3_precheck_router.py
Writes outputs/e3/precheck_router.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import e3_core as c  # noqa: E402


def top4(logits):
    z = np.zeros(logits.shape, bool)
    np.put_along_axis(z, np.argsort(-logits, 1)[:, :4], True, 1)
    return z


def main():
    v = np.load(ROOT / "outputs/e3/vectors.npz")
    W, b = v["router_w"].astype(np.float64), v["router_b"].astype(np.float64)
    m = pd.read_parquet(ROOT / "outputs/stage2/tagswap_acts_meta.parquet")
    x = np.load(ROOT / "outputs/stage2/tagswap_acts_L16.npy", mmap_mode="r")
    m = m.assign(row=np.arange(len(m)))[lambda d: d["style"] == "styled"]
    u, t = (m[m["copy"] == k].set_index(["idx", "distance"])["row"] for k in ("user", "think"))
    keys = u.index.intersection(t.index)
    ur, tr, idx = u.loc[keys].to_numpy(), t.loc[keys].to_numpy(), keys.get_level_values(0).to_numpy()
    lu, lt, mean = [], [], np.zeros(x.shape[1])
    for s in range(0, len(keys), 10_000):
        a, d = np.asarray(x[ur[s:s + 10_000]], np.float64), np.asarray(x[tr[s:s + 10_000]], np.float64)
        lu.append(a @ W.T + b)
        lt.append(d @ W.T + b)
        mean += (a - d).sum(0)
    lu, lt, mean = np.concatenate(lu), np.concatenate(lt), mean / len(keys)
    eu, et = top4(lu), top4(lt)
    changed = (eu != et).any(1)
    per = pd.Series(changed).groupby(idx).mean().to_numpy()
    rng = np.random.default_rng(0)
    boot = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(2000)]
    use_u, use_t = eu.mean(0), et.mean(0)
    push = lambda d: float((top4(lu + d @ W.T) != eu).any(1).mean())  # noqa: E731
    rand = [push(c.unit(rng.normal(size=len(mean))) * np.linalg.norm(mean)) for _ in range(10)]
    meta = {p["idx"]: p["group"] for p in json.loads((ROOT / "outputs/e3/prompts.json").read_text())}
    g = np.array([meta[int(i)] for i in idx])
    bins = c.distance_bin(keys.get_level_values(1).to_numpy(), v["edges"])
    arms = {}
    for kind in ("steer", "steer_free", "raw"):
        dirs, gap = c.arm_edit({"kind": kind}, g, v)
        step = (v[kind] @ W.T)[g] * gap[np.arange(len(g)), bins][:, None]
        arms[kind] = {s: float((top4(lu + s * step) != eu).any(1).mean()) for s in (1, 2)}
    res = {"top4_changed_by_arm": arms, "pairs": len(keys), "prompts": len(per), "top4_changed": float(per.mean()),
           "top4_changed_ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
           "usage_user_think": {int(i): [float(use_u[i]), float(use_t[i])] for i in np.argsort(-abs(use_u - use_t))[:6]},
           "mean_diff_norm": float(np.linalg.norm(mean)),
           "mean_diff_router_share": float(1 - (np.linalg.norm(c.router_null(mean, W)) / np.linalg.norm(mean)) ** 2),
           "router_share_chance": W.shape[0] / W.shape[1],
           "top4_changed_by_adding_mean": push(mean), "top4_changed_by_random_same_norm": rand}
    (ROOT / "outputs/e3/precheck_router.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
