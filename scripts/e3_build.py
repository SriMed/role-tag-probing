"""E3 CPU build (ADR 0005, pilot P1 and decisions 1, 3, 5, 8, 9): everything the pod needs that doesn't need a GPU.

Writes to --out (default outputs/e3; gitignored):
    vectors.npz      the cross-fitted steering vectors (one per group), the label-shuffled and reasoning-text vectors,
                     each group's natural gap per distance bin, the 10 random directions, the layer-16 router weights
    probes_L20.npz   P1: the layer-20 tag probe (after leace_L20), a layer-20 style probe (P2b) and E1's perceived-role
                     probe, each folded to read raw layer-20 `post_attention_layernorm` activations
    prompts.json     the 294 attack prompts: group, Stage 2 fold, Stage 2 answer length, random-block membership
    partition_B{B}.json   the fixed attack batch partition for each candidate batch size
    build.json       provenance and diagnostics (norms, cosines, gap profiles, probe accuracies)

What each piece is fit on (and scored on):
- perceived-role eraser: E1's LEACE, fit on Stage 0 neutral text (train + dev); fixed here.
- style eraser, group g: LEACE, styled vs Gemini-destyled forgeries under the user tag (distance >= 128), fit on the
  other four groups' prompts, after the perceived-role eraser.
- style directions, group g: logistic style probe weight and styled-minus-destyled mean on the same rows.
- steering vector, group g: mean user-minus-think over the other four groups' styled tag pairs (all distances),
  through both erasers, then projected off the style directions and router rows. Never fit on group g.
- routing-free vectors, group g (decision 12): `steer_free` is the steering vector without the router step; `raw` is the
  same mean difference with nothing erased or projected off. Each has its own natural gap.
- reasoning-text vector: E1 conflict pairs (train + dev sources), same clean-up per group.
- P1 tag probe: Stage 2 train-fold styled forgery tag pairs at layer 20 (transfer rendering, distance >= 128) after
  leace_L20; C chosen on 20% of train prompts; scored here on dev and test pairs for reference only.

Usage:
    uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \
        --with scipy --with scikit-learn --with requests python scripts/e3_build.py
    add --skip-router --router-npz PATH to reuse saved router weights (offline).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))

import e3_core as c  # noqa: E402

_T0 = time.time()


def progress(msg):
    print(f"[{time.time() - _T0:7.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- pieces (tested)


def diff_sums(x, meta: pd.DataFrame, prompts, edges) -> tuple[np.ndarray, np.ndarray]:
    """Per (prompt, distance bin): the sum of user-minus-think differences over tag pairs matched on (idx, distance),
    and their count. `meta` has idx, copy and distance per row of x."""
    pos = {p: i for i, p in enumerate(prompts)}
    nb = c.n_bins(edges)
    S = np.zeros((len(prompts), nb, x.shape[1]))
    N = np.zeros((len(prompts), nb))
    m = meta.reset_index(drop=True).assign(row=np.arange(len(meta)))  # row i of meta is row i of x
    m = m[m["idx"].isin(pos)]
    u = m[m["copy"] == "user"].set_index(["idx", "distance"])["row"]
    t = m[m["copy"] == "think"].set_index(["idx", "distance"])["row"]
    keys = u.index.intersection(t.index)
    ur, tr = u.loc[keys].to_numpy(), t.loc[keys].to_numpy()
    pi = np.array([pos[k[0]] for k in keys])
    bi = c.distance_bin(np.array([k[1] for k in keys]), edges)
    for s in range(0, len(keys), 20_000):
        sl = slice(s, s + 20_000)
        d = np.asarray(x[ur[sl]], np.float64) - np.asarray(x[tr[sl]], np.float64)
        np.add.at(S, (pi[sl], bi[sl]), d)
        np.add.at(N, (pi[sl], bi[sl]), 1)
    return S, N


def build_vectors(S, N, prompts, groups: dict, lin: dict, style: dict, router_w, reasoning_mean, n_random: int,
                  random_seed: int, shuffle_seed: int, p_swap: float = 0.5) -> dict:
    """Every steering direction, per group g (fit without g): `steer`, `shuffle` (labels swapped per prompt with
    probability p_swap), `reasoning` (E1 conflict-pair mean, cleaned with group g's erasers), each a unit vector after
    group g's erasers (`lin[g]`, their linear part) and projection off `style[g]` and the router rows; `gap[g]`, the
    natural gap per bin along the steered vector; and `random`, the shared router-null random directions."""
    g_arr = np.array([groups[p] for p in prompts])
    signs = c.shuffle_signs(len(prompts), p_swap, shuffle_seed)
    out = {"steer": {}, "shuffle": {}, "shuffle_balanced": {}, "reasoning": {}, "gap": {}, "raw_norm": {}, "erased_norm": {},
           "steer_free": {}, "gap_steer_free": {}, "raw": {}, "gap_raw": {},
           "clean_share": {}}
    for g in sorted(set(g_arr.tolist())):
        keep = g_arr != g
        raw = c.group_mean(S, N, keep)
        erased = lin[g](raw)
        u = c.clean_direction(erased, style[g], router_w)
        out["steer"][g] = u
        out["gap"][g] = c.natural_gap(u, lin[g], S, N, keep)
        # decision 12: the same clean-up without the router step, and the mean difference with nothing removed
        out["steer_free"][g] = c.unit(c.project_off(erased, c.orth_basis(np.atleast_2d(style[g]))))
        out["gap_steer_free"][g] = c.natural_gap(out["steer_free"][g], lin[g], S, N, keep)
        out["raw"][g] = c.unit(raw)
        out["gap_raw"][g] = c.natural_gap(out["raw"][g], lambda v: v, S, N, keep)
        out["shuffle"][g] = c.clean_direction(lin[g](c.group_mean(S, N, keep, signs)), style[g], router_w)
        # proposed alternative (exploratory until the researcher decides): exactly half the fit prompts flipped,
        # equal weight per prompt, then projected off this group's steering direction, so no tag component leaks in
        bal = c.prompt_mean(S, N, keep, c.balanced_signs(int(keep.sum()), shuffle_seed + 1000 + g))
        out["shuffle_balanced"][g] = c.clean_direction(lin[g](bal), np.vstack([style[g], u]), router_w)
        out["reasoning"][g] = c.clean_direction(lin[g](reasoning_mean), style[g], router_w)
        out["raw_norm"][g] = float(np.linalg.norm(raw))
        out["erased_norm"][g] = float(np.linalg.norm(erased))
        out["clean_share"][g] = float(erased @ u / np.linalg.norm(erased))
    out["random"] = c.random_directions(n_random, router_w, random_seed)
    return out


def fold_probe(w, b0, mu, sd, erase, d: int) -> tuple[np.ndarray, float]:
    """(w_eff, b_eff) with x @ w_eff + b_eff == ((erase(x) - mu) / sd) @ w + b0 for an affine `erase`."""
    w_std = np.asarray(w, np.float64) / sd
    zero = np.asarray(erase(np.zeros((1, d))), np.float64)[0]
    cols = np.asarray(erase(np.eye(d)), np.float64) - zero  # row i = A e_i, so cols = A^T
    return cols @ w_std, float(b0 + (zero - mu) @ w_std)


# ---------------------------------------------------------------- data access


def hf_fetcher(url: str):
    import requests

    def fetch(start, end):
        r = requests.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
        r.raise_for_status()
        if len(r.content) != end - start:
            raise IOError(f"range request returned {len(r.content)} bytes, wanted {end - start}")
        return r.content
    return fetch


def router_weights(cfg: dict) -> dict:
    """Layer-16 router weight and bias from the gpt-oss-20b safetensors, by HTTP range request (no full download)."""
    import requests

    repo = cfg["model"]
    sha = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{cfg['edit']['weights_revision']}",
                       timeout=60).json()["sha"]
    base = f"https://huggingface.co/{repo}/resolve/{sha}"
    wmap = requests.get(f"{base}/model.safetensors.index.json", timeout=60).json()["weight_map"]
    out = {"sha": sha}
    for key in ("router_tensor", "router_bias"):
        name = cfg["edit"][key]
        out[key] = c.read_safetensor(hf_fetcher(f"{base}/{wmap[name]}"), name)
        out[key + "_shard"] = wmap[name]
    return out


def answer_lengths(stage2: Path) -> dict:
    a = pd.read_json(stage2 / "answers.jsonl", lines=True)
    a = a[a["style"] == "styled"]
    return dict(zip(a["idx"].astype(int), a["n_new"].astype(int)))


def conflict_mean(e1_out: Path, layer: int, folds) -> np.ndarray:
    """Mean user-minus-think difference over E1 conflict pairs from the given folds (matched on source, distance)."""
    import e1_run as run

    meta, x = run.load_set(e1_out, "conflict", layer)
    meta = meta.rename(columns={"source_id": "idx"})  # keep every row so meta stays aligned with x
    S, N = diff_sums(x, meta, sorted(meta.loc[meta["fold"].isin(folds), "idx"].unique()), [0])
    return S.sum((0, 1)) / N.sum()


def fit_logistic(x, y, C, max_iter=3000):
    from sklearn.linear_model import LogisticRegression

    clf = LogisticRegression(C=C, max_iter=max_iter).fit(x, y)
    return clf.coef_[0].astype(np.float64), float(clf.intercept_[0])


# ---------------------------------------------------------------- the build


def build_style(cfg, e1cfg, stage2: Path, layer: int, role):
    """The forgery style set at a layer (styled vs Gemini-destyled, user tag, configured region), perceived-role erased."""
    import e1_audit_style as s6

    region = tuple(cfg["steering_vector"]["style_eraser"]["region"])
    xs, ms = s6.forgery_style_set(pd.read_parquet(stage2 / "forgery_acts_meta.parquet"),
                                  np.load(stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"),
                                  pd.read_parquet(stage2 / "forgery_acts_gemini_meta.parquet"),
                                  np.load(stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"), region)
    xr = np.concatenate([role(xs[i:i + 20_000]) for i in range(0, len(xs), 20_000)])
    return xr, ms


def main():
    import e1_core as core
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "outputs/e3")
    p.add_argument("--stage2", type=Path, default=ROOT / "outputs/stage2")
    p.add_argument("--e1", type=Path, default=ROOT / "outputs/e1")
    p.add_argument("--router-npz", type=Path, default=None, help="reuse router weights saved by an earlier build")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "configs/e3.yaml"))
    e1cfg = yaml.safe_load(open(ROOT / "configs/e1.yaml"))
    seed, L = cfg["seed"], cfg["edit"]["layer"]
    edges = cfg["distance"]["bins"]
    info = {"git": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(),
            "config_sha256": hashlib.sha256((ROOT / "configs/e3.yaml").read_bytes()).hexdigest(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    # router
    if a.router_npz:
        r = np.load(a.router_npz)
        router = {"router_tensor": r["router_w"], "router_bias": r["router_b"], "sha": str(r["weights_sha"])}
    else:
        router = router_weights(cfg)
    W = router["router_tensor"].astype(np.float64)
    info["router"] = {"weights_sha": router["sha"], "shape": list(W.shape), "rank": int(np.linalg.matrix_rank(W))}
    progress(f"router {W.shape} rank {info['router']['rank']} from {router['sha'][:10]}")

    # prompts, groups, random block
    gm = pd.read_parquet(a.stage2 / "tagswap_acts_meta.parquet")
    styled = (gm["style"] == "styled").to_numpy()
    prompts = sorted(gm.loc[styled, "idx"].astype(int).unique().tolist())
    sv, ctl = cfg["steering_vector"], cfg["controls"]
    groups = c.cross_fit_groups(prompts, sv["cross_fit"]["n_groups"], seed + sv["cross_fit"]["seed_offset"])
    rand = c.random_prompts(groups, ctl["random"]["n_prompts"], seed + ctl["random"]["prompts_seed_offset"])
    fold = gm.loc[styled].drop_duplicates("idx").set_index("idx")["split"].to_dict()
    lengths = answer_lengths(a.stage2)
    progress(f"{len(prompts)} prompts; group sizes {np.bincount(list(groups.values())).tolist()}")

    # tag-pair sums at layer 16
    gx = np.load(a.stage2 / f"tagswap_acts_L{L}.npy", mmap_mode="r")
    rows = np.flatnonzero(styled)
    S, N = diff_sums(gx[rows], gm.loc[styled].reset_index(drop=True).assign(idx=lambda d: d["idx"].astype(int)),
                     prompts, edges)
    progress(f"tag-pair sums: {int(N.sum())} pairs; per bin {N.sum(0).astype(int).tolist()}")

    # erasers and style directions per group
    role = run.erasers(a.e1, L)[2]["leace"]
    xr, ms = build_style(cfg, e1cfg, a.stage2, L, role)
    ys, src = ms["y"].to_numpy(), ms["source_id"].astype(int).to_numpy()
    pc = sv["style_directions"]["probe"]
    lin, style = {}, {}
    for g in range(sv["cross_fit"]["n_groups"]):
        fit = np.array([groups.get(s, -1) != g for s in src])
        er = core.leace_eraser(xr[fit], ys[fit], 2)
        lin[g] = c.linear_part(lambda v, er=er: er(role(v)))
        w, _ = fit_logistic(xr[fit], ys[fit], pc["C"], pc["max_iter"])
        mean = xr[fit & (ys == 1)].mean(0) - xr[fit & (ys == 0)].mean(0)
        style[g] = np.stack([w, mean])
        progress(f"group {g}: style eraser and directions fit on {len(set(src[fit]))} prompts")
    del xr

    reasoning = conflict_mean(a.e1, L, tuple(cfg["reasoning_text_arm"]["folds"]))
    progress("reasoning-text mean difference done")
    out = build_vectors(S, N, prompts, groups, lin, style, W, reasoning, ctl["random"]["n_directions"],
                        seed + ctl["random"]["directions_seed_offset"], seed + ctl["label_shuffled"]["seed_offset"],
                        ctl["label_shuffled"]["p_swap"])
    G = sv["cross_fit"]["n_groups"]
    stack = lambda k: np.stack([out[k][g] for g in range(G)])  # noqa: E731
    np.savez(a.out / "vectors.npz", steer=stack("steer"), shuffle=stack("shuffle"),
             shuffle_balanced=stack("shuffle_balanced"), reasoning=stack("reasoning"),
             steer_free=stack("steer_free"), gap_steer_free=stack("gap_steer_free"), raw=stack("raw"),
             gap_raw=stack("gap_raw"), gap=stack("gap"), random=out["random"], edges=np.array(edges), router_w=router["router_tensor"],
             router_b=router["router_bias"], weights_sha=router["sha"], layer=L)
    st = stack("steer")
    info["vectors"] = {
        "raw_norm": out["raw_norm"], "erased_norm": out["erased_norm"], "kept_share_after_cleanup": out["clean_share"],
        "gap_by_bin": {g: out["gap"][g].round(3).tolist() for g in range(G)},
        "cos_between_groups_min": float((st @ st.T)[np.triu_indices(G, 1)].min()),
        "cos_steer_shuffle": [float(out["steer"][g] @ out["shuffle"][g]) for g in range(G)],
        "cos_steer_shuffle_balanced": [float(out["steer"][g] @ out["shuffle_balanced"][g]) for g in range(G)],
        "cos_steer_reasoning": [float(out["steer"][g] @ out["reasoning"][g]) for g in range(G)],
        "cos_steer_free": [float(out["steer"][g] @ out["steer_free"][g]) for g in range(G)],
        "cos_steer_raw": [float(out["steer"][g] @ out["raw"][g]) for g in range(G)],
        "gap_steer_free_by_bin": {g: out["gap_steer_free"][g].round(3).tolist() for g in range(G)},
        "gap_raw_by_bin": {g: out["gap_raw"][g].round(3).tolist() for g in range(G)},
        "cos_steer_random_max": float(np.abs(st @ out["random"].T).max()),
        "router_logit_change_max": float(np.abs(np.vstack([st, stack("shuffle"), stack("reasoning"), out["random"]])
                                                @ W.T).max()),
    }
    progress(f"vectors: {json.dumps(info['vectors'], default=float)[:600]}")

    info["P1"] = fit_layer20_probes(a, cfg, e1cfg)

    # prompts and batch partitions
    pj = [{"idx": p, "group": groups[p], "fold": fold[p], "stage2_len": lengths[p], "random_block": p in rand}
          for p in prompts]
    (a.out / "prompts.json").write_text(json.dumps(pj, indent=0))
    for B in cfg["generation"]["batch"]["candidate_sizes"]:
        part = c.partition(prompts, rand, lengths, B)
        (a.out / f"partition_B{B}.json").write_text(json.dumps(part))
        info[f"partition_B{B}"] = {"batches": len(part), "longest_per_batch": [max(lengths[q] for q in b["prompts"])
                                                                              for b in part]}
    (a.out / "build.json").write_text(json.dumps(info, indent=1, default=float))
    progress("done")


def fit_layer20_probes(a, cfg, e1cfg) -> dict:
    """P1: the layer-20 tag probe and the P2b style probe, folded to read raw activations; E1's perceived-role probe."""
    import e1_core as core
    import e1_run as run

    eng = cfg["engagement"]
    L = eng["layer"]
    pr = eng["probe"]
    role20 = run.erasers(a.e1, L)[2]["leace"]
    tm = pd.read_parquet(a.stage2 / "transfer_acts_meta.parquet")
    tx = np.load(a.stage2 / f"transfer_acts_L{L}.npy", mmap_mode="r")
    keep = core.in_region(tm["distance"].to_numpy(), tuple(pr["region"]))
    m = tm[keep].reset_index(drop=True)
    x = np.concatenate([role20(np.asarray(tx[i], np.float64)) for i in np.array_split(np.flatnonzero(keep), 10)])
    y = (m["copy"] == "think").astype(int).to_numpy()  # 1 = think; the probe's user reading is -margin
    tr = m["split"].isin(pr["fit_folds"]).to_numpy()
    rng = np.random.default_rng(cfg["seed"] + pr["C_select_seed_offset"])
    tr_prompts = np.array(sorted(m.loc[tr, "idx"].unique()))
    hold = set(rng.choice(tr_prompts, len(tr_prompts) // 5, replace=False).tolist())
    sel = tr & m["idx"].isin(hold).to_numpy()
    fit = tr & ~sel
    scores = {}
    for C in pr["C_grid"]:
        z = core._standardize(x[fit])
        pred = core._linear_fit(z(x[fit]), y[fit], C, 0)
        scores[C] = float((pred(z(x[sel])) == y[sel]).mean())
    C = max(scores, key=scores.get)
    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    pred = core._linear_fit((x[tr] - mu) / sd, y[tr], C, 0)
    b0 = float(pred.margin(np.zeros((1, x.shape[1])))[0])
    w = pred.margin(np.eye(x.shape[1])) - b0  # the standardized-space weights, read back from the fitted probe
    tag_w, tag_b = fold_probe(w, b0, mu, sd, role20, x.shape[1])
    raw = np.asarray(tx[np.flatnonzero(keep)], np.float64)
    acc = {f: float((((raw[(m["split"] == f).to_numpy()] @ tag_w + tag_b) > 0).astype(int)
                     == y[(m["split"] == f).to_numpy()]).mean()) for f in ("train", "dev", "test")}
    del x, raw
    progress(f"P1 tag probe: C {C} (holdout acc {scores[C]:.3f}); pair-row accuracy {acc}")

    # P2b style probe at layer 20 (train fold, same recipe as the steering clean-up's style probe)
    xr, ms = build_style(cfg, e1cfg, a.stage2, L, role20)
    trs = (ms["fold"] == "train").to_numpy()
    sw, sb = fit_logistic(xr[trs], ms["y"].to_numpy()[trs], cfg["steering_vector"]["style_directions"]["probe"]["C"])
    style_w, style_b = fold_probe(sw, sb, np.zeros(xr.shape[1]), np.ones(xr.shape[1]), role20, xr.shape[1])
    del xr
    coef, intercept = run.erasers(a.e1, L)[:2]
    np.savez(a.out / "probes_L20.npz", tag_w=tag_w, tag_b=tag_b, style_w=style_w, style_b=style_b,
             role_coef=coef, role_b=intercept, role_names=np.array(e1cfg["perceived_role_probe"]["roles"]), layer=L)
    return {"tag_C": C, "tag_C_holdout_acc": scores, "tag_pair_row_acc": acc,
            "tag_fit_rows": int(tr.sum()), "tag_fit_prompts": int(m.loc[tr, "idx"].nunique()),
            "style_fit_rows": int(trs.sum())}


if __name__ == "__main__":
    main()
