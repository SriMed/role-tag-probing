"""Issue #8 (exploratory): is the tag signal that survives the perceived-role eraser one shared code across text types?

Four text types carry user-vs-think pairs at layer 16 in E1's natural rendering:
  N  neutral prose (Stage 0 texts, `posctrl`),   R  the model's own reasoning (E1 `conflict`),
  S  styled forgeries (`tagswap`, styled),        D  Gemini-destyled forgeries (`tagswap`, destyled).
Rows are restricted to distance [128, 204) and matched so that every type has the same number of pairs in each 8-token
bin. Each type keeps its own source folds; S and D share prompts and folds.

Cells, each with E1's linear and MLP recipe (select on dev, refit on train + dev):
  loto-t    fit on the three other types, score t's test sources (the primary, leave-one-type-out cell);
  intype-t  fit on t, score t's test sources;
  pooled    fit on all four types, score each type's test sources.
Every cell also scores reasoning's position controls on R's test sources: `same_offset` (both copies user-tagged, one
shifted by 2 positions) and `matched` (user vs think with equal positions).

Metric: threshold-reset row accuracy (`reset_rows` of check 6b-t), with the probe direction untouched. The control is
10 refits on balanced label swaps (exactly half of each fit type's sources swapped), each scored with the same reset;
its interval runs over permutations and sources. Beats control: probe CI lower bound above the control's upper bound.

Pass 1 applies the perceived-role eraser (E1's `leace_L16.pt`, fit on Stage 0 neutral text). Pass 2 adds the content
eraser: LEACE with text type as the label, fit on user-copy rows of train + dev sources of all four types. A version
fit on only the three fit types ("content3", linear only) is descriptive. Scoring uses test sources only, so no scored
source enters any fit. Spec, forecasts and readings: issue #8.

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            --with scipy --with scikit-learn python scripts/e1_generality.py --out outputs/e1 --stage2 outputs/stage2
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_audit_transfer as tr  # noqa: E402
import e1_audit_transfer_style as ts  # noqa: E402
import e1_core as core  # noqa: E402

TYPES = ("N", "R", "S", "D")
EDGES = list(range(128, 204, 8)) + [204]  # [128, 204) in 8-token bins; the last bin is [200, 204)
FIT = ("train", "dev")
KS = (1, 4, 16)
N_BOOT_SUBSPACE = 30


# ---------------------------------------------------------------- folds


def _prompts(m: pd.DataFrame) -> pd.Series:
    return m["prompt"] if "prompt" in m else m["source_id"]


def cell_folds(m: pd.DataFrame, fit_types, score_type: str) -> np.ndarray:
    """Per row: its fold if it is a train/dev row of a fit type, "test" if it is a test row of the scored type, else
    "drop". Raises if a scored prompt (in any style) is also in the fit."""
    types, folds = m["type"].to_numpy(), m["fold"].to_numpy()
    fit = np.isin(types, list(fit_types)) & np.isin(folds, FIT)
    test = (types == score_type) & (folds == "test")
    if set(_prompts(m)[fit]) & set(_prompts(m)[test]):
        raise ValueError("a scored prompt is also in the fit")
    return np.where(fit, folds, np.where(test, "test", "drop"))


# ---------------------------------------------------------------- distance matching


def match_distance(m: pd.DataFrame, edges=EDGES, seed: int = 0) -> np.ndarray:
    """Row mask: rows in [edges[0], edges[-1]), subsampled by whole pairs so that every type has the same number of
    pairs in each bin (the smallest type's count). Seeded; both copies of a pair are kept or dropped together."""
    d = m["distance"].to_numpy()
    inside = (d >= edges[0]) & (d < edges[-1])
    pairs = m[inside].groupby(["type", "source_id", "distance"])["copy"].nunique()
    pairs = pairs[pairs == 2].reset_index()[["type", "source_id", "distance"]]
    pairs["bin"] = np.digitize(pairs["distance"], edges[1:-1])
    types = sorted(m["type"].unique())
    chosen = []
    for b, grp in pairs.groupby("bin"):
        by_type = {t: grp[grp["type"] == t] for t in types}
        n = min(len(v) for v in by_type.values())
        for i, t in enumerate(types):
            if n:
                rng = np.random.default_rng([seed, int(b), i])
                chosen.append(by_type[t].iloc[np.sort(rng.choice(len(by_type[t]), n, replace=False))])
    if not chosen:
        return np.zeros(len(m), bool)
    keys = pd.concat(chosen)[["type", "source_id", "distance"]].assign(_k=True)
    hit = m[["type", "source_id", "distance"]].merge(keys, how="left", on=["type", "source_id", "distance"])["_k"]
    return hit.fillna(False).to_numpy(bool) & inside


# ---------------------------------------------------------------- scoring and control labels


def reset_scores(margin: np.ndarray, meta: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Threshold-reset row correctness per source (check 6b-t's reset_rows) for one scored set."""
    return ts.reset_rows(margin, meta, seed)


def balanced_swap_by_type(types, sources, copies, rng) -> np.ndarray:
    """Control labels on fit rows: within each type, exactly half of its sources (rounded down) have their pair
    labels swapped, so no type keeps a net tag sign."""
    types, sources = np.asarray(types), np.asarray(sources)
    y = core.copy_labels(copies)
    for t in np.unique(types):
        r = types == t
        y[r] = tr.balanced_swap_labels(sources[r], np.asarray(copies)[r], rng)
    return y


def beats(real: dict, ctrl: dict) -> bool:
    """Stage 0's rule (CI lower bound above the control's upper bound), and the CI lower bound above chance (0.5).

    The second clause was added in fixture tests, before any data: when held-out pairs carry a strong consistent shift,
    a label-swap control can sit systematically below 0.5 (the sign-test behaviour of 6b), so a chance-level probe
    would otherwise "beat" it."""
    return bool(core.beats_control(real, ctrl) and real["ci_lo"] > 0.5)


def _ps_dict(ps: pd.DataFrame) -> dict:
    return {str(k): [float(v["sum"]), float(v["count"])] for k, v in ps.iterrows()}


def probe_cell(kind: str, x: np.ndarray, m: pd.DataFrame, fit_types, score: dict, cfg: dict, seed: int,
               fit_mask=None) -> dict:
    """Fit on the fit types' train + dev rows of (x, m); score each named set's test rows with a per-set threshold reset.

    `score` maps a name to (x_s, m_s, score_type); each set's rows of score_type in fold "test" are scored. The control is
    n_permutations refits on balanced per-type label swaps, scored the same way."""
    types, folds = m["type"].to_numpy(), m["fold"].to_numpy()
    fit = np.isin(types, list(fit_types)) & np.isin(folds, FIT)
    if fit_mask is not None:  # the diversity curve's fixed-size subsample of the fit rows
        fit &= np.asarray(fit_mask, bool)
    fit_prompts = set(_prompts(m)[fit])
    tests = {}
    for name, (xs, ms, st) in score.items():
        r = (ms["type"] == st).to_numpy() & (ms["fold"] == "test").to_numpy()
        if set(_prompts(ms)[r]) & fit_prompts:
            raise ValueError(f"{name}: a scored prompt is also in the fit")
        tests[name] = (xs[r], ms[r].reset_index(drop=True))
    xf, mf = x[fit], m[fit].reset_index(drop=True)
    ff, sf, cf, tf = mf["fold"].to_numpy(), mf["source_id"].to_numpy(), mf["copy"].to_numpy(), mf["type"].to_numpy()

    def score_all(y, s):
        predict, z, param = core.select_and_fit(kind, xf, y, ff, cfg, s)
        out = {}
        for k, (xt, mt) in tests.items():
            mg = predict.margin(z(xt))
            out[k] = (reset_scores(mg, mt, seed), tr.row_correct(mg, mt), tr.pair_correct(mg, mt))
        return out, param, predict, z

    real, param, predict, z = score_all(core.copy_labels(cf), seed)
    rng, ctrl = np.random.default_rng(seed), {k: [] for k in tests}
    for i in range(cfg["control"]["n_permutations"]):
        out, *_ = score_all(balanced_swap_by_type(tf, sf, cf, rng), seed + 1 + i)
        for k, v in out.items():
            ctrl[k].append(v[0])
    res = {"_param": param}
    if kind == "linear":
        res["_w"] = raw_weights(predict.margin, z, x.shape[1])
    for k in tests:
        rs, cs = core._score(real[k][0], cfg, seed), tr.null_ci(ctrl[k], cfg, seed)
        res[k] = {"real": rs, "control": cs, "beats_control": beats(rs, cs),
                  "raw_row": core._score(real[k][1], cfg, seed)["acc"], "pair": core._score(real[k][2], cfg, seed)["acc"],
                  "per_source": _ps_dict(real[k][0])}
    return res


# ---------------------------------------------------------------- diversity curve (fixed-size mixes)


def pair_budget(m: pd.DataFrame) -> int:
    """B: the smallest number of train + dev pairs that any single type has."""
    u = m[(m["copy"] == "user") & m["fold"].isin(FIT)]
    return int(u.groupby("type").size().min())


def mix_mask(m: pd.DataFrame, mix, budget: int, seed: int) -> np.ndarray:
    """Row mask for a fit mix: from each type in `mix`, whole train + dev sources, shuffled with a seed per type, until
    that type contributes at least budget / len(mix) pairs. Sources keep their folds."""
    keep = np.zeros(len(m), bool)
    target = budget / len(mix)
    for t in mix:
        r = (m["type"] == t).to_numpy() & m["fold"].isin(FIT).to_numpy()
        pairs = m[r & (m["copy"] == "user").to_numpy()].groupby("source_id").size()
        order = np.random.default_rng([seed, TYPES.index(t)]).permutation(sorted(pairs.index))
        n, chosen = 0, []
        for src in order:
            if n >= target:
                break
            chosen.append(src)
            n += int(pairs[src])
        keep |= r & m["source_id"].isin(chosen).to_numpy()
    return keep


def contrast_ci(ps_a: dict, ps_others: list, cfg: dict, seed: int) -> list:
    """acc(a) minus the mean accuracy of the others, with a paired bootstrap over the sources all of them scored."""
    common = sorted(set(ps_a).intersection(*map(set, ps_others)))
    arrs = [np.array([d[s] for s in common]) for d in [ps_a, *ps_others]]

    def stat(w):
        accs = [(w @ a[:, 0]) / (w @ a[:, 1]) for a in arrs]
        return accs[0] - float(np.mean(accs[1:]))

    rng = np.random.default_rng(seed)
    boots = [stat(np.bincount(rng.integers(len(common), size=len(common)), minlength=len(common)))
             for _ in range(cfg["bootstrap"]["n"])]
    return [float(stat(np.ones(len(common)))), *np.percentile(boots, [2.5, 97.5]).tolist()]


# ---------------------------------------------------------------- content eraser


def content_eraser(x: np.ndarray, m: pd.DataFrame, types):
    """LEACE with text type as the label, fit on user-copy rows of train + dev sources of `types`."""
    t = m["type"].to_numpy()
    fit = (m["copy"] == "user").to_numpy() & m["fold"].isin(FIT).to_numpy() & np.isin(t, list(types))
    labels = np.searchsorted(np.array(sorted(types)), t[fit])
    return core.leace_eraser(np.asarray(x[fit], dtype=np.float64), labels, len(types))


def type_readability(x: np.ndarray, m: pd.DataFrame, seed: int) -> dict:
    """Descriptive: a multinomial linear type probe on user copies, fit on train + dev, scored on test (chance 0.25)."""
    from sklearn.linear_model import LogisticRegression

    u = (m["copy"] == "user").to_numpy()
    fit, te = u & m["fold"].isin(FIT).to_numpy(), u & (m["fold"] == "test").to_numpy()
    z = core._standardize(x[fit])
    clf = LogisticRegression(max_iter=300, random_state=seed).fit(z(x[fit]), m["type"].to_numpy()[fit])
    return {"acc": float((clf.predict(z(x[te])) == m["type"].to_numpy()[te]).mean()),
            "chance": float(m.loc[te, "type"].value_counts(normalize=True).max())}


# ---------------------------------------------------------------- directions


def raw_weights(margin, z, d: int) -> np.ndarray:
    """A linear probe's weight vector in raw (unstandardized) coordinates, read off its margin function."""
    return np.asarray(margin(z(np.eye(d, dtype=np.float32))) - margin(z(np.zeros((1, d), np.float32))), float)


def pair_diffs(x: np.ndarray, m: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """think minus user activation per (source, distance) pair, with each pair's source."""
    idx = pd.DataFrame({"s": m["source_id"].to_numpy(), "d": m["distance"].to_numpy(), "c": m["copy"].to_numpy(),
                        "i": np.arange(len(m))}).pivot_table(index=["s", "d"], columns="c", values="i", aggfunc="first")
    idx = idx.dropna()
    return (np.asarray(x[idx["think"].astype(int)], float) - np.asarray(x[idx["user"].astype(int)], float),
            idx.index.get_level_values("s").to_numpy())


def subspace(dm: np.ndarray, k: int) -> np.ndarray:
    """Top-k right singular vectors (columns) of the paired-difference matrix, uncentered."""
    vals, vecs = np.linalg.eigh(dm.T @ dm)
    return vecs[:, np.argsort(vals)[::-1][:k]]


def principal_cosines(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Cosines of the principal angles between the column spans of u and v."""
    qu, qv = np.linalg.qr(u)[0], np.linalg.qr(v)[0]
    return np.clip(np.linalg.svd(qu.T @ qv, compute_uv=False), 0, 1)


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def directions(x: np.ndarray, m: pd.DataFrame, weights: dict, cfg: dict, seed: int) -> dict:
    """Mean paired differences, in-type linear weights, and principal angles between per-type tag subspaces, from
    train + dev pairs; split-half ceilings and bootstrap intervals over sources."""
    rng = np.random.default_rng(seed)
    diffs = {}
    for t in TYPES:
        r = (m["type"] == t).to_numpy() & m["fold"].isin(FIT).to_numpy()
        diffs[t] = pair_diffs(x[r], m[r].reset_index(drop=True))
    out = {"mean_diff_cos": {}, "weight_cos": {}, "principal": {}, "split_half": {}, "random_floor": {}}
    per_src = {t: pd.DataFrame(dm).groupby(src).agg(["sum", "count"]) for t, (dm, src) in diffs.items()}

    def src_means(t, w=None):
        s = per_src[t]
        sums, cnt = s.xs("sum", axis=1, level=1).to_numpy(), s.xs("count", axis=1, level=1).to_numpy()[:, 0]
        w = np.ones(len(cnt)) if w is None else w
        return (w @ sums) / (w @ cnt)

    for i, a in enumerate(TYPES):
        for b in TYPES[i + 1:]:
            boots = []
            for _ in range(cfg["bootstrap"]["n"]):
                wa = np.bincount(rng.integers(len(per_src[a]), size=len(per_src[a])), minlength=len(per_src[a]))
                wb = np.bincount(rng.integers(len(per_src[b]), size=len(per_src[b])), minlength=len(per_src[b]))
                boots.append(_cos(src_means(a, wa), src_means(b, wb)))
            out["mean_diff_cos"][f"{a}-{b}"] = [_cos(src_means(a), src_means(b)), *np.percentile(boots, [2.5, 97.5])]
            if a in weights and b in weights:
                out["weight_cos"][f"{a}-{b}"] = _cos(weights[a], weights[b])
    kmax = max(KS)
    full = {t: subspace(diffs[t][0], kmax) for t in TYPES}
    boot = [{t: subspace(_resample(diffs[t], rng), kmax) for t in TYPES} for _ in range(N_BOOT_SUBSPACE)]
    for i, a in enumerate(TYPES):
        for b in TYPES[i + 1:]:
            out["principal"][f"{a}-{b}"] = {}
            for k in KS:
                pc = principal_cosines(full[a][:, :k], full[b][:, :k])
                bs = [float(np.mean(principal_cosines(d[a][:, :k], d[b][:, :k]) ** 2)) for d in boot]
                out["principal"][f"{a}-{b}"][k] = {"cos": pc.tolist(), "mean_cos2": float(np.mean(pc ** 2)),
                                                    "mean_cos2_ci": np.percentile(bs, [2.5, 97.5]).tolist()}
    for t in TYPES:
        dm, src = diffs[t]
        u = np.unique(src)
        half = np.isin(src, rng.permutation(u)[: len(u) // 2])
        a_, b_ = dm[half], dm[~half]
        sa, sb = subspace(a_, kmax), subspace(b_, kmax)
        out["split_half"][t] = {"mean_diff_cos": _cos(a_.mean(0), b_.mean(0)),
                                **{k: float(np.mean(principal_cosines(sa[:, :k], sb[:, :k]) ** 2)) for k in KS}}
    out["random_floor"] = {k: k / x.shape[1] for k in KS}
    return out


def _resample(diff_src, rng):
    dm, src = diff_src
    u = np.unique(src)
    pick = rng.choice(u, size=len(u), replace=True)
    rows = np.concatenate([np.flatnonzero(src == s) for s in pick])
    return dm[rows]


# ---------------------------------------------------------------- summary and readings


def ratio_ci(ps_a: dict, ps_b: dict, cfg: dict, seed: int) -> list:
    """(acc_a - 0.5) / (acc_b - 0.5) with a paired bootstrap over shared sources."""
    common = sorted(set(ps_a) & set(ps_b))
    a, b = np.array([ps_a[s] for s in common]), np.array([ps_b[s] for s in common])
    f = lambda w: ((w @ a[:, 0]) / (w @ a[:, 1]) - 0.5) / ((w @ b[:, 0]) / (w @ b[:, 1]) - 0.5)  # noqa: E731
    rng = np.random.default_rng(seed)
    boots = [f(np.bincount(rng.integers(len(common), size=len(common)), minlength=len(common)))
             for _ in range(cfg["bootstrap"]["n"])]
    return [float(f(np.ones(len(common)))), *np.percentile(boots, [2.5, 97.5]).tolist()]


def readings(res: dict, pass_name: str, cfg: dict, seed: int) -> dict:
    """The frozen readings of issue #8's spec, for one pass."""
    out = {"types": {}}
    for t in TYPES:
        cells = {k: res.get(f"{pass_name}/loto-{t}/{k}") for k in ("linear", "mlp")}
        intype = {k: res.get(f"{pass_name}/intype-{t}/{k}") for k in ("linear", "mlp")}
        row = {}
        for k in ("linear", "mlp"):
            if cells[k] is None:
                row[k] = None
                continue
            c = cells[k][t]
            row[k] = {"acc": c["real"]["acc"], "ci": [c["real"]["ci_lo"], c["real"]["ci_hi"]],
                      "control_hi": c["control"]["ci_hi"], "beats": c["beats_control"]}
            if intype[k] is not None:
                row[k]["intype"] = intype[k][t]["real"]["acc"]
                row[k]["intype_beats"] = intype[k][t]["beats_control"]
                row[k]["ratio"] = ratio_ci(c["per_source"], intype[k][t]["per_source"], cfg, seed)
            off, tag_r = cells[k]["offset"]["real"]["acc"], None
            row[k]["offset_acc"] = off
            row[k]["offset_share"] = (off - 0.5) / (c["real"]["acc"] - 0.5) if c["real"]["acc"] != 0.5 else None
            if t == "R":
                row[k]["matched"] = cells[k]["matched"]["real"]["acc"]
                row[k]["matched_beats"] = cells[k]["matched"]["beats_control"]
        lin, mlp = row.get("linear"), row.get("mlp")
        if lin is None or mlp is None:
            row["transfers"] = None
        elif lin["beats"] != mlp["beats"]:
            row["transfers"] = "probe-dependent"
        else:
            row["transfers"] = bool(lin["beats"])
        positional = bool(row["transfers"] is True and any(
            (r["offset_share"] is not None and r["offset_share"] >= 0.5) or (t == "R" and not r.get("matched_beats", True))
            for r in (lin, mlp)))
        row["position_carried"] = positional
        out["types"][t] = row
    tr_ = [t for t, r in out["types"].items() if r["transfers"] is True and not r["position_carried"]]
    out["n_transfer"] = len(tr_)
    if any(r["transfers"] is None for r in out["types"].values()):
        out["reading"] = "incomplete"
    elif len(tr_) == 4:
        out["reading"] = "B: one shared tag code for these four types"
    elif tr_:
        out["reading"] = f"partial shared code: {', '.join(tr_)} transfer"
    elif all(r[k]["intype_beats"] for r in out["types"].values() for k in ("linear", "mlp")):
        out["reading"] = "A without B: tag information per type"
    else:
        out["reading"] = "no transfer; some in-type cell fails its control"
    return out


# ---------------------------------------------------------------- data


def load_types(out: Path, stage2: Path, layer: int, seed: int):
    """Meta for the four types in [128, 204), distance-matched, plus the raw activations of the kept rows, and R's
    position-control sets on the same kept (source, distance) rows."""
    import e1_run as run

    parts, arrays = [], {}
    for t, name in (("N", "posctrl"), ("R", "conflict")):
        meta, acts = run.load_set(out, name, layer)
        arrays[t] = acts
        parts.append(pd.DataFrame({"type": t, "source_id": t + ":" + meta["source_id"], "prompt": meta["source_id"],
                                   "distance": meta["distance"], "copy": meta["copy"], "fold": meta["fold"],
                                   "row": np.arange(len(meta))}))
    gm = pd.read_parquet(stage2 / "tagswap_acts_meta.parquet")
    arrays["F"] = np.load(stage2 / f"tagswap_acts_L{layer}.npy", mmap_mode="r")
    for t, style in (("S", "styled"), ("D", "destyled")):
        r = (gm["style"] == style).to_numpy()
        g = gm[r]
        parts.append(pd.DataFrame({"type": t, "source_id": t + ":" + g["idx"].astype(str),
                                   "prompt": "F" + g["idx"].astype(str), "distance": g["distance"].to_numpy(),
                                   "copy": g["copy"].to_numpy(), "fold": g["split"].to_numpy(),
                                   "row": np.flatnonzero(r)}))
    m = pd.concat(parts, ignore_index=True)
    m = m[match_distance(m, EDGES, seed)].reset_index(drop=True)
    x = np.empty((len(m), arrays["R"].shape[1]), np.float32)
    for t in TYPES:
        r = (m["type"] == t).to_numpy()
        src = arrays["F"] if t in ("S", "D") else arrays[t]
        rows = m.loc[r, "row"].to_numpy()
        order = np.argsort(rows)
        x[np.flatnonzero(r)[order]] = np.asarray(src[rows[order]], np.float32)
    controls = {}
    keep = m.loc[(m["type"] == "R") & (m["fold"] == "test"), ["prompt", "distance"]]
    for name in ("same_offset", "matched"):
        meta, acts = run.load_set(out, name, layer)
        cm = pd.DataFrame({"type": "R", "source_id": "R:" + meta["source_id"], "prompt": meta["source_id"],
                           "distance": meta["distance"], "copy": meta["copy"], "fold": meta["fold"],
                           "row": np.arange(len(meta))})
        cm = cm.merge(keep.drop_duplicates(), on=["prompt", "distance"]).sort_values("row").reset_index(drop=True)
        controls[name] = (np.asarray(acts[cm["row"].to_numpy()], np.float32), cm)
    return x, m, controls


def diversity_readings(res: dict, cfg: dict, seed: int) -> dict:
    """The diversity curve's frozen readings: per held-out type and probe, triple minus mean of singles (and pairs minus
    singles), paired over test sources; best single vs triple is descriptive."""
    from itertools import combinations

    out = {"types": {}}
    for t in TYPES:
        others = [u for u in TYPES if u != t]
        row = {}
        for kind in ("linear", "mlp"):
            get = lambda mix: res.get(f"div/{t}/{'+'.join(mix)}/{kind}")  # noqa: E731
            singles = [get((u,)) for u in others]
            pairs = [get(c) for c in combinations(others, 2)]
            triple = get(tuple(others))
            if None in singles + pairs + [triple]:
                row[kind] = None
                continue
            ps = lambda c: c[t]["per_source"]  # noqa: E731
            accs = {"+".join(mix): get(mix)[t]["real"]["acc"] for k in (1, 2, 3) for mix in combinations(others, k)}
            best = max(others, key=lambda u: get((u,))[t]["real"]["acc"])
            d = contrast_ci(ps(triple), [ps(c) for c in singles], cfg, seed)
            row[kind] = {"acc": accs, "beats": {"+".join(mix): get(mix)[t]["beats_control"]
                                                for k in (1, 2, 3) for mix in combinations(others, k)},
                         "triple_minus_singles": d,
                         "pairs_minus_singles": _pairs_vs_singles(pairs, singles, t, cfg, seed),
                         "best_single": best, "triple_minus_best": contrast_ci(ps(triple), [ps(get((best,)))], cfg, seed),
                         "helps": bool(d[1] > 0)}
        if any(row.get(k) is None for k in ("linear", "mlp")):
            row["helps"] = None
        else:
            row["helps"] = row["linear"]["helps"] and row["mlp"]["helps"]
            row["no_gain"] = not row["linear"]["helps"] and not row["mlp"]["helps"]
        out["types"][t] = row
    rows = list(out["types"].values())
    if any(r["helps"] is None for r in rows):
        out["reading"] = "incomplete"
    elif all(r["helps"] for r in rows):
        out["reading"] = "variety helps"
    elif all(r["no_gain"] for r in rows):
        out["reading"] = "flat"
    else:
        out["reading"] = "mixed: helps on " + (", ".join(t for t, r in out["types"].items() if r["helps"]) or "none")
    return out


def _pairs_vs_singles(pairs, singles, t, cfg, seed):
    """Mean pair accuracy minus mean single accuracy, paired over shared sources (bootstrap of the difference)."""
    sp = [c[t]["per_source"] for c in pairs]
    ss = [c[t]["per_source"] for c in singles]
    common = sorted(set.intersection(*map(set, sp + ss)))
    A = [np.array([d[s] for s in common]) for d in sp]
    B = [np.array([d[s] for s in common]) for d in ss]

    def stat(w):
        f = lambda arrs: float(np.mean([(w @ a[:, 0]) / (w @ a[:, 1]) for a in arrs]))  # noqa: E731
        return f(A) - f(B)

    rng = np.random.default_rng(seed)
    boots = [stat(np.bincount(rng.integers(len(common), size=len(common)), minlength=len(common)))
             for _ in range(cfg["bootstrap"]["n"])]
    return [stat(np.ones(len(common))), *np.percentile(boots, [2.5, 97.5]).tolist()]


def main_diversity(a, cfg: dict, seed: int) -> None:
    """Issue #8's diversity curve: fixed-size fits on every non-empty subset of the other three types, after the
    perceived-role eraser; scored on the held-out type with the threshold reset."""
    from itertools import combinations

    import e1_run as run

    layer = 16
    path = a.out / "logs" / "generality_diversity.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    t0 = time.time()
    x, m, controls = load_types(a.out, a.stage2, layer, seed)
    role = run.erasers(a.out, layer)[2]["leace"]
    er = lambda arr: run.erased(arr, np.ones(len(arr), bool), role)  # noqa: E731
    x1 = er(x)
    del x
    c1 = {("offset" if k == "same_offset" else k): (er(v[0]), v[1], "R") for k, v in controls.items()}
    budget = pair_budget(m)
    res["_budget_pairs"] = budget
    print(f"budget {budget} pairs; loaded in {time.time() - t0:.0f}s", flush=True)
    for kind in a.kinds.split(","):
        for t in TYPES:
            others = [u for u in TYPES if u != t]
            for k in (1, 2, 3):
                for mix in combinations(others, k):
                    key = f"div/{t}/{'+'.join(mix)}/{kind}"
                    if key in res:
                        continue
                    t1 = time.time()
                    keep = mix_mask(m, mix, budget, seed)
                    out = probe_cell(kind, x1, m, mix, {t: (x1, m, t), **c1}, cfg, seed, fit_mask=keep)
                    out.pop("_w", None)
                    out["_fit_pairs"] = int((keep & (m["copy"] == "user").to_numpy()).sum())
                    res[key] = out
                    path.write_text(json.dumps(res, indent=1, default=float))
                    c = out[t]
                    print(f"{key} ({time.time() - t1:.0f}s, {out['_fit_pairs']} pairs): {c['real']['acc']:.3f} "
                          f"[{c['real']['ci_lo']:.3f}, {c['real']['ci_hi']:.3f}] ctrl<= {c['control']['ci_hi']:.3f} "
                          f"{'BEATS' if c['beats_control'] else 'no'}; offset {out['offset']['real']['acc']:.3f}",
                          flush=True)
    res["readings"] = diversity_readings(res, cfg, seed)
    path.write_text(json.dumps(res, indent=1, default=float))
    print("diversity reading:", res["readings"]["reading"], flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def main():
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    p.add_argument("--kinds", default="linear,mlp")
    p.add_argument("--diversity", action="store_true", help="the diversity curve (fixed-size fit mixes)")
    a = p.parse_args()
    layer = 16
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed = cfg["conflict_set"]["prompts"]["seed"]
    if a.diversity:
        return main_diversity(a, cfg, seed)
    path = a.out / "logs" / "generality.json"
    wpath = a.out / "logs" / "generality_weights.npz"
    res = json.loads(path.read_text()) if path.exists() else {}
    weights = dict(np.load(wpath)) if wpath.exists() else {}

    def save():
        path.write_text(json.dumps(res, indent=1, default=float))
        np.savez(wpath, **weights)

    t0 = time.time()
    x, m, controls = load_types(a.out, a.stage2, layer, seed)
    res["_data"] = {"rows": {t: int((m["type"] == t).sum()) for t in TYPES},
                    "test_sources": {t: int(m.loc[(m["type"] == t) & (m["fold"] == "test"), "source_id"].nunique())
                                     for t in TYPES},
                    "control_rows": {k: len(v[1]) for k, v in controls.items()}}
    print(json.dumps(res["_data"]), f"loaded in {time.time() - t0:.0f}s", flush=True)

    role = run.erasers(a.out, layer)[2]["leace"]
    er = lambda arr: run.erased(arr, np.ones(len(arr), bool), role)  # noqa: E731
    x1 = er(x)
    del x
    c1 = {k: (er(v[0]), v[1]) for k, v in controls.items()}
    content = content_eraser(x1, m, TYPES)
    ce = lambda arr: run.erased(arr, np.ones(len(arr), bool), content)  # noqa: E731
    x2, c2 = ce(x1), {k: (ce(v[0]), v[1]) for k, v in c1.items()}
    passes = {"pass1": (x1, c1), "pass2": (x2, c2)}
    if "pass2/type_readability" not in res:
        res["pass1/type_readability"] = type_readability(x1, m, seed)
        res["pass2/type_readability"] = type_readability(x2, m, seed)
        save()
        print("type readability", res["pass1/type_readability"], res["pass2/type_readability"], flush=True)

    def cells():
        for t in TYPES:
            yield f"loto-{t}", tuple(u for u in TYPES if u != t), [t]
        for t in TYPES:
            yield f"intype-{t}", (t,), [t]
        yield "pooled", TYPES, list(TYPES)

    def run_cell(key, xp, cp, fit_types, scored, kind):
        if key in res:
            return
        t1 = time.time()
        score = {t: (xp, m, t) for t in scored}
        score.update({("offset" if k == "same_offset" else k): (v[0], v[1], "R") for k, v in cp.items()})
        out = probe_cell(kind, xp, m, fit_types, score, cfg, seed)
        if "_w" in out:
            weights[key] = out.pop("_w")
        res[key] = out
        save()
        msg = "; ".join(f"{k} {v['real']['acc']:.3f} [{v['real']['ci_lo']:.3f}, {v['real']['ci_hi']:.3f}] ctrl<= "
                        f"{v['control']['ci_hi']:.3f} {'BEATS' if v['beats_control'] else 'no'}"
                        for k, v in out.items() if not k.startswith("_"))
        print(f"{key} ({time.time() - t1:.0f}s): {msg}", flush=True)

    kinds = a.kinds.split(",")
    order = [(pn, k) for k in kinds for pn in passes]
    for pn, kind in order:
        xp, cp = passes[pn]
        for name, fit_types, scored in cells():
            run_cell(f"{pn}/{name}/{kind}", xp, cp, fit_types, scored, kind)
        if kind == "linear" and pn == "pass2":
            for t in TYPES:
                key = f"content3/loto-{t}/linear"
                if key in res:
                    continue
                fit_types = tuple(u for u in TYPES if u != t)
                e3 = content_eraser(x1, m, fit_types)
                x3 = run.erased(x1, np.ones(len(x1), bool), e3)
                c3 = {k: (run.erased(v[0], np.ones(len(v[0]), bool), e3), v[1]) for k, v in c1.items()}
                run_cell(key, x3, c3, fit_types, [t], "linear")
                del x3
        if kind == "linear" and f"{pn}/directions" not in res:
            w = {t: weights[f"{pn}/intype-{t}/linear"] for t in TYPES if f"{pn}/intype-{t}/linear" in weights}
            res[f"{pn}/directions"] = directions(xp, m, w, cfg, seed)
            save()
            print(f"{pn} directions: mean-diff cos", res[f"{pn}/directions"]["mean_diff_cos"], flush=True)
    for pn in passes:
        res[f"{pn}/readings"] = readings(res, pn, cfg, seed)
        print(pn, res[f"{pn}/readings"]["reading"], flush=True)
    save()
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
