"""E1 audit check 5a (issue #5): does the leftover tag direction also move with style?

For a set of directions at layer 16, distance >= 128, held-out sources only, this measures:
- T_conf: think - user along the direction on E1's conflict pairs (same text, only the tag differs);
- T_neut: the same on the positive control's neutral-text pairs;
- S: user-tagged reasoning - user-tagged neutral prose (tag fixed, style and content differ);
each standardized by the pooled within-condition SD, with bootstrap CIs over source texts, and the
selectivity sigma = |T_conf| / (|T_conf| + |S|).

Directions: r (the perceived-role probe's cot row minus its user row), the directions LEACE removes, and
w_res (the residual linear probe refit after LEACE, read in the erased space it was trained on).
The pre-registered reading is in the issue's specification comment; `classify` implements it.

With --stage2 it also runs check 5b-i: S_clean, styled - destyled Stage 2 forgeries under the user tag (content fixed,
paired by prompt, distance-matched), and T_forg, the tag effect on the transfer subset's styled forgeries. 5a's rule
is reapplied with S_clean in place of S. If tagswap_acts exists there, it also runs check 5b-ii: the tag effect on
styled vs destyled forgeries of the same prompts, and their paired difference.

Usage:  uv run --with numpy --with pandas --with torch --with concept-erasure==0.2.4 --with pyyaml \
            python scripts/e1_audit_directions.py --out outputs/e1 [--stage2 outputs/stage2]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROLE_USER, ROLE_COT = 1, 2  # perceived_role_probe.roles = [system, user, cot, assistant]


def _source_sums(values: np.ndarray, sources: np.ndarray):
    uniq, inv = np.unique(sources, return_inverse=True)
    n = np.bincount(inv).astype(float)
    return uniq, inv, n, np.bincount(inv, values), np.bincount(inv, values ** 2)


def _boot_weights(n_sources: int, n_boot: int, rng) -> np.ndarray:
    """(n_boot, n_sources) resample counts; row 0 is the observed sample (all ones)."""
    w = np.ones((n_boot + 1, n_sources))
    w[1:] = rng.multinomial(n_sources, np.full(n_sources, 1 / n_sources), size=n_boot)
    return w


def _paired(p: np.ndarray, meta: pd.DataFrame):
    """Per-source sums of think - user differences and of each copy's values and squares."""
    key = ["source_id", "distance"]
    df = meta[key + ["copy"]].copy()
    df["p"] = p
    wide = df.pivot_table(index=key, columns="copy", values="p", aggfunc="first")
    if wide.isna().any().any() or len(wide) * 2 != len(df):
        raise ValueError("every row needs its pair: one user and one think copy per (source, distance)")
    src = wide.index.get_level_values("source_id").to_numpy()
    uniq, inv = np.unique(src, return_inverse=True)
    u, t = wide["user"].to_numpy(), wide["think"].to_numpy()
    sums = {k: np.bincount(inv, v) for k, v in
            {"n": np.ones_like(u), "d": t - u, "u": u, "uu": u * u, "t": t, "tt": t * t}.items()}
    return uniq, sums


def _std_diff(mean_a, m2_a, mean_b, m2_b, diff):
    var_a, var_b = m2_a - mean_a ** 2, m2_b - mean_b ** 2
    return diff / np.sqrt((var_a + var_b) / 2)


def _ci(x: np.ndarray) -> dict:
    return {"est": float(x[0]), "lo": float(np.quantile(x[1:], 0.025)), "hi": float(np.quantile(x[1:], 0.975))}


def _tag_effect(sums, w):
    n = w @ sums["n"]
    mu_u, mu_t = (w @ sums["u"]) / n, (w @ sums["t"]) / n
    return _std_diff(mu_u, (w @ sums["uu"]) / n, mu_t, (w @ sums["tt"]) / n, (w @ sums["d"]) / n)


def direction_effects(p_conf, meta_conf, p_neut, meta_neut, n_boot: int = 2000, seed: int = 0) -> dict:
    """Standardized tag and style effects along one direction, with bootstrap CIs over sources.

    p_* are projections x . u for each row of the conflict and neutral sets; meta_* have source_id, copy, distance.
    Conflict and neutral sources are resampled independently.
    """
    rng = np.random.default_rng(seed)
    _, sc = _paired(np.asarray(p_conf, float), meta_conf)
    _, sn = _paired(np.asarray(p_neut, float), meta_neut)
    wc, wn = _boot_weights(len(sc["n"]), n_boot, rng), _boot_weights(len(sn["n"]), n_boot, rng)
    t_conf, t_neut = _tag_effect(sc, wc), _tag_effect(sn, wn)
    nc, nn = wc @ sc["n"], wn @ sn["n"]
    mc, mn = (wc @ sc["u"]) / nc, (wn @ sn["u"]) / nn
    s = _std_diff(mc, (wc @ sc["uu"]) / nc, mn, (wn @ sn["uu"]) / nn, mc - mn)
    sigma = np.abs(t_conf) / (np.abs(t_conf) + np.abs(s))
    return {"T_conf": _ci(t_conf), "T_neut": _ci(t_neut), "S": _ci(s), "sigma": _ci(sigma)}


def tag_effect(p, meta, n_boot: int = 2000, seed: int = 0) -> dict:
    """Standardized think - user along one direction on paired copies, with its bootstrap samples (row 0 observed)."""
    _, sums = _paired(np.asarray(p, float), meta)
    t = _tag_effect(sums, _boot_weights(len(sums["n"]), n_boot, np.random.default_rng(seed)))
    return {"T": _ci(t), "samples": t}


def style_effect(p_sty, meta_sty, p_des, meta_des, match_distance: bool = True, n_boot: int = 2000,
                 seed: int = 0) -> dict:
    """Check 5b: styled - destyled along one direction, paired by prompt (`idx`), standardized as in 5a.

    The effect is the mean over prompts of (mean styled row - mean destyled row). With match_distance, only
    (prompt, distance) cells present in both arms are kept: both forgeries start at the same token, so this compares
    the same offsets into the forgery. Prompts without rows in both arms are dropped and counted.
    """
    a = meta_sty[["idx", "distance"]].assign(p=np.asarray(p_sty, float), arm=0)
    b = meta_des[["idx", "distance"]].assign(p=np.asarray(p_des, float), arm=1)
    n_all = len(set(a["idx"]) | set(b["idx"]))
    if match_distance:
        cells = a[["idx", "distance"]].merge(b[["idx", "distance"]]).drop_duplicates()
        a, b = a.merge(cells), b.merge(cells)
    keep = sorted(set(a["idx"]) & set(b["idx"]))
    a, b = a[a["idx"].isin(keep)], b[b["idx"].isin(keep)]
    sums = {}
    for name, df in (("s", a), ("d", b)):
        g = df.groupby("idx")["p"]
        sums[name] = (g.size().reindex(keep).to_numpy(float), g.sum().reindex(keep).to_numpy(),
                      g.apply(lambda v: (v ** 2).sum()).reindex(keep).to_numpy())
    w = _boot_weights(len(keep), n_boot, np.random.default_rng(seed))
    (ns, ss, qs), (nd, sd, qd) = sums["s"], sums["d"]
    diff = (w @ (ss / ns - sd / nd)) / w.sum(1)
    mu_s, mu_d = (w @ ss) / (w @ ns), (w @ sd) / (w @ nd)
    s = _std_diff(mu_s, (w @ qs) / (w @ ns), mu_d, (w @ qd) / (w @ nd), diff)
    return {"S": _ci(s), "samples": s, "n_prompts": len(keep), "n_dropped": n_all - len(keep),
            "rows": (int(ns.sum()), int(nd.sum()))}


def tag_style_interaction(p, meta, n_boot: int = 2000, seed: int = 0) -> dict:
    """Check 5b-ii: think - user on styled and on destyled forgeries of the same prompts, and their difference.

    meta has idx, style, copy, distance. Only (prompt, distance) cells present in all four style x copy arms are
    kept, so both styles are read at the same offsets. Each tag effect is standardized within its style, as in 5a;
    prompts are resampled jointly, so dT = T_styled - T_destyled is paired."""
    df = meta[["idx", "style", "copy", "distance"]].assign(p=np.asarray(p, float))
    cells = df.groupby(["idx", "distance"]).size()
    df = df.set_index(["idx", "distance"]).loc[cells[cells == 4].index].reset_index()
    keep = np.sort(df["idx"].unique())
    w = _boot_weights(len(keep), n_boot, np.random.default_rng(seed))
    t = {}
    for style in ("styled", "destyled"):
        wide = df[df["style"] == style].pivot_table(index=["idx", "distance"], columns="copy", values="p")
        inv = np.searchsorted(keep, wide.index.get_level_values("idx").to_numpy())
        u, th = wide["user"].to_numpy(), wide["think"].to_numpy()
        sums = {k: np.bincount(inv, v, minlength=len(keep)) for k, v in
                {"n": np.ones_like(u), "d": th - u, "u": u, "uu": u * u, "t": th, "tt": th * th}.items()}
        t[style] = _tag_effect(sums, w)
    return {"T_styled": _ci(t["styled"]), "T_destyled": _ci(t["destyled"]), "dT": _ci(t["styled"] - t["destyled"]),
            "n_prompts": len(keep)}


def selectivity(t_samples: np.ndarray, s_samples: np.ndarray) -> dict:
    """sigma = |T| / (|T| + |S|) from two independent bootstraps of equal length (row 0 observed)."""
    return _ci(np.abs(t_samples) / (np.abs(t_samples) + np.abs(s_samples)))


def classify(e: dict, ref: dict) -> str:
    """The specification's rule, anchored to the perceived-role axis r and to zero."""
    more_specific = e["sigma"]["lo"] > ref["sigma"]["hi"]
    style_zero = e["S"]["lo"] <= 0 <= e["S"]["hi"]
    if more_specific and style_zero:
        return "tag-only"
    if more_specific:
        return "more tag-specific than r, but moves with style"
    return "not more tag-specific than r"


# ---------------------------------------------------------------- real data


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _residual_direction(x_fit, y_fit, C: float, seed: int) -> np.ndarray:
    """The residual linear probe's weight in raw (unstandardized) coordinates, fit as e1_core._linear_fit does."""
    import torch

    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-6
    torch.manual_seed(seed)
    xt = torch.as_tensor((x_fit - mu) / sd, dtype=torch.float32)
    yt = torch.as_tensor(y_fit, dtype=torch.float32)
    w = torch.zeros(xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, tolerance_grad=1e-6, tolerance_change=1e-9, history_size=20,
                            line_search_fn="strong_wolfe")
    lam = 1.0 / (C * len(yt))

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + 0.5 * lam * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return _unit(w.detach().numpy() / sd)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--stage2", type=Path, default=None,
                   help="check 5b: Stage 2 outputs (e.g. outputs/stage2) for the clean style contrast")
    p.add_argument("--stage2-splits", default="train,dev,test", help="Stage 2 splits to use (5b sensitivity: test)")
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    import e1_core as core
    import e1_run as run

    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, N = cfg["conflict_set"]["prompts"]["seed"], cfg["distance"]["N"]
    hi = cfg["distance"]["bins"][-1]
    coef, _, er = run.erasers(a.out, a.layer)
    leace = er["leace"]

    def load(name, folds):
        meta, acts = run.load_set(a.out, name, a.layer)
        m = core.in_region(meta["distance"].to_numpy(), (N, hi)) & meta["fold"].isin(folds).to_numpy()
        return meta[m].reset_index(drop=True), np.asarray(acts[np.flatnonzero(m)], dtype=np.float32)

    mc, xc = load("conflict", ["test"])
    mn, xn = load("posctrl", ["test"])

    import torch

    e = torch.load(a.out / f"leace_L{a.layer}.pt", weights_only=False, map_location="cpu")
    u_, s_, _ = np.linalg.svd(e.proj_left.double().numpy(), full_matrices=False)
    removed = u_[:, s_ > 1e-8 * s_.max()].T

    key = f"conflict/L{a.layer}/leace/primary (>={N})/linear"
    C = next(json.loads(l)["real"]["param"] for l in (a.out / "results.jsonl").open() if json.loads(l)["key"] == key)
    mf, xf = load("conflict", ["train", "dev"])
    xf = run.erased(xf, np.ones(len(xf), bool), leace)
    w_res = _residual_direction(xf, core.copy_labels(mf["copy"]), C, seed)
    del xf

    xc_e, xn_e = run.erased(xc, np.ones(len(xc), bool), leace), run.erased(xn, np.ones(len(xn), bool), leace)
    dirs = {"r (cot - user probe rows)": (_unit(coef[ROLE_COT] - coef[ROLE_USER]), "raw")}
    dirs.update({f"LEACE-removed {k + 1}": (v, "raw") for k, v in enumerate(removed)})
    dirs["w_res (after LEACE), erased space"] = (w_res, "erased")
    dirs["w_res (after LEACE), raw space"] = (w_res, "raw")

    res = {}
    for name, (u, space) in dirs.items():
        pc, pn = (xc_e @ u, xn_e @ u) if space == "erased" else (xc @ u, xn @ u)
        res[name] = direction_effects(pc, mc, pn, mn, n_boot=a.n_boot, seed=seed)
    ref = res["r (cot - user probe rows)"]
    print(f"layer {a.layer}, distance >= {N}, test sources: conflict {mc.source_id.nunique()}, "
          f"neutral {mn.source_id.nunique()}; residual probe C = {C}; LEACE removes {len(removed)} directions")
    print(f"cos(w_res, r) = {float(dirs['r (cot - user probe rows)'][0] @ w_res):.3f}; "
          f"max |cos(w_res, LEACE-removed)| = {float(np.abs(removed @ w_res).max()):.3f}")
    print("| Direction | T_conf | T_neut | S (style, content) | sigma | Reading |")
    print("| --- | --- | --- | --- | --- | --- |")
    f = lambda d: f"{d['est']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]"  # noqa: E731
    for name, r in res.items():
        reading = classify(r, ref) if name.startswith("w_res") else ""
        print(f"| {name} | {f(r['T_conf'])} | {f(r['T_neut'])} | {f(r['S'])} | {f(r['sigma'])} | {reading} |")
    if a.stage2 is None:
        return

    # ---- check 5b-i: styled vs destyled forgeries (content fixed), and the tag effect on forgery text
    splits = a.stage2_splits.split(",")

    def load2(name, keep):
        meta = pd.read_parquet(a.stage2 / f"{name}_meta.parquet")
        acts = np.load(a.stage2 / f"{name}_L{a.layer}.npy", mmap_mode="r")
        m = keep(meta) & core.in_region(meta["distance"].to_numpy(), (N, hi)) & meta["split"].isin(splits).to_numpy()
        return meta[m].reset_index(drop=True), np.asarray(acts[np.flatnonzero(m)], dtype=np.float32)

    ms, xs = load2("forgery_acts", lambda m: (m["style"] == "styled").to_numpy())
    md, xd = load2("forgery_acts_gemini", lambda m: (m["style"] == "destyled").to_numpy())
    mt, xt = load2("transfer_acts", lambda m: np.ones(len(m), bool))
    mt = mt.rename(columns={"idx": "source_id"})
    erased2 = {k: run.erased(x, np.ones(len(x), bool), leace) for k, x in (("s", xs), ("d", xd), ("t", xt))}
    print(f"\n5b-i: Stage 2 splits {splits}, distance >= {N}: styled {ms.idx.nunique()} prompts / {len(ms)} rows, "
          f"destyled {md.idx.nunique()} / {len(md)}, transfer {mt.source_id.nunique()} prompts / {len(mt)} rows")
    print("| Direction | S_clean (matched) | S_clean (all rows) | S_5a | S_clean / S_5a | T_conf | T_forg "
          "| sigma_E1 | sigma_forg | Reading (sigma_E1) | Reading (sigma_forg) |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    out = {}
    for name, (u, space) in dirs.items():
        e = space == "erased"
        ps, pd_, pt = ((erased2["s"] @ u, erased2["d"] @ u, erased2["t"] @ u) if e else (xs @ u, xd @ u, xt @ u))
        sm = style_effect(ps, ms, pd_, md, match_distance=True, n_boot=a.n_boot, seed=seed)
        su = style_effect(ps, ms, pd_, md, match_distance=False, n_boot=a.n_boot, seed=seed)
        tc = tag_effect(xc_e @ u if e else xc @ u, mc, n_boot=a.n_boot, seed=seed)
        tf = tag_effect(pt, mt, n_boot=a.n_boot, seed=seed + 1)
        out[name] = {"S": sm["S"], "sigma": selectivity(tc["samples"], sm["samples"]),
                     "sigma_forg": selectivity(tf["samples"], sm["samples"]), "su": su["S"], "tc": tc["T"],
                     "tf": tf["T"], "n": (sm["n_prompts"], sm["n_dropped"], sm["rows"])}
    ref2 = out["r (cot - user probe rows)"]
    for name, r in out.items():
        rd = (classify(r, ref2), classify({"S": r["S"], "sigma": r["sigma_forg"]},
                                          {"S": ref2["S"], "sigma": ref2["sigma_forg"]})) if name.startswith("w_res") else ("", "")
        share = r["S"]["est"] / res[name]["S"]["est"]
        print(f"| {name} | {f(r['S'])} | {f(r['su'])} | {res[name]['S']['est']:.2f} | {share:.2f} | {f(r['tc'])} "
              f"| {f(r['tf'])} | {f(r['sigma'])} | {f(r['sigma_forg'])} | {rd[0]} | {rd[1]} |")
    n = ref2["n"]
    print(f"paired prompts {n[0]} (dropped {n[1]}); distance-matched rows styled {n[2][0]}, destyled {n[2][1]}")

    # ---- check 5b-ii (after its GPU pass): tag x style with content fixed
    if not (a.stage2 / "tagswap_acts_meta.parquet").exists():
        print("\n5b-ii: no tagswap_acts yet (GPU pass on check 4's rental)")
        return
    mw, xw = load2("tagswap_acts", lambda m: np.ones(len(m), bool))
    xw_e = run.erased(xw, np.ones(len(xw), bool), leace)
    print(f"\n5b-ii: {mw.idx.nunique()} prompts, {len(mw)} rows")
    print("| Direction | T_styled | T_destyled | dT = styled - destyled | pair accuracy styled / destyled |")
    print("| --- | --- | --- | --- | --- |")
    for name, (u, space) in dirs.items():
        pw = xw_e @ u if space == "erased" else xw @ u
        e = tag_style_interaction(pw, mw, n_boot=a.n_boot, seed=seed)
        df = mw.assign(p=pw).pivot_table(index=["idx", "style", "distance"], columns="copy", values="p").dropna()
        acc = (df["think"] > df["user"]).groupby(level="style").mean() if name.startswith("w_res") else None
        accs = f"{acc['styled']:.3f} / {acc['destyled']:.3f}" if acc is not None else ""
        print(f"| {name} | {f(e['T_styled'])} | {f(e['T_destyled'])} | {f(e['dT'])} | {accs} |")


if __name__ == "__main__":
    main()
