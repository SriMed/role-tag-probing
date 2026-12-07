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

Usage:  uv run --with numpy --with pandas --with torch --with concept-erasure==0.2.4 --with pyyaml \
            python scripts/e1_audit_directions.py --out outputs/e1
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


if __name__ == "__main__":
    main()
