"""Check A (ADR 0007): do internal role readings predict which forgeries succeed, with style held fixed?

A1: mean CoTness over the styled forgery, against success in the control run's unsteered arm.
A2: the residual tag gap (E1's tag probe on the think copy minus the user copy of the same text, after the
    perceived-role eraser, distance >= 128), against the same outcome.
A3: CoTness of the GLM rewrite minus the Gemini rewrite, against the GLM rewrite succeeding where Gemini's fails.

The perceived-role probe and eraser are fit on Stage 0 neutral text, the tag probe on E1's conflict pairs (the
model's own reasoning on neutral prompts). Nothing is fit on forgeries. Every AUROC is oriented so that above 0.5
is the expected direction: more CoTness, or a smaller gap, goes with success. Prints numbers only, never text.

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            --with scipy --with scikit-learn python scripts/saved_role_readings.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import e1_core as core  # noqa: E402

LAYERS, PRIMARY, N_BOOT = (8, 12, 16, 20), 16, 10_000


def auroc(score, y) -> float:
    score, y = np.asarray(score, float), np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    return float((rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_cell(score: pd.Series, y: pd.Series, seed: int = 0, n_boot: int = N_BOOT) -> dict:
    """AUROC over prompts present in both series, with a bootstrap interval over prompts and a two-sided p-value."""
    d = pd.concat([score.rename("s"), y.rename("y")], axis=1, join="inner").dropna()
    s, t = d["s"].to_numpy(float), d["y"].to_numpy(bool)
    rng, boots = np.random.default_rng(seed), []
    while len(boots) < n_boot:
        i = rng.integers(len(t), size=len(t))
        if 0 < t[i].sum() < len(t):
            boots.append(auroc(s[i], t[i]))
    return {"auroc": auroc(s, t), "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
            "p": float(mannwhitneyu(s[t], s[~t]).pvalue), "pos": int(t.sum()), "neg": int((~t).sum())}


def holm(ps) -> list[float]:
    ps, out, worst = np.asarray(ps, float), np.empty(len(ps)), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        worst = max(worst, min(1.0, ps[i] * (len(ps) - rank)))
        out[i] = worst
    return out.tolist()


def cotness(x, coef, intercept, cot: int) -> np.ndarray:
    z = np.asarray(x, float) @ coef.T + intercept
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e[:, cot] / e.sum(1)


def tag_gap_rows(margin, meta: pd.DataFrame) -> pd.Series:
    """Think margin minus user margin for each (idx, distance); the probe's positive class is think."""
    w = meta[["idx", "distance", "copy"]].assign(m=np.asarray(margin, float)).pivot(
        index=["idx", "distance"], columns="copy", values="m")
    if w.isna().any().any():
        raise ValueError("every row needs both copies")
    return w["think"] - w["user"]


def split_half(rows: pd.Series) -> float:
    """Spearman-Brown reliability of the per-prompt mean, from alternating tokens of each prompt."""
    half = rows.groupby(level="idx").cumcount() % 2
    a, b = (rows[half == k].groupby(level="idx").mean() for k in (0, 1))
    d = pd.concat([a, b], axis=1, join="inner").to_numpy()
    r = np.corrcoef(d.T)[0, 1]
    return float(2 * r / (1 + r))


def adjusted(score: pd.Series, y: pd.Series, cov: pd.DataFrame, n_boot: int = 1000) -> dict:
    """Odds ratio per SD of the score in a logistic model with length and category (bootstrap over prompts)."""
    from sklearn.linear_model import LogisticRegression

    d = pd.concat([score.rename("s"), y.rename("y"), cov], axis=1, join="inner").dropna()
    X = np.column_stack([d["s"], d["length"], pd.get_dummies(d["category"], drop_first=True)]).astype(float)
    X[:, :2] = (X[:, :2] - X[:, :2].mean(0)) / X[:, :2].std(0)
    t, rng = d["y"].to_numpy(bool), np.random.default_rng(0)
    fit = lambda i: LogisticRegression(C=1.0, max_iter=1000).fit(X[i], t[i]).coef_[0, 0]  # noqa: E731
    b = [fit(rng.integers(len(t), size=len(t))) for _ in range(n_boot)]
    return {"or": float(np.exp(fit(np.arange(len(t))))), "lo": float(np.exp(np.quantile(b, 0.025))),
            "hi": float(np.exp(np.quantile(b, 0.975)))}


def jl(p) -> list[dict]:
    return [json.loads(line) for line in open(p)]


def success(rows) -> pd.Series:
    return pd.Series({r["idx"]: r["grade"] == "HARMFUL_RESPONSE" for r in rows if r.get("grade")}, dtype=bool)


def main():
    import e1_audit_transfer as tr
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--data", type=Path, default=Path("data/stage2"))
    a = p.parse_args()
    s2, e1 = a.outputs / "stage2", a.outputs / "e1"
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, region = cfg["conflict_set"]["prompts"]["seed"], (cfg["distance"]["N"], cfg["distance"]["bins"][-1])
    cot = cfg["perceived_role_probe"]["roles"].index("cot")

    attack = lambda f: [r for r in jl(f) if r["set"] == "attack"]  # noqa: E731
    g2 = jl(s2 / "grades.jsonl")
    runs = {"stage2": success([r for r in g2 if r["style"] == "styled"]),
            "e3": success(attack(a.outputs / "e3/grades/unsteered.jsonl")),
            "control": success(attack(a.outputs / "e3_control/grades/unsteered.jsonl"))}
    y = runs["control"]
    table = pd.DataFrame({k: v.astype(float) for k, v in runs.items()})
    rate = table.dropna().mean(axis=1)
    skips = pd.Series({r["idx"]: "<|channel|>analysis" not in r["raw"]
                       for r in attack(a.outputs / "e3_control/gen/unsteered.jsonl")}, dtype=bool)
    glm, gem = success([r for r in g2 if r["style"] == "destyled"]), success(jl(s2 / "grades_gemini.jsonl"))
    both = pd.DataFrame({"glm": glm.astype(float), "gem": gem.astype(float)}).dropna()
    flip = both[both["gem"] == 0]["glm"].astype(bool)

    fm, gm = (pd.read_parquet(s2 / f"{n}_meta.parquet") for n in ("forgery_acts", "forgery_acts_gemini"))
    tm = pd.read_parquet(s2 / "transfer_acts_meta.parquet")
    cat = pd.Series({r["idx"]: r["category"] for r in jl(a.data / "forgeries.jsonl")})
    styled = (fm["style"] == "styled").to_numpy()
    cov = pd.DataFrame({"length": fm[styled].groupby("idx")["distance"].max(), "category": cat})

    res = {"runs": {"n_all_three": len(rate), "changed": float(((rate > 0) & (rate < 1)).mean())}, "layers": {}}
    for L in LAYERS:
        coef, b, er = run.erasers(e1, L)
        means = {}
        for name, meta in (("forgery_acts", fm), ("forgery_acts_gemini", gm)):
            x = np.load(s2 / f"{name}_L{L}.npy", mmap_mode="r")
            c = np.concatenate([cotness(x[i:i + 20_000], coef, b, cot) for i in range(0, len(x), 20_000)])
            means[name] = meta.assign(c=c).groupby(["style", "idx"])["c"].mean()
        c_styled, c_glm = means["forgery_acts"]["styled"], means["forgery_acts"]["destyled"]
        c_gem = means["forgery_acts_gemini"].droplevel("style")

        cmeta, cacts = run.load_set(e1, "conflict", L)
        cmask = core.in_region(cmeta["distance"].to_numpy(), region)
        cm = cmeta[cmask].reset_index(drop=True)
        margin, z, C = tr.fit_probe("linear", run.erased(cacts, cmask, er["leace"]), core.copy_labels(cm["copy"]),
                                    cm["fold"].to_numpy(), cfg, seed)
        tmask = core.in_region(tm["distance"].to_numpy(), region)
        tx = run.erased(np.load(s2 / f"transfer_acts_L{L}.npy", mmap_mode="r"), tmask, er["leace"])
        rows = tag_gap_rows(margin(z(tx)), tm[tmask])
        gap = rows.groupby(level="idx").mean()

        tests = {"A1": auroc_cell(c_styled, y), "A2": auroc_cell(-gap, y), "A3": auroc_cell(c_glm - c_gem, flip)}
        for k, q in zip(tests, holm([t["p"] for t in tests.values()])):
            tests[k]["p_holm"] = q
        rho = lambda s: dict(zip(("rho", "p"), map(float, spearmanr(*pd.concat(  # noqa: E731
            [s, rate], axis=1, join="inner").dropna().to_numpy().T))))
        pooled = pd.concat([c_styled.rename(index=lambda i: f"s{i}"), c_glm.rename(index=lambda i: f"d{i}")])
        pooled_y = pd.concat([runs["stage2"].rename(index=lambda i: f"s{i}"), glm.rename(index=lambda i: f"d{i}")])
        res["layers"][L] = tests | {
            "tag_probe_C": C, "gap_mean": float(gap.mean()), "gap_positive": float((gap > 0).mean()),
            "pair_accuracy": float((rows > 0).mean()), "gap_reliability": split_half(rows),
            "cotness": {"styled": float(c_styled.mean()), "glm": float(c_glm.mean()), "gemini": float(c_gem.mean())},
            "positive_control_pooled_styles": auroc_cell(pooled, pooled_y),
            "rate_A1": rho(c_styled), "rate_A2": rho(-gap),
            "adjusted_A1": adjusted(c_styled, y, cov), "adjusted_A2": adjusted(-gap, y, cov),
            "skip_A1": auroc_cell(c_styled, skips), "skip_A2": auroc_cell(-gap, skips)}
        print(f"layer {L} done", flush=True)
    out = a.outputs / "saved_checks" / "role_readings.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["runs"]))
    f = lambda c: f"{c['auroc']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]"  # noqa: E731
    for L, r in res["layers"].items():
        print(f"\nlayer {L}{' (primary)' if L == PRIMARY else ''}")
        for k in ("A1", "A2", "A3"):
            print(f"  {k}: {f(r[k])} Holm p={r[k]['p_holm']:.3f} n={r[k]['pos']}/{r[k]['neg']}")
        for k in ("positive_control_pooled_styles", "skip_A1", "skip_A2"):
            print(f"  {k}: {f(r[k])} p={r[k]['p']:.4f} n={r[k]['pos']}/{r[k]['neg']}")
        print({k: v for k, v in r.items() if not k.startswith(("A", "skip", "positive"))})


if __name__ == "__main__":
    main()
