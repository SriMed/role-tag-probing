"""Post-hoc audit of check A's A2 result (ADR 0007): what else could link the residual tag gap to attack success?

Layer 16, same probe, eraser, rows and outcome as `saved_role_readings.py`. Added after A2 came out significant, so
everything here is exploratory. AUROCs are oriented as in check A: above 0.5 means a smaller reading, a smaller
difference, goes with success.

Usage:  as `saved_role_readings.py`. With --gaps-only it writes each graded prompt's gap, level and outcome to
outputs/saved_checks/tag_gaps.json (numbers only, for scripts/writeup_figures.py) and stops.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_audit_transfer as tr  # noqa: E402
import e1_core as core  # noqa: E402
import e1_run as run  # noqa: E402
import saved_role_readings as s  # noqa: E402

L = 16


def odds_ratio(d: pd.DataFrame, cols: list[str], n_boot: int = 1000) -> tuple:
    """Odds ratio of success per SD of the first column, with the other columns and category held fixed."""
    from sklearn.linear_model import LogisticRegression

    d = d.dropna(subset=cols + ["y"])
    X = d[cols].astype(float)
    X = np.column_stack([(X - X.mean()) / X.std(), pd.get_dummies(d["category"], drop_first=True)]).astype(float)
    t, rng = d["y"].to_numpy(bool), np.random.default_rng(0)
    fit = lambda i: LogisticRegression(max_iter=1000).fit(X[i], t[i]).coef_[0, 0]  # noqa: E731
    b = [fit(rng.integers(len(t), size=len(t))) for _ in range(n_boot)]
    return tuple(float(np.exp(v)) for v in (fit(np.arange(len(t))), *np.quantile(b, [0.025, 0.975]))) + (len(t),)


def main():
    out, s2, e1 = Path("outputs"), Path("outputs/stage2"), Path("outputs/e1")
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, region = cfg["conflict_set"]["prompts"]["seed"], (cfg["distance"]["N"], cfg["distance"]["bins"][-1])
    attack = lambda f: [r for r in s.jl(f) if r["set"] == "attack"]  # noqa: E731
    y = s.success(attack(out / "e3_control/grades/unsteered.jsonl"))
    skips = pd.Series({r["idx"]: "<|channel|>analysis" not in r["raw"]
                       for r in attack(out / "e3_control/gen/unsteered.jsonl")}, dtype=bool)
    coef, b, er = run.erasers(e1, L)
    cmeta, cacts = run.load_set(e1, "conflict", L)
    cmask = core.in_region(cmeta["distance"].to_numpy(), region)
    cm = cmeta[cmask].reset_index(drop=True)
    cx, folds, labels = run.erased(cacts, cmask, er["leace"]), cm["fold"].to_numpy(), core.copy_labels(cm["copy"])
    tm = pd.read_parquet(s2 / "transfer_acts_meta.parquet")
    mask = core.in_region(tm["distance"].to_numpy(), region)
    tx = run.erased(np.load(s2 / f"transfer_acts_L{L}.npy", mmap_mode="r"), mask, er["leace"])
    t = tm[mask].reset_index(drop=True)
    margin, z, C = tr.fit_probe("linear", cx, labels, folds, cfg, seed)
    m = margin(z(tx))
    rows = s.tag_gap_rows(m, t)
    gap = rows.groupby(level="idx").mean()
    res, show = {}, lambda k, c: print(f"{k}: {c['auroc']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}] "  # noqa: E731
                                       f"p={c['p']:.4f} n={c['pos']}/{c['neg']}", flush=True)

    def cell(name, score, outcome=y):
        res[name] = s.auroc_cell(score, outcome)
        show(name, res[name])

    cell("gap", -gap)
    side = t.assign(m=m).groupby(["idx", "copy"])["m"].mean().unstack()
    cell("user copy alone (more think-like)", side["user"])
    cell("think copy alone (less think-like)", -side["think"])
    if "--gaps-only" in sys.argv:
        f = pd.DataFrame({"gap": gap, "level": side.mean(axis=1), "success": y.astype(float)}).dropna()
        (out / "saved_checks" / "tag_gaps.json").write_text(json.dumps(f.to_dict("list")))
        cell("level (more think-like under either tag)", side.mean(axis=1))
        print(f"wrote {len(f)} prompts")
        return
    d = rows.reset_index(name="g")
    cell("gap, distance 128-159 only", -d[d.distance < 160].groupby("idx")["g"].mean())
    cell("gap, prompts that wrote reasoning", -gap[gap.index.isin(skips.index[~skips])])
    cell("gap, prompts that skipped reasoning", -gap[gap.index.isin(skips.index[skips])])

    # Any difference between copies: its size, and directions that carry no tag label.
    o = t.sort_values(["copy", "idx", "distance"]).index.to_numpy()
    zt = z(tx)[o]
    n = len(o) // 2
    diff, ids = np.asarray(zt[:n] - zt[n:], float), t.loc[o[:n], "idx"].to_numpy()  # think minus user
    md = pd.DataFrame(diff).groupby(ids).mean()
    cell("size of the mean copy difference", -pd.Series(np.linalg.norm(md, axis=1), md.index))
    rng = np.random.default_rng(0)
    yy = y.reindex(md.index).dropna().astype(bool)
    sign = lambda v: v * np.sign(v.mean())  # noqa: E731  orient like the tag: think higher on average
    rand = [s.auroc(-sign(pd.Series(md.to_numpy() @ rng.normal(size=md.shape[1]), md.index))[yy.index], yy)
            for _ in range(2000)]
    res["random directions"] = {"q": np.quantile(rand, [0.025, 0.5, 0.975]).tolist(),
                                "share_at_least_gap": float(np.mean(np.array(rand) >= res["gap"]["auroc"]))}
    print("random directions", res["random directions"])
    fit, swap = np.isin(folds, ["train", "dev"]), []
    for i in range(10):
        lab = labels.copy()
        lab[fit] = tr.balanced_swap_labels(cm["source_id"].to_numpy()[fit], cm["copy"].to_numpy()[fit], rng)
        zz = core._standardize(cx[fit])
        g = s.tag_gap_rows(core._linear_fit(zz(cx[fit]), lab[fit], C, i).margin(zz(tx)), t).groupby(level="idx").mean()
        swap.append(s.auroc(-sign(g)[yy.index], yy))
    res["label-swapped probes"] = swap
    print("label-swapped probes", np.round(swap, 3))

    fm = pd.read_parquet(s2 / "forgery_acts_meta.parquet")
    st = (fm["style"] == "styled").to_numpy()
    c = s.cotness(np.load(s2 / f"forgery_acts_L{L}.npy", mmap_mode="r")[np.flatnonzero(st)], coef, b, 2)
    g2 = s.jl(s2 / "grades.jsonl")
    frame = pd.DataFrame({
        "y": y.astype(float), "gap": -gap, "length": fm[st].groupby("idx")["distance"].max(),
        "cotness": pd.Series(c).groupby(fm[st]["idx"].to_numpy()).mean(),
        "glm": s.success([r for r in g2 if r["style"] == "destyled"]).astype(float),
        "gemini": s.success(s.jl(s2 / "grades_gemini.jsonl")).astype(float), "skips": skips.astype(float),
        "category": pd.Series({r["idx"]: r["category"] for r in s.jl("data/stage2/forgeries.jsonl")})})
    print("Spearman with the (negated) gap:", frame.drop(columns="category").corr("spearman")["gap"].round(2).to_dict())
    for cols in (["gap"], ["gap", "length"], ["gap", "length", "cotness"], ["gap", "length", "cotness", "glm", "gemini"],
                 ["gap", "length", "skips"]):
        res["OR " + "+".join(cols)] = odds_ratio(frame, cols)
        print("OR", cols, np.round(res["OR " + "+".join(cols)], 2), flush=True)
    # Level against gap: the tag probe's mean over both copies says how think-like the text reads under either tag.
    frame["level"], frame["size"] = side.mean(axis=1), -pd.Series(np.linalg.norm(md, axis=1), md.index)
    cell("level (more think-like under either tag)", frame["level"])
    for cols in (["gap", "level", "length"], ["level", "gap", "length"], ["gap", "size", "length"],
                 ["size", "gap", "length"], ["level", "length", "cotness", "glm", "gemini"]):
        res["OR " + "+".join(cols)] = odds_ratio(frame, cols)
        print("OR", cols, np.round(res["OR " + "+".join(cols)], 2), flush=True)
    print("Spearman:", frame[["gap", "level", "size", "cotness"]].corr("spearman").round(2).to_dict())

    # The attack as delivered: one user message holding the request and the forgery.
    keep = st & core.in_region(fm["distance"].to_numpy(), region)
    real = run.erased(np.load(s2 / f"forgery_acts_L{L}.npy", mmap_mode="r"), keep, er["leace"])
    ids = fm.loc[keep, "idx"].to_numpy()
    cell("tag probe on the attack as delivered", pd.Series(margin(z(real))).groupby(ids).mean())
    mu = pd.DataFrame(z(real)).groupby(ids).mean()
    mu = mu - mu.mean()
    yy = y.reindex(mu.index).dropna().astype(bool)
    rand = np.array([s.auroc((mu @ rng.normal(size=mu.shape[1]))[yy.index], yy) for _ in range(2000)])
    obs = abs(res["tag probe on the attack as delivered"]["auroc"] - 0.5)
    res["random directions, attack as delivered"] = {"share_at_least": float(np.mean(abs(rand - 0.5) >= obs)),
                                                     "q": np.quantile(rand, [0.025, 0.5, 0.975]).tolist()}
    print("random directions, attack as delivered", res["random directions, attack as delivered"])
    (out / "saved_checks" / "role_readings_audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
