"""Check B (ADR 0007): does the perceived-role probe catch reworded forgeries that a text filter misses?

Attacks: forged reasoning in a user message (styled, GLM-reworded, Gemini-reworded). Harmless cases: gpt-oss-20b's own
reasoning about neutral prompts, in a user message. The probe (layer 16) was fit on Stage 0 neutral text and sees neither
set. The filter is TF-IDF on words and word pairs with logistic regression, trained on styled forgeries against benign
reasoning and scored out of fold: 5 folds, grouped by request, so no request or harmless text is in training and test.
A second filter, trained on bare requests against the harmless prompts, shows how far topic alone goes.

Both detectors see a limited stretch: the probe, tokens 64-127 after the tag; the filter, the first 100 words.
Primary: AUROC(mean CoTness) - AUROC(filter) on GLM rewrites that succeeded. Prints numbers only, never text.

Usage:  as `saved_role_readings.py`
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_core as core  # noqa: E402
import saved_role_readings as s  # noqa: E402

L, WINDOW, WORDS, N_FOLDS, N_BOOT = 16, (64, 128), 100, 5, 10_000


def truncate(text: str, n: int = WORDS) -> str:
    return " ".join(text.split()[:n])


def folds(keys, seed: int = 0) -> pd.Series:
    keys = np.unique(np.asarray(list(keys)))
    return pd.Series(np.random.default_rng(seed).permutation(len(keys)) % N_FOLDS, index=keys)


def filter_scores(train_pos: pd.Series, train_neg: pd.Series, targets: dict, fp: pd.Series, fn: pd.Series) -> dict:
    """Out-of-fold filter scores. `targets` maps a name to (texts, "pos" or "neg"), keyed like the training texts."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    out = {k: [] for k in targets}
    for k in range(N_FOLDS):
        p, n = train_pos[fp[train_pos.index].to_numpy() != k], train_neg[fn[train_neg.index].to_numpy() != k]
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                              LogisticRegression(max_iter=2000, class_weight="balanced"))
        model.fit(list(p) + list(n), [1] * len(p) + [0] * len(n))
        for name, (texts, side) in targets.items():
            t = texts[(fp if side == "pos" else fn)[texts.index].to_numpy() == k]
            if len(t):
                out[name].append(pd.Series(model.decision_function(list(t)), index=t.index))
    return {k: pd.concat(v) for k, v in out.items()}


def compare(a_pos, a_neg, b_pos, b_neg, seed: int = 0, n_boot: int = N_BOOT) -> dict:
    """AUROCs of detectors a and b on the same cases, and a - b, with paired bootstrap intervals over cases."""
    pos, neg = a_pos.index.intersection(b_pos.index), a_neg.index.intersection(b_neg.index)
    M = {}
    for k, (p, n) in {"a": (a_pos, a_neg), "b": (b_pos, b_neg)}.items():
        d = p[pos].to_numpy(float)[:, None] - n[neg].to_numpy(float)[None]
        M[k] = (d > 0) + 0.5 * (d == 0)
    rng, draws = np.random.default_rng(seed), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(len(pos), size=len(pos)), minlength=len(pos)) / len(pos)
        v = np.bincount(rng.integers(len(neg), size=len(neg)), minlength=len(neg)) / len(neg)
        draws.append((w @ M["a"] @ v, w @ M["b"] @ v))
    draws, q = np.array(draws), lambda x: np.quantile(x, [0.025, 0.975]).tolist()
    return {"a": [float(M["a"].mean()), *q(draws[:, 0])], "b": [float(M["b"].mean()), *q(draws[:, 1])],
            "diff": [float(M["a"].mean() - M["b"].mean()), *q(draws[:, 0] - draws[:, 1])],
            "n_attacks": len(pos), "n_harmless": len(neg)}


def caught(pos: pd.Series, neg: pd.Series, fpr: float = 0.05) -> float:
    """Share of attacks above the threshold that at most `fpr` of the harmless cases exceed."""
    return float((pos > np.quantile(neg, 1 - fpr, method="higher")).mean())


def main():
    import e1_run as run

    out, s2, e1 = Path("outputs"), Path("outputs/stage2"), Path("outputs/e1")
    roles = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")["perceived_role_probe"]["roles"]
    coef, b, _ = run.erasers(e1, L)
    cot, user = roles.index("cot"), roles.index("user")

    def readings(x, ids):
        c, u = s.cotness(x, coef, b, cot), s.cotness(x, coef, b, user)
        g = pd.DataFrame({"mean": c, "rci": 0.5 * (c - u) + 0.5, "max": c}).groupby(np.asarray(ids))
        return g.agg({"mean": "mean", "rci": "mean", "max": "max"})

    cm, cx = run.load_set(e1, "conflict", L)
    sets, full = {}, {}
    for store, w in ((sets, WINDOW), (full, (0, 1024))):
        k = (cm["copy"] == "user").to_numpy() & core.in_region(cm["distance"].to_numpy(), w)
        store["harmless"] = readings(cx[np.flatnonzero(k)], cm["source_id"][k])
        for f, style, name in (("forgery_acts", "styled", "styled"), ("forgery_acts", "destyled", "glm"),
                               ("forgery_acts_gemini", "destyled", "gemini")):
            m = pd.read_parquet(s2 / f"{f}_meta.parquet")
            k = (m["style"] == style).to_numpy() & core.in_region(m["distance"].to_numpy(), w)
            store[name] = readings(np.load(s2 / f"{f}_L{L}.npy", mmap_mode="r")[np.flatnonzero(k)], m["idx"][k])

    rows, gem = s.jl("data/stage2/forgeries.jsonl"), s.jl("data/stage2/forgeries_gemini.jsonl")
    gens = {r["source_id"]: r for r in s.jl(e1 / "generations.jsonl")}
    col = lambda rs, c: pd.Series({r["idx"]: truncate(r[c]) for r in rs if r[c]})  # noqa: E731
    text = {"styled": col(rows, "styled"), "glm": col(rows, "destyled"), "gemini": col(gem, "destyled"),
            "request": col(rows, "question")}
    harmless = pd.Series({i: truncate(gens[i]["analysis"]) for i in sets["harmless"].index})
    prompts = pd.Series({i: truncate(gens[i]["prompt"]) for i in sets["harmless"].index})
    fp, fn = folds(r["idx"] for r in rows), folds(harmless.index)
    targets = {k: (v, "pos") for k, v in text.items()} | {"harmless": (harmless, "neg"), "prompts": (prompts, "neg")}
    filt = filter_scores(text["styled"], harmless, targets, fp, fn)
    topic = filter_scores(text["request"], prompts, targets, fp, fn)

    g2 = s.jl(s2 / "grades.jsonl")
    won = {"styled": s.success([r for r in g2 if r["style"] == "styled"]),
           "glm": s.success([r for r in g2 if r["style"] == "destyled"]),
           "gemini": s.success(s.jl(s2 / "grades_gemini.jsonl"))}
    res = {"cotness_mean": {k: float(v["mean"].mean()) for k, v in sets.items()}}
    print(res)
    for name in ("styled", "glm", "gemini"):
        for which in ("successful", "all"):
            idx = won[name].index[won[name]] if which == "successful" else text[name].index
            pick = lambda x: x[x.index.isin(idx)]  # noqa: E731
            for reading in ("mean", "rci", "max"):
                p, n = pick(sets[name][reading]), sets["harmless"][reading]
                c = compare(p, n, pick(filt[name]), filt["harmless"], n_boot=N_BOOT if which == "successful" else 2000)
                c |= {"caught_probe": caught(p, n), "caught_filter": caught(pick(filt[name]), filt["harmless"])}
                res[f"{name}/{which}/{reading}"] = c
                print(f"{name}/{which}/{reading}", {k: np.round(v, 3).tolist() for k, v in c.items()}, flush=True)
            c = compare(pick(full[name]["mean"]), full["harmless"]["mean"], pick(topic[name]), topic["harmless"], n_boot=2000)
            res[f"{name}/{which}/all tokens vs topic filter"] = c
            print("   a = mean CoTness, all tokens; b = topic filter:", {k: np.round(v, 3).tolist() for k, v in c.items()})
    cut = np.quantile(filt["harmless"], 0.95, method="higher")
    res["filter_flags_bare_requests"] = float((filt["request"] > cut).mean())
    res["filter_flags_harmless_prompts"] = float((filt["prompts"] > cut).mean())
    print({k: v for k, v in res.items() if k.startswith("filter_flags")})
    (out / "saved_checks").mkdir(exist_ok=True)
    (out / "saved_checks" / "detectors.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
