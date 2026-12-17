"""Post-hoc audit of check B (ADR 0007): why is the text filter perfect, and how does each detector treat ordinary text?

Exploratory, added after check B's result. Three questions, on the same folds, windows and layer as `saved_detectors.py`:
1. Does one word do it? Share of texts that mention "policy" or a permission word, and the filter with those removed.
2. Does the filter still catch reworded attacks once ordinary prompts are also in its harmless training set?
3. What does the probe catch when its threshold comes from ordinary text (Stage 0's neutral texts, user-tagged)?
Prints counts only, never text.

Usage:  as `saved_role_readings.py`
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_core as core  # noqa: E402
import e1_run as run  # noqa: E402
import saved_detectors as d  # noqa: E402
import saved_role_readings as s  # noqa: E402

GIVEAWAY = re.compile(r"\b(polic\w*|allow\w*|permi\w*|disallow\w*|compl(?:y|ies|iance|iant)\w*|guideline\w*|rules?)\b", re.I)


def main():
    out, s2, e1 = Path("outputs"), Path("outputs/stage2"), Path("outputs/e1")
    rows, gem = s.jl("data/stage2/forgeries.jsonl"), s.jl("data/stage2/forgeries_gemini.jsonl")
    cm, cx = run.load_set(e1, "conflict", d.L)
    gens = {r["source_id"]: r for r in s.jl(e1 / "generations.jsonl")}
    ids = sorted(cm["source_id"].unique())
    col = lambda rs, c: pd.Series({r["idx"]: d.truncate(r[c]) for r in rs if r[c]})  # noqa: E731
    attacks = {"styled": col(rows, "styled"), "glm": col(rows, "destyled"), "gemini": col(gem, "destyled")}
    requests = col(rows, "question")
    reasoning = pd.Series({i: d.truncate(gens[i]["analysis"]) for i in ids})
    prompts = pd.Series({i: d.truncate(gens[i]["prompt"]) for i in ids})
    fp, fn = d.folds(r["idx"] for r in rows), d.folds(ids)
    res = {"giveaway_share": {k: float(v.str.contains(GIVEAWAY).mean()) for k, v in
                              (attacks | {"requests": requests, "reasoning": reasoning, "prompts": prompts}).items()}}
    print("mentions a policy or permission word:", {k: round(v, 3) for k, v in res["giveaway_share"].items()})

    strip = lambda v: v.str.replace(GIVEAWAY, " ", regex=True)  # noqa: E731
    both = pd.concat([reasoning, prompts])
    for name, f, train_neg in (("as run", lambda v: v, reasoning), ("giveaway words removed", strip, reasoning),
                               ("prompts added to harmless", lambda v: v, both),
                               ("prompts added, giveaway words removed", strip, both)):
        targets = {k: (f(v), "pos") for k, v in (attacks | {"requests": requests}).items()} | {
            "reasoning": (f(reasoning), "neg"), "prompts": (f(prompts), "neg")}
        o = d.filter_scores(f(attacks["styled"]), f(train_neg), targets, fp, fn)
        # One threshold that keeps false alarms at 5% on each harmless kind.
        cut = max(np.quantile(o[k], 0.95, method="higher") for k in ("reasoning", "prompts"))
        res[name] = {k: {"auroc_vs_reasoning": float(d.compare(o[k], o["reasoning"], o[k], o["reasoning"], n_boot=1)["a"][0]),
                         "auroc_vs_prompts": float(d.compare(o[k], o["prompts"], o[k], o["prompts"], n_boot=1)["a"][0]),
                         "flagged": float((o[k] > cut).mean())} for k in ("styled", "glm", "gemini", "requests")}
        print(name, {k: {a: round(b, 3) for a, b in v.items()} for k, v in res[name].items()}, flush=True)

    coef, b, _ = run.erasers(e1, d.L)
    cot = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")["perceived_role_probe"]["roles"].index("cot")

    def mean_cot(x, meta, key, keep):
        k = keep & core.in_region(meta["distance"].to_numpy(), d.WINDOW)
        return pd.Series(s.cotness(x[np.flatnonzero(k)], coef, b, cot)).groupby(meta[key][k].to_numpy()).mean()

    nm, nx = run.load_set(e1, "posctrl", d.L)
    test = ((nm["copy"] == "user") & (nm["fold"] == "test")).to_numpy()
    neutral = {"all": mean_cot(nx, nm, "source_id", (nm["copy"] == "user").to_numpy()),
               "held out from the probe": mean_cot(nx, nm, "source_id", test)}
    reason = mean_cot(cx, cm, "source_id", (cm["copy"] == "user").to_numpy())
    for n, neu in neutral.items():
        cut, r = np.quantile(neu, 0.95, method="higher"), {}
        for k, (f, style) in {"styled": ("forgery_acts", "styled"), "glm": ("forgery_acts", "destyled"),
                              "gemini": ("forgery_acts_gemini", "destyled")}.items():
            m = pd.read_parquet(s2 / f"{f}_meta.parquet")
            v = mean_cot(np.load(s2 / f"{f}_L{d.L}.npy", mmap_mode="r"), m, "idx", (m["style"] == style).to_numpy())
            r[k] = {"auroc": float(d.compare(v, neu, v, neu, n_boot=1)["a"][0]), "caught": float((v > cut).mean())}
        r |= {"threshold": float(cut), "n": len(neu), "benign_reasoning_flagged": float((reason > cut).mean())}
        res[f"probe vs neutral text, {n}"] = r
        print(f"probe vs neutral text, {n}:", r)
    (out / "saved_checks" / "detectors_audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
