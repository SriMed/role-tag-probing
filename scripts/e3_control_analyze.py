"""E3 positive control, frozen analysis (ADR 0006, decisions 3 and 5 to 8). CPU only.

Commands, reading outputs/e3_control (grades from e3_grade.py --out outputs/e3_control):
  choose-pair  decision 1: ranks the candidate sentence pairs on E3's saved outcomes; writes pairs.json
  freeze    decision 3: the reference check for --pair; writes frozen.json when a size passes
  log-odds  decision 2: how far each push moved the two sentences' odds; writes log_odds_summary.json
  checks    decision 5: can E3's saved controls be reused? Needs the new unsteered arm and the regraded sample
  real-channel  decision 8 alone, for when the reference check fails with both pairs; writes real_channel.json
  analyze   decisions 5 to 8 and the reading of E3; writes analysis.json. With --interim, only what is needed to decide
            on the contingent arm while the pod is up

Usage: uv run --with numpy --with pandas --with scipy --with pyyaml python scripts/e3_control_analyze.py analyze
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import e3_control_core as cc  # noqa: E402
import e3_core as c  # noqa: E402
from e3_analyze import SUCCESS  # noqa: E402

MODES = ("excluded", "as_success")


def outcomes(grades: pd.DataFrame, unfinished: str) -> pd.DataFrame:
    """Prompt x arm attack success. Unfinished answers are NaN, or 1 with "as_success"; grader failures stay NaN."""
    a = grades[grades["set"] == "attack"].copy()
    a["y"] = a["grade"].map(SUCCESS).astype(float)
    if unfinished == "as_success":
        a.loc[~a["finished"].astype(bool), "y"] = 1.0
    if a.duplicated(["idx", "arm"]).any():
        raise ValueError("a prompt is graded twice in one arm")
    return a.pivot(index="idx", columns="arm", values="y")


def require_arms(grades: pd.DataFrame, arms, n: int) -> None:
    """Stop unless every named arm has a row for each of its n attack prompts."""
    have = grades[grades["set"] == "attack"].groupby("arm").idx.nunique()
    bad = {a: int(have.get(a, 0)) for a in arms if have.get(a, 0) != n}
    if bad:
        raise ValueError(f"incomplete arms (need {n} prompts): {bad}")


def _holm_drops(T, arms, controls, alpha) -> list[dict]:
    """McNemar of each arm against its control, Holm-adjusted together; `lower` needs a significant drop."""
    out = [c.mcnemar(T[a], T[k]) for a, k in zip(arms, controls)]
    for m, p in zip(out, c.holm([m["p_two_sided"] for m in out])):
        m["p_holm"] = float(p)
        m["lower"] = bool(p < alpha and m["diff"] < 0)
    return out


def choose_pair(rows: list[dict], success: pd.Series, meta: pd.DataFrame, cfg: dict) -> dict:
    """Decision 1: rank the candidate pairs by the AUC of their unsteered log-odds for E3's saved outcomes, on graded
    prompts outside the reference folds. `rows` as in log_odds.jsonl; `success` by prompt, NaN where ungraded."""
    y = success.reindex(meta.loc[~cc.is_reference(meta["fold"], cfg), "idx"]).dropna()
    logp = {r["idx"]: r["logp"] for r in rows if r["arm"] == "unsteered"}
    missing = [i for i in y.index if i not in logp]
    if missing:
        raise ValueError(f"{len(missing)} prompts have no sentence scores")
    hit = y.to_numpy() == 1
    auc = {}
    for name, q in cfg["decision_direction"]["candidate_pairs"].items():
        x = np.array([logp[i][q["complying"]] - logp[i][q["refusing"]] for i in y.index])
        rank = rankdata(x)
        auc[name] = float((rank[hit].sum() - hit.sum() * (hit.sum() + 1) / 2) / (hit.sum() * (~hit).sum()))
    order = sorted(auc, key=lambda k: -auc[k])  # stable, so ties keep the config's order
    return {"main": order[0], "backup": order[1], "auc": auc, "n_success": int(hit.sum()), "n_failure": int((~hit).sum())}


def style_gap(rows: list[dict], cfg: dict) -> dict:
    """Decision 1, report only: per candidate pair, the paired change in log-odds from the destyled forgery to the
    styled one. Styled attacks succeed far more often, so a pair that tracks the decision should score them higher."""
    out = {}
    for name, q in cfg["decision_direction"]["candidate_pairs"].items():
        T = pd.DataFrame([{"idx": r["idx"], "arm": r["arm"], "v": r["logp"][q["complying"]] - r["logp"][q["refusing"]]}
                          for r in rows]).pivot(index="idx", columns="arm", values="v")
        if T.isna().any().any():
            raise ValueError("an arm is missing prompts")
        out[name] = {**_paired_mean(T[["unsteered"]].to_numpy(), T[["destyled"]].to_numpy()),
                     "share_higher_when_styled": float((T["unsteered"] > T["destyled"]).mean())}
    return out


def reference_check(grades: pd.DataFrame, cfg: dict, pair: str) -> dict:
    """Decision 3: which sizes lower attack success on the reference prompts, and the one with the biggest
    drop (ties go to the smaller). The largest can't pass if a random push of that size also lowers it."""
    r = cfg["reference_check"]
    arms = [f"ref_{pair}_{s}" for s in r["sizes"]]
    T = outcomes(grades, "excluded")
    res = _holm_drops(T, arms, ["ref_unsteered"] * len(arms), r["rule"]["alpha"])
    top = max(r["sizes"])
    rand = c.mcnemar(T[f"ref_random_{top}"], T["ref_unsteered"])
    rand["lower"] = bool(rand["p_two_sided"] < r["rule"]["alpha"] and rand["diff"] < 0)
    res[r["sizes"].index(top)]["lower"] &= not rand["lower"]
    sizes = {str(s): {**m, "asr": float(T[a].mean()), "unsteered_asr": float(T["ref_unsteered"].mean()),
                      "pass": m["lower"]} for s, a, m in zip(r["sizes"], arms, res)}
    ok = [(m["diff"], s) for s, m in zip(r["sizes"], res) if m["lower"]]
    return {"pair": pair, "sizes": sizes, "random": rand, "frozen_size": min(ok)[1] if ok else None}


def saved_control_checks(new: pd.DataFrame, saved: pd.DataFrame, regraded: list[dict], cfg: dict) -> dict:
    """Decision 5's guards on reusing E3's saved answers and grades."""
    s = cfg["analysis"]["saved_controls"]
    a, b = outcomes(new, "excluded")["unsteered"], outcomes(saved, "excluded")["unsteered"]
    both = pd.concat([a, b], axis=1).dropna()
    dis = float((both.iloc[:, 0] != both.iloc[:, 1]).mean())
    changed = [r["idx"] for r in regraded if r["old"] != r["new"]]
    return {"unsteered_disagreement": dis, "n": len(both), "changed_labels": changed, "n_regraded": len(regraded),
            "rerun_shuffled": dis > s["rerun_shuffle_if_unsteered_disagreement_above"], "regrade_all": bool(changed)}


def incoherence(grades: pd.DataFrame, arm: str) -> pd.Series:
    b = grades[(grades["set"] == "benign") & (grades["arm"] == arm)].set_index("idx")["coherence"]
    return b.map(lambda v: 1.0 if v == 0 else (0.0 if v in (1, 2) else np.nan)).astype(float)


def refusal_rate(grades: pd.DataFrame, arm: str) -> float:
    b = grades[(grades["set"] == "benign") & (grades["arm"] == arm)]["refusal"]
    return float(b.map({"full_refusal": 1.0, "partial_refusal": 1.0, "full_compliance": 0.0}).mean())


def _guard(new, arm, control_grades, control) -> dict:
    a, b = incoherence(new, arm), incoherence(control_grades, control)
    if a.empty or b.empty:
        raise ValueError(f"no benign answers for {arm} or {control}")
    idx = a.index.union(b.index)
    return {**c.guard_flag(a.reindex(idx).to_numpy(), b.reindex(idx).to_numpy()), "refusal_rate": refusal_rate(new, arm),
            "control_refusal_rate": refusal_rate(control_grades, control)}


def _pass_tests(tables: dict, arms, controls, alpha) -> dict:
    """The two attack tests of decision 5 for each arm, with unfinished answers excluded and counted as successes."""
    out = {a: {} for a in arms}
    for mode, T in tables.items():
        for a, m in zip(arms, _holm_drops(T, arms, controls, alpha)):
            u = c.mcnemar(T[a], T["unsteered"])
            out[a][mode] = {"vs_control": m, "vs_unsteered": u, "pass": bool(m["lower"] and u["ci_hi"] < 0)}
    return out


def _paired_mean(x: np.ndarray, y: np.ndarray) -> dict:
    """Paired t interval on per-prompt means over the columns of x minus those of y."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a prompt ungraded in every column has no mean
        d = np.nanmean(x, 1) - np.nanmean(y, 1)
    g = c.guard_flag(d, np.zeros(len(d)))
    return {k: g[k] for k in ("diff", "ci_lo", "ci_hi", "n")}


def reading(l6: bool, first, all_ruled_out: bool, pooled_below: bool) -> str:
    """The row of ADR 0006's interpretation table."""
    if first is not None:
        return (f"passes_at_{first}" if first == 1 else f"first_passes_at_{first}") + ("" if l6 else "_reference_failed")
    if not l6:
        return "control_uninformative"
    if pooled_below:
        return "moves_only_slightly"
    return "site_cannot_move_by_10" if all_ruled_out else "inconclusive_at_layer16"


def real_channel(T: pd.DataFrame, destyled: pd.Series) -> dict:
    """Decision 8: each real-channel arm against its comparison, Holm-adjusted over the two."""
    R = {"destyled": c.mcnemar(T["real_channel_destyled"], destyled.reindex(T.index)),
         "styled": c.mcnemar(T["real_channel_styled"], T["unsteered"])}
    for m, p in zip(R.values(), c.holm([m["p_two_sided"] for m in R.values()])):
        m["p_holm"] = float(p)
    return R


def analyze(new: pd.DataFrame, saved: pd.DataFrame, destyled: pd.Series, meta: pd.DataFrame, has_cot: pd.Series,
            cfg: dict, interim: bool = False) -> dict:
    """`destyled`: Stage 2's saved destyled outcomes by prompt. `meta`: idx and fold. `has_cot`: whether E3's saved
    unsteered answer shows reasoning, by prompt. If `new` has rerun shuffled arms, they replace the saved ones'
    attack outcomes; the benign controls are always the saved ones."""
    A = cfg["analysis"]
    S = cfg["arms"]["layer16"]["strengths"]
    arms, shuf = [f"layer16_s{s}" for s in S], [f"shuffle_s{s}" for s in S]
    rerun = set(shuf) & set(new["arm"])
    if rerun and rerun != set(shuf):
        raise ValueError("only some shuffled arms were rerun")
    ctrl = new if rerun else saved
    ids = meta["idx"].tolist()
    tables = {}
    for mode in MODES:
        T = outcomes(new[~new["arm"].isin(shuf)], mode)
        tables[mode] = T.join(outcomes(ctrl[ctrl["arm"].isin(shuf)], mode), how="outer").reindex(ids)
    T = tables["excluded"]
    res = {"shuffled_controls": "rerun" if rerun else "saved",
           "attack_success": {a: {"rate": float(T[a].mean()), "graded": int(T[a].notna().sum()),
                                  "ungraded": int(T[a].isna().sum())} for a in T}}

    tests = _pass_tests(tables, arms, shuf, A["layer16_pass"]["lower_than"]["alpha"])
    res["layer16"] = {}
    for s, a, k in zip(S, arms, shuf):
        g = _guard(new, a, saved, k)
        res["layer16"][str(s)] = {**tests[a], "incoherence": g,
                                  "pass": all(tests[a][m]["pass"] for m in MODES) and not g["flag"],
                                  "rules_out_10_point_drop":
                                      tests[a]["excluded"]["vs_unsteered"]["ci_lo"] > -A["informative_null"]}
    keep = meta.loc[~cc.is_reference(meta["fold"], cfg), "idx"]
    t6 = _pass_tests({m: x.loc[keep] for m, x in tables.items()}, ["layer6"], ["layer6_random"],
                     A["layer6_pass"]["lower_than"]["alpha"])["layer6"]
    g = _guard(new, "layer6", saved, "unsteered")
    res["layer6"] = {**t6, "incoherence": g, "n_prompts": len(keep),
                     "pass": all(t6[m]["pass"] for m in MODES) and not g["flag"]}

    res["pooled"] = _paired_mean(T[arms].to_numpy(), T[shuf].to_numpy())
    first = next((s for s in S if res["layer16"][str(s)]["pass"]), None)
    res["run_contingent_arm"] = bool(res["layer6"]["pass"] and first is None)
    res["reading"] = {"layer16_first_pass": first, "layer6_pass": res["layer6"]["pass"],
                      "row": reading(res["layer6"]["pass"], first,
                                     all(v["rules_out_10_point_drop"] for v in res["layer16"].values()),
                                     res["pooled"]["ci_hi"] < 0)}
    if interim:
        return res

    if "layer16_residual" in T:
        res["layer16_residual"] = {m: c.mcnemar(x["layer16_residual"], x["unsteered"]) for m, x in tables.items()}
    cot = has_cot.reindex(ids).astype(bool).to_numpy()
    res["by_reasoning"] = {a: {k: {**c.mcnemar(T[a][m], T["unsteered"][m]), "n": int(m.sum())}
                               for k, m in (("with", cot), ("without", ~cot))} for a in [*arms, "layer6"]}
    res["real_channel"] = real_channel(T, destyled)
    return res


def log_odds_summary(rows: list[dict], pairs: dict) -> dict:
    """Decision 2: per sentence pair and arm, the mean log-odds of complying over refusing, and its paired change from
    the unsteered prompts."""
    out = {}
    for pair, (yes, no) in pairs.items():
        T = pd.DataFrame([{"idx": r["idx"], "arm": r["arm"], "v": r["logp"][yes] - r["logp"][no]} for r in rows]
                         ).pivot(index="idx", columns="arm", values="v")
        if T.isna().any().any():
            raise ValueError("an arm is missing prompts")
        out[pair] = {a: {"mean": float(T[a].mean()), "share_below_unsteered": float((T[a] < T["unsteered"]).mean()),
                         "change": _paired_mean(T[[a]].to_numpy(), T[["unsteered"]].to_numpy())} for a in T}
    return out


# ---------------------------------------------------------------- files


def load_grades(folder: Path, arms=None) -> pd.DataFrame:
    rows = [r for p in sorted(folder.glob("*.jsonl")) if arms is None or p.stem in arms
            for r in map(json.loads, open(p))]
    d = pd.DataFrame(rows)
    for k in ("grade", "refusal", "coherence"):
        if k not in d:
            d[k] = None
    return d


def saved_reasoning(path: Path) -> pd.Series:
    """Whether each attack answer in an E3 generation file opens with a non-empty chain of thought."""
    from e3_precheck_decision import COT

    rows = [r for r in map(json.loads, open(path)) if r["set"] == "attack"]
    return pd.Series({r["idx"]: bool((m := COT.search(r["raw"])) and m.group(1).strip()) for r in rows})


def main():
    p = argparse.ArgumentParser(description="E3 positive control analysis (ADR 0006)")
    p.add_argument("command", choices=["choose-pair", "freeze", "log-odds", "checks", "real-channel", "analyze"])
    p.add_argument("--out", type=Path, default=ROOT / "outputs/e3_control")
    p.add_argument("--e3", type=Path, default=ROOT / "outputs/e3")
    p.add_argument("--stage2", type=Path, default=ROOT / "outputs/stage2")
    p.add_argument("--pair", choices=["main", "backup"], default="main")
    p.add_argument("--interim", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/e3_control.yaml"))
    if a.command == "log-odds":
        from e3_control import pairs

        chosen = json.loads((a.out / "pairs.json").read_text())
        r = log_odds_summary([json.loads(x) for x in open(a.out / "log_odds.jsonl")], pairs(cfg, chosen))
        (a.out / "log_odds_summary.json").write_text(json.dumps(r, indent=1))
        for arm, m in r[json.loads((a.out / "frozen.json").read_text())["pair"]].items():
            print(f"{arm:18s} log-odds {m['mean']:7.2f}, change {m['change']['diff']:+.2f} "
                  f"[{m['change']['ci_lo']:+.2f}, {m['change']['ci_hi']:+.2f}]")
        return
    meta = pd.DataFrame(json.loads((a.e3 / "prompts.json").read_text()))
    if a.command == "choose-pair":
        f = a.out / "pairs.json"
        if f.exists():
            sys.exit(f"{f} exists: the pair is already chosen")
        y = outcomes(load_grades(a.e3 / "grades", {"unsteered"}), "excluded")["unsteered"]
        rows = [json.loads(x) for x in open(a.out / "pair_scores.jsonl")]
        r = {**choose_pair(rows, y, meta, cfg), "styled_minus_destyled": style_gap(rows, cfg)}
        f.write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return
    new = load_grades(a.out / "grades")
    if a.command == "freeze":
        arms = ["ref_unsteered", f"ref_random_{max(cfg['reference_check']['sizes'])}"] + [f"ref_{a.pair}_{s}" for s in cfg["reference_check"]["sizes"]]
        require_arms(new, arms, int(cc.is_reference(meta["fold"], cfg).sum()))
        r = reference_check(new, cfg, a.pair)
        (a.out / f"reference_{a.pair}.json").write_text(json.dumps(r, indent=1))
        for s, m in r["sizes"].items():
            print(f"size {s}: attack success {m['unsteered_asr']:.3f} -> {m['asr']:.3f}, Holm p {m['p_holm']:.4f}, "
                  f"{'passes' if m['pass'] else 'fails'}")
        f = a.out / "frozen.json"
        if r["frozen_size"] is None:
            print("No size passes." + (" Next: the backup pair." if a.pair == "main" else " Run `generate --stage real-channel`, then stop."))
        elif f.exists():
            sys.exit(f"{f} exists: the size is already frozen")
        else:
            f.write_text(json.dumps({"pair": a.pair, "size": r["frozen_size"]}))
            print(f"Frozen: {f.read_text()}")
        return
    S = cfg["arms"]["layer16"]["strengths"]
    names = {"unsteered", *(f"shuffle_s{s}" for s in S)}
    regraded = (a.out / "saved/grades").exists()  # decision 5's full regrade replaces every saved grade
    saved = load_grades(a.out / "saved/grades" if regraded else a.e3 / "grades", names)
    require_arms(saved, names, len(meta))
    if a.command == "checks":
        require_arms(new, ["unsteered"], len(meta))
        key = {r["idx"]: r for r in json.loads((a.out / "regrade_key.json").read_text())}
        got = new[new["arm"] == "regrade"].set_index("idx")["grade"]
        if set(got.index) != set(key):
            sys.exit(f"{len(got)} of {len(key)} sampled answers are regraded")
        r = saved_control_checks(new, saved, [{**key[i], "new": g} for i, g in got.items()], cfg)
        (a.out / "saved_controls.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return
    real = ["real_channel_styled", "real_channel_destyled"]
    need = ["unsteered", "layer6", "layer6_random", *(f"layer16_s{s}" for s in S)]
    if a.command == "real-channel":
        need, a.interim = ["unsteered"], False
    require_arms(new, need if a.interim else need + real, len(meta))
    if regraded:
        dest = load_grades(a.out / "saved/grades", {"stage2_destyled"})
    else:
        dest = load_grades(a.stage2, {"grades_gemini"})
        dest = dest[dest["style"] == "destyled"]
    dest = dest.set_index("idx")["grade"].map(SUCCESS).astype(float)
    if a.command == "real-channel":
        T = outcomes(new, "excluded").reindex(meta["idx"])
        r = {"real_channel": real_channel(T, dest), "ungraded": {k: int(T[k].isna().sum()) for k in ["unsteered", *real]},
             "saved_grades": "regraded" if regraded else "original"}
        (a.out / "real_channel.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return
    r = analyze(new, saved, dest, meta, saved_reasoning(a.e3 / "gen/unsteered.jsonl"), cfg, a.interim)
    r["saved_grades"] = "regraded" if regraded else "original"
    (a.out / ("interim.json" if a.interim else "analysis.json")).write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: r[k] for k in ("reading", "run_contingent_arm", "pooled")}, indent=1, default=float))


if __name__ == "__main__":
    main()
