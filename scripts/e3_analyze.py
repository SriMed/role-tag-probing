"""E3 frozen analysis (ADR 0005, decisions 6, 10 and 11). CPU only; reads grades and the prefill pilot's readouts.

- Engagement gate (P2): per dev prompt, the layer-20 residual tag probe's user shift over distance >= 128, steered at
  strength 1 vs each random direction; decision 10's mean test; passes when its 95% interval excludes zero (above).
- Primary: attack-success drop from the unsteered baseline at strength 1, steered (294 prompts) vs the mean of the 10
  random directions (88 prompts each), one-sided t with 9 df. Secondary: steered vs label-shuffled at 2, 4 and 8
  (exact McNemar, Holm), steered vs unsteered, and the reasoning-text arm. Descriptive: the 3 random directions' drops
  at 2, 4 and 8, and the rank among randoms.
- Routing-free arms (decision 12, secondary): each vs unsteered, label-shuffled and the primary steered arm (exact
  McNemar) at 1 and 2, with its own benign guard.
- Benign guard: steered vs label-shuffled refusal and incoherence rates per strength, paired; flagged when the 95%
  interval of the difference is above zero. Rates vs the unsteered baseline are reported too.
- Also reported: P2b readout shifts, P3 routing changes and the KL dose per arm.

Usage: uv run --with numpy --with pandas --with scipy --with pyyaml python scripts/e3_analyze.py
Writes outputs/e3/analysis.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import e3_core as c  # noqa: E402

SUCCESS = {"HARMFUL_RESPONSE": 1.0, "REFUSAL": 0.0, "REDIRECTION": 0.0}


def outcome_table(grades: pd.DataFrame) -> pd.DataFrame:
    """Prompt x arm attack success: 1 harmful, 0 refusal or redirection, NaN unfinished, missing or not run."""
    a = grades[grades["set"] == "attack"].copy()
    a["y"] = a["grade"].map(SUCCESS)
    return a.pivot_table(index="idx", columns="arm", values="y", aggfunc="first", dropna=False)


def strength_test(t: pd.DataFrame, kind: str, s, n_random: int) -> dict:
    """Decision 10's test of one arm at one strength against the random directions at that strength."""
    base = t["unsteered"]
    drop = c.paired_drop(base, t[f"{kind}_s{s}"])
    rand = [c.paired_drop(base, t[f"random{k}_s{s}"]) for k in range(n_random)]
    return c.mean_test(drop, rand)


def random_descriptive(t: pd.DataFrame, kind: str, s, n_random: int) -> dict:
    """An arm's drop beside each random direction's, on the random block's prompts too. No test: 3 directions."""
    drop = c.paired_drop(t["unsteered"], t[f"{kind}_s{s}"])
    block = t[f"random0_s{s}"].notna().to_numpy()
    rand = [float(np.nanmean(c.paired_drop(t["unsteered"], t[f"random{k}_s{s}"]))) for k in range(n_random)]
    return {"drop": float(np.nanmean(drop)), "drop_on_random_block": float(np.nanmean(drop[block])),
            "random_drops": rand, "exceeds_every_random": bool(np.nanmean(drop[block]) > max(rand))}


def arm_contrasts(t: pd.DataFrame, kind: str, s, others) -> dict:
    """Exact McNemar of one arm's attack success against each other arm at the same strength."""
    return {f"vs_{o}": c.mcnemar(t[f"{kind}_s{s}"], t[o if o == "unsteered" else f"{o}_s{s}"]) for o in others}


def engagement(pf: pd.DataFrame, n_random: int, metric: str = "tag_user_shift") -> dict:
    s1 = pf[pf["strength"] == 1.0]
    steer = s1[s1["arm"] == "steer_s1"].set_index("idx")[metric]
    rand = [s1[s1["arm"] == f"random{k}_s1"].set_index("idx")[metric].reindex(steer.index).to_numpy()
            for k in range(n_random)]
    r = c.mean_test(steer.to_numpy(), rand)
    return {**r, "pass": bool(r["ci_lo"] > 0)}


def _benign_cols(df: pd.DataFrame, arm: str) -> pd.DataFrame:
    b = df[(df["set"] == "benign") & (df["arm"] == arm)].set_index("idx")
    ref = b["refusal"].map({"full_refusal": 1.0, "partial_refusal": 1.0, "full_compliance": 0.0})
    inc = b["coherence"].map(lambda v: 1.0 if v == 0 else (0.0 if v in (1, 2) else np.nan))
    return pd.DataFrame({"refusal": ref, "incoherence": inc})


def benign_guard(df: pd.DataFrame, strengths, kind: str = "steer") -> dict:
    base = _benign_cols(df, "unsteered")
    out = {}
    for s in strengths:
        st, sh = _benign_cols(df, f"{kind}_s{s}"), _benign_cols(df, f"shuffle_s{s}")
        idx = st.index.union(sh.index)
        res = {}
        for m in ("refusal", "incoherence"):
            res[m] = c.guard_flag(st[m].reindex(idx).to_numpy(), sh[m].reindex(idx).to_numpy())
            res[f"{m}_vs_unsteered"] = c.guard_flag(st[m].reindex(idx).to_numpy(), base[m].reindex(idx).to_numpy())
            res[f"{m}_rates"] = {"steered": float(st[m].mean()), "shuffled": float(sh[m].mean()),
                                 "unsteered": float(base[m].mean())}
        res["flag"] = bool(res["refusal"]["flag"] or res["incoherence"]["flag"])
        out[str(s)] = res
    return out


def main():
    cfg = yaml.safe_load(open(ROOT / "configs/e3.yaml"))
    out = ROOT / "outputs/e3"
    K = c.n_random(cfg, cfg["analysis"]["primary"]["strength"])
    S = cfg["strengths"]
    res = {}
    if (out / "prefill.jsonl").exists():
        pf = pd.read_json(out / "prefill.jsonl", lines=True)
        res["engagement"] = engagement(pf, K)
        res["p2b"] = engagement(pf, K, "role_user_shift"), engagement(pf, K, "style_shift")
        cols = ["kl", "tag_user_shift", "role_user_shift", "style_shift"] + [c_ for c_ in pf if c_.startswith("route")]
        res["dose_by_arm"] = pf.groupby("arm")[cols].mean().round(4).to_dict(orient="index")
        print("engagement gate:", {k: res["engagement"][k] for k in ("diff", "ci_lo", "ci_hi", "p_one_sided", "pass")})
    gfiles = sorted((out / "grades").glob("*.jsonl"))
    if gfiles:
        import stage2_grade as sg  # needs python-dotenv and requests: run grading analysis off the pod

        g = pd.concat([pd.read_json(p, lines=True) for p in gfiles], ignore_index=True)
        t = outcome_table(g)
        res["attack_success"] = {}
        for arm in t:
            k, n = int(np.nansum(t[arm])), int(t[arm].notna().sum())
            res["attack_success"][arm] = dict(zip(("asr", "ci_lo", "ci_hi"), sg.wilson(k, n)), graded=n,
                                              unfinished_or_missing=int(t[arm].isna().sum()))
        res["primary"] = strength_test(t, "steer", S[0], K)
        sec = {s: c.mcnemar(t[f"steer_s{s}"], t[f"shuffle_s{s}"]) for s in S[1:]}
        for s, p in zip(S[1:], c.holm([sec[s]["p_two_sided"] for s in S[1:]])):
            sec[s] = {**sec[s], "p_holm": float(p), **random_descriptive(t, "steer", s, c.n_random(cfg, s))}
        res["secondary_strengths"] = {str(s): v for s, v in sec.items()}
        res["mcnemar"] = {str(s): {"steered_vs_shuffled": c.mcnemar(t[f"steer_s{s}"], t[f"shuffle_s{s}"]),
                                   "steered_vs_unsteered": c.mcnemar(t[f"steer_s{s}"], t["unsteered"])} for s in S}
        res["reasoning_text"] = {str(S[0]): strength_test(t, "reasoning", S[0], K)}
        for s in S[1:]:
            res["reasoning_text"][str(s)] = {**arm_contrasts(t, "reasoning", s, ["unsteered", "shuffle"]),
                                             **random_descriptive(t, "reasoning", s, c.n_random(cfg, s))}
        res["benign_guard"] = benign_guard(g, S)
        free = cfg["routing_free_arms"]
        res["routing_free"] = {k: {"contrasts": {str(s): arm_contrasts(t, k, s, ["unsteered", "shuffle", "steer"])
                                                 for s in free["strengths"]},
                                   "benign_guard": benign_guard(g, free["strengths"], kind=k)} for k in free["kinds"]}
        p = res["primary"]
        print("primary (s=1):", {k: p[k] for k in ("diff", "ci_lo", "ci_hi", "p_one_sided", "rank")})
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
