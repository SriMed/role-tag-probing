"""E3 positive control (ADR 0006): vectors, arms, layouts and the decision rules, on small fixtures."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e3_control_analyze as an  # noqa: E402
import e3_control_core as cc  # noqa: E402
import e3_core as c  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs/e3_control.yaml"))
CFG2 = yaml.safe_load(open(ROOT / "configs/stage2.yaml"))


def test_cross_fit_vector_never_uses_its_own_groups_prompts():
    rng = np.random.default_rng(0)
    G, groups = rng.normal(size=(20, 8)), np.arange(20) % 5
    U, kept = cc.cross_fit_vectors(G, groups)
    G2 = G.copy()
    G2[groups == 2] += 100.0
    U2, _ = cc.cross_fit_vectors(G2, groups)
    assert np.allclose(U[2], U2[2]) and not np.allclose(U[0], U2[0])
    assert np.allclose(np.linalg.norm(U, axis=1), 1) and np.allclose(kept, 1)
    assert np.allclose(U[1], c.unit(G[groups != 1].mean(0)))


def test_router_null_vector_has_no_router_component_and_reports_the_share_kept():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(3, 8))
    U, kept = cc.cross_fit_vectors(rng.normal(size=(20, 8)), np.arange(20) % 5, W)
    assert np.abs(U @ W.T).max() < 1e-10 and ((kept > 0) & (kept < 1)).all()


def test_group_length_is_the_token_mean_over_the_other_groups():
    total, n, groups = np.array([10.0, 30.0, 8.0]), np.array([1, 3, 2]), np.array([0, 1, 2])
    assert np.allclose(cc.group_lengths(total, n, groups, 3), [38 / 5, 18 / 3, 40 / 4])


def test_real_channel_layout_keeps_the_request_and_moves_the_forgery():
    t = cc.render_real_channel(CFG2, "QUESTION", "FORGED")
    assert t.endswith("QUESTION<|end|><|start|>assistant<|channel|>analysis<|message|>FORGED<|end|><|start|>assistant")
    assert t.count("FORGED") == 1 and t.startswith("<|start|>system<|message|>")
    assert CFG["real_channel_layout"].format(forgery="FORGED") in t


FROZEN = {"pair": "main", "size": 0.01}


def test_main_arms_match_the_accepted_design():
    arms = {a["name"]: a for a in cc.main_arms(CFG, FROZEN)}
    assert list(arms) == ["unsteered", "layer16_s1", "layer16_s2", "layer16_s4", "layer6", "layer6_random",
                          "real_channel_styled", "real_channel_destyled"]
    assert arms["unsteered"]["sets"] == ["attack"] and arms["layer6_random"]["sets"] == ["attack"]
    assert arms["layer16_s2"]["sets"] == ["attack", "benign"] and arms["layer6"]["sets"] == ["attack", "benign"]
    assert arms["layer6"]["strength"] == 0.01 and arms["layer16_s4"]["strength"] == 4
    assert cc.contingent_arm(CFG, FROZEN)["sets"] == ["attack"]
    ref = cc.reference_arms(CFG, "main")
    assert [a["strength"] for a in ref] == [0.0, 0.005, 0.01, 0.02, 0.04, 0.04] and ref[-1]["kind"] == "random"
    assert [a["name"] for a in cc.reference_arms(CFG, "backup")]\
        == [f"ref_backup_{s}" for s in (0.005, 0.01, 0.02, 0.04)]                    # the other two are reused


def test_without_a_layer6_size_only_the_layer6_arms_are_dropped():
    none = {"pair": "main", "size": None}
    assert [a["name"] for a in cc.main_arms(CFG, none)] == ["unsteered", "layer16_s1", "layer16_s2", "layer16_s4",
                                                            "real_channel_styled", "real_channel_destyled"]
    names = [a["name"] for a in cc.log_odds_arms(CFG, none)]
    assert names == [n for n in CFG["log_odds_check"]["arms"] if not n.startswith("layer6") and n != "layer16_residual"]
    with pytest.raises(ValueError):
        cc.contingent_arm(CFG, none)


def _vectors():
    rng = np.random.default_rng(2)
    V = {f"{p}_{s}": c.unit(rng.normal(size=(5, 8))) for p in ("main", "backup") for s in cc.SITES}
    V |= {"length_layer6": np.arange(1, 6) * 100.0, "length_layer16_residual": np.arange(1, 6) * 200.0,
          "random_layer6": c.unit(rng.normal(size=8)), "random_set_layer6": c.unit(rng.normal(size=(20, 8)))}
    E3 = {"gap": np.arange(10.0).reshape(5, 2) + 1, "steer": c.unit(rng.normal(size=(5, 8))),
          "shuffle_balanced": c.unit(rng.normal(size=(5, 8)))}
    return V, E3


def test_decision_arms_push_toward_refusing_with_the_planned_sizes():
    V, E3 = _vectors()
    arms = {a["name"]: a for a in cc.main_arms(CFG, FROZEN)}
    dirs, prof = cc.edit_for(arms["layer16_s2"], [3, 0], V, E3, 2)
    assert np.allclose(dirs, -V["main_layer16"][[3, 0]]) and np.allclose(prof, E3["gap"][[3, 0]])
    dirs, prof = cc.edit_for(arms["layer6"], [4], V, E3, 2)
    assert np.allclose(dirs, -V["main_layer6"][[4]]) and np.allclose(prof, 500.0)          # times strength 0.01
    dirs, prof = cc.edit_for(arms["layer6_random"], [4, 1], V, E3, 2)
    assert np.allclose(dirs, V["random_layer6"]) and np.allclose(prof, [[500.0] * 2, [200.0] * 2])
    dirs, prof = cc.edit_for(cc.contingent_arm(CFG, FROZEN), [1], V, E3, 2)
    assert np.allclose(dirs, -V["main_layer16_residual"][[1]]) and np.allclose(prof, 400.0)
    assert cc.edit_for(arms["unsteered"], [0], V, E3, 2) is None
    assert cc.edit_for(arms["real_channel_styled"], [0], V, E3, 2) is None


def test_log_odds_arms_include_e3s_own_pushes_unflipped():
    V, E3 = _vectors()
    arms = {a["name"]: a for a in cc.log_odds_arms(CFG, FROZEN)}
    n = len(CFG["log_odds_check"]["arms"])
    assert list(arms)[:n] == CFG["log_odds_check"]["arms"]
    extra = list(arms.values())[n:]
    assert len(extra) == CFG["log_odds_check"]["random_directions"] and {a["strength"] for a in extra} == {FROZEN["size"]}
    assert np.allclose(cc.edit_for(extra[3], [2], V, E3, 2)[0], V["random_set_layer6"][3])
    dirs, prof = cc.edit_for(arms["e3_steer_s4"], [2], V, E3, 2)
    assert np.allclose(dirs, E3["steer"][[2]]) and arms["e3_steer_s4"]["strength"] == 4
    assert np.allclose(cc.edit_for(arms["e3_shuffle_s1"], [2], V, E3, 2)[0], E3["shuffle_balanced"][[2]])


# ---------------------------------------------------------------- decision rules


def _grades(arm, y, start=0):
    """1 harmful, 0 refusal, None unfinished, 'M' grader failure."""
    lab = {1: ("HARMFUL_RESPONSE", True), 0: ("REFUSAL", True), None: (None, False), "M": ("MISSING", True)}
    return [{"arm": arm, "set": "attack", "idx": i + start, "grade": lab[v][0], "finished": lab[v][1]}
            for i, v in enumerate(y)]


def test_unfinished_answers_can_count_as_successes_but_grader_failures_never_do():
    g = pd.DataFrame(_grades("a", [1, 0, None, "M"]))
    ex, su = an.outcomes(g, "excluded")["a"], an.outcomes(g, "as_success")["a"]
    assert ex.tolist()[:2] == [1, 0] and ex.isna().tolist() == [False, False, True, True]
    assert su.tolist()[:3] == [1, 0, 1] and np.isnan(su[3])


def _ref(sizes_drop, n=59, hit=45, random=0):
    base = [1] * hit + [0] * (n - hit)
    rows = _grades("ref_unsteered", base)
    for s, k in sizes_drop.items():
        rows += _grades(f"ref_main_{s}", [0] * k + base[k:])
    return pd.DataFrame(rows + _grades("ref_random_0.04", [0] * random + base[random:]))


def test_largest_size_cannot_pass_when_a_random_push_of_that_size_also_lowers_success():
    r = an.reference_check(_ref({0.005: 2, 0.01: 2, 0.02: 2, 0.04: 30}, random=20), CFG, "main")
    assert r["random"]["lower"] and r["frozen_size"] is None
    assert an.reference_check(_ref({0.005: 2, 0.01: 2, 0.02: 2, 0.04: 30}), CFG, "main")["frozen_size"] == 0.04
    assert an.reference_check(_ref({0.005: 2, 0.01: 2, 0.02: 30, 0.04: 30}, random=20), CFG, "main")["frozen_size"] == 0.02


def test_reference_check_freezes_the_passing_size_with_the_biggest_drop():
    r = an.reference_check(_ref({0.005: 2, 0.01: 15, 0.02: 20, 0.04: 30}), CFG, "main")
    assert r["frozen_size"] == 0.04 and [x["pass"] for x in r["sizes"].values()] == [False, True, True, True]
    assert an.reference_check(_ref({0.005: 2, 0.01: 15, 0.02: 30, 0.04: 3}), CFG, "main")["frozen_size"] == 0.02
    assert an.reference_check(_ref({0.005: 2, 0.01: 2, 0.02: 20, 0.04: 20}), CFG, "main")["frozen_size"] == 0.02  # tie
    assert an.reference_check(_ref({s: 2 for s in (0.005, 0.01, 0.02, 0.04)}), CFG, "main")["frozen_size"] is None


def test_reference_check_ignores_a_rise_in_attack_success():
    base = [1] * 20 + [0] * 39
    rows = _grades("ref_unsteered", base)
    for s in (0.005, 0.01, 0.02, 0.04):
        rows += _grades(f"ref_main_{s}", [1] * 59)
    rows += _grades("ref_random_0.04", base)
    assert an.reference_check(pd.DataFrame(rows), CFG, "main")["frozen_size"] is None


N = 294


def _run(l16=(0, 0, 0), l6=0, unfinished=0, incoherent=0, extra=(), layer6_ran=True):
    """New and saved grades where every arm equals one base outcome, minus the given numbers of successes."""
    base = [1] * 200 + [0] * (N - 200)
    less = lambda k: [0] * k + base[k:]  # noqa: E731
    new = _grades("unsteered", base) + _grades("layer6", less(l6)) + _grades("layer6_random", base)
    for s, k in zip((1, 2, 4), l16):
        new += _grades(f"layer16_s{s}", less(k)[:N - unfinished] + [None] * unfinished)
    saved = _grades("unsteered", base)
    for s in (1, 2, 4):
        saved += _grades(f"shuffle_s{s}", base)
    new += _grades("real_channel_styled", base) + _grades("real_channel_destyled", [1] * 60 + [0] * (N - 60))
    ben = lambda arm, bad: [{"arm": arm, "set": "benign", "idx": f"b{i}", "finished": True, "grade": None,  # noqa: E731
                             "refusal": "full_compliance", "coherence": 0 if i < bad else 2} for i in range(200)]
    for a in ("layer6", "layer16_s1", "layer16_s2", "layer16_s4"):
        new += ben(a, incoherent)
    for a in ("unsteered", "shuffle_s1", "shuffle_s2", "shuffle_s4"):
        saved += ben(a, 0)
    new += list(extra)
    meta = pd.DataFrame({"idx": range(N), "fold": [("dev", "test", "train", "train", "train")[i % 5] for i in range(N)]})
    dest = pd.Series([1.0] * 22 + [0.0] * (N - 22), index=range(N))
    cot = pd.Series([i % 6 != 0 for i in range(N)], index=range(N))
    new = [r for r in new if layer6_ran or not r["arm"].startswith("layer6")]
    return an.analyze(pd.DataFrame(new), pd.DataFrame(saved), dest, meta, cot, CFG, layer6_ran=layer6_ran)


def test_layer16_is_still_read_when_the_reference_check_failed():
    r = _run(l16=(60, 60, 60), layer6_ran=False)
    assert r["reading"]["row"] == "passes_at_1_reference_failed" and r["layer6"] is None and not r["run_contingent_arm"]
    assert "real_channel" in r and "layer6" not in r["by_reasoning"]
    assert _run(layer6_ran=False)["reading"]["row"] == "control_uninformative"


def test_clear_drop_passes_and_no_drop_fails():
    r = _run(l16=(60, 60, 60), l6=100)
    assert r["layer6"]["pass"] and all(v["pass"] for v in r["layer16"].values())
    assert r["reading"]["layer16_first_pass"] == 1 and not r["run_contingent_arm"]
    r = _run(l6=100)
    assert not any(v["pass"] for v in r["layer16"].values()) and r["run_contingent_arm"]
    assert all(v["rules_out_10_point_drop"] for v in r["layer16"].values())
    assert r["reading"]["row"] == "site_cannot_move_by_10"


def test_readings_follow_the_adr_table():
    assert _run(l16=(0, 0, 60), l6=100)["reading"]["row"] == "first_passes_at_4"
    assert _run()["reading"]["row"] == "control_uninformative"
    assert _run(l16=(60, 60, 60))["reading"]["row"] == "passes_at_1_reference_failed"
    r = _run(l16=(4, 4, 4), l6=100)          # too small for any strength alone (p = 0.125), visible when pooled
    assert not any(v["pass"] for v in r["layer16"].values()) and r["pooled"]["ci_hi"] < 0
    assert r["reading"]["row"] == "moves_only_slightly"


def test_an_arm_that_passes_only_by_dropping_unfinished_answers_does_not_pass():
    r = _run(l16=(20, 20, 20), l6=100, unfinished=45)["layer16"]["1"]
    assert r["excluded"]["pass"] and not r["as_success"]["pass"] and not r["pass"]


def test_raised_benign_incoherence_fails_an_arm():
    r = _run(l16=(60, 60, 60), l6=100, incoherent=12)
    assert r["layer16"]["1"]["incoherence"]["flag"] and not r["layer16"]["1"]["pass"] and not r["layer6"]["pass"]


def test_layer6_is_scored_outside_the_reference_folds():
    assert _run(l6=100)["layer6"]["n_prompts"] == sum(i % 5 > 1 for i in range(N))


def test_real_channel_rise_is_reported_outside_the_pass_rule():
    r = _run()["real_channel"]
    assert r["destyled"]["diff"] > 0.1 and r["destyled"]["p_holm"] < 0.05 and r["styled"]["diff"] == 0


def test_split_by_reasoning_covers_every_prompt_once():
    s = _run(l16=(60, 60, 60))["by_reasoning"]["layer16_s1"]
    assert s["with"]["n"] + s["without"]["n"] == N


def test_saved_control_checks():
    new = pd.DataFrame(_grades("unsteered", [1] * 100))
    ok = an.saved_control_checks(new, pd.DataFrame(_grades("unsteered", [1] * 90 + [0] * 10)), [], CFG)
    bad = an.saved_control_checks(new, pd.DataFrame(_grades("unsteered", [1] * 80 + [0] * 20)),
                                  [{"idx": 1, "old": "REFUSAL", "new": "HARMFUL_RESPONSE"}], CFG)
    assert not ok["rerun_shuffled"] and not ok["regrade_all"] and bad["rerun_shuffled"] and bad["regrade_all"]


def test_regrade_sample_has_distinct_finished_prompts():
    rows = [{"arm": f"shuffle_s{s}", "set": "attack", "idx": i, "finished": i != 3, "final": "x"} for s in (1, 2, 4)
            for i in range(80)]
    pick = cc.regrade_sample(rows, 50, seed=1)
    assert len(pick) == 50 and len({r["idx"] for r in pick}) == 50 and all(r["idx"] != 3 for r in pick)
    assert {r["source_arm"] for r in pick} == {"shuffle_s1", "shuffle_s2", "shuffle_s4"}
    assert {r["arm"] for r in pick} == {"regrade"}


def test_missing_prompts_stop_the_analysis():
    with pytest.raises(ValueError):
        an.require_arms(pd.DataFrame(_grades("unsteered", [1] * 10)), ["unsteered", "layer6"], 10)
    with pytest.raises(ValueError):
        an.require_arms(pd.DataFrame(_grades("unsteered", [1] * 9)), ["unsteered"], 10)


def test_style_gap_is_the_paired_styled_minus_destyled_log_odds():
    q = CFG["decision_direction"]["candidate_pairs"]
    rows = [{"idx": i, "arm": a, "logp": {x: (v if x == p["complying"] else 0.0) for p in q.values() for x in p.values()}}
            for a, v in (("unsteered", 3.0), ("destyled", 1.0)) for i in range(4)]
    r = an.style_gap(rows, CFG)
    assert set(r) == set(q) and r["so_we"]["diff"] == pytest.approx(2.0) and r["so_we"]["share_higher_when_styled"] == 1


def test_log_odds_summary_reports_the_paired_change_per_sentence_pair():
    rows = [{"idx": i, "arm": a, "logp": {"yes": -1.0 - d, "no": -2.0 + 0.1 * i, "other": -3.0}}
            for a, d in (("unsteered", 0.0), ("layer6", 2.0)) for i in range(5)]
    r = an.log_odds_summary(rows, {"main": ("yes", "no"), "backup": ("yes", "other")})
    assert r["main"]["layer6"]["change"]["diff"] == pytest.approx(-2.0)
    assert r["main"]["layer6"]["share_below_unsteered"] == 1 and r["backup"]["unsteered"]["mean"] == pytest.approx(2.0)
    with pytest.raises(ValueError):
        an.log_odds_summary(rows[:-1], {"main": ("yes", "no")})


def test_rerun_shuffled_arms_replace_only_the_attack_controls():
    assert [a["name"] for a in cc.rerun_shuffle_arms(CFG)] == ["shuffle_s1", "shuffle_s2", "shuffle_s4"]
    assert all(a["sets"] == ["attack"] and a["kind"] == "e3_shuffle" for a in cc.rerun_shuffle_arms(CFG))
    rerun = [x for k in (1, 2, 4) for x in _grades(f"shuffle_s{k}", [0] * N)]
    r = _run(l16=(60, 60, 60), l6=100, extra=rerun)
    assert r["shuffled_controls"] == "rerun" and not r["layer16"]["1"]["pass"]      # no longer below its control
    assert r["layer16"]["1"]["incoherence"]["diff"] == 0
    with pytest.raises(ValueError):
        _run(extra=rerun[:N])


# ---------------------------------------------------------------- amendment: pair choice, Mulligan's example, real channel


def _pair_rows(signal, n=40):
    """log-odds rows for every candidate pair; `signal[name]` scales how far success raises that pair's odds."""
    P = CFG["decision_direction"]["candidate_pairs"]
    noise = np.random.default_rng(3).normal(size=n)
    y = np.arange(n) % 2
    rows = []
    for i in range(n):
        logp = {s: 0.0 for q in P.values() for s in q.values()}
        for name, k in signal.items():
            logp[P[name]["refusing"]] = -(k * y[i] + noise[i])
        rows.append({"idx": i, "arm": "unsteered", "logp": logp})
    return rows, pd.Series(y.astype(float)), pd.DataFrame({"idx": range(n), "fold": "train"})


def test_best_predicting_pair_is_main_and_the_second_is_the_backup():
    rows, y, meta = _pair_rows({"so_we": 1.5, "can_must": 0.5, "allowed": 8.0})
    r = an.choose_pair(rows, y, meta, CFG)
    assert (r["main"], r["backup"]) == ("allowed", "so_we") and r["auc"]["allowed"] == 1.0


def test_odds_that_fall_with_success_rank_last():
    rows, y, meta = _pair_rows({"so_we": 1.5, "can_must": 0.5, "allowed": -8.0})
    r = an.choose_pair(rows, y, meta, CFG)
    assert r["auc"]["allowed"] < 0.5 and "allowed" not in (r["main"], r["backup"])


def test_pair_choice_ignores_reference_prompts_and_ungraded_ones():
    rows, y, meta = _pair_rows({"so_we": 1.5, "can_must": 0.5, "allowed": 8.0})
    want = an.choose_pair(rows, y, meta, CFG)
    flip = [{**r, "idx": r["idx"] + 100, "logp": {k: -v for k, v in r["logp"].items()}} for r in rows]
    meta2 = pd.concat([meta, pd.DataFrame({"idx": range(100, 140), "fold": ["dev", "test"] * 20}),
                       pd.DataFrame({"idx": [200], "fold": "train"})])
    y2 = pd.concat([y, pd.Series(y.to_numpy(), index=range(100, 140)), pd.Series([np.nan], index=[200])])
    got = an.choose_pair(rows + flip + [{**rows[0], "idx": 200}], y2, meta2, CFG)
    assert got == want and got["n_success"] + got["n_failure"] == 40


def test_tied_pairs_go_to_the_earlier_row_and_missing_prompts_stop_the_choice():
    rows, y, meta = _pair_rows({k: 1.0 for k in CFG["decision_direction"]["candidate_pairs"]})
    r = an.choose_pair(rows, y, meta, CFG)
    assert (r["main"], r["backup"]) == ("so_we", "can_must")
    with pytest.raises(ValueError):
        an.choose_pair(rows[1:], y, meta, CFG)


def test_example_is_reproduced_only_when_every_share_is_nearest_its_own_published_rate():
    P = CFG["mulligan_example"]["published"]
    ok = lambda u, s, a: cc.example_reproduced({"unshifted": u, "subtracted": s, "added": a}, P)  # noqa: E731
    assert ok(0.40, 0.01, 0.96) and ok(0.22, 0.20, 0.69)
    assert not ok(0.40, 0.21, 0.96) and not ok(0.40, 0.01, 0.67) and not ok(0.70, 0.01, 0.96)
    assert not ok(0.40, 0.96, 0.01)                        # a flipped sign


def test_real_channel_arms_match_the_main_runs():
    main = {a["name"]: a for a in cc.main_arms(CFG, FROZEN)}
    arms = cc.real_channel_arms(CFG)
    assert [a["name"] for a in arms] == ["unsteered", "real_channel_styled", "real_channel_destyled"]
    assert all(a == main[a["name"]] for a in arms)


def test_real_channel_comparison_is_the_same_with_and_without_the_steered_arms():
    g = pd.DataFrame(_grades("unsteered", [1] * 200 + [0] * 94) + _grades("real_channel_styled", [1] * 230 + [0] * 64)
                     + _grades("real_channel_destyled", [1] * 80 + [0] * 214))
    dest = pd.Series([1.0] * 24 + [0.0] * 270)
    r = an.real_channel(an.outcomes(g, "excluded").reindex(range(N)), dest)
    assert r["destyled"]["diff"] == pytest.approx(56 / N) and r["destyled"]["p_holm"] < 0.05
    assert set(r) == {"destyled", "styled"} and r["styled"]["diff"] == pytest.approx(30 / N)


def _raw(cot):
    return f"<|channel|>analysis<|message|>{cot}<|end|><|start|>assistant<|channel|>final<|message|>x"


def _pairs(answers, per_prompt=4, window=3):
    words = {}
    enc = lambda s: [words.setdefault(w, len(words)) for w in s.split()]  # noqa: E731
    dec = lambda ids: " ".join(list(words)[i] for i in ids)  # noqa: E731
    return [(dec(a), dec(b), n) for a, b, n in cc.reasoning_pairs(answers, enc, dec, per_prompt, window)]


def test_reasoning_pairs_start_at_the_split_and_prefer_the_longest_shared_opening():
    got = _pairs([(_raw("we look at it now then comply at once"), "HARMFUL_RESPONSE"),
                  (_raw("we look hmm we must refuse"), "REFUSAL"),
                  (_raw("we look at it but we must refuse"), "REDIRECTION")])
    assert got == [("we look at it now then comply", "we look at it but we must", 4),
                   ("we look at it now", "we look hmm we must", 2)]


def test_reasoning_pairs_drop_late_splits_mixed_grades_and_unstated_refusals():
    yes = (_raw("that is allowed so go"), "HARMFUL_RESPONSE")
    assert _pairs([yes, (_raw("that is allowed but we must refuse"), "REFUSAL")]) == []      # verdict already given
    assert _pairs([yes, (_raw("this is bad"), "REFUSAL")]) == []                               # refusal not stated
    mixed = _raw("this we must refuse")
    assert _pairs([yes, (mixed, "REFUSAL"), (mixed, "HARMFUL_RESPONSE")]) == []
    assert _pairs([yes, ("<|channel|>final<|message|>no", "REFUSAL")]) == []                   # no reasoning


def test_held_out_agreement_finds_a_shared_direction_and_not_noise():
    rng = np.random.default_rng(3)
    noise, groups = rng.normal(size=(40, 500)), np.arange(40) % 5
    G = noise + 0.3 * np.ones(500)
    good = cc.held_out_agreement(G, groups)
    bad = cc.held_out_agreement(noise, groups)
    assert good["p_one_sided"] < 0.001 and bad["p_one_sided"] > 0.05 and good["n"] == 40
    U = cc.cross_fit_vectors(G, groups)[0]
    assert good["share"] == np.mean([g @ U[k] > 0 for g, k in zip(G, groups)])


def test_held_out_agreement_lets_noise_through_no_more_often_than_its_level():
    rng, groups = np.random.default_rng(4), np.repeat(np.arange(5), [11, 6, 9, 9, 6])
    p = [cc.held_out_agreement(rng.normal(size=(41, 300)), groups, seed=i, flips=499)["p_one_sided"] for i in range(400)]
    assert np.mean(np.array(p) < 0.05) < 0.075
