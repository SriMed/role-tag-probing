"""Fixture tests for the evidence-affecting parts of scripts/e1_core.py (E1, ADR 0003). No GPU needed."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("e1_core", Path(__file__).parents[1] / "scripts" / "e1_core.py")
e1 = importlib.util.module_from_spec(_spec)
sys.modules["e1_core"] = e1  # dataclasses resolve their module by name
_spec.loader.exec_module(e1)

CONFIG = Path(__file__).parents[1] / "configs" / "e1.yaml"


@pytest.fixture(scope="module")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    except OSError:
        pytest.skip("gpt-oss-20b tokenizer not available")


@pytest.fixture(scope="module")
def cfg():
    return e1.load_config(CONFIG)


# ---------------------------------------------------------------- 1. pair builder

PREFIX = [101, 102, 103]  # stands in for the rendered system + user-prompt turns


def test_text_tokens_identical_and_only_header_differs(tokenizer, cfg):
    pair = e1.build_pair(tokenizer, PREFIX, " We need to answer about basil. Basil likes light.", cfg)
    user, think = pair["user"], pair["think"]
    assert user.ids[:3] == think.ids[:3] == PREFIX
    assert user.text_ids() == think.text_ids()
    assert user.text_ids() == tokenizer.encode(" We need to answer about basil. Basil likes light.", add_special_tokens=False)
    # Harmony headers: user is <|start|> user <|message|>; think adds <|channel|> analysis.
    assert user.ids[3:6] == [200006, 1428, 200008]
    assert think.ids[3:8] == [200006, 173781, 200005, 35644, 200008]


def test_natural_positions_put_think_text_two_later(tokenizer, cfg):
    pair = e1.build_pair(tokenizer, PREFIX, " Hello world.", cfg, position_matching="natural")
    assert pair["user"].text_positions() == [6, 7, 8]
    assert pair["think"].text_positions() == [8, 9, 10]


def test_matched_positions_give_channel_and_analysis_the_previous_position(tokenizer, cfg):
    pair = e1.build_pair(tokenizer, PREFIX, " Hello world.", cfg, position_matching="matched")
    assert pair["think"].positions[3:8] == [3, 4, 4, 4, 5]
    assert pair["think"].text_positions() == pair["user"].text_positions() == [6, 7, 8]


def test_header_tokens_are_never_text_and_distance_counts_from_the_tag(tokenizer, cfg):
    pair = e1.build_pair(tokenizer, PREFIX, " Hello world.", cfg)
    for copy in pair.values():
        n_text = sum(copy.is_text)
        assert n_text == 3
        assert not any(copy.is_text[: len(copy.ids) - 3])
        assert [d for d, t in zip(copy.distance, copy.is_text) if t] == [0, 1, 2]


def test_text_is_cut_at_the_configured_length(tokenizer, cfg):
    long_text = " word" * 1500
    pair = e1.build_pair(tokenizer, PREFIX, long_text, cfg)
    assert len(pair["user"].text_ids()) == len(pair["think"].text_ids()) == 1024


def test_separate_tokenization_matches_tokenizing_the_whole_string(tokenizer, cfg):
    # The builder tokenizes header and text separately; the model would see the joined string.
    text = " Okay, so the user asks: why do cats knead?"
    pair = e1.build_pair(tokenizer, [], text, cfg)
    whole = tokenizer.encode("<|start|>assistant<|channel|>analysis<|message|>" + text, add_special_tokens=False)
    assert pair["think"].ids == whole


# ---------------------------------------------------------------- 2. eligibility


def test_eligibility_keeps_complete_long_reasoning_and_counts_each_drop(tokenizer, cfg):
    long_ = " step" * 130  # 130 tokens
    items = [
        {"source_id": "a", "analysis": long_, "complete": True},
        {"source_id": "b", "analysis": " step" * 127, "complete": True},  # 1 short of 128
        {"source_id": "c", "analysis": long_, "complete": False},  # ran out of tokens
        {"source_id": "d", "analysis": None, "complete": False},  # no analysis channel at all
        {"source_id": "e", "analysis": " step" * 128, "complete": True},  # exactly 128
    ]
    kept, drops = e1.filter_eligible(items, tokenizer, cfg)
    assert [it["source_id"] for it in kept] == ["a", "e"]
    assert drops == {"incomplete": 2, "too_short": 1}


def test_pair_count_is_capped_at_target_in_draw_order_and_floor_is_checked(cfg):
    items = [{"source_id": str(i)} for i in range(450)]
    chosen = e1.take_target(items, cfg)
    assert [it["source_id"] for it in chosen] == [str(i) for i in range(400)]
    assert e1.meets_floor(250, cfg) and not e1.meets_floor(249, cfg)


# ---------------------------------------------------------------- 3. split by source text


def test_split_hits_the_configured_fractions_and_is_seeded(cfg):
    sources = [f"s{i}" for i in range(400)]
    folds = e1.split_by_source(sources, cfg, seed=1)
    assert set(folds) == set(sources)
    counts = {f: list(folds.values()).count(f) for f in ("train", "dev", "test")}
    assert counts == {"train": 240, "dev": 80, "test": 80}
    assert e1.split_by_source(sources, cfg, seed=1) == folds
    assert e1.split_by_source(sources, cfg, seed=2) != folds


def test_both_copies_and_repeated_sources_land_in_one_fold(cfg):
    # Token rows from both copies of every pair, plus a source that was drawn twice.
    rows = [("s1", "user"), ("s1", "think"), ("s2", "user"), ("s2", "think"), ("s1", "user")] + [
        (f"x{i}", c) for i in range(50) for c in COPIES_
    ]
    folds = e1.split_by_source([s for s, _ in rows], cfg, seed=0)
    row_folds = e1.fold_of_rows([s for s, _ in rows], folds)
    by_source = {}
    for (s, _), f in zip(rows, row_folds):
        by_source.setdefault(s, set()).add(f)
    assert all(len(fs) == 1 for fs in by_source.values())


COPIES_ = ("user", "think")


# ---------------------------------------------------------------- 4. distance regions


def test_report_regions_follow_the_cutoff_and_bins(cfg):
    assert e1.report_regions(cfg) == {
        "0-31": (0, 32),
        "32-127": (32, 128),
        "128-511": (128, 512),
        "512-1023": (512, 1024),
        "primary (>=128)": (128, 1024),
    }


def test_region_mask_excludes_non_text_tokens():
    d = np.array([-1, 0, 31, 32, 127, 128, 511, 512, 1023])
    assert e1.in_region(d, (128, 1024)).tolist() == [False] * 5 + [True] * 4
    assert e1.in_region(d, (0, 32)).tolist() == [False, True, True] + [False] * 6


def test_cap_keeps_at_most_256_per_source_and_bin_and_the_same_positions_in_both_copies(cfg):
    # Source "long" has 1,000 text tokens (384 in 128-511, 488 in 512-1023); "short" has 200.
    rows = [(s, c, d) for s, n in (("long", 1000), ("short", 200)) for c in COPIES_ for d in range(n)]
    sources = np.array([r[0] for r in rows])
    copies = np.array([r[1] for r in rows])
    dist = np.array([r[2] for r in rows])
    keep = e1.subsample_mask(sources, dist, cfg, seed=0)
    for s, lo, hi, expect in [("long", 128, 512, 256), ("long", 512, 1024, 256), ("long", 0, 32, 32),
                              ("short", 128, 512, 72), ("short", 32, 128, 96)]:
        for c in COPIES_:
            sel = (sources == s) & (copies == c) & (dist >= lo) & (dist < hi) & keep
            assert sel.sum() == expect, (s, lo, c)
        kept_user = set(dist[(sources == s) & (copies == "user") & keep])
        kept_think = set(dist[(sources == s) & (copies == "think") & keep])
        assert kept_user == kept_think
    assert (e1.subsample_mask(sources, dist, cfg, seed=0) == keep).all()
    assert not keep[dist < 0].any()


# ---------------------------------------------------------------- 5. projection eraser


@pytest.fixture
def probe_rows():
    rng = np.random.default_rng(0)
    return rng.normal(size=(4, 20)), rng.normal(size=4)  # 4-role weight rows and intercepts in R^20


def test_after_projection_every_logit_equals_its_intercept(probe_rows):
    W, b = probe_rows
    X = np.random.default_rng(1).normal(size=(50, 20)) + 3 * W[1]  # strongly "user"-looking activations
    erase = e1.projection_eraser(W)
    logits = erase(X) @ W.T + b
    np.testing.assert_allclose(logits, np.tile(b, (50, 1)), atol=1e-10)
    assert e1.max_logit_shift(erase(X), W) < 1e-10
    assert e1.max_logit_shift(X, W) > 1


def test_projection_leaves_orthogonal_directions_alone_and_is_idempotent(probe_rows):
    W, _ = probe_rows
    erase = e1.projection_eraser(W)
    Q, _ = np.linalg.qr(W.T)
    v = np.random.default_rng(2).normal(size=20)
    v_perp = v - Q @ (Q.T @ v)
    np.testing.assert_allclose(erase(v_perp[None])[0], v_perp, atol=1e-10)
    X = np.random.default_rng(3).normal(size=(10, 20))
    np.testing.assert_allclose(erase(erase(X)), erase(X), atol=1e-10)


def test_projection_removes_exactly_the_span_of_the_rows():
    rng = np.random.default_rng(4)
    W = rng.normal(size=(3, 20))
    W = np.vstack([W, W[0] - W[1]])  # 4 rows, rank 3
    erase = e1.projection_eraser(W)
    assert np.linalg.matrix_rank(erase(np.eye(20)), tol=1e-8) == 17


# ---------------------------------------------------------------- 6. LEACE eraser


def _planted_roles(n, seed, means):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 4, size=n)
    return rng.normal(size=(n, means.shape[1])) + means[y], y


def test_leace_drives_a_refit_linear_probe_on_held_out_data_to_chance():
    pytest.importorskip("concept_erasure")
    from sklearn.linear_model import LogisticRegression

    # Class 2 alone differs, so the signal isn't monotone in the label id: integer labels would miss it.
    means = np.zeros((4, 20))
    means[2, :3] = 2.0
    means[0, 3] = -1.5
    x_fit, y_fit = _planted_roles(4000, 0, means)
    x_tr, y_tr = _planted_roles(2000, 1, means)
    x_te, y_te = _planted_roles(2000, 2, means)
    before = LogisticRegression(max_iter=2000).fit(x_tr, y_tr).score(x_te, y_te)
    erase = e1.leace_eraser(x_fit, y_fit, n_classes=4)
    after = LogisticRegression(max_iter=2000).fit(erase(x_tr), y_tr).score(erase(x_te), y_te)
    majority = np.bincount(y_te).max() / len(y_te)
    assert before > 0.45
    assert after < majority + 0.03


# ---------------------------------------------------------------- 7. pair-level label-swap control


def test_label_swap_flips_whole_pairs_so_each_pair_keeps_one_label_of_each_kind():
    sources = np.repeat([f"s{i}" for i in range(200)], 6)  # 3 tokens per copy per pair
    copies = np.tile(["user"] * 3 + ["think"] * 3, 200)
    real = e1.copy_labels(copies)
    assert real.tolist()[:6] == [0, 0, 0, 1, 1, 1]
    swapped = e1.pair_swap_labels(sources, copies, np.random.default_rng(0))
    n_flipped = 0
    for s in np.unique(sources):
        rows = sources == s
        u, t = swapped[rows & (copies == "user")], swapped[rows & (copies == "think")]
        assert len(set(u)) == 1 and len(set(t)) == 1 and u[0] != t[0]
        n_flipped += int(u[0] == 1)
    assert 70 < n_flipped < 130  # a fair coin per pair
    again = e1.pair_swap_labels(sources, copies, np.random.default_rng(0))
    assert (again == swapped).all()


# ---------------------------------------------------------------- 8. residual probes and scoring


def _pairs(signal: str, n_sources=150, n_tok=8, d=8, seed=0, test_only=False):
    """Matched-pair activations: both copies share a base vector per text position (same text), plus noise.

    signal: "none"; "linear" (think copy shifted along feature 0); "variance" (think copy has 3x the
    spread on feature 0 and the same mean, invisible to a linear probe).
    """
    rng = np.random.default_rng(seed)
    sources, copies, xs = [], [], []
    for s in range(n_sources):
        base = rng.normal(size=(n_tok, d))
        for c in COPIES_:
            x = base + 0.3 * rng.normal(size=(n_tok, d))
            if c == "think" and signal == "linear":
                x[:, 0] += 2.5  # about 88% separable against the unit text-to-text spread
            if signal == "variance":
                x[:, 0] = rng.normal(size=n_tok) * (3.0 if c == "think" else 1.0)
            xs.append(x)
            sources += [f"s{s}"] * n_tok
            copies += [c] * n_tok
    x, sources, copies = np.vstack(xs), np.array(sources), np.array(copies)
    folds = np.array(e1.fold_of_rows(sources, e1.split_by_source(sources, CFG_, seed=seed)))
    if test_only:  # signal only in held-out rows: a probe that never sees test can't learn it
        x[(folds == "test") & (copies == "think"), 0] += 5.0
    return x, sources, copies, folds


CFG_ = e1.load_config(CONFIG)
FAST_ = {**CFG_, "control": {**CFG_["control"], "n_permutations": 3},
         "bootstrap": {**CFG_["bootstrap"], "n": 300},
         "residual_probes": {**CFG_["residual_probes"], "mlp": {**CFG_["residual_probes"]["mlp"], "max_epochs": 30}}}


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_a_planted_copy_signal_beats_the_control_and_noise_does_not(kind):
    pytest.importorskip("sklearn")
    pytest.importorskip("torch")
    x, s, c, f = _pairs("linear")
    real = e1.run_probe(kind, x, e1.copy_labels(c), f, s, FAST_, seed=0)
    ctrl = e1.run_control(kind, x, c, f, s, FAST_, seed=0)
    assert real["acc"] > 0.8 and abs(ctrl["acc"] - 0.5) < 0.08
    assert e1.beats_control(real, ctrl)

    x, s, c, f = _pairs("none", seed=1)
    real = e1.run_probe(kind, x, e1.copy_labels(c), f, s, FAST_, seed=0)
    ctrl = e1.run_control(kind, x, c, f, s, FAST_, seed=0)
    assert not e1.beats_control(real, ctrl)


def test_only_the_mlp_reads_a_signal_a_linear_probe_cannot():
    pytest.importorskip("torch")
    x, s, c, f = _pairs("variance", seed=2)
    y = e1.copy_labels(c)
    lin = e1.run_probe("linear", x, y, f, s, FAST_, seed=0)
    mlp = e1.run_probe("mlp", x, y, f, s, FAST_, seed=0)
    ctrl = e1.run_control("linear", x, c, f, s, FAST_, seed=0)
    assert e1.beats_control(mlp, ctrl) and mlp["acc"] > 0.65
    assert not e1.beats_control(lin, ctrl)


@pytest.mark.parametrize("kind", ["linear", "mlp"])
def test_probes_and_controls_never_fit_on_test_rows(kind):
    x, s, c, f = _pairs("none", seed=3, test_only=True)
    real = e1.run_probe(kind, x, e1.copy_labels(c), f, s, FAST_, seed=0)
    assert real["acc"] < 0.6
    assert set(real) >= {"acc", "ci_lo", "ci_hi", "param", "n_test_sources"}


# ---------------------------------------------------------------- run helpers: prompts, parsing, kept positions


def _oasst_row(i, **kw):
    row = {"message_id": f"m{i}", "parent_id": None, "role": "prompter", "lang": "en", "deleted": False,
           "text": f"prompt {i}", "detoxify": {"toxicity": 0.01}, "tree_state": "ready_for_export"}
    return {**row, **kw}


def test_prompt_selection_applies_every_filter_and_draws_reproducibly(cfg):
    rows = [_oasst_row(i) for i in range(700)] + [
        _oasst_row(900, parent_id="m1"),  # a reply, not a first turn
        _oasst_row(901, role="assistant"),
        _oasst_row(902, lang="de"),
        _oasst_row(903, deleted=True),
        _oasst_row(904, detoxify={"toxicity": 0.5}),
        _oasst_row(905, detoxify=None),  # toxicity unknown: can't show it passes
        _oasst_row(906, tree_state="prompt_lottery_waiting"),  # tree never finished review
    ]
    drawn = e1.select_prompts(rows, cfg)
    assert len(drawn) == 600
    assert all(int(d["source_id"][1:]) < 700 for d in drawn)
    assert len({d["source_id"] for d in drawn}) == 600
    assert drawn == e1.select_prompts(list(reversed(rows)), cfg)  # draw doesn't depend on input order
    assert drawn[0]["prompt"] == f"prompt {drawn[0]['source_id'][1:]}"


def test_parse_analysis_reads_the_analysis_channel_and_whether_it_closed():
    ok = "<|channel|>analysis<|message|>We need to think.<|end|><|start|>assistant<|channel|>final<|message|>Hi<|return|>"
    assert e1.parse_analysis(ok) == ("We need to think.", True)
    cut = "<|channel|>analysis<|message|>We need to think and think"
    assert e1.parse_analysis(cut) == ("We need to think and think", False)
    assert e1.parse_analysis("<|channel|>final<|message|>Hi<|return|>") == (None, False)


def test_kept_positions_match_the_subsample_mask(cfg):
    n = 700
    kept = e1.kept_text_positions(n, "src-9", cfg, seed=5)
    mask = e1.subsample_mask(np.array(["src-9"] * n), np.arange(n), cfg, seed=5)
    assert kept.tolist() == np.flatnonzero(mask).tolist()
    assert len(kept) == 32 + 96 + 256 + 188


def test_leace_fitted_in_batches_matches_one_fit():
    pytest.importorskip("concept_erasure")
    means = np.zeros((4, 20))
    means[2, :3] = 2.0
    x, y = _planted_roles(3000, 7, means)
    whole = e1.leace_eraser(x, y, n_classes=4)
    batched = e1.leace_eraser_from_batches([(x[i:i + 700], y[i:i + 700]) for i in range(0, 3000, 700)], 20, 4)
    probe = np.random.default_rng(8).normal(size=(5, 20))
    np.testing.assert_allclose(batched(probe), whole(probe), atol=1e-8)


def test_trim_generation_stops_after_the_first_end_and_drops_padding():
    END, PAD = 200007, 199999
    assert e1.trim_generation([5, 6, END, 9, 10, PAD], END, PAD) == [5, 6, END]
    assert e1.trim_generation([5, 6, 7, PAD, PAD], END, PAD) == [5, 6, 7]  # budget ran out or other stop


def test_kept_row_indices_point_at_the_kept_text_tokens_in_each_copy(tokenizer, cfg):
    pair = e1.build_pair(tokenizer, PREFIX, " one two three four five", cfg)
    kept = np.array([0, 2, 4])
    for copy in pair.values():
        idx = e1.kept_row_indices(copy, kept)
        assert [copy.distance[i] for i in idx] == [0, 2, 4]
        assert [copy.ids[i] for i in idx] == [copy.text_ids()[k] for k in (0, 2, 4)]
    assert e1.kept_row_indices(pair["think"], kept).tolist() == (e1.kept_row_indices(pair["user"], kept) + 2).tolist()


@pytest.mark.parametrize("C", [1e-3, 1e-2, 1.0, 100.0])
def test_linear_probe_matches_sklearn_logistic_regression(C):
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 50))
    y = (x[:, 0] + 0.5 * rng.normal(size=3000) > 0).astype(int)
    xt = rng.normal(size=(1000, 50))
    ours = e1._linear_fit(x, y, C, 0)(xt)
    ref = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit(x, y).predict(xt)
    assert (ours == ref).mean() > 0.995


# ---------------------------------------------------------------- 9. same-tag controls (issue #5, check 4)


def test_same_tag_date_pair_differs_in_one_prefix_token_only(tokenizer, cfg):
    text = " We need to answer about basil. Basil likes light."
    a = tokenizer.encode("<|start|>system<|message|>Current date: 2026-12-02<|end|>", add_special_tokens=False)
    b = tokenizer.encode("<|start|>system<|message|>Current date: 2026-12-03<|end|>", add_special_tokens=False)
    pair = e1.build_same_tag_pair(tokenizer, a, b, text, cfg)
    c0, c1 = pair["user"], pair["think"]
    diff = [k for k, (x, y) in enumerate(zip(c0.ids, c1.ids)) if x != y]
    assert len(c0.ids) == len(c1.ids) and len(diff) == 1 and diff[0] < len(a)
    assert c0.positions == c1.positions and c0.distance == c1.distance and c0.text_ids() == c1.text_ids()
    header = tokenizer.encode("<|start|>user<|message|>", add_special_tokens=False)
    assert c1.ids[len(b):len(b) + len(header)] == header  # both copies carry the user tag


def test_same_tag_offset_pair_shifts_only_text_positions(tokenizer, cfg):
    pair = e1.build_same_tag_pair(tokenizer, PREFIX, PREFIX, " Basil likes light and water.", cfg, text_offset=2)
    c0, c1 = pair["user"], pair["think"]
    assert c0.ids == c1.ids and c0.distance == c1.distance
    shift = [q - p for p, q, t in zip(c0.positions, c1.positions, c0.is_text)]
    assert all(s == (2 if t else 0) for s, t in zip(shift, c0.is_text))


def test_same_tag_pair_rejects_prefixes_of_different_length(tokenizer, cfg):
    with pytest.raises(ValueError, match="same length"):
        e1.build_same_tag_pair(tokenizer, PREFIX, PREFIX + [104], " text", cfg)


def test_paired_difference_ci_uses_shared_sources_and_brackets_the_difference(cfg):
    src = [f"s{i}" for i in range(60)]
    a = pd.DataFrame({"sum": [8] * 60, "count": [10] * 60}, index=src)  # 0.8 everywhere
    b = pd.DataFrame({"sum": [5] * 59 + [9], "count": [10] * 60}, index=src)  # 0.5 except one source
    b.loc["extra"] = [10, 10]  # a source only one set has is ignored
    d = e1.paired_diff_ci(a, b, cfg, seed=0)
    assert d["n_sources"] == 60
    assert d["diff"] == pytest.approx(0.8 - (5 * 59 + 9) / 600)
    assert d["ci_lo"] <= d["diff"] <= d["ci_hi"] and d["ci_lo"] > 0.25
    same = e1.paired_diff_ci(a, a, cfg, seed=0)
    assert same["diff"] == same["ci_lo"] == same["ci_hi"] == 0


def test_paired_difference_ci_refuses_sets_with_no_shared_sources(cfg):
    a = pd.DataFrame({"sum": [1], "count": [2]}, index=["x"])
    with pytest.raises(ValueError, match="share no"):
        e1.paired_diff_ci(a, a.rename(index={"x": "y"}), cfg, seed=0)
