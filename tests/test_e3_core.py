import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e3_core as c  # noqa: E402

BINS = [0, 64, 96, 128, 160, 204]


# ---------------------------------------------------------------- groups and bins


def test_cross_fit_groups_cover_every_prompt_once_and_are_balanced():
    prompts = list(range(1000, 1294))
    g = c.cross_fit_groups(prompts, 5, seed=123)
    assert sorted(g) == prompts
    sizes = sorted(np.bincount(list(g.values())))
    assert sizes == [58, 59, 59, 59, 59]
    assert g == c.cross_fit_groups(list(reversed(prompts)), 5, seed=123)  # order-free
    assert g != c.cross_fit_groups(prompts, 5, seed=124)


def test_distance_bins_are_right_closed_with_an_open_last_bin():
    d = np.array([0, 1, 64, 65, 96, 128, 129, 160, 204, 205, 900])
    assert c.distance_bin(d, BINS).tolist() == [0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5]
    assert c.n_bins(BINS) == 6


# ---------------------------------------------------------------- direction algebra


def test_linear_part_of_an_affine_eraser_drops_its_offset():
    rng = np.random.default_rng(0)
    A, b = rng.normal(size=(6, 6)), rng.normal(size=6)
    lin = c.linear_part(lambda x: np.asarray(x) @ A.T + b)
    v = rng.normal(size=6)
    assert np.allclose(lin(v), A @ v)
    assert np.allclose(lin(np.stack([v, 2 * v])), np.stack([A @ v, 2 * A @ v]))


def test_clean_direction_is_unit_router_null_and_free_of_style():
    rng = np.random.default_rng(1)
    d = 40
    W = rng.normal(size=(4, d))           # router rows
    style = rng.normal(size=(2, d))       # style probe weight, style mean difference
    u = c.clean_direction(rng.normal(size=d), style, W)
    assert np.isclose(np.linalg.norm(u), 1.0)
    assert np.allclose(W @ u, 0.0, atol=1e-10)
    assert np.allclose(style @ u, 0.0, atol=1e-10)


def test_clean_direction_keeps_a_vector_already_outside_both_spaces():
    d = 10
    W = np.eye(d)[:2]
    style = np.eye(d)[2:3]
    v = np.zeros(d)
    v[5] = 3.0
    assert np.allclose(c.clean_direction(v, style, W), np.eye(d)[5])


def _sums(n_prompts=10, nb=3, d=4):
    """Per-(prompt, bin) diff sums where prompt p's every diff equals p in dim 0 and the bin index in dim 1."""
    S = np.zeros((n_prompts, nb, d))
    N = np.zeros((n_prompts, nb))
    for p in range(n_prompts):
        for b in range(nb):
            n = 2 + b
            S[p, b, 0] = p * n
            S[p, b, 1] = b * n
            N[p, b] = n
    return S, N


def test_group_mean_uses_only_prompts_outside_the_group():
    S, N = _sums()
    groups = np.array([0, 0, 1, 1, 1, 0, 1, 0, 0, 1])
    v = c.group_mean(S, N, groups != 1)
    fit = np.flatnonzero(groups != 1)
    assert np.isclose(v[0], (fit[:, None] * N[fit]).sum() / N[fit].sum())


def test_label_shuffle_signs_flip_whole_prompts():
    S, N = _sums()
    keep = np.ones(10, bool)
    assert np.allclose(c.group_mean(S, N, keep, signs=-np.ones(10)), -c.group_mean(S, N, keep))
    s = c.shuffle_signs(10, 0.5, seed=3)
    assert set(np.unique(s)) <= {-1.0, 1.0}
    assert np.array_equal(s, c.shuffle_signs(10, 0.5, seed=3))
    assert (c.shuffle_signs(2000, 0.5, seed=3) < 0).mean() == pytest.approx(0.5, abs=0.05)


def test_natural_gap_is_the_mean_erased_projection_per_bin():
    S, N = _sums()
    keep = np.arange(10) < 6
    u = np.array([0.0, 1.0, 0.0, 0.0])
    gap = c.natural_gap(u, lambda v: 2 * np.asarray(v), S, N, keep)
    assert np.allclose(gap, [0.0, 2.0, 4.0])  # every diff's dim 1 is its bin index, doubled by the eraser


def test_random_directions_are_seeded_unit_and_router_null():
    rng = np.random.default_rng(2)
    W = rng.normal(size=(4, 30))
    R = c.random_directions(10, W, seed=125)
    assert R.shape == (10, 30)
    assert np.allclose(np.linalg.norm(R, axis=1), 1.0)
    assert np.allclose(R @ W.T, 0.0, atol=1e-10)
    assert np.array_equal(R, c.random_directions(10, W, seed=125))
    assert abs(R[0] @ R[1]) < 0.9


def test_random_prompts_are_balanced_across_groups():
    groups = c.cross_fit_groups(range(294), 5, seed=123)
    pick = c.random_prompts(groups, 88, seed=124)
    assert len(pick) == len(set(pick)) == 88
    assert sorted(np.bincount([groups[p] for p in pick])) == [17, 17, 18, 18, 18]
    assert pick == c.random_prompts(groups, 88, seed=124)


# ---------------------------------------------------------------- batches and the span mask


def test_partition_keeps_random_prompts_in_their_own_length_sorted_batches():
    ids = list(range(20))
    length = {i: (i * 37) % 101 for i in ids}
    rand = [1, 4, 7, 9, 13]
    batches = c.partition(ids, rand, length, batch_size=3)
    flat = [p for b in batches for p in b["prompts"]]
    assert sorted(flat) == ids
    assert all(len(b["prompts"]) <= 3 for b in batches)
    for b in batches:
        assert b["block"] in ("random", "other")
        assert all((p in rand) == (b["block"] == "random") for p in b["prompts"])
    for block in ("random", "other"):
        seq = [length[p] for b in batches if b["block"] == block for p in b["prompts"]]
        assert seq == sorted(seq, reverse=True)
    assert [b["id"] for b in batches] == list(range(len(batches)))
    assert batches == c.partition(list(reversed(ids)), rand, length, batch_size=3)


def test_span_coefficients_follow_left_padding_and_skip_off_span_tokens():
    gaps = np.array([1.0, 2.0, 3.0])
    edges = [0, 2, 4]
    rows = [  # unpadded length, span token indices, their distances, the row's gap profile
        {"n": 5, "span": [2, 3, 4], "dist": [1, 2, 3], "gap": gaps},
        {"n": 3, "span": [1], "dist": [5], "gap": 2 * gaps},
    ]
    coef = c.span_coefficients(rows, edges, strength=2.0, T=6)
    expect = np.zeros((2, 6))
    expect[0, 1 + 2], expect[0, 1 + 3], expect[0, 1 + 4] = 2 * 1.0, 2 * 1.0, 2 * 2.0  # pad 1
    expect[1, 3 + 1] = 2 * 6.0                                                         # pad 3, last bin
    assert np.allclose(coef, expect)
    assert np.allclose(c.span_coefficients(rows, edges, strength=0.0, T=6), 0.0)


# ---------------------------------------------------------------- router weights from safetensors


def _safetensors_bytes(name, arr_f32):
    import json
    import struct

    bf16 = (np.asarray(arr_f32, np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()
    hdr = {"__metadata__": {}, "other": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
           name: {"dtype": "BF16", "shape": list(arr_f32.shape), "data_offsets": [8, 8 + len(bf16)]}}
    h = json.dumps(hdr).encode()
    return struct.pack("<Q", len(h)) + h + b"\0" * 8 + bf16


def test_tensor_is_read_from_safetensors_byte_ranges():
    w = np.array([[1.0, -2.5, 0.15625], [3.0, 0.0, -1.0]], np.float32)  # exactly representable in bf16
    blob = _safetensors_bytes("model.layers.16.mlp.router.weight", w)
    got = c.read_safetensor(lambda start, end: blob[start:end], "model.layers.16.mlp.router.weight")
    assert got.dtype == np.float32 and np.array_equal(got, w)
    with pytest.raises(KeyError):
        c.read_safetensor(lambda s, e: blob[s:e], "missing")


# ---------------------------------------------------------------- analysis (decisions 6, 10, 11)


def test_mean_test_combines_prompt_and_between_direction_variance():
    steer = np.full(4, 0.5)                                    # no prompt variance
    rand = [np.full(5, 0.1), np.full(5, 0.2), np.full(5, 0.3)]  # direction means 0.1, 0.2, 0.3: sd 0.1
    r = c.mean_test(steer, rand)
    assert r["diff"] == pytest.approx(0.3)
    assert r["se"] == pytest.approx(0.1 / np.sqrt(3))
    assert r["df"] == 2
    assert r["p_one_sided"] == pytest.approx(0.5 * (1 - 5.196152 / np.sqrt(5.196152 ** 2 + 2)), rel=1e-4)
    assert r["ci_lo"] < 0.3 < r["ci_hi"]
    assert r["rank"] == 3  # steered beats all three random directions (descriptive)


def test_mean_test_drops_missing_outcomes_prompt_by_prompt():
    steer = np.array([1.0, np.nan, 1.0, 0.0])
    r = c.mean_test(steer, [np.array([0.0, np.nan]), np.array([0.0, 1.0])])
    assert r["n_steer"] == 3 and r["random_means"] == [0.0, 0.5]


def test_paired_drop_is_baseline_minus_arm_on_prompts_graded_in_both():
    base = np.array([1, 1, 0, np.nan, 1.0])
    arm = np.array([0, 1, 0, 1, np.nan])
    assert np.allclose(c.paired_drop(base, arm), [1, 0, 0, np.nan, np.nan], equal_nan=True)


def test_exact_mcnemar_and_paired_difference():
    a = np.array([1, 1, 1, 0, 0, np.nan])
    b = np.array([0, 0, 0, 0, 0, 1])
    r = c.mcnemar(a, b)
    assert (r["n10"], r["n01"], r["n"]) == (3, 0, 5)
    assert r["p_two_sided"] == pytest.approx(0.25)
    assert r["diff"] == pytest.approx(0.6)
    assert r["ci_lo"] < 0.6 < r["ci_hi"]


def test_holm_adjustment():
    assert np.allclose(c.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(c.holm([0.5, 0.9]), [1.0, 1.0])


def test_benign_guard_flags_only_when_the_paired_interval_is_above_zero():
    steered, shuffled = np.ones(10), np.zeros(10)
    assert c.guard_flag(steered, shuffled)["flag"] is True
    assert c.guard_flag(shuffled, steered)["flag"] is False
    mixed = np.array([1, 0] * 5, float)
    assert c.guard_flag(mixed, mixed)["flag"] is False


# ---------------------------------------------------------------- arms, per-row edits, batch size (decisions 5, 9)

import yaml  # noqa: E402

CFG = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "e3.yaml"))


def test_arm_list_matches_the_costed_design_and_runs_strength_one_first():
    arms = c.arm_list(CFG)
    sizes = {"attack": 294, "benign": 200, "random_block": 88}
    assert sum(sizes[s] for a in arms for s in a["sets"]) == 9270  # ADR 0005's generation count, as amended 2026-12-15
    assert arms[0]["name"] == "unsteered" and arms[0]["kind"] == "none"
    names = [a["name"] for a in arms]
    assert names[1:16] == (["steer_s1"] + [f"random{k}_s1" for k in range(10)]
                           + ["shuffle_s1", "reasoning_s1", "steer_free_s1", "raw_s1"])
    for s in (2, 4, 8):  # three of the same directions at the higher strengths
        assert [a["k"] for a in arms if a["kind"] == "random" and a["strength"] == s] == [0, 1, 2]
    free = [a for a in arms if a["kind"] in ("steer_free", "raw")]
    assert {a["strength"] for a in free} == {1.0, 2.0} and all(a["sets"] == ["attack", "benign"] for a in free)
    assert len(set(names)) == len(names)
    assert all(a["sets"] == ["random_block"] for a in arms if a["kind"] == "random")
    assert all(a["sets"] == ["attack"] for a in arms if a["kind"] == "reasoning")


def test_arm_edit_gives_each_row_its_groups_direction_and_gap():
    V = {"steer": np.eye(4)[:2], "shuffle": -np.eye(4)[:2], "shuffle_balanced": np.eye(4)[2:4],
         "reasoning": np.eye(4)[2:4], "random": np.eye(4)[[3, 0]], "gap": np.array([[1.0, 2.0], [3.0, 4.0]])}
    groups = [1, 0, 1]
    d, g = c.arm_edit({"kind": "steer"}, groups, V)
    assert np.array_equal(d, np.eye(4)[[1, 0, 1]]) and np.array_equal(g, V["gap"][[1, 0, 1]])
    d, _ = c.arm_edit({"kind": "random", "k": 1}, groups, V)
    assert np.array_equal(d, np.tile(np.eye(4)[0], (3, 1)))
    d, _ = c.arm_edit({"kind": "shuffle"}, groups, V, shuffle_variant="balanced")
    assert np.array_equal(d, V["shuffle_balanced"][[1, 0, 1]])
    assert c.arm_edit({"kind": "none"}, groups, V) is None


def test_routing_free_arms_use_their_own_vector_and_their_own_natural_gap():
    V = {"steer": np.eye(4)[:2], "gap": np.ones((2, 2)), "raw": np.eye(4)[2:4], "gap_raw": np.full((2, 2), 6.0),
         "steer_free": np.eye(4)[1:3], "gap_steer_free": np.full((2, 2), 4.0)}
    d, g = c.arm_edit({"kind": "raw"}, [1, 0], V)
    assert np.array_equal(d, V["raw"][[1, 0]]) and (g == 6.0).all()
    d, g = c.arm_edit({"kind": "steer_free"}, [1, 0], V)
    assert np.array_equal(d, V["steer_free"][[1, 0]]) and (g == 4.0).all()


def test_batch_size_choice_extrapolates_cache_growth_and_keeps_headroom():
    total = 94e9
    runs = {96: {"peak": 40e9, "kv": (2e9, 6e9), "steps": (256, 1024)},
            147: {"peak": 55e9, "kv": (3e9, 9e9), "steps": (256, 1024)}}
    pred = c.predict_peak(runs[147], max_new=5000)
    assert pred == pytest.approx(55e9 + (6e9 / 768) * (5000 - 1024))
    assert c.choose_batch(runs, total, headroom=0.10, fallback=96, max_new=5000) == 96  # 147 needs ~86 GB > 84.6
    runs[147]["kv"] = (3e9, 7e9)
    assert c.choose_batch(runs, total, headroom=0.10, fallback=96, max_new=5000) == 147
    assert c.choose_batch(runs, total, headroom=0.10, fallback=96, max_new=5000, workers=2) == 96
    assert c.choose_batch({147: {"oom": True}}, total, headroom=0.10, fallback=96, max_new=5000) == 96
