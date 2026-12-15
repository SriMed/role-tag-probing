import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e3_build as b  # noqa: E402
import e3_core as c  # noqa: E402

EDGES = [0, 2, 4]


def _tagpairs(n_prompts=10, n_pos=6, dim=12, seed=0, tag=1.0):
    """Tag-pair rows: user and think copies of each (prompt, distance); the user copy is shifted by `tag` along dim 0
    (dim 1 for prompts >= 5, so groups differ) plus noise shared by the pair."""
    rng = np.random.default_rng(seed)
    rows, xs = [], []
    for p in range(n_prompts):
        for d in range(1, n_pos + 1):
            base = rng.normal(size=dim)
            for copy in ("user", "think"):
                x = base.copy()
                if copy == "user":
                    x[0 if p < 5 else 1] += tag * (1 + d)
                xs.append(x)
                rows.append({"idx": 100 + p, "copy": copy, "distance": d})
    order = rng.permutation(len(rows))  # rows need not come paired or sorted
    return np.array(xs)[order], pd.DataFrame(rows).iloc[order].reset_index(drop=True)


def test_diff_sums_pair_rows_by_prompt_and_distance():
    x, m = _tagpairs()
    prompts = sorted(m["idx"].unique())
    S, N = b.diff_sums(x, m, prompts, EDGES)
    assert S.shape == (10, 3, 12) and N.shape == (10, 3)
    assert N[0].tolist() == [2, 2, 2]               # distances 1-2, 3-4, 5-6
    assert np.allclose(S[0, 0, 0], (1 + 1) + (1 + 2))  # prompt 100's tag shift at distances 1 and 2
    assert np.allclose(S[0, :, 1:], 0.0) and np.allclose(S[7, :, 0], 0.0)


def test_build_vectors_are_cross_fitted_clean_and_scaled():
    x, m = _tagpairs()
    prompts = sorted(m["idx"].unique())
    S, N = b.diff_sums(x, m, prompts, EDGES)
    groups = {p: (0 if p < 105 else 1) for p in prompts}
    W = np.eye(12)[5:7]                               # router rows
    style = {0: np.eye(12)[8:9], 1: np.eye(12)[9:10]}
    lin = {0: lambda v: np.asarray(v), 1: lambda v: np.asarray(v)}
    reasoning_mean = np.eye(12)[2] + np.eye(12)[5]
    out = b.build_vectors(S, N, prompts, groups, lin, style, W, reasoning_mean, n_random=3, random_seed=1,
                          shuffle_seed=2)
    # group 0's vector is fit on prompts >= 105 only, which carry the tag in dim 1
    assert np.allclose(out["steer"][0], np.eye(12)[1]) and np.allclose(out["steer"][1], np.eye(12)[0])
    for g in (0, 1):
        for kind in ("steer", "shuffle", "reasoning"):
            v = out[kind][g]
            assert np.isclose(np.linalg.norm(v), 1.0)
            assert np.allclose(W @ v, 0, atol=1e-10) and np.allclose(style[g] @ v, 0, atol=1e-10)
        assert out["gap"][g].shape == (3,) and (out["gap"][g] > 0).all()
    assert np.allclose(out["reasoning"][0], np.eye(12)[2])
    for g in (0, 1):
        assert out["gap_steer_free"][g].shape == out["gap_raw"][g].shape == (3,)
    assert out["random"].shape == (3, 12) and np.allclose(out["random"] @ W.T, 0, atol=1e-10)
    # the steered gap in group 1 (fit on prompts < 105) grows with distance, as the fixture's tag does
    assert out["gap"][1][0] < out["gap"][1][2]


def test_routing_free_vectors_keep_what_the_clean_up_removes():
    """raw keeps the erased, style and router parts; steer_free is erased and style-free but keeps the router part."""
    d = 6
    diff = np.array([3.0, 0.0, 2.0, 4.0, 1.0, 0.0])  # 0 tag, 2 router, 3 style, 4 perceived role
    S, N = np.tile(diff, (4, 1, 1)) * 10, np.full((4, 1), 10.0)
    groups = {p: p % 2 for p in range(4)}
    erase_role = lambda v: np.asarray(v) * np.array([1, 1, 1, 1, 0, 1.0])  # noqa: E731
    out = b.build_vectors(S, N, list(range(4)), groups, {0: erase_role, 1: erase_role}, {g: np.eye(d)[3:4] for g in (0, 1)},
                          np.eye(d)[2:3], np.eye(d)[1], n_random=2, random_seed=0, shuffle_seed=1)
    assert np.allclose(out["raw"][0], diff / np.linalg.norm(diff))
    assert np.allclose(out["gap_raw"][0], np.linalg.norm(diff))      # strength 1 adds the whole mean difference
    assert np.allclose(out["steer_free"][0], np.array([3, 0, 2, 0, 0, 0]) / np.sqrt(13))
    assert np.allclose(out["gap_steer_free"][0], np.sqrt(13))
    assert np.allclose(out["steer"][0], np.eye(d)[0])


def test_folded_probe_reads_raw_activations_like_eraser_then_standardized_probe():
    rng = np.random.default_rng(3)
    d = 7
    A, cvec = rng.normal(size=(d, d)), rng.normal(size=d)
    erase = lambda a: np.asarray(a) @ A.T + cvec  # noqa: E731
    mu, sd = rng.normal(size=d), rng.random(d) + 0.5
    w, b0 = rng.normal(size=d), 0.3
    x = rng.normal(size=(20, d))
    w_eff, b_eff = b.fold_probe(w, b0, mu, sd, erase, d)
    assert np.allclose(x @ w_eff + b_eff, ((erase(x) - mu) / sd) @ w + b0)


def test_diff_sums_skips_unlisted_prompts_and_keeps_row_alignment():
    x, m = _tagpairs()
    listed = [101, 107]
    S, N = b.diff_sums(x, m, listed, EDGES)  # full x and meta: rows of other prompts must be skipped, not misread
    S_all, N_all = b.diff_sums(x, m, sorted(m["idx"].unique()), EDGES)
    assert np.allclose(S, S_all[[1, 7]]) and np.allclose(N, N_all[[1, 7]])


def test_balanced_shuffle_is_noise_where_independent_flips_leak_the_tag_direction():
    """With prompts that agree closely (as Stage 2's forgeries do), a coin-flip shuffle leaves an excess of one label
    and its mean points along +-v; flipping exactly half the per-prompt means, then projecting off v, does not."""
    rng = np.random.default_rng(5)
    n, d = 41, 60
    v = np.zeros(d)
    v[0] = 5.0
    S = (v + 0.3 * rng.normal(size=(n, d)))[:, None, :] * 10   # one bin, 10 pairs per prompt
    N = np.full((n, 1), 10.0)
    prompts = list(range(n))
    groups = {p: p % 2 for p in prompts}
    W = np.eye(d)[50:52]
    style = {0: np.eye(d)[55:56], 1: np.eye(d)[56:57]}
    lin = {0: lambda x: np.asarray(x), 1: lambda x: np.asarray(x)}
    out = b.build_vectors(S, N, prompts, groups, lin, style, W, np.eye(d)[1], n_random=2, random_seed=0,
                          shuffle_seed=11)
    for g in (0, 1):
        u = out["shuffle_balanced"][g]
        assert abs(u @ out["steer"][g]) < 1e-10
        assert np.allclose(W @ u, 0, atol=1e-10) and np.allclose(style[g] @ u, 0, atol=1e-10)
    assert max(abs(out["shuffle"][g] @ out["steer"][g]) for g in (0, 1)) > 0.5


def test_balanced_signs_flip_exactly_half():
    s = b.c.balanced_signs(11, seed=3)
    assert (s == -1).sum() == 5 and (s == 1).sum() == 6
    assert np.array_equal(s, b.c.balanced_signs(11, seed=3))
