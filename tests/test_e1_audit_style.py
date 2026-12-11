"""Fixture tests for scripts/e1_audit_style.py (issue #5, check 6): erase by style, then re-read the tag."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e1_audit_style as s6  # noqa: E402
import e1_core as core  # noqa: E402


def _cfg():
    cfg = copy.deepcopy(core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml"))
    cfg["residual_probes"]["linear"]["C_grid"] = [0.01, 1.0]
    cfg["control"]["n_permutations"] = 3
    cfg["bootstrap"]["n"] = 200
    return cfg


def _folds(n):
    return np.array(["train"] * (n // 2) + ["dev"] * (n // 4) + ["test"] * (n - 3 * (n // 4)))


def _tagswap_meta(n_prompts=4, dist=np.arange(120, 140)):
    rows = []
    for i, split in zip(range(n_prompts), _folds(n_prompts)):
        for style in ("styled", "destyled"):
            for c in ("user", "think"):
                rows.append(pd.DataFrame({"idx": i, "style": style, "copy": c, "split": split, "distance": dist}))
    return pd.concat(rows, ignore_index=True)


def test_user_style_set_keeps_user_copies_in_region_with_style_labels():
    meta = _tagswap_meta()
    x = np.arange(len(meta) * 2, dtype=np.float32).reshape(len(meta), 2)
    xs, m = s6.user_style_set(meta, x, (128, 1023))
    keep = ((meta["copy"] == "user") & (meta["distance"] >= 128)).to_numpy()
    np.testing.assert_array_equal(xs, x[keep])
    assert (m["copy"] == "user").all() and len(m) == keep.sum()
    assert set(m.columns) >= {"source_id", "fold", "style", "y"}
    assert (m["y"] == (m["style"] == "styled").astype(int)).all()
    assert dict(zip(m["source_id"], m["fold"])) == {"0": "train", "1": "train", "2": "dev", "3": "test"}


def _style_data(rng, n=40, d=6, n_tok=10):
    """Per source: styled and destyled rows; style shifts axes 0 and 1 by a source-specific mix."""
    rows, xs = [], []
    for s, f in zip(range(n), _folds(n)):
        mix = rng.normal(size=2)
        for st in ("styled", "destyled"):
            x = rng.normal(size=(n_tok, d))
            if st == "styled":
                x[:, :2] += 2.0 + mix
            xs.append(x)
            rows.append(pd.DataFrame({"source_id": str(s), "fold": f, "style": st, "y": int(st == "styled")},
                                     index=range(n_tok)))
    return np.concatenate(xs), pd.concat(rows, ignore_index=True)


def test_style_eraser_equalizes_style_means_on_fit_rows():
    x, m = _style_data(np.random.default_rng(0))
    erase = s6.fit_style_eraser(x, m)
    e = erase(x)
    fit = m["fold"].isin(["train", "dev"]).to_numpy()
    gap = e[fit & (m["y"] == 1).to_numpy()].mean(0) - e[fit & (m["y"] == 0).to_numpy()].mean(0)
    assert np.abs(gap).max() < 1e-6


def test_style_directions_span_the_style_subspace_and_ignore_test_sources():
    rng = np.random.default_rng(1)
    x, m = _style_data(rng, n_tok=50)
    test = (m["fold"] == "test").to_numpy()
    x[test & (m["y"] == 1).to_numpy(), 5] += 50.0  # a test-only "style" axis must not be picked
    v = s6.style_directions(x, m, k=2)
    assert v.shape == (2, x.shape[1])
    np.testing.assert_allclose(v @ v.T, np.eye(2), atol=1e-8)
    assert np.abs(v[:, 2:]).max() < 0.2  # both directions lie in the axes style moves (0, 1)


def test_project_out_and_compose():
    v = np.array([[1.0, 0.0, 0.0]])
    drop = s6.project_out(v)
    x = np.array([[3.0, 2.0, 1.0]])
    np.testing.assert_allclose(drop(x), [[0.0, 2.0, 1.0]])
    add = lambda a: a + 1.0  # noqa: E731
    np.testing.assert_allclose(s6.compose(add, drop)(x), [[0.0, 3.0, 2.0]])  # first add, then drop


def _conflict(rng, tag_axis, n=48, n_tok=8, d=6):
    rows, xs = [], []
    for s, f in zip(range(n), _folds(n)):
        base = rng.normal(size=(n_tok, d))
        for c in ("user", "think"):
            x = base + 0.3 * rng.normal(size=(n_tok, d))
            if c == "think":
                x[:, tag_axis] += 1.5
            xs.append(x)
            rows.append(pd.DataFrame({"source_id": f"c{s}", "copy": c, "distance": np.arange(n_tok), "fold": f}))
    return np.concatenate(xs).astype(np.float32), pd.concat(rows, ignore_index=True)


def _fixed_style(rng, n=40, d=6, n_tok=10, n_destyled=None):
    """Style moves only axis 0. Destyled texts are shorter when n_destyled < n_tok, as in Stage 2."""
    rows, xs = [], []
    for s, f in zip(range(n), _folds(n)):
        for st in ("styled", "destyled"):
            n_tok_st = n_tok if st == "styled" or n_destyled is None else n_destyled
            x = rng.normal(size=(n_tok_st, d))
            if st == "styled":
                x[:, 0] += 3.0
            xs.append(x)
            rows.append(pd.DataFrame({"source_id": str(s), "fold": f, "style": st, "y": int(st == "styled")},
                                     index=range(n_tok_st)))
    return np.concatenate(xs), pd.concat(rows, ignore_index=True)


def test_balance_styles_keeps_equal_rows_per_prompt():
    _, m = _fixed_style(np.random.default_rng(4), n_destyled=6)
    keep = s6.balance_styles(m, np.random.default_rng(0))
    counts = m[keep].groupby(["source_id", "y"]).size().unstack()
    assert (counts[0] == 6).all() and (counts[1] == 6).all()


def test_style_gate_is_not_fooled_by_more_styled_rows():
    # After erasure nothing separates the styles, but 10 styled vs 5 destyled rows per prompt lets an
    # always-"styled" probe score 0.67 while the label-swap control sits near 0.5.
    rng, cfg = np.random.default_rng(5), _cfg()
    xs, ms = _fixed_style(rng, n_destyled=5)
    erase = s6.fit_style_eraser(xs, ms)
    assert not s6.style_gate(erase(xs).astype(np.float32), ms, cfg)["beats_control"]


def test_tag_on_the_style_axis_is_erased_and_tag_off_it_survives():
    rng, cfg = np.random.default_rng(2), _cfg()
    xs, ms = _fixed_style(rng)
    erase = s6.fit_style_eraser(xs, ms)
    for tag_axis, survives in ((0, False), (3, True)):
        x, m = _conflict(rng, tag_axis)
        cell = s6.tag_cell("linear", erase(x).astype(np.float32), m, cfg)
        assert cell["beats_control"] is survives, (tag_axis, cell["real"], cell["control"])


def test_style_gate_passes_after_erasure_and_fails_before():
    rng, cfg = np.random.default_rng(3), _cfg()
    xs, ms = _fixed_style(rng)
    assert s6.style_gate(xs.astype(np.float32), ms, cfg)["beats_control"]
    erase = s6.fit_style_eraser(xs, ms)
    assert not s6.style_gate(erase(xs).astype(np.float32), ms, cfg)["beats_control"]


def test_forgery_style_set_takes_styled_and_gemini_destyled_rows_for_shared_prompts():
    def meta(styles, idxs):
        return pd.concat([pd.DataFrame({"idx": i, "style": st, "split": sp, "distance": np.arange(126, 131)})
                          for i, sp in idxs for st in styles], ignore_index=True)
    ms = meta(("styled", "destyled"), [(0, "train"), (1, "test"), (9, "dev")])  # GLM-destyled rows must be dropped
    md = meta(("destyled",), [(0, "train"), (1, "test"), (5, "train")])
    xs = np.arange(len(ms), dtype=np.float32)[:, None] * np.ones((1, 3), np.float32)
    xd = 1000 + np.arange(len(md), dtype=np.float32)[:, None] * np.ones((1, 3), np.float32)
    x, m = s6.forgery_style_set(ms, xs, md, xd, (128, 1023))
    assert set(m["source_id"]) == {"0", "1"} and (m["distance"] >= 128).all()
    assert len(m) == 2 * 2 * 3  # 2 shared prompts x 2 styles x 3 distances
    assert (m["y"] == (m["style"] == "styled").astype(int)).all()
    assert (x[m["y"].to_numpy() == 0] >= 1000).all() and (x[m["y"].to_numpy() == 1] < 1000).all()
    assert dict(zip(m["source_id"], m["fold"])) == {"0": "train", "1": "test"}


def test_e1_grid_acc_reads_the_leace_cell(tmp_path):
    p = tmp_path / "results.jsonl"
    p.write_text('{"key": "conflict/L8/leace/primary (>=128)/linear", "real": {"acc": 0.7, "ci_lo": 0.6, "ci_hi": 0.8}}\n'
                 '{"key": "conflict/L8/none/primary (>=128)/linear", "real": {"acc": 0.9}}\n')
    assert s6.e1_grid_acc(p, 8, "linear")["acc"] == 0.7
    assert s6.e1_grid_acc(p, 12, "linear") is None
