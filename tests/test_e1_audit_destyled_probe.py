"""Item 8: cross-fitted residual probes on destyled forgery pairs."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e1_audit_destyled_probe as dp  # noqa: E402
import e1_core as core  # noqa: E402


def _cfg():
    cfg = copy.deepcopy(core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml"))
    cfg["residual_probes"]["linear"]["C_grid"] = [0.01, 1.0]
    cfg["control"]["n_permutations"] = 3
    cfg["bootstrap"]["n"] = 200
    return cfg


def _pairs(n_src=50, n_tok=4, d=6, signal=1.5, seed=0):
    rng = np.random.default_rng(seed)
    rows, xs = [], []
    for s in range(n_src):
        base = rng.normal(0, 1, d)
        for t in range(n_tok):
            noise = rng.normal(0, 1, d)
            for c in ("user", "think"):
                v = base + noise + rng.normal(0, 0.3, d)
                v[0] += signal if c == "think" else -signal
                xs.append(v)
                rows.append({"source_id": str(s), "distance": 130 + t, "copy": c})
    return np.array(xs, dtype=np.float32), pd.DataFrame(rows)


def test_groups_are_balanced_and_deterministic():
    ids = [str(i) for i in range(23)]
    g = dp.crossfit_groups(ids, 5, seed=1)
    assert sorted(set(g.values())) == [0, 1, 2, 3, 4]
    sizes = np.bincount(list(g.values()))
    assert sizes.max() - sizes.min() <= 1
    assert g == dp.crossfit_groups(ids, 5, seed=1)


def test_fold_labels_put_one_group_in_test_one_in_dev():
    groups = np.array([0, 1, 2, 3, 4, 0, 1])
    f = dp.fold_labels(groups, test_group=2, n_groups=5)
    assert list(f) == ["train", "train", "test", "dev", "train", "train", "train"]


def test_every_source_is_scored_once_and_a_planted_tag_beats_control():
    x, m = _pairs()
    groups = dp.crossfit_groups(m["source_id"].unique(), 5, seed=0)
    out = dp.crossfit_cell("linear", x, m, lambda g, x_: x_, groups, 5, _cfg(), seed=0)
    assert out["real"]["n_test_sources"] == m["source_id"].nunique()
    assert out["beats_control"] and out["real"]["acc"] > 0.8


def test_no_tag_signal_does_not_beat_control():
    x, m = _pairs(signal=0.0)
    groups = dp.crossfit_groups(m["source_id"].unique(), 5, seed=0)
    out = dp.crossfit_cell("linear", x, m, lambda g, x_: x_, groups, 5, _cfg(), seed=0)
    assert not out["beats_control"]


def test_target_scored_with_the_erasers_group_assignment():
    """Rows of group g are scored only in round g, the round whose eraser excluded them."""
    x, m = _pairs(n_src=20)
    groups = dp.crossfit_groups([str(i) for i in range(30)], 5, seed=3)  # a superset, as in main
    marks = {}

    def erase_for(g, x_):
        marks[g] = True
        out = x_.copy()
        rows = m["source_id"].map(groups).to_numpy() == g
        out[rows, 0] += 100.0  # only group g's own rows carry the mark in round g
        return out

    out = dp.crossfit_cell("linear", x, m, erase_for, groups, 5, _cfg(), seed=0)
    assert sorted(marks) == [0, 1, 2, 3, 4]
    assert out["real"]["n_test_sources"] == 20


def test_target_source_without_group_is_rejected():
    x, m = _pairs(n_src=6)
    import pytest
    with pytest.raises(ValueError):
        dp.crossfit_cell("linear", x, m, lambda g, x_: x_, {"0": 0}, 5, _cfg(), seed=0)


def test_style_fit_rows_exclude_the_test_group():
    sm = pd.DataFrame({"source_id": ["1", "2", "3", "1"], "fold": ["train", "dev", "test", "train"]})
    groups = {"1": 0, "2": 1, "3": 2}
    f = dp.style_fit_folds(sm, groups, test_group=0)
    assert list(f["fold"]) == ["drop", "train", "train", "drop"]
