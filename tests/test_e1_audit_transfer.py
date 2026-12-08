"""Fixture tests for scripts/e1_audit_transfer.py (issue #5, check 5c): residual probes scored across text types."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_dir = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_dir))
import e1_audit_transfer as tr  # noqa: E402
import e1_core as core  # noqa: E402


def _cfg():
    cfg = copy.deepcopy(core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml"))
    cfg["residual_probes"]["linear"]["C_grid"] = [0.01, 1.0]
    cfg["residual_probes"]["mlp"].update({"hidden": [8], "weight_decay_grid": [1e-3], "max_epochs": 3})
    cfg["control"]["n_permutations"] = 3
    cfg["bootstrap"]["n"] = 200
    return cfg


def _set(name, rng, tag_axis, shift=0.0, n_sources=64, n_tok=8, d=5):
    """User/think pairs per (source, distance); think adds 1.5 on tag_axis; `shift` moves the whole set on axis 0."""
    rows, xs = [], []
    folds = np.array(["train"] * (n_sources // 2) + ["dev"] * (n_sources // 4) + ["test"] * (n_sources - 3 * (n_sources // 4)))
    for s in range(n_sources):
        base = rng.normal(size=(n_tok, d))
        base[:, 0] += shift
        for c in ("user", "think"):
            x = base + 0.3 * rng.normal(size=(n_tok, d))
            if c == "think":
                x[:, tag_axis] += 1.5
            xs.append(x)
            rows.append(pd.DataFrame({"source_id": f"{name}{s}", "copy": c, "distance": np.arange(n_tok),
                                      "fold": folds[s]}))
    return pd.concat(rows, ignore_index=True), np.concatenate(xs).astype(np.float32)


def test_shared_direction_transfers_on_pair_accuracy_even_when_rows_fall_to_chance():
    rng = np.random.default_rng(0)
    ma, xa = _set("a", rng, tag_axis=0)
    mb, xb = _set("b", rng, tag_axis=0, shift=8.0)
    out = tr.transfer_cells("linear", (xa, ma), {"a": (xa, ma), "b": (xb, mb)}, _cfg(), seed=0)
    assert out["b"]["pair"]["real"]["ci_lo"] > 0.9
    assert out["b"]["pair"]["beats_control"]
    assert out["b"]["row"]["real"]["acc"] < 0.7  # the shift pushes every row to one side of the threshold
    assert out["a"]["pair"]["real"]["ci_lo"] > 0.9


def test_direction_only_in_the_source_does_not_transfer():
    rng = np.random.default_rng(1)
    ma, xa = _set("a", rng, tag_axis=0)
    mb, xb = _set("b", rng, tag_axis=1)
    out = tr.transfer_cells("linear", (xa, ma), {"b": (xb, mb)}, _cfg(), seed=0)
    assert not out["b"]["pair"]["beats_control"]
    assert out["b"]["pair"]["real"]["ci_lo"] < 0.5 < out["b"]["pair"]["real"]["ci_hi"] + 0.05


def test_control_reads_about_chance_and_its_interval_spans_permutations():
    rng = np.random.default_rng(2)
    ma, xa = _set("a", rng, tag_axis=0)
    cfg = _cfg()
    cfg["control"]["n_permutations"] = 10
    out = tr.transfer_cells("linear", (xa, ma), {"a": (xa, ma)}, cfg, seed=0)
    c = out["a"]["pair"]["control"]
    assert abs(c["acc"] - 0.5) < 0.15
    assert c["ci_lo"] <= min(c["per_permutation"]) + 0.05 and c["ci_hi"] >= max(c["per_permutation"]) - 0.05


def test_balanced_swap_flips_exactly_half_of_the_sources():
    sources = np.repeat([f"s{i}" for i in range(10)], 4)
    copies = np.tile(["user", "think", "user", "think"], 10)
    for seed in range(5):
        y = tr.balanced_swap_labels(sources, copies, np.random.default_rng(seed))
        flipped = pd.Series(y != core.copy_labels(copies)).groupby(sources).agg(["all", "any"])
        assert (flipped["all"] == flipped["any"]).all()  # a source's pairs flip together
        assert flipped["all"].sum() == 5


def test_test_rows_never_enter_fitting_or_selection():
    rng = np.random.default_rng(3)
    ma, xa = _set("a", rng, tag_axis=0)
    probe = rng.normal(size=(20, xa.shape[1])).astype(np.float32)
    y, folds = core.copy_labels(ma["copy"]), ma["fold"].to_numpy()
    m1, z1, p1 = tr.fit_probe("linear", xa, y, folds, _cfg(), seed=0)
    xa2 = xa.copy()
    xa2[folds == "test"] = 1e3 * rng.normal(size=((folds == "test").sum(), xa.shape[1]))
    m2, z2, p2 = tr.fit_probe("linear", xa2, y, folds, _cfg(), seed=0)
    assert p1 == p2
    np.testing.assert_allclose(m1(z1(probe)), m2(z2(probe)), rtol=1e-4, atol=1e-4)


def test_mlp_exposes_a_margin_that_orders_pairs():
    rng = np.random.default_rng(4)
    ma, xa = _set("a", rng, tag_axis=0)
    cfg = _cfg()
    cfg["residual_probes"]["mlp"].update({"hidden": [16], "max_epochs": 40, "batch_size": 32})
    out = tr.transfer_cells("mlp", (xa, ma), {"a": (xa, ma)}, cfg, seed=0)
    assert out["a"]["pair"]["real"]["acc"] > 0.8


def test_ties_count_half():
    meta = pd.DataFrame({"source_id": ["s", "s"], "copy": ["user", "think"], "distance": [0, 0]})
    ps = tr.pair_correct(np.array([1.0, 1.0]), meta)
    assert ps.loc["s", "sum"] == 0.5 and ps.loc["s", "count"] == 1
