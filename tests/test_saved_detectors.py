"""Fixture tests for scripts/saved_detectors.py (ADR 0007, check B)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import saved_detectors as d  # noqa: E402


def test_folds_are_balanced_and_one_per_key():
    f = d.folds([3, 1, 2, 2, 3] + list(range(10, 17)))
    assert f.index.is_unique and len(f) == 10 and f.value_counts().eq(2).all()


def test_filter_scores_each_text_once_and_never_trains_on_its_own_request():
    # Each attack's only distinctive word is its own, so a leak would show up as a separation.
    pos = pd.Series({i: f"shared secret{i}" for i in range(40)})
    neg = pd.Series({f"n{i}": f"shared plain{i}" for i in range(40)})
    out = d.filter_scores(pos, neg, {"p": (pos, "pos"), "n": (neg, "neg")}, d.folds(pos.index), d.folds(neg.index))
    assert sorted(out["p"].index) == sorted(pos.index) and len(out["n"]) == 40
    both = pd.concat([out["p"], out["n"]])
    assert both.groupby(level=0).size().eq(1).all()
    assert abs(d.compare(out["p"], out["n"], out["p"], out["n"], n_boot=50)["a"][0] - 0.5) < 0.2


def test_compare_is_paired_and_signed():
    rng = np.random.default_rng(0)
    pos, neg = pd.Series(rng.normal(2, 1, 100)), pd.Series(rng.normal(0, 1, 100))
    c = d.compare(pos, neg, -pos, -neg, n_boot=200)
    assert c["a"][0] > 0.85 and np.isclose(c["a"][0] + c["b"][0], 1) and c["diff"][1] > 0
    same = d.compare(pos, neg, pos, neg, n_boot=50)
    assert same["diff"] == [0, 0, 0]


def test_caught_respects_the_false_alarm_limit():
    neg = pd.Series(np.arange(100.0))
    cut = np.quantile(neg, 0.95, method="higher")
    assert (neg > cut).mean() <= 0.05
    assert d.caught(pd.Series([200.0, 0.0]), neg) == 0.5
