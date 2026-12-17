"""Fixture tests for scripts/saved_role_readings.py (ADR 0007, check A)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import saved_role_readings as s  # noqa: E402


def test_auroc_orientation_and_ties():
    assert s.auroc([1, 2, 3, 4], [0, 0, 1, 1]) == 1.0
    assert s.auroc([4, 3, 2, 1], [0, 0, 1, 1]) == 0.0
    assert s.auroc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5


def test_cell_aligns_prompts_by_index_and_drops_missing():
    score = pd.Series([3.0, 1.0, 2.0, 9.0], index=[30, 10, 20, 99])
    y = pd.Series([False, False, True], index=[10, 20, 30])
    c = s.auroc_cell(score, y, n_boot=50)
    assert c["auroc"] == 1.0 and (c["pos"], c["neg"]) == (1, 2)


def test_cell_recovers_a_planted_link_and_stays_null_without_one():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.random(400) < 0.7)
    linked = s.auroc_cell(pd.Series(rng.normal(size=400) + y), y, n_boot=300)
    null = s.auroc_cell(pd.Series(rng.normal(size=400)), y, n_boot=300)
    assert linked["lo"] > 0.6 and linked["p"] < 0.001
    assert null["lo"] < 0.5 < null["hi"]


def test_holm_matches_hand_calculation_in_input_order():
    np.testing.assert_allclose(s.holm([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])


def test_cotness_is_the_softmax_probability_of_the_cot_class():
    p = s.cotness(np.array([[2.0, 0.0], [1000.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros(2), cot=1)
    np.testing.assert_allclose(p, [np.exp(2) / (1 + np.exp(2)), 1.0])


def test_gap_is_think_minus_user_at_the_same_distance():
    meta = pd.DataFrame({"idx": [1, 1, 1, 1], "distance": [128, 129, 129, 128],
                         "copy": ["user", "user", "think", "think"]})
    gap = s.tag_gap_rows([1.0, 2.0, 5.0, 2.0], meta)
    assert gap.loc[(1, 128)] == 1.0 and gap.loc[(1, 129)] == 3.0
    with pytest.raises(ValueError):
        s.tag_gap_rows([1.0, 2.0, 5.0], meta.iloc[:3])


def test_split_half_is_high_for_stable_prompts_and_low_for_noise():
    rng = np.random.default_rng(1)
    ix = pd.MultiIndex.from_product([range(200), range(30)], names=["idx", "distance"])
    noise = pd.Series(rng.normal(size=len(ix)), index=ix)
    stable = noise + np.repeat(rng.normal(size=200), 30)
    assert s.split_half(stable) > 0.9 and abs(s.split_half(noise)) < 0.3
