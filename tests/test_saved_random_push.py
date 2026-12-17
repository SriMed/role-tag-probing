"""Fixture tests for scripts/saved_random_push.py (ADR 0007, check C)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import saved_random_push as c  # noqa: E402


def test_difference_is_paired_by_prompt_and_skips_missing_grades():
    a = pd.DataFrame({0: [1.0, 1.0, np.nan], 1: [1.0, 0.0, np.nan]}, index=[1, 2, 3])
    b = pd.DataFrame({"x": [0.0, 1.0], "y": [np.nan, 1.0]}, index=[2, 1])
    d = c.paired_diff(a, b, n_boot=50)
    assert d["n"] == 2 and d["diff"] == pytest.approx(0.25)  # prompt 1: 1 - 1; prompt 2: 0.5 - 0


def test_interval_covers_zero_without_an_effect_and_excludes_it_with_one():
    rng = np.random.default_rng(0)
    base = rng.random(300) < 0.5
    arm = lambda flip: pd.Series(np.where(rng.random(300) < flip, 1.0, base.astype(float)))  # noqa: E731
    un = pd.DataFrame({k: base.astype(float) for k in "abc"})
    assert c.paired_diff(pd.DataFrame({i: arm(0.3) for i in range(5)}), un, n_boot=500)["lo"] > 0
    noise = pd.DataFrame({i: rng.random(300) < 0.5 for i in range(5)}).astype(float)
    d = c.paired_diff(noise, pd.DataFrame({k: rng.random(300) < 0.5 for k in "abc"}).astype(float), n_boot=500)
    assert d["lo"] < 0 < d["hi"]
