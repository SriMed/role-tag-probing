"""Fixture tests for scripts/e1_audit_style_dose.py (issue #5, check 6d): tag readout across style-erasure strengths."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e1_audit_style_dose as d  # noqa: E402
import e1_audit_style_r as r  # noqa: E402


def _folds(n):
    return np.array(["train"] * (n // 2) + ["dev"] * (n // 4) + ["test"] * (n - 3 * (n // 4)))


def _style(rng, n=40, dim=6, n_tok=10):
    rows, xs = [], []
    for s, f in zip(range(n), _folds(n)):
        for st in ("styled", "destyled"):
            x = rng.normal(size=(n_tok, dim))
            if st == "styled":
                x[:, 0] += 3.0
            xs.append(x)
            rows.append(pd.DataFrame({"source_id": str(s), "fold": f, "style": st, "y": int(st == "styled")}, index=range(n_tok)))
    return np.concatenate(xs), pd.concat(rows, ignore_index=True)


def test_dose_zero_is_identity_and_one_is_the_eraser():
    x, m = _style(np.random.default_rng(0))
    full = r.style_eraser(x, m, 0)
    assert np.allclose(d.dose_eraser(full, 0.0)(x), x)
    assert np.allclose(d.dose_eraser(full, 1.0)(x), full(x))


def test_gap_fraction_falls_linearly_with_dose_on_fit_rows():
    x, m = _style(np.random.default_rng(1))
    full = r.style_eraser(x, m, 0)
    fr = [d.gap_fraction(d.dose_eraser(full, a)(x), x, m, folds=("train",)) for a in (0.0, 0.5, 1.0)]
    assert np.allclose(fr, [1.0, 0.5, 0.0], atol=1e-6)


def test_gap_fraction_on_new_prompts_is_small_but_not_zero():
    x, m = _style(np.random.default_rng(2))
    full = r.style_eraser(x, m, 0)
    f = d.gap_fraction(full(x), x, m, folds=("dev",))
    assert 0.0 < f < 0.3
