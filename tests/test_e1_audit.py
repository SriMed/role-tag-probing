"""Fixture tests for scripts/e1_audit_directions.py (issue #5, check 5a): tag and style effects along a direction."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_dir = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_dir))
_spec = importlib.util.spec_from_file_location("e1_audit_directions", _dir / "e1_audit_directions.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def _set(name, n_sources, n_tok, rng, style, tag_axes, style_axes, d=4):
    """Rows for user and think copies; think adds 1 on tag_axes, and the set adds `style` on style_axes."""
    rows, xs = [], []
    for s in range(n_sources):
        base = rng.normal(size=(n_tok, d))
        base[:, style_axes] += style
        for c in ("user", "think"):
            x = base + 0.5 * rng.normal(size=(n_tok, d))
            if c == "think":
                x[:, tag_axes] += 1.0
            xs.append(x)
            rows.append(pd.DataFrame({"source_id": f"{name}{s}", "copy": c, "distance": np.arange(n_tok)}))
    return pd.concat(rows, ignore_index=True), np.concatenate(xs)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    # axis 0: tag only; axis 1: style only; axis 2: both; axis 3: neither
    mc, xc = _set("c", 40, 30, rng, style=1.5, tag_axes=[0, 2], style_axes=[1, 2])
    mn, xn = _set("n", 40, 30, rng, style=0.0, tag_axes=[0, 2], style_axes=[1, 2])
    return mc, xc, mn, xn


def _eff(data, axis):
    mc, xc, mn, xn = data
    return audit.direction_effects(xc[:, axis], mc, xn[:, axis], mn, n_boot=300, seed=0)


def test_tag_only_axis_moves_with_tag_not_style(data):
    e = _eff(data, 0)
    assert e["T_conf"]["lo"] > 0.5 and e["T_neut"]["lo"] > 0.5
    assert e["S"]["lo"] < 0 < e["S"]["hi"]


def test_style_only_axis_moves_with_style_not_tag(data):
    e = _eff(data, 1)
    assert e["S"]["lo"] > 0.5
    assert e["T_conf"]["lo"] < 0 < e["T_conf"]["hi"]


def test_selectivity_orders_tag_only_above_mixed_above_style_only(data):
    s0, s2, s1 = (_eff(data, a)["sigma"] for a in (0, 2, 1))
    assert s0["lo"] > s2["hi"] and s2["lo"] > s1["hi"]


def test_classification_follows_the_preregistered_rule(data):
    ref = _eff(data, 2)  # mixed axis plays the perceived-role reference
    assert audit.classify(_eff(data, 0), ref) == "tag-only"
    assert audit.classify(_eff(data, 1), ref) == "not more tag-specific than r"


def test_unpaired_rows_are_rejected(data):
    mc, xc, mn, xn = data
    with pytest.raises(ValueError, match="pair"):
        audit.direction_effects(xc[1:, 0], mc.iloc[1:].reset_index(drop=True), xn[:, 0], mn, n_boot=10, seed=0)
