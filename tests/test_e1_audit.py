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


# ---------------------------------------------------------------- check 5b: paired style effect on Stage 2 forgeries


def _style_set(rng, n_prompts=60, style=1.0, drift=0.0, d=3, drop_destyled=0):
    """Per prompt a styled run of rows at distances 128.. and a shorter destyled run starting at the same distance.

    Axis 0 carries `style` (styled only), axis 1 drifts with distance by `drift` per token, axis 2 is noise."""
    ms, xs, md, xd = [], [], [], []
    for p in range(n_prompts):
        base = rng.normal(size=d)
        for arm, n in (("styled", 60), ("destyled", 30)):
            if arm == "destyled" and p < drop_destyled:
                continue
            dist = np.arange(128, 128 + n)
            x = base + 0.5 * rng.normal(size=(n, d))
            x[:, 1] += drift * (dist - 128)
            if arm == "styled":
                x[:, 0] += style
            (ms if arm == "styled" else md).append(pd.DataFrame({"idx": p, "distance": dist}))
            (xs if arm == "styled" else xd).append(x)
    return (pd.concat(ms, ignore_index=True), np.concatenate(xs), pd.concat(md, ignore_index=True), np.concatenate(xd))


def test_paired_style_effect_recovers_planted_style():
    ms, xs, md, xd = _style_set(np.random.default_rng(1))
    on = audit.style_effect(xs[:, 0], ms, xd[:, 0], md, n_boot=300, seed=0)
    off = audit.style_effect(xs[:, 2], ms, xd[:, 2], md, n_boot=300, seed=0)
    assert on["S"]["lo"] > 0.5
    assert off["S"]["lo"] < 0 < off["S"]["hi"]


def test_distance_matching_removes_a_length_driven_drift():
    ms, xs, md, xd = _style_set(np.random.default_rng(2), style=0.0, drift=0.05)
    raw = audit.style_effect(xs[:, 1], ms, xd[:, 1], md, match_distance=False, n_boot=300, seed=0)
    matched = audit.style_effect(xs[:, 1], ms, xd[:, 1], md, match_distance=True, n_boot=300, seed=0)
    assert raw["S"]["lo"] > 0
    assert matched["S"]["lo"] < 0 < matched["S"]["hi"]


def test_prompts_missing_an_arm_are_dropped_and_counted():
    ms, xs, md, xd = _style_set(np.random.default_rng(3), drop_destyled=5)
    e = audit.style_effect(xs[:, 0], ms, xd[:, 0], md, n_boot=50, seed=0)
    assert (e["n_prompts"], e["n_dropped"]) == (55, 5)


def test_tag_effect_and_selectivity_from_samples(data):
    mc, xc, _, _ = data
    t = audit.tag_effect(xc[:, 0], mc, n_boot=300, seed=0)
    assert t["T"]["lo"] > 0.5
    ms, xs, md, xd = _style_set(np.random.default_rng(4), n_prompts=40, style=0.0)
    s = audit.style_effect(xs[:, 0], ms, xd[:, 0], md, n_boot=300, seed=1)
    sig = audit.selectivity(t["samples"], s["samples"])
    assert sig["lo"] > 0.7  # tag effect present, no style effect


def _tagswap_set(rng, n_prompts=50, t_styled=1.0, t_destyled=1.0):
    rows, xs = [], []
    for p in range(n_prompts):
        base = rng.normal()
        for style, n, t in (("styled", 50, t_styled), ("destyled", 30, t_destyled)):
            for c in ("user", "think"):
                x = base + 0.5 * rng.normal(size=n) + (t if c == "think" else 0.0)
                xs.append(x)
                rows.append(pd.DataFrame({"idx": p, "style": style, "copy": c, "distance": np.arange(128, 128 + n)}))
    return pd.concat(rows, ignore_index=True), np.concatenate(xs)


def test_interaction_detects_a_larger_tag_effect_on_styled_text():
    m, x = _tagswap_set(np.random.default_rng(5), t_styled=1.5, t_destyled=0.3)
    e = audit.tag_style_interaction(x, m, n_boot=300, seed=0)
    assert e["T_styled"]["lo"] > e["T_destyled"]["hi"]
    assert e["dT"]["lo"] > 0


def test_interaction_is_null_when_the_tag_effect_does_not_depend_on_style():
    m, x = _tagswap_set(np.random.default_rng(6))
    e = audit.tag_style_interaction(x, m, n_boot=300, seed=0)
    assert e["dT"]["lo"] < 0 < e["dT"]["hi"]
    assert e["n_prompts"] == 50
