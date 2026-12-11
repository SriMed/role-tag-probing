"""Fixture tests for scripts/e1_audit_style_r.py (issue #5, check 6r): a style gate with three disjoint prompt sets."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e1_audit_style as s6  # noqa: E402
import e1_audit_style_r as r  # noqa: E402
import e1_core as core  # noqa: E402


def _cfg():
    cfg = copy.deepcopy(core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml"))
    cfg["residual_probes"]["linear"]["C_grid"] = [0.01, 1.0]
    cfg["control"]["n_permutations"] = 3
    cfg["bootstrap"]["n"] = 200
    return cfg


def _folds(n):
    return np.array(["train"] * (n // 2) + ["dev"] * (n // 4) + ["test"] * (n - 3 * (n // 4)))


def _style_data(rng, n=120, d=8, n_tok=10, spread=1.5):
    """Per source: styled and destyled rows. Style shifts axis 0 by 2 plus a source-specific shift on axes 1-3, so the
    mean style shift of the train sources differs from that of new sources and one LEACE direction leaks there."""
    rows, xs = [], []
    for s, f in zip(range(n), _folds(n)):
        mix = np.zeros(d)
        mix[0] = 2.0
        mix[1:4] = rng.normal(scale=spread, size=3)
        for st in ("styled", "destyled"):
            x = rng.normal(size=(n_tok, d))
            if st == "styled":
                x += mix
            xs.append(x)
            rows.append(pd.DataFrame({"source_id": str(s), "fold": f, "style": st, "y": int(st == "styled")},
                                     index=range(n_tok)))
    return np.concatenate(xs), pd.concat(rows, ignore_index=True)


def test_relabel_select_cross_validates_over_dev_sources_only():
    _, m = _style_data(np.random.default_rng(0), n=40)
    dev, src = m["fold"].to_numpy() == "dev", m["source_id"].to_numpy()
    tested = []
    for i in range(5):
        f = r.relabel_folds(m, "select", seed=0, fold_i=i)
        assert (f[~dev] == "drop").all()
        assert set(f[dev]) <= {"train", "dev", "test"} and "test" in set(f[dev])
        assert (pd.Series(f).groupby(src).nunique() == 1).all()
        tested += sorted(set(src[f == "test"]))
    assert sorted(tested) == sorted(set(src[dev]))  # every dev source is scored exactly once


def test_relabel_final_trains_on_dev_and_scores_on_test():
    _, m = _style_data(np.random.default_rng(0), n=40)
    f = r.relabel_folds(m, "final", seed=0)
    fold = m["fold"].to_numpy()
    assert (f[fold == "train"] == "drop").all()
    assert set(f[fold == "dev"]) == {"train", "dev"}
    assert (f[fold == "test"] == "test").all()
    assert (pd.Series(f).groupby(m["source_id"].to_numpy()).nunique() == 1).all()


def test_style_eraser_and_directions_can_be_fit_on_train_only():
    x, m = _style_data(np.random.default_rng(1), n=40)
    erase = s6.fit_style_eraser(x, m, fit_folds=("train",))
    e, tr, y = erase(x), (m["fold"] == "train").to_numpy(), m["y"].to_numpy()
    assert np.abs(e[tr & (y == 1)].mean(0) - e[tr & (y == 0)].mean(0)).max() < 1e-6
    a = s6.style_directions(x, m, 2, fit_folds=("train",))
    x2 = x.copy()
    x2[(m["fold"] != "train").to_numpy()] += 50.0  # changing non-train rows must not move the directions
    b = s6.style_directions(x2, m, 2, fit_folds=("train",))
    assert np.allclose(np.abs(a @ b.T), np.eye(2), atol=1e-8)


def test_choose_k_takes_smallest_k_at_or_below_control_upper_bound():
    cell = lambda acc, hi: {"real": {"acc": acc}, "control": {"ci_hi": hi}}  # noqa: E731
    cells = {0: cell(0.60, 0.52), 4: cell(0.53, 0.52), 16: cell(0.515, 0.52), 64: cell(0.50, 0.52)}
    assert r.choose_k(cells) == (16, False)
    assert r.choose_k({0: cell(0.6, 0.5), 8: cell(0.55, 0.5)}) == (8, True)
    # a pass that later k fail doesn't count: leftover style can be hidden until noisy directions go
    assert r.choose_k({0: cell(0.50, 0.52), 4: cell(0.56, 0.52), 8: cell(0.50, 0.52)}) == (8, False)


def test_random_directions_are_orthonormal_and_seeded():
    a, b = r.random_directions(10, 3, seed=5), r.random_directions(10, 3, seed=5)
    assert np.allclose(a, b) and np.allclose(a @ a.T, np.eye(3), atol=1e-10)


def test_select_k_skips_a_pass_that_hides_leftover_style_and_final_gate_passes():
    # k=0 passes only because the noisy per-prompt style spread hides a small leftover shift from the LEACE fit;
    # removing 4 style directions exposes it, removing all 8 clears it
    cfg, x, m = _cfg(), *_style_data(np.random.default_rng(2), n=160, spread=1.0)
    out = r.select_k(x, m, (0, 4, 8), cfg, seed=0)
    assert out["cells"][4]["beats_control"]
    assert out["k"] == 8 and not out["partial"]
    gate = r.final_gate(out["erase"](x).astype(np.float32), m, cfg, seed=0)
    assert not gate["beats_control"]
