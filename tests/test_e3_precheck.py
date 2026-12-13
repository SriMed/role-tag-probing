import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e3_precheck as pc  # noqa: E402


def _pairs(n_prompts=40, n_pos=20, gap=1.0, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    rows, xs = [], []
    for p in range(n_prompts):
        fold = "test" if p % 4 == 0 else ("dev" if p % 4 == 1 else "train")
        for dist in range(n_pos):
            base = rng.normal(size=dim)
            for copy, shift in (("user", gap / 2), ("think", -gap / 2)):
                x = base.copy()
                x[0] += shift
                xs.append(x)
                rows.append({"prompt": p, "distance": dist, "copy": copy, "fold": fold})
    return np.array(xs), pd.DataFrame(rows)


def test_paired_diffs_matches_user_minus_think():
    x, m = _pairs()
    d, km = pc.paired_diffs(x, m)
    assert len(d) == len(m) // 2
    assert np.allclose(d[:, 0], 1.0) and np.allclose(d[:, 1:], 0.0)
    assert set(km["fold"]) == {"train", "dev", "test"}


def test_gap_stats_reads_a_true_gap_and_not_a_null():
    x, m = _pairs(gap=1.0)
    st = pc.gap_stats(*pc.paired_diffs(x, m), x[(m["copy"] == "think").to_numpy()])
    assert st["test_rows_positive"] == 1.0 and st["gap_over_spread"] > 0.5
    rng = np.random.default_rng(1)
    x0 = rng.normal(size=x.shape)
    st0 = pc.gap_stats(*pc.paired_diffs(x0, m), x0)
    assert 0.35 < st0["test_rows_positive"] < 0.65


def test_power_is_alpha_like_at_no_drop_and_high_at_large_drop():
    nul = pc.simulate_power(0.7, 0.0, 294, 100, 3, 0.1, 0.0, 300, 0)
    big = pc.simulate_power(0.7, 0.4, 294, 100, 3, 0.1, 0.0, 300, 0)
    assert nul["vs_baseline"] < 0.1 and big["vs_every_random"] > 0.9
    assert big["vs_every_random"] <= big["vs_baseline"]


def test_null_sim_false_positive_rate_is_bounded():
    import e3_precheck_null as nl
    r = nl.simulate(0.0, 0.0, 0.0, 0.1, 20, 44, sims=300)
    assert r["mean"] < 0.12 and r["predict"] < 0.06 and r["rank"] < 0.12
    big = nl.simulate(0.4, 0.0, 0.0, 0.1, 20, 44, sims=200)
    assert big["mean"] > 0.9 and big["predict"] > 0.5
