"""Issue #8: leave-one-type-out generality of the tag signal (folds, distance matching, threshold reset, cells)."""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e1_core as core  # noqa: E402
import e1_generality as gen  # noqa: E402


def _cfg():
    cfg = copy.deepcopy(core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml"))
    cfg["residual_probes"]["linear"]["C_grid"] = [0.01, 1.0]
    cfg["control"]["n_permutations"] = 4
    cfg["bootstrap"]["n"] = 200
    return cfg


def _meta(types=("N", "R", "S", "D"), n_src=20, distances=range(128, 136), seed=0):
    """Pair rows for each type; folds split 60/20/20 by source; S and D share prompt ids and folds."""
    rng = np.random.default_rng(seed)
    rows = []
    folds = {}
    for t in types:
        key = "F" if t in ("S", "D") else t
        for s in range(n_src):
            pid = f"{key}{s}"
            if pid not in folds:
                folds[pid] = "train" if s < 0.6 * n_src else "dev" if s < 0.8 * n_src else "test"
            for d in distances:
                if rng.random() < 0.15:
                    continue
                for c in ("user", "think"):
                    rows.append({"type": t, "source_id": f"{t}:{pid}", "prompt": pid, "distance": d, "copy": c,
                                 "fold": folds[pid]})
    return pd.DataFrame(rows)


def _acts(m: pd.DataFrame, directions: dict, signal=1.5, type_shift=None, d=8, seed=0):
    """Activations with a tag signal along directions[type] and an optional per-type mean shift."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (len(m), d))
    sign = np.where(m["copy"] == "think", 1.0, -1.0)
    for t, v in directions.items():
        rows = (m["type"] == t).to_numpy()
        x[rows] += signal * sign[rows, None] * np.asarray(v, float)[None]
        if type_shift is not None:
            x[rows] += type_shift[t]
    return x.astype(np.float32)


# ---------------------------------------------------------------- folds


def test_loto_folds_keep_held_out_type_out_of_every_fit():
    m = _meta()
    f = gen.cell_folds(m, fit_types=("N", "R", "S"), score_type="D")
    fit = np.isin(f, ["train", "dev"])
    assert not (m["type"].to_numpy()[fit] == "D").any()
    assert (m["type"].to_numpy()[f == "test"] == "D").all()
    assert (m["fold"].to_numpy()[f == "test"] == "test").all()
    # no scored prompt (in any style) enters the fit
    assert not set(m["prompt"][fit]) & set(m["prompt"][f == "test"])


def test_loto_folds_never_fit_on_test_sources_of_fit_types():
    m = _meta()
    f = gen.cell_folds(m, fit_types=("N", "R", "S"), score_type="D")
    fit = np.isin(f, ["train", "dev"])
    assert (m["fold"].to_numpy()[fit] != "test").all()
    assert (f[(m["type"] != "D").to_numpy() & (m["fold"] == "test").to_numpy()] == "drop").all()


def test_in_type_and_pooled_folds():
    m = _meta()
    f = gen.cell_folds(m, fit_types=("R",), score_type="R")
    assert set(m["type"][f != "drop"]) == {"R"}
    f = gen.cell_folds(m, fit_types=gen.TYPES, score_type="N")
    assert set(m["type"][np.isin(f, ["train", "dev"])]) == set(gen.TYPES)
    assert set(m["type"][f == "test"]) == {"N"}


def test_cell_folds_reject_a_scored_type_whose_prompts_are_fit():
    m = _meta()
    m.loc[(m["type"] == "D") & (m["prompt"] == "F0"), "fold"] = "test"  # S copy of F0 stays train: a leak
    with pytest.raises(ValueError):
        gen.cell_folds(m, fit_types=("N", "R", "S"), score_type="D")


# ---------------------------------------------------------------- distance matching


def test_distance_matching_equalizes_pairs_per_bin_and_keeps_pairs_whole():
    m = _meta(n_src=30, distances=range(128, 204))
    # make D thin in the upper bins
    m = m[~((m["type"] == "D") & (m["distance"] >= 170) & (m["source_id"].str[-1].isin(list("13579"))))]
    keep = gen.match_distance(m, edges=gen.EDGES, seed=0)
    k = m[keep]
    bins = np.digitize(k["distance"], gen.EDGES[1:-1])
    pairs = k.groupby(["type", "source_id", "distance"])["copy"].nunique()
    assert (pairs == 2).all()
    per = k[k["copy"] == "user"].assign(b=bins[(k["copy"] == "user").to_numpy()]).groupby(["b", "type"]).size()
    assert (per.groupby(level="b").nunique() == 1).all()
    assert keep.sum() < len(m)
    assert (keep == gen.match_distance(m, edges=gen.EDGES, seed=0)).all()


def test_distance_matching_drops_rows_outside_the_region():
    m = _meta(distances=[100, 130, 210])
    k = m[gen.match_distance(m, edges=gen.EDGES, seed=0)]
    assert set(k["distance"]) == {130}


# ---------------------------------------------------------------- threshold reset and control labels


def test_reset_is_applied_per_scored_type():
    """Two scored sets with opposite mean shifts: one shared threshold fails, a per-set reset recovers both."""
    m = _meta(types=("S", "D"))
    x = _acts(m, {"S": [1, 0, 0, 0, 0, 0, 0, 0], "D": [1, 0, 0, 0, 0, 0, 0, 0]},
              type_shift={"S": np.r_[4, np.zeros(7)], "D": np.r_[-4, np.zeros(7)]})
    margin = x[:, 0]
    sets = {t: (margin[(m["type"] == t).to_numpy()], m[m["type"] == t].reset_index(drop=True)) for t in ("S", "D")}
    for t, (mg, mm) in sets.items():
        raw = ((mg > 0).astype(int) == core.copy_labels(mm["copy"])).mean()
        ps = gen.reset_scores(mg, mm, seed=0)
        acc = ps["sum"].sum() / ps["count"].sum()
        assert raw < 0.6 and acc > 0.85


def test_balanced_swap_halves_each_type():
    m = _meta()
    rng = np.random.default_rng(0)
    y = gen.balanced_swap_by_type(m["type"].to_numpy(), m["source_id"].to_numpy(), m["copy"].to_numpy(), rng)
    flipped = (y != core.copy_labels(m["copy"]))
    for t in gen.TYPES:
        r = (m["type"] == t).to_numpy()
        per_src = pd.Series(flipped[r]).groupby(m["source_id"].to_numpy()[r]).agg(["min", "max"])
        assert (per_src["min"] == per_src["max"]).all()  # whole pairs flip together
        assert per_src["min"].sum() == len(per_src) // 2


# ---------------------------------------------------------------- cells


def _sets(x, m):
    return {"tag": (x, m)}


def test_shared_direction_transfers_to_held_out_type():
    m = _meta(n_src=30)
    v = [1, 0, 0, 0, 0, 0, 0, 0]
    x = _acts(m, {t: v for t in gen.TYPES}, type_shift={t: np.eye(8)[i + 2] * 3 for i, t in enumerate(gen.TYPES)})
    out = gen.probe_cell("linear", x, m, fit_types=("N", "R", "S"), score={"D": (x, m, "D")}, cfg=_cfg(), seed=0)
    c = out["D"]
    assert c["beats_control"] and c["real"]["acc"] > 0.8


def test_per_type_directions_do_not_transfer_but_in_type_does():
    m = _meta(n_src=30)
    x = _acts(m, {t: np.eye(8)[i] for i, t in enumerate(gen.TYPES)})
    loto = gen.probe_cell("linear", x, m, fit_types=("N", "R", "S"), score={"D": (x, m, "D")}, cfg=_cfg(), seed=0)
    intype = gen.probe_cell("linear", x, m, fit_types=("D",), score={"D": (x, m, "D")}, cfg=_cfg(), seed=0)
    assert not loto["D"]["beats_control"]
    assert intype["D"]["beats_control"]


def test_probe_cell_never_sees_scored_rows(monkeypatch):
    m = _meta(n_src=30)
    x = _acts(m, {t: [1, 0, 0, 0, 0, 0, 0, 0] for t in gen.TYPES})
    seen = []
    real = core.select_and_fit

    def spy(kind, xf, y, folds, cfg, seed):
        seen.append(len(xf))
        assert set(np.unique(folds)) <= {"train", "dev"}
        return real(kind, xf, y, folds, cfg, seed)

    monkeypatch.setattr(core, "select_and_fit", spy)
    f = gen.cell_folds(m, ("N", "R", "S"), "D")
    gen.probe_cell("linear", x, m, fit_types=("N", "R", "S"), score={"D": (x, m, "D")}, cfg=_cfg(), seed=0)
    assert set(seen) == {int(np.isin(f, ["train", "dev"]).sum())}


def test_extra_score_sets_use_only_test_sources():
    """Position-control sets (reasoning only) are scored on their own test fold, with their own reset."""
    m = _meta(n_src=30)
    x = _acts(m, {t: [1, 0, 0, 0, 0, 0, 0, 0] for t in gen.TYPES})
    r = (m["type"] == "R").to_numpy()
    xo, mo = x[r], m[r].reset_index(drop=True)
    out = gen.probe_cell("linear", x, m, fit_types=("N", "S", "D"),
                         score={"R": (x, m, "R"), "offset": (xo, mo, "R")}, cfg=_cfg(), seed=0)
    assert out["offset"]["real"]["n_test_sources"] == mo.loc[mo["fold"] == "test", "source_id"].nunique()


# ---------------------------------------------------------------- content eraser and directions


def test_content_eraser_fits_user_copies_of_fit_folds_and_equalizes_type_means():
    m = _meta(n_src=30)
    shift = {t: np.eye(8)[i] * 5 for i, t in enumerate(gen.TYPES)}
    x = _acts(m, {t: np.eye(8)[7] for t in gen.TYPES}, type_shift=shift)
    erase = gen.content_eraser(x, m, gen.TYPES)
    fit = (m["copy"] == "user").to_numpy() & m["fold"].isin(["train", "dev"]).to_numpy()
    xe = erase(x[fit].astype(np.float64))
    means = np.stack([xe[(m["type"].to_numpy()[fit] == t)].mean(0) for t in gen.TYPES])
    assert np.abs(means - means.mean(0)).max() < 1e-6


def test_linear_weights_recovered_from_margin():
    m = _meta(n_src=30)
    x = _acts(m, {t: [0, 1, 0, 0, 0, 0, 0, 0] for t in gen.TYPES}, signal=2.0)
    f = np.where(m["fold"] == "test", "drop", m["fold"])
    keep = f != "drop"
    predict, z, _ = core.select_and_fit("linear", x[keep], core.copy_labels(m["copy"][keep]), f[keep], _cfg(), 0)
    w = gen.raw_weights(predict.margin, z, x.shape[1])
    assert abs(w[1]) / np.linalg.norm(w) > 0.95


def test_principal_cosines():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(20, 6)))
    assert np.allclose(gen.principal_cosines(q[:, :3], q[:, :3]), 1)
    assert np.allclose(gen.principal_cosines(q[:, :3], q[:, 3:]), 0, atol=1e-9)


def test_pair_diffs_line_up_copies():
    m = _meta(types=("R",), n_src=5)
    x = np.zeros((len(m), 3), np.float32)
    x[(m["copy"] == "think").to_numpy(), 0] = 2.0
    dm, src = gen.pair_diffs(x, m)
    assert np.allclose(dm[:, 0], 2.0) and np.allclose(dm[:, 1:], 0)
    assert len(dm) == len(m) // 2 and len(src) == len(dm)


def test_beats_needs_lower_bound_above_chance_as_well_as_control():
    ctrl = {"acc": 0.24, "ci_lo": 0.15, "ci_hi": 0.33}
    assert not gen.beats({"acc": 0.5, "ci_lo": 0.42, "ci_hi": 0.62}, ctrl)
    assert gen.beats({"acc": 0.6, "ci_lo": 0.55, "ci_hi": 0.65}, ctrl)
    assert not gen.beats({"acc": 0.6, "ci_lo": 0.55, "ci_hi": 0.65}, {"acc": 0.5, "ci_lo": 0.4, "ci_hi": 0.58})


# ---------------------------------------------------------------- diversity curve (fixed-size mixes)


def test_budget_is_smallest_types_fit_pairs():
    m = _meta(n_src=30)
    m = m[~((m["type"] == "N") & (m["source_id"].str.endswith(("1", "3"))))]
    fit = m["fold"].isin(gen.FIT) & (m["copy"] == "user")
    assert gen.pair_budget(m) == int(fit.groupby(m["type"]).sum().min())


def test_mix_mask_has_equal_size_whole_sources_and_no_held_out_rows():
    m = _meta(n_src=40)
    b = gen.pair_budget(m)
    per_src = m[m["copy"] == "user"].groupby("source_id").size().max()
    sizes = {}
    for mix in [("N",), ("R",), ("N", "R"), ("N", "R", "S")]:
        keep = gen.mix_mask(m, mix, b, seed=0)
        k = m[keep]
        assert set(k["type"]) == set(mix)
        assert set(k["fold"]) <= set(gen.FIT)
        # whole sources: every kept source keeps all its fit rows
        for s, g in k.groupby("source_id"):
            assert len(g) == len(m[(m["source_id"] == s)])
        pairs = int((k["copy"] == "user").sum())
        assert b <= pairs + len(mix) * per_src and pairs <= b + len(mix) * per_src
        sizes[mix] = pairs
        # each type contributes about b / k
        for t in mix:
            assert abs((k["type"] == t).sum() / 2 - b / len(mix)) <= per_src
    assert (gen.mix_mask(m, ("N", "R"), b, seed=0) == gen.mix_mask(m, ("N", "R"), b, seed=0)).all()


def test_probe_cell_respects_fit_mask():
    m = _meta(n_src=30)
    x = _acts(m, {t: [1, 0, 0, 0, 0, 0, 0, 0] for t in gen.TYPES})
    keep = gen.mix_mask(m, ("N", "R"), gen.pair_budget(m) // 2, seed=0)
    seen = []
    real = core.select_and_fit

    def spy(kind, xf, y, folds, cfg, seed):
        seen.append(len(xf))
        return real(kind, xf, y, folds, cfg, seed)

    import pytest as _pt
    mp = _pt.MonkeyPatch()
    mp.setattr(core, "select_and_fit", spy)
    try:
        gen.probe_cell("linear", x, m, fit_types=("N", "R"), score={"D": (x, m, "D")}, cfg=_cfg(), seed=0,
                       fit_mask=keep)
    finally:
        mp.undo()
    assert set(seen) == {int(keep.sum())}


def test_contrast_ci_is_paired_difference_from_mean_of_others():
    a = {"s1": [8, 10], "s2": [6, 10]}
    b1 = {"s1": [5, 10], "s2": [5, 10]}
    b2 = {"s1": [7, 10], "s2": [5, 10]}
    est, lo, hi = gen.contrast_ci(a, [b1, b2], _cfg(), seed=0)
    assert abs(est - (0.7 - 0.55)) < 1e-9 and lo <= est <= hi


def _fake_div(triple_acc, single_acc, pair_acc, n_src=40):
    from itertools import combinations
    res = {}
    for t in gen.TYPES:
        others = [u for u in gen.TYPES if u != t]
        for kind in ("linear", "mlp"):
            for k, acc in ((1, single_acc), (2, pair_acc), (3, triple_acc)):
                for mix in combinations(others, k):
                    ps = {f"s{i}": [acc * 100 + (i % 3) - 1, 100] for i in range(n_src)}
                    res[f"div/{t}/{'+'.join(mix)}/{kind}"] = {
                        t: {"per_source": ps, "real": {"acc": acc}, "beats_control": acc > 0.55}}
    return res


def test_diversity_readings():
    assert gen.diversity_readings(_fake_div(0.70, 0.60, 0.65), _cfg(), 0)["reading"] == "variety helps"
    assert gen.diversity_readings(_fake_div(0.60, 0.60, 0.60), _cfg(), 0)["reading"] == "flat"
    r = gen.diversity_readings(_fake_div(0.70, 0.60, 0.65), _cfg(), 0)
    assert r["types"]["N"]["linear"]["best_single"] in ("R", "S", "D")
