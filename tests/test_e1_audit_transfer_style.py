"""Check 6b: scoring sets for E1's tag probes on forged-CoT pairs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e1_audit_transfer_style as t6b  # noqa: E402


def _meta():
    rows = []
    for idx, split in ((1, "train"), (2, "dev"), (3, "test")):
        for style in ("styled", "destyled"):
            for d in (100, 130, 140):
                for copy in ("user", "think"):
                    rows.append({"idx": idx, "style": style, "copy": copy, "split": split, "distance": d})
    return pd.DataFrame(rows)


def test_target_keeps_only_scored_folds_region_and_style_and_marks_them_test():
    meta = _meta()
    x = np.arange(len(meta), dtype=np.float32)[:, None]
    xt, mt = t6b.target_set(meta, x, folds=("dev", "test"), region=(128, 300), style="destyled")
    assert set(mt["source_id"]) == {"2", "3"}
    assert (mt["fold"] == "test").all()
    assert (mt["distance"] >= 128).all()
    keep = ((meta["style"] == "destyled") & meta["split"].isin(["dev", "test"]) & (meta["distance"] >= 128)).to_numpy()
    np.testing.assert_array_equal(xt[:, 0], x[keep, 0])
    assert mt.groupby(["source_id", "distance"]).size().eq(2).all()


def test_target_without_style_column_uses_every_row_and_all_folds():
    meta = _meta().query("style == 'styled'").drop(columns="style").reset_index(drop=True)
    x = np.zeros((len(meta), 3), dtype=np.float32)
    xt, mt = t6b.target_set(meta, x, folds=("train", "dev", "test"), region=(128, 300))
    assert set(mt["source_id"]) == {"1", "2", "3"} and len(mt) == len(xt) == 12


def _pairs(n_src=40, n_tok=6, signal=1.0, shift=5.0, seed=0):
    rng = np.random.default_rng(seed)
    rows, margin = [], []
    for s in range(n_src):
        for d in range(n_tok):
            for copy in ("user", "think"):
                rows.append({"source_id": str(s), "distance": 130 + d, "copy": copy, "fold": "test"})
                margin.append(shift + (signal if copy == "think" else -signal) + rng.normal(0, 1.0))
    return np.array(margin), pd.DataFrame(rows)


def test_threshold_reset_recovers_rows_pushed_to_one_side():
    margin, meta = _pairs(signal=2.0, shift=10.0)
    plain = t6b.tr.row_correct(margin, meta)
    assert plain["sum"].sum() / plain["count"].sum() == 0.5
    reset = t6b.reset_rows(margin, meta, seed=0)
    assert reset["sum"].sum() / reset["count"].sum() > 0.9
    assert reset["count"].sum() == len(meta) and set(reset.index) == set(meta["source_id"])


def test_threshold_reset_reads_chance_without_signal():
    margin, meta = _pairs(signal=0.0, shift=5.0)
    reset = t6b.reset_rows(margin, meta, seed=0)
    assert abs(reset["sum"].sum() / reset["count"].sum() - 0.5) < 0.05


def test_threshold_is_set_only_on_the_other_half():
    margin, meta = _pairs(signal=2.0, shift=3.0)
    a = (t6b.halves(meta["source_id"], seed=0) == 0)
    base = t6b.reset_rows(margin, meta, seed=0)
    flipped = meta.copy()
    flipped.loc[a, "copy"] = flipped.loc[a, "copy"].map({"user": "think", "think": "user"})
    moved = t6b.reset_rows(margin, flipped, seed=0)
    src_a = sorted(set(meta.loc[a, "source_id"]))
    # half A's threshold comes from half B, so flipping A's labels exactly inverts A's correct counts
    np.testing.assert_array_equal(moved.loc[src_a, "sum"], base.loc[src_a, "count"] - base.loc[src_a, "sum"])
