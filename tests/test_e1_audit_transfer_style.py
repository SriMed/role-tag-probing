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
