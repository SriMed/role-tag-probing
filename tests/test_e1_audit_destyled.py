"""Fixture test for scripts/e1_audit_destyled.py (issue #5, check 5d): building per-style tag-pair sets."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e1_audit_destyled as d5  # noqa: E402


def test_style_sets_split_by_style_keep_pairs_and_map_folds():
    rows = []
    for idx, split in ((1, "train"), (2, "test")):
        for style in ("styled", "destyled"):
            for c in ("user", "think"):
                rows.append(pd.DataFrame({"idx": idx, "style": style, "copy": c, "split": split,
                                          "distance": np.arange(120, 140)}))
    meta = pd.concat(rows, ignore_index=True)
    x = np.arange(len(meta) * 2, dtype=np.float32).reshape(len(meta), 2)
    sets = d5.style_sets(meta, x, (128, 1023))
    assert set(sets) == {"styled", "destyled"}
    for style, (xs, m) in sets.items():
        assert (m["distance"] >= 128).all() and len(m) == 2 * 2 * 12  # 2 prompts x 2 copies x 12 distances
        assert set(m.columns) >= {"source_id", "copy", "distance", "fold"}
        assert m.groupby("source_id")["fold"].nunique().max() == 1
        assert dict(zip(m["source_id"], m["fold"])) == {"1": "train", "2": "test"}
        np.testing.assert_array_equal(xs, x[((meta["style"] == style) & (meta["distance"] >= 128)).to_numpy()])
