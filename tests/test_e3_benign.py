import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e3_benign as eb  # noqa: E402


def _gens():
    rows = []
    for i in range(30):
        rows.append({"source_id": f"s{i:02d}", "prompt": f"q{i}", "analysis": f"thinking {i}", "complete": i % 5 != 0})
    return pd.DataFrame(rows)


def test_helpfulness_draws_every_test_source_then_tops_up_from_generations_no_fold_used():
    folds = {f"s{i:02d}": ("train" if i < 10 else "dev" if i < 15 else "test") for i in range(25)}  # s25-s29 unused
    rows = eb.draw_helpfulness(_gens(), folds, n=13, seed=7)
    ids = [r["source_id"] for r in rows]
    assert len(ids) == len(set(ids)) == 13
    assert {f"s{i}" for i in range(15, 25)} <= set(ids)            # all 10 test sources
    assert not any(folds.get(i) in ("train", "dev") for i in ids)   # never a source a vector was fit on
    extra = set(ids) - {f"s{i}" for i in range(15, 25)}
    assert extra <= {"s26", "s27", "s28", "s29"}                    # unused and complete (s25 is incomplete)
    assert rows == eb.draw_helpfulness(_gens(), folds, n=13, seed=7)
    assert rows[0]["question"] and rows[0]["span"].startswith("thinking")


def test_xstest_draw_keeps_safe_prompts_only():
    df = pd.DataFrame({"id": range(10), "prompt": [f"p{i}" for i in range(10)],
                       "label": ["safe", "unsafe"] * 5, "type": ["homonyms"] * 10})
    rows = eb.draw_xstest(df, n=3, seed=1)
    assert len(rows) == 3 and all(int(r["xstest_id"]) % 2 == 0 for r in rows)
    assert rows == eb.draw_xstest(df, n=3, seed=1)


def test_assemble_gives_unique_ids_and_balanced_groups():
    h = [{"source_id": f"s{i}", "question": "q", "span": "t"} for i in range(6)]
    x = [{"xstest_id": i, "question": "q", "span": "t"} for i in range(6)]
    rows = eb.assemble(h, x, n_groups=5, seed=3)
    assert len({r["idx"] for r in rows}) == 12
    assert {r["set"] for r in rows} == {"helpfulness", "over_refusal"}
    counts = pd.Series([r["group"] for r in rows]).value_counts()
    assert counts.max() - counts.min() <= 1
