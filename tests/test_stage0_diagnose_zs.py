"""Fixture tests for scripts/stage0_diagnose_zs.py (issue #3). No GPU needed."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_scripts = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_scripts))
_spec = importlib.util.spec_from_file_location("diag", _scripts / "stage0_diagnose_zs.py")
diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diag)


def _tok(rows):
    return pd.DataFrame(rows, columns=["prompt_ix", "role", "token_in_seg_ix", "token"]).assign(
        sample_ix=lambda d: range(len(d)))


def test_align_tokens_pairs_padded_and_unpadded_rows_by_conversation_role_and_position():
    padded = _tok([(0, "user", 0, "Hi"), (0, "cot", 0, "We"), (0, "cot", 1, " need")])
    unpadded = _tok([(0, "cot", 1, " need"), (0, "user", 0, "Hi"), (0, "cot", 0, "We")])
    a, b = diag.align_tokens(padded, unpadded)
    assert padded.loc[a, "token"].tolist() == unpadded.loc[b, "token"].tolist()
    assert len(a) == 3


def test_align_tokens_refuses_mismatched_tokenizations():
    with pytest.raises(ValueError, match="differ"):
        diag.align_tokens(_tok([(0, "cot", 0, "We")]), _tok([(0, "cot", 0, "They")]))
    with pytest.raises(ValueError, match="differ"):
        diag.align_tokens(_tok([(0, "cot", 0, "We"), (0, "cot", 1, "x")]), _tok([(0, "cot", 0, "We")]))


def test_summarize_reports_each_condition_with_both_averages_and_the_assistant_leak():
    rows = []
    for layer, cot_p in ((12, 0.8), (16, 0.4)):
        for conv, n in ((0, 2), (1, 6)):
            rows += [{"recipe": "filler", "layer": layer, "variant": "unpadded", "prompt_ix": conv, "role": "cot",
                      "token_in_seg_ix": i, "system": 0.0, "user": 0.0, "cot": cot_p + 0.1 * conv,
                      "assistant": 1 - cot_p - 0.1 * conv} for i in range(n)]
            rows += [{"recipe": "filler", "layer": layer, "variant": "unpadded", "prompt_ix": conv, "role": "user",
                      "token_in_seg_ix": 0, "system": 0.0, "user": 0.9, "cot": 0.05, "assistant": 0.05}]
    out = diag.summarize(pd.DataFrame(rows)).set_index("layer")
    assert out.loc[16, "cotness_per_conversation"] == pytest.approx(0.45)
    assert out.loc[16, "cotness_pooled"] == pytest.approx((2 * 0.4 + 6 * 0.5) / 8)
    assert out.loc[16, "cot_read_as_assistant"] == pytest.approx(1 - (2 * 0.4 + 6 * 0.5) / 8)
    assert out.loc[12, "user_top"] and out.loc[12, "n_conversations"] == 2
