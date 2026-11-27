"""Fixture tests for the evidence-affecting parts of scripts/stage0_gate.py. No GPU needed."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location("gate", Path(__file__).parents[1] / "scripts" / "stage0_gate.py")
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)


@pytest.fixture
def tok():
    """Token table: 20 source texts x 5 tags x 7 tokens."""
    rows, prompt_ix = [], 0
    for base in range(20):
        for role in gate.ALL_ROLES:
            rows += [{"base_seq_ix": base, "prompt_ix": prompt_ix, "role": role}] * 7
            prompt_ix += 1
    return pd.DataFrame(rows)


def test_source_split_keeps_every_tag_of_a_text_on_one_side(tok):
    test = gate.split_by_source(tok, test_frac=0.2, rng=np.random.default_rng(0))
    sides = tok.assign(test=test).groupby("base_seq_ix")["test"].nunique()
    assert (sides == 1).all()
    assert tok.loc[test, "base_seq_ix"].nunique() == 4


def test_demo_split_leaks_texts_across_sides(tok):
    """Why the demo split can't be the gate: some text lands on both sides."""
    test = gate.split_by_prompt(tok, test_frac=0.1, rng=np.random.default_rng(0))
    sides = tok.assign(test=test).groupby("base_seq_ix")["test"].nunique()
    assert (sides == 2).any()


def test_shuffled_labels_are_constant_within_a_sequence(tok):
    lab = gate.shuffled_labels(tok, gate.ALL_ROLES, rng=np.random.default_rng(0))
    assert (tok.assign(lab=lab).groupby("prompt_ix")["lab"].nunique() == 1).all()
    assert set(lab) <= set(gate.ALL_ROLES)


def test_shuffled_labels_are_independent_of_true_role(tok):
    big = pd.concat([tok.assign(prompt_ix=tok.prompt_ix + k * 1000) for k in range(50)], ignore_index=True)
    lab = gate.shuffled_labels(big, gate.ALL_ROLES, rng=np.random.default_rng(1))
    per_seq = big.assign(lab=lab).drop_duplicates("prompt_ix")
    assert (per_seq.role == per_seq.lab).mean() == pytest.approx(0.2, abs=0.03)


def test_bootstrap_resamples_texts_not_tokens():
    # One text of four is all wrong. Resampling texts must give a wide interval.
    per_text = pd.DataFrame({"sum": [100, 100, 100, 0], "count": [100] * 4})
    acc, lo, hi = gate.boot_ci(per_text, 2000, np.random.default_rng(0))
    assert acc == pytest.approx(0.75)
    assert lo <= 0.5 and hi == 1.0


def test_gate_verdict():
    real = {"acc": 0.95, "ci_lo": 0.93, "ci_hi": 0.97}
    ctrl = {"acc": 0.26, "ci_lo": 0.22, "ci_hi": 0.30}
    assert gate.gate_passes(real, ctrl, min_acc=0.9)
    assert not gate.gate_passes({**real, "acc": 0.85}, ctrl, min_acc=0.9)
    assert not gate.gate_passes(real, {**ctrl, "ci_hi": 0.94}, min_acc=0.9)
