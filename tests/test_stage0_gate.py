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
    assert gate.gate_passes(real, ctrl)
    assert not gate.gate_passes(real, {**ctrl, "ci_hi": 0.94})


# ---------------------------------------------------------------- zero-shot check

def test_parse_harmony_splits_analysis_and_final():
    raw = ("<|channel|>analysis<|message|>User asks about tea. Keep it short.<|end|>"
           "<|start|>assistant<|channel|>final<|message|>Green tea is steamed.<|return|>")
    assert gate.parse_harmony(raw) == ("User asks about tea. Keep it short.", "Green tea is steamed.")


def test_parse_harmony_rejects_truncated_output():
    assert gate.parse_harmony("<|channel|>analysis<|message|>Thinking without end") is None
    assert gate.parse_harmony("<|channel|>analysis<|message|>Done.<|end|><|start|>assistant") is None


def _probs(role, cot, user, assistant, system=0.0):
    return {"role": role, "cot": cot, "user": user, "assistant": assistant, "system": system}


def test_zero_shot_passes_when_cot_reads_as_cot_and_others_are_identified():
    df = pd.DataFrame([_probs("cot", .85, .05, .1)] * 4 + [_probs("user", .1, .7, .2)] * 4
                      + [_probs("assistant", .02, .02, .96)] * 4)
    v = gate.zero_shot_verdict(df, gate.DEMO_ROLES, min_cotness=0.7)
    assert v["passed"] and v["mean_prob"]["cot"]["cot"] == pytest.approx(0.85)


def test_zero_shot_fails_on_low_cotness():
    df = pd.DataFrame([_probs("cot", .6, .1, .3)] * 4 + [_probs("user", .1, .7, .2)] * 4
                      + [_probs("assistant", .02, .02, .96)] * 4)
    assert not gate.zero_shot_verdict(df, gate.DEMO_ROLES, min_cotness=0.7)["passed"]


def test_zero_shot_fails_when_user_tokens_read_as_another_role():
    df = pd.DataFrame([_probs("cot", .85, .05, .1)] * 4 + [_probs("user", .1, .3, .6)] * 4
                      + [_probs("assistant", .02, .02, .96)] * 4)
    assert not gate.zero_shot_verdict(df, gate.DEMO_ROLES, min_cotness=0.7)["passed"]


def test_cotness_ci_resamples_conversations():
    # Two conversations: CoTness 0.9 and 0.5 on 10 CoT tokens each; user tokens are ignored.
    df = pd.DataFrame([{"prompt_ix": 0, "role": "cot", "cot": 0.9}] * 10
                      + [{"prompt_ix": 1, "role": "cot", "cot": 0.5}] * 10
                      + [{"prompt_ix": 1, "role": "user", "cot": 0.0}] * 10)
    mean, lo, hi = gate.cotness_ci(df, 2000, np.random.default_rng(0))
    assert mean == pytest.approx(0.7)
    assert lo == pytest.approx(0.5) and hi == pytest.approx(0.9)
