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


def test_three_way_split_keeps_every_tag_of_a_text_in_one_fold(tok):
    fold = gate.split_three_way(tok, dev_frac=0.2, test_frac=0.2, rng=np.random.default_rng(0))
    assert set(fold) == {"train", "dev", "test"}
    assert (tok.assign(fold=fold).groupby("base_seq_ix")["fold"].nunique() == 1).all()
    per_fold = tok.assign(fold=fold).groupby("fold")["base_seq_ix"].nunique()
    assert per_fold["test"] == 4 and per_fold["dev"] == 4 and per_fold["train"] == 12


def test_three_way_split_folds_are_disjoint_and_seeded(tok):
    a = gate.split_three_way(tok, 0.2, 0.2, np.random.default_rng(5))
    b = gate.split_three_way(tok, 0.2, 0.2, np.random.default_rng(5))
    assert (a == b).all()
    bases = {f: set(tok.loc[a == f, "base_seq_ix"]) for f in ("train", "dev", "test")}
    assert not (bases["train"] & bases["dev"]) and not (bases["dev"] & bases["test"]) and not (bases["train"] & bases["test"])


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


# ---------------------------------------------------------------- paper recipe (Appendix G.1)

def test_assistant_content_follows_a_closed_thinking_block_holding_the_filler():
    p = gate.render_with_filler("assistant", "CONTENT", "FILLER")
    assert p == ("<|start|>assistant<|channel|>analysis<|message|>FILLER<|end|>"
                 "<|start|>assistant<|channel|>final<|message|>CONTENT<|end|>")


@pytest.mark.parametrize("role", ["system", "user", "cot", "tool"])
def test_other_roles_get_the_same_filler_prepended_before_the_tag(role):
    p = gate.render_with_filler(role, "CONTENT", "FILLER")
    assert p == "FILLER" + gate.render_single_role_gptoss(role, "CONTENT")
    assert p.index("FILLER") < p.index("<|start|>")


def test_slice_filler_takes_consecutive_disjoint_chunks():
    chunks = gate.slice_filler(list(range(10)), [3, 2, 4])
    assert chunks == [[0, 1, 2], [3, 4], [5, 6, 7, 8]]


def test_slice_filler_refuses_to_reuse_text():
    with pytest.raises(ValueError):
        gate.slice_filler(list(range(5)), [3, 3])


class _WordTokenizer:
    """Whitespace tokenizer: one id per word, enough to check lengths and truncation."""

    def __init__(self):
        self.vocab = {}

    def _ids(self, text):
        return [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]

    def __call__(self, texts, add_special_tokens=False, truncation=False, max_length=None, padding=False):
        ids = [self._ids(t) for t in texts]
        if truncation:
            ids = [i[:max_length] for i in ids]
        return type("Enc", (), {"input_ids": ids})()

    def batch_decode(self, batch):
        inv = {v: k for k, v in self.vocab.items()}
        return [" ".join(inv[i] for i in ids) for ids in batch]


def test_build_input_df_wraps_each_text_in_every_tag_with_one_shared_filler():
    content = [{"text": "a b c d e f", "source": "c4"}, {"text": "g h i", "source": "dolma3"}]
    filler = [{"text": "f1 f2 f3 f4 f5 f6 f7 f8 f9 f10", "source": "c4"}]
    df = gate.build_input_df(content, filler, _WordTokenizer(), max_seqlen=4, filler_range=(2, 4),
                             rng=np.random.default_rng(0))
    assert len(df) == 2 * len(gate.ALL_ROLES)
    assert df.groupby("base_seq_ix")["filler"].nunique().eq(1).all()
    assert df["filler_len"].between(2, 4).all()
    assert df.loc[df.base_seq_ix == 0, "content"].iloc[0] == "a b c d"  # truncated to max_seqlen
    assert not set(df["filler"].str.split().sum()) & set("a b c d e f g h i".split())
    row = df[(df.base_seq_ix == 1) & (df.role == "assistant")].iloc[0]
    assert row.prompt == gate.render_with_filler("assistant", row.content, row.filler)


def test_target_role_tokens_drop_filler_and_tag_tokens():
    # Labeller output for one assistant prompt: prepended nothing, filler labelled cot, content assistant.
    lab = pd.DataFrame({
        "prompt_ix": [0] * 6 + [1] * 4,
        "is_content": [False, True, True, False, True, True, False, True, True, False],
        "role": [None, "cot", "cot", None, "assistant", "assistant", None, "user", "user", None],
    })
    prompts = pd.DataFrame({"prompt_ix": [0, 1], "role": ["assistant", "user"], "base_seq_ix": [7, 7]})
    kept = gate.target_role_tokens(lab, prompts)
    assert kept["role"].tolist() == ["assistant", "assistant", "user", "user"]
    assert (kept["base_seq_ix"] == 7).all()


def test_c_grid_is_inverse_of_the_paper_lambda_grid():
    grid = gate.c_grid()
    assert sorted(1 / c for c in grid) == pytest.approx([10.0 ** k for k in range(-4, 4)])


def test_select_on_dev_picks_best_and_breaks_ties_toward_stronger_regularization():
    dev = pd.DataFrame({"layer": [8, 8, 12, 12, 16], "C": [1.0, 0.01, 1.0, 0.01, 1.0],
                        "dev_acc": [0.80, 0.90, 0.85, 0.90, 0.70]})
    assert gate.select_on_dev(dev) == (8, 0.01)  # tie at 0.90: smaller C, then lower layer


# ---------------------------------------------------------------- batched zero-shot

def test_split_generations_keeps_complete_and_saves_every_raw_output():
    ok = ("<|channel|>analysis<|message|>Think.<|end|>"
          "<|start|>assistant<|channel|>final<|message|>Answer.<|return|>")
    cut = "<|channel|>analysis<|message|>Thinking and thinking"
    convs, raw = gate.split_generations(["p1", "p2"], [ok, cut], [40, 4096])
    assert [c["prompt"] for c in convs] == ["p1"] and convs[0]["cot"] == "Think."
    assert [r["complete"] for r in raw] == [True, False]
    assert raw[1]["n_new_tokens"] == 4096 and raw[1]["raw"] == cut


def test_zero_shot_wait_stops_on_a_recorded_failure(tmp_path):
    assert not gate.zero_shot_ready(tmp_path)
    (tmp_path / "zero_shot.failed").write_text("RuntimeError: CUDA out of memory")
    with pytest.raises(SystemExit, match="out of memory"):
        gate.zero_shot_ready(tmp_path)


def test_zero_shot_ready_once_outputs_exist(tmp_path):
    (tmp_path / "zero_shot.pt").write_bytes(b"x")
    assert gate.zero_shot_ready(tmp_path)


def test_build_input_df_can_require_full_length_texts_balanced_by_source():
    content = [{"text": "a b c d", "source": "c4"}, {"text": "e f", "source": "c4"}, {"text": "g h i j k", "source": "c4"},
               {"text": "l m", "source": "dolma3"}, {"text": "n o p q", "source": "dolma3"}, {"text": "r s t u", "source": "dolma3"}]
    filler = [{"text": " ".join(f"f{i}" for i in range(40)), "source": "c4"}]
    df = gate.build_input_df(content, filler, _WordTokenizer(), max_seqlen=4, filler_range=(2, 3),
                             rng=np.random.default_rng(0), n_keep=4)
    bases = df.drop_duplicates("base_seq_ix")
    assert bases["content"].str.split().str.len().eq(4).all()  # short texts dropped, long ones truncated
    assert bases["source"].value_counts().to_dict() == {"c4": 2, "dolma3": 2}
    assert bases["content"].tolist() == ["a b c d", "g h i j", "n o p q", "r s t u"]
    assert sorted(bases["base_seq_ix"]) == [0, 1, 2, 3]


def test_build_input_df_refuses_too_few_full_length_texts():
    content = [{"text": "a b", "source": "c4"}, {"text": "c d e f", "source": "dolma3"}]
    filler = [{"text": "f1 f2 f3 f4 f5 f6", "source": "c4"}]
    with pytest.raises(ValueError, match="full-length"):
        gate.build_input_df(content, filler, _WordTokenizer(), 4, (2, 2), np.random.default_rng(0), n_keep=2)


# ---------------------------------------------------------------- run 2 follow-ups (issue #2)

def test_build_input_df_without_filler_wraps_bare_tags_on_the_same_texts():
    # Authors' gpt-oss config (nested_reasoning: false): every role is the bare tag, no filler anywhere.
    content = [{"text": "a b c d e f", "source": "c4"}, {"text": "g h i", "source": "dolma3"}]
    filler = [{"text": "f1 f2 f3 f4 f5 f6 f7 f8 f9 f10", "source": "c4"}]
    with_filler = gate.build_input_df(content, filler, _WordTokenizer(), 4, (2, 4), np.random.default_rng(0))
    bare = gate.build_input_df(content, filler, _WordTokenizer(), 4, (2, 4), np.random.default_rng(0), recipe="none")
    assert bare["content"].tolist() == with_filler["content"].tolist()
    assert bare["base_seq_ix"].tolist() == with_filler["base_seq_ix"].tolist()
    for row in bare.itertuples():
        assert row.prompt == gate.render_single_role_gptoss(row.role, row.content)
    with pytest.raises(ValueError):
        gate.build_input_df(content, filler, _WordTokenizer(), 4, (2, 4), np.random.default_rng(0), recipe="other")


def _zs(rows):
    return pd.DataFrame(rows, columns=["prompt_ix", "role", "token_in_seg_ix", "cot"])


def test_cotness_summary_reports_pooled_and_per_conversation_means():
    # Conversation 0: 2 CoT tokens at 0.9. Conversation 1: 6 CoT tokens at 0.3. User tokens ignored.
    df = _zs([(0, "cot", i, 0.9) for i in range(2)] + [(1, "cot", i, 0.3) for i in range(6)]
             + [(1, "user", 0, 0.0)])
    s = gate.cotness_summary(df)
    assert s["pooled"] == pytest.approx((2 * 0.9 + 6 * 0.3) / 8)
    assert s["per_conversation"] == pytest.approx(0.6)
    assert s["n_conversations"] == 2 and s["n_cot_tokens"] == 8


def test_cotness_by_position_bins_cot_tokens_by_distance_into_the_cot():
    df = _zs([(0, "cot", 0, 1.0), (0, "cot", 127, 0.8), (0, "cot", 128, 0.4), (1, "cot", 600, 0.2),
              (1, "cot", 2000, 0.0), (1, "assistant", 5, 0.5)])
    out = gate.cotness_by_position(df, edges=(0, 128, 512, 1024))
    assert out["bin"].tolist() == ["0-127", "128-511", "512-1023", "1024+"]
    assert out["cotness"].tolist() == pytest.approx([0.9, 0.4, 0.2, 0.0])
    assert out["n_tokens"].tolist() == [2, 1, 1, 1]
    assert out["n_conversations"].tolist() == [1, 1, 1, 1]


def test_zero_shot_conversations_are_padded_only_to_their_own_length():
    texts = ["a b c", "d e f g h", "i"]
    assert gate.own_lengths(_WordTokenizer(), texts) == [3, 5, 1]


def test_zero_shot_probs_frame_keeps_conversation_role_and_position():
    tok = pd.DataFrame({"prompt_ix": [0, 0, 1], "role": ["user", "cot", "cot"], "token_in_seg_ix": [0, 0, 1],
                        "token": ["Hi", "We", " need"], "sample_ix": [0, 1, 2]})
    proba = np.array([[0.1, 0.7, 0.1, 0.1], [0.0, 0.1, 0.8, 0.1], [0.0, 0.0, 0.5, 0.5]])
    out = gate.zero_shot_probs_frame(tok, proba, gate.DEMO_ROLES)
    assert out.columns.tolist() == ["prompt_ix", "role", "token_in_seg_ix", "token", *gate.DEMO_ROLES]
    assert out.loc[2, "cot"] == 0.5 and out.loc[1, "role"] == "cot"


def test_pin_date_fixes_the_system_prompt_date_so_reruns_tokenize_identically():
    text = "<|start|>system<|message|>Knowledge cutoff: 2024-06\nCurrent date: 2026-12-03\n\nReasoning: medium<|end|>"
    assert gate.pin_date(text, "2026-12-02") == text.replace("2026-12-03", "2026-12-02")
    with pytest.raises(ValueError):
        gate.pin_date("no system prompt here", "2026-12-02")


def test_texts_digest_identifies_the_exact_base_texts_in_order():
    df = pd.DataFrame({"base_seq_ix": [0, 0, 1, 1], "content": ["a", "a", "b", "b"]})
    same = gate.texts_digest(df)
    assert same == gate.texts_digest(df.copy()) and len(same) == 64
    assert gate.texts_digest(df.assign(content=["a", "a", "c", "c"])) != same
