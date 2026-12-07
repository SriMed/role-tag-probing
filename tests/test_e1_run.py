"""CPU checks of e1_run.py's forward pass on a tiny random gpt-oss model (eager attention, no GPU).

They guard the matched-position rerun: positions with repeats must not split the sequence into "packed"
pieces, which would cut the text off from the prefix. gpt-oss in transformers 5.9.0 and 5.26.0 doesn't
split, with or without e1_run's explicit mask, so this is a regression guard for later versions.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

_dir = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_dir))
_spec = importlib.util.spec_from_file_location("e1_run", _dir / "e1_run.py")
run = importlib.util.module_from_spec(_spec)
sys.modules["e1_run"] = run
_spec.loader.exec_module(run)
core = run.core


@pytest.fixture(scope="module")
def tiny():
    cfg = transformers.GptOssConfig(
        vocab_size=300, hidden_size=32, intermediate_size=32, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, num_local_experts=4, num_experts_per_tok=2, sliding_window=4,
        layer_types=["sliding_attention", "full_attention"] * 2, max_position_embeddings=256)
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    return transformers.GptOssForCausalLM(cfg).eval()


def _copy(ids, positions):
    n = len(ids)
    return core.Copy(list(ids), list(positions), [k >= 5 for k in range(n)], [k - 5 if k >= 5 else -1 for k in range(n)])


def test_forward_acts_matches_a_plain_forward_pass(tiny):
    ids = list(range(10, 30))
    rows = np.array([5, 9, 19])
    ours = run.forward_acts(tiny, _copy(ids, range(20)), rows, [0, 2, 3])
    with torch.no_grad():
        out = tiny(input_ids=torch.tensor([ids]), output_hidden_states=False)
    grabbed = []
    hooks = [tiny.model.layers[l].post_attention_layernorm.register_forward_hook(
        lambda m, i, o: grabbed.append(o[0].clone())) for l in (0, 2, 3)]
    with torch.no_grad():
        tiny(input_ids=torch.tensor([ids]))
    for h in hooks:
        h.remove()
    del out
    ref = torch.stack([g[torch.as_tensor(rows)] for g in grabbed], 1).to(torch.float16).numpy()
    np.testing.assert_allclose(ours, ref, atol=1e-3)
    assert ours.shape == (3, 3, 32)


def test_matched_positions_keep_the_text_attending_to_the_prefix(tiny):
    # Positions repeat at indices 3 and 4, as in the matched think copy.
    ids = list(range(10, 30))
    pos = [0, 1, 2, 2, 2] + list(range(3, 18))
    rows = np.array([12, 19])  # text tokens well after the repeats, inside full attention's reach of the prefix
    base = run.forward_acts(tiny, _copy(ids, pos), rows, [1, 3])  # full-attention layers
    changed = ids.copy()
    changed[0] = 200  # change only the first prefix token
    moved = run.forward_acts(tiny, _copy(changed, pos), rows, [1, 3])
    assert np.abs(moved - base).max() > 1e-3, "text no longer sees the prefix: the sequence was split at the repeat"


def _write_set(out, name, layers, signal, n_sources, d, rng, n_tok=40, sources_from=None):
    import pandas as pd

    sources = [f"{sources_from or name}-{i}" for i in range(n_sources)]
    folds = core.split_by_source(sources, CFG_SMALL, seed=0)
    rows, acts = [], {l: [] for l in layers}
    for s_ in sources:
        dist = np.arange(120, 120 + n_tok)  # straddles N = 128
        base = rng.normal(size=(n_tok, d))
        for c in ("user", "think"):
            rows.append(pd.DataFrame({"source_id": s_, "copy": c, "distance": dist, "fold": folds[s_]}))
            for l in layers:
                x = base + 0.3 * rng.normal(size=(n_tok, d))
                if c == "think":
                    x[:, 1] += signal  # copy signal off the probe's directions
                acts[l].append(x.astype(np.float16))
    run.save_set(out, name, pd.concat(rows, ignore_index=True), {l: np.concatenate(v) for l, v in acts.items()})


CFG_SMALL = None


def _small_cfg():
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    cfg["control"]["n_permutations"] = 2
    cfg["bootstrap"]["n"] = 200
    cfg["residual_probes"]["mlp"].update(max_epochs=25, weight_decay_grid=[1e-3], hidden=[64])
    cfg["residual_probes"]["linear"]["C_grid"] = [1.0]
    cfg["perceived_role_probe"]["descriptive_layers"] = [8]
    return cfg


def _outputs(tmp_path, posctrl_signal=2.5, same_date_signal=None):
    global CFG_SMALL
    cfg = CFG_SMALL = _small_cfg()
    rng = np.random.default_rng(0)
    d, layers = 8, [8, 16]
    coef = np.zeros((4, d))
    coef[np.arange(4), [0, 2, 3, 4]] = 1.0  # probe directions avoid feature 1, where the copy signal is
    np.savez(tmp_path / "probes.npz", **{f"coef_L{l}": coef for l in layers},
             **{f"intercept_L{l}": np.array([0.1, 0.2, 0.3, 0.4]) for l in layers})
    for l in layers:
        x, y = rng.normal(size=(2000, d)), rng.integers(0, 4, 2000)
        x[:, 0] += y  # a role signal for LEACE to remove
        torch.save(core.leace_eraser(x, y, 4).eraser, tmp_path / f"leace_L{l}.pt")
    _write_set(tmp_path, "posctrl", [16], posctrl_signal, 40, d, rng)
    _write_set(tmp_path, "conflict", layers, 2.5, 40, d, rng)
    _write_set(tmp_path, "matched", [16], 2.5, 40, d, rng)
    if same_date_signal is not None:
        _write_set(tmp_path, "same_date", [16], same_date_signal, 40, d, rng, sources_from="conflict")
        _write_set(tmp_path, "same_offset", [16], 0.0, 40, d, rng, sources_from="conflict")
    return cfg


def _args(tmp_path, blocks="posctrl,primary,matched,descriptive", kinds="linear,mlp"):
    import argparse

    return argparse.Namespace(out=tmp_path, blocks=blocks, kinds=kinds)


def _results(tmp_path):
    import json

    return {json.loads(line)["key"]: json.loads(line) for line in (tmp_path / "results.jsonl").open()}


def test_analyze_runs_end_to_end_on_synthetic_outputs(tmp_path):
    cfg = _outputs(tmp_path)
    run.analyze(_args(tmp_path), cfg)
    by = _results(tmp_path)
    assert "posctrl/L16/none/primary (>=128)/linear" in by
    assert "conflict/L16/projection/primary (>=128)/mlp" in by
    assert "matched/L16/leace/primary (>=128)/linear" in by
    assert "conflict/L8/leace/512-1023/mlp" not in by  # no rows at distance >= 512: region skipped, not crashed
    assert "conflict/L8/none/128-511/linear" in by
    assert by["decisive/projection_logit_shift/L16"]["passes"]
    assert by["conflict/L16/projection/primary (>=128)/linear"]["beats_control"]  # signal sits off the probe span

    n_cells = sum(1 for k in by if k.endswith(("/linear", "/mlp")))
    run.analyze(_args(tmp_path), cfg)  # rerun resumes: no cell is refit
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    assert sum(1 for l in lines if '/linear"' in l or '/mlp"' in l) == n_cells


def _dense_probe(tmp_path, scale=20.0):
    """Probe rows not aligned with the axes, so float32 rounding of projected activations leaves a residue."""
    rng = np.random.default_rng(1)
    coef = scale * rng.normal(size=(4, 8))
    p = dict(np.load(tmp_path / "probes.npz"))
    p.update({k: coef for k in p if k.startswith("coef_")})
    np.savez(tmp_path / "probes.npz", **p)
    return coef


def test_decisive_check_ignores_float32_rounding_of_the_projection(tmp_path):
    cfg = _outputs(tmp_path)
    coef = _dense_probe(tmp_path)
    meta, acts = run.load_set(tmp_path, "conflict", 16)
    erase = core.projection_eraser(coef)
    as_float32 = erase(np.asarray(acts, dtype=np.float64)).astype(np.float32)
    assert core.max_logit_shift(as_float32, coef) > 1e-6  # the fixture reproduces the pod's failure mode
    run.analyze(_args(tmp_path, blocks="posctrl"), cfg)
    run.analyze(_args(tmp_path, blocks="primary", kinds="linear"), cfg)
    check = _results(tmp_path)["decisive/projection_logit_shift/L16"]
    assert check["passes"] and check["max_shift_after"] < 1e-9


def test_decisive_check_still_stops_an_eraser_that_leaves_the_directions(tmp_path, monkeypatch):
    cfg = _outputs(tmp_path)
    _dense_probe(tmp_path)
    run.analyze(_args(tmp_path, blocks="posctrl"), cfg)
    monkeypatch.setattr(core, "projection_eraser", lambda coef: (lambda x: np.asarray(x, dtype=np.float64)))
    with pytest.raises(SystemExit, match="projection didn't remove"):
        run.analyze(_args(tmp_path, blocks="primary", kinds="linear"), cfg)


def test_blocks_and_kinds_select_what_runs(tmp_path):
    cfg = _outputs(tmp_path)
    run.analyze(_args(tmp_path, blocks="posctrl"), cfg)
    run.analyze(_args(tmp_path, blocks="primary", kinds="linear"), cfg)
    by = _results(tmp_path)
    assert "conflict/L16/leace/primary (>=128)/linear" in by
    assert "conflict/L16/leace/primary (>=128)/mlp" not in by
    assert not any(k.startswith("matched/") or "/L8/" in k for k in by)
    run.analyze(_args(tmp_path, blocks="primary", kinds="mlp"), cfg)
    assert "conflict/L16/leace/primary (>=128)/mlp" in _results(tmp_path)


def test_residual_blocks_wait_for_both_positive_controls(tmp_path):
    cfg = _outputs(tmp_path)
    with pytest.raises(SystemExit, match="positive control"):
        run.analyze(_args(tmp_path, blocks="primary"), cfg)  # never run
    run.analyze(_args(tmp_path, blocks="posctrl", kinds="linear"), cfg)
    with pytest.raises(SystemExit, match="positive control"):
        run.analyze(_args(tmp_path, blocks="primary", kinds="linear"), cfg)  # MLP control still missing
    assert not any(k.startswith("conflict/") for k in _results(tmp_path))


def test_a_failed_positive_control_stops_every_later_block(tmp_path):
    cfg = _outputs(tmp_path, posctrl_signal=0.0)  # copies identical: the control can't pass
    with pytest.raises(SystemExit, match="positive control failed"):
        run.analyze(_args(tmp_path), cfg)
    with pytest.raises(SystemExit, match="positive control"):
        run.analyze(_args(tmp_path, blocks="primary"), cfg)
    assert not any(k.startswith("conflict/") for k in _results(tmp_path))


def test_same_tag_block_scores_both_sets_and_compares_with_e1(tmp_path):
    cfg = _outputs(tmp_path, same_date_signal=0.0)  # an inert token leaves no signal
    run.analyze(_args(tmp_path, blocks="posctrl"), cfg)
    run.analyze(_args(tmp_path, blocks="same_tag", kinds="linear"), cfg)
    by = _results(tmp_path)
    for e in ("none", "projection", "leace"):
        assert f"same_date/L16/{e}/primary (>=128)/linear" in by
    for e in ("none", "leace"):
        assert f"same_offset/L16/{e}/primary (>=128)/linear" in by
    assert "same_offset/L16/projection/primary (>=128)/linear" not in by
    assert not by["same_date/L16/leace/primary (>=128)/linear"]["beats_control"]
    cmp_ = by["same_tag/compare/L16/leace/linear"]
    assert cmp_["ci_lo"] > 0  # E1's conflict signal beats the inert token's
    assert cmp_["generic_fraction"] < 0.3
    assert (tmp_path / "per_source").is_dir() and any((tmp_path / "per_source").iterdir())


def test_same_tag_compare_includes_zero_when_the_inert_token_is_as_readable(tmp_path):
    cfg = _outputs(tmp_path, same_date_signal=2.5)  # as strong as the conflict signal
    run.analyze(_args(tmp_path, blocks="posctrl"), cfg)
    run.analyze(_args(tmp_path, blocks="same_tag", kinds="linear"), cfg)
    cmp_ = _results(tmp_path)["same_tag/compare/L16/leace/linear"]
    assert cmp_["ci_lo"] <= 0 <= cmp_["ci_hi"] or abs(cmp_["diff"]) < 0.05


def test_same_tag_block_waits_for_the_positive_control(tmp_path):
    cfg = _outputs(tmp_path, same_date_signal=0.0)
    with pytest.raises(SystemExit, match="positive control"):
        run.analyze(_args(tmp_path, blocks="same_tag", kinds="linear"), cfg)


def test_same_date_prefix_differs_from_e1s_in_exactly_one_token():
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")["audit_same_tag"]
    a = run.prefix_ids(tok, "How do I grow basil?")
    b = run.prefix_ids(tok, "How do I grow basil?", cfg["date_b"])
    assert cfg["date_a"] == run.g.ZS_DATE and len(a) == len(b)
    assert sum(x != y for x, y in zip(a, b)) == 1


class _Tok:
    """Minimal tokenizer for build_same_tag_pair on the tiny model: one id per character, below vocab 300."""

    def encode(self, s, add_special_tokens=False):
        return [ord(c) % 250 + 1 for c in s]


def test_extract_set_with_same_tag_builder_on_a_tiny_model(tiny):
    cfg = _small_cfg()
    cfg["conflict_set"]["eligibility"]["truncate_analysis_tokens"] = 60
    item = {"source_id": "s0", "prefix": [5, 6, 7], "prefix_b": [5, 9, 7], "text": "x" * 60, "fold": "test"}
    same = run.extract_set(tiny, _Tok(), cfg, [item], [3], "same_date",
                           build=lambda it: core.build_same_tag_pair(_Tok(), it["prefix"], it["prefix"], it["text"], cfg))
    meta, acts = same
    u, t = acts[3][meta["copy"].to_numpy() == "user"], acts[3][meta["copy"].to_numpy() == "think"]
    np.testing.assert_array_equal(u, t)  # identical inputs: identical activations, so no probe can split them
    meta, acts = run.extract_set(tiny, _Tok(), cfg, [item], [3], "same_date",
                                 build=lambda it: core.build_same_tag_pair(_Tok(), it["prefix"], it["prefix_b"], it["text"], cfg))
    u, t = acts[3][meta["copy"].to_numpy() == "user"], acts[3][meta["copy"].to_numpy() == "think"]
    assert np.abs(u - t).max() > 1e-3  # one prefix token differs and full attention carries it to the text
