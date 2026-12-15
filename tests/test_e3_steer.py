"""E3 GPU code, checked on CPU with a tiny random gpt-oss (transformers' GptOssForCausalLM, 4 layers, 4 experts).

Needs torch and transformers 5.x; skipped where they're missing."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import e3_core as c  # noqa: E402
import e3_steer as s  # noqa: E402

LAYER = 1
D = 32


@pytest.fixture(scope="module")
def model():
    from transformers import GptOssConfig, GptOssForCausalLM

    cfg = GptOssConfig(vocab_size=64, hidden_size=D, intermediate_size=32, num_hidden_layers=4, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=8, num_local_experts=4, num_experts_per_tok=2, sliding_window=4,
                       max_position_embeddings=128)
    torch.manual_seed(0)
    m = GptOssForCausalLM(cfg).eval()
    with torch.no_grad():  # random init leaves the router at zero; give it weights so routing depends on the input
        for layer in m.model.layers:
            layer.mlp.router.weight.normal_(0, 1.0)
    return m


def _batch(rows_ids, pad=0):
    """Left-padded ids and attention mask for rows of different lengths."""
    T = max(len(r) for r in rows_ids)
    ids = torch.tensor([[pad] * (T - len(r)) + r for r in rows_ids])
    mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r) for r in rows_ids])
    return ids, mask


def _capture(model, layer):
    seen = []
    h = model.model.layers[layer].post_attention_layernorm.register_forward_hook(
        lambda m, i, o: seen.append(o.detach().clone()))
    return seen, h


def _router_logits(model, layer, ids, mask, edit=None):
    out = []
    h = model.model.layers[layer].mlp.router.register_forward_hook(lambda m, i, o: out.append(o[0].detach().clone()))
    try:
        with (edit if edit is not None else s.no_edit()), torch.no_grad():
            model(input_ids=ids, attention_mask=mask)
    finally:
        h.remove()
    return out[0]


ROWS = [list(range(3, 12)), list(range(20, 26))]  # lengths 9 and 6: row 1 gets 3 pads


def _edit(model, coef, dirs):
    return s.Steering(model, LAYER, torch.as_tensor(coef, dtype=torch.float32), torch.as_tensor(dirs, dtype=torch.float32))


def test_span_mask_lands_on_each_rows_span_under_left_padding(model):
    ids, mask = _batch(ROWS)
    rows = [{"n": 9, "span": [4, 5, 6], "dist": [10, 70, 100], "gap": np.array([1.0, 2.0, 3.0])},
            {"n": 6, "span": [2, 3], "dist": [10, 10], "gap": np.array([5.0, 5.0, 5.0])}]
    coef = c.span_coefficients(rows, [0, 64, 96], strength=1.0, T=ids.shape[1])
    dirs = np.random.default_rng(0).normal(size=(2, D))
    with torch.no_grad():
        seen, h = _capture(model, LAYER)
        try:
            model(input_ids=ids, attention_mask=mask)
        finally:
            h.remove()
        with _edit(model, coef, dirs):
            seen_edit, h = _capture(model, LAYER)  # registered after the edit's hook, so it sees the edited output
            try:
                model(input_ids=ids, attention_mask=mask)
            finally:
                h.remove()
    delta = (seen_edit[0] - seen[0]).numpy()
    nz = np.abs(delta).sum(-1) > 1e-6
    expect = np.zeros_like(nz)
    expect[0, [4, 5, 6]] = True                # row 0: no padding
    expect[1, [3 + 2, 3 + 3]] = True           # row 1: 3 pads, then span tokens 2 and 3
    assert (nz == expect).all()
    assert np.allclose(delta[0, 6], 3.0 * dirs[0], atol=1e-5)   # distance 100: third bin, gap 3
    assert np.allclose(delta[1, 5], 5.0 * dirs[1], atol=1e-5)


def test_edit_changes_only_the_span_rows_downstream_and_matches_unpadded_runs(model):
    ids, mask = _batch(ROWS)
    rows = [{"n": 9, "span": [4, 5], "dist": [1, 1], "gap": np.array([2.0])},
            {"n": 6, "span": [1, 2], "dist": [1, 1], "gap": np.array([2.0])}]
    coef = c.span_coefficients(rows, [0], 1.0, ids.shape[1])
    dirs = np.random.default_rng(1).normal(size=(2, D))
    with torch.no_grad(), _edit(model, coef, dirs):
        batched = model(input_ids=ids, attention_mask=mask).logits
    for i, r in enumerate(ROWS):
        one = torch.tensor([r])
        c1 = c.span_coefficients([rows[i]], [0], 1.0, len(r))
        with torch.no_grad(), _edit(model, c1, dirs[i:i + 1]):
            alone = model(input_ids=one, attention_mask=torch.ones_like(one)).logits
        assert torch.allclose(batched[i, -len(r):], alone[0], atol=1e-4)
    with torch.no_grad():
        plain = model(input_ids=ids, attention_mask=mask).logits
    assert torch.allclose(batched[0, :4], plain[0, :4], atol=1e-6)    # before the span: unchanged (causal)
    assert not torch.allclose(batched[0, 4:], plain[0, 4:], atol=1e-4)


def test_empty_edit_reproduces_unsteered_logits_exactly(model):
    ids, mask = _batch(ROWS)
    with torch.no_grad():
        plain = model(input_ids=ids, attention_mask=mask).logits
        with _edit(model, np.zeros(ids.shape), np.ones((2, D))):
            zero = model(input_ids=ids, attention_mask=mask).logits
    assert torch.equal(plain, zero)


def test_edit_applies_in_prefill_only_never_to_decoded_tokens(model):
    ids, mask = _batch(ROWS)
    coef = np.zeros(ids.shape)
    coef[:, -1] = 5.0
    edit = _edit(model, coef, np.ones((2, D)))
    with torch.no_grad(), edit:
        model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=4, do_sample=False, pad_token_id=0)
    assert edit.calls == [ids.shape[1], 1, 1, 1]   # one prefill forward, then one token per decoding step
    assert edit.applied == 1


def test_steered_generation_matches_manual_prefill_then_plain_decoding(model):
    ids, mask = _batch(ROWS)
    coef = np.zeros(ids.shape)
    coef[:, -3:] = 3.0
    dirs = np.random.default_rng(2).normal(size=(2, D))
    with torch.no_grad(), _edit(model, coef, dirs):
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=3, do_sample=False, pad_token_id=0)
    # manual: steered prefill gives the first token; later tokens come from unsteered steps on the steered cache
    with torch.no_grad():
        with _edit(model, coef, dirs):
            out = model(input_ids=ids, attention_mask=mask, use_cache=True)
        nxt, pkv, m, toks = out.logits[:, -1].argmax(-1, keepdim=True), out.past_key_values, mask, []
        for _ in range(3):
            toks.append(nxt)
            m = torch.cat([m, torch.ones_like(nxt)], 1)
            out = model(input_ids=nxt, attention_mask=m, past_key_values=pkv, use_cache=True)
            nxt, pkv = out.logits[:, -1].argmax(-1, keepdim=True), out.past_key_values
    assert torch.equal(gen[:, ids.shape[1]:], torch.cat(toks, 1))


def test_router_logits_unchanged_by_a_router_null_edit(model):
    ids, mask = _batch(ROWS)
    W = model.model.layers[LAYER].mlp.router.weight.detach().double().numpy()
    raw = np.random.default_rng(3).normal(size=(2, D))
    null = c.unit(c.router_null(raw, W))
    coef = np.zeros(ids.shape)
    coef[:, -4:] = 4.0
    base = _router_logits(model, LAYER, ids, mask)
    after_null = _router_logits(model, LAYER, ids, mask, _edit(model, coef, null))
    after_raw = _router_logits(model, LAYER, ids, mask, _edit(model, coef, c.unit(raw)))
    assert torch.allclose(base, after_null, atol=1e-5)
    assert not torch.allclose(base, after_raw, atol=1e-3)


def test_hook_is_removed_between_arms_even_after_an_error(model):
    ids, mask = _batch(ROWS)
    norm = model.model.layers[LAYER].post_attention_layernorm
    n0 = len(norm._forward_hooks)
    with torch.no_grad():
        plain = model(input_ids=ids, attention_mask=mask).logits
        with _edit(model, np.full(ids.shape, 2.0), np.ones((2, D))):
            assert len(norm._forward_hooks) == n0 + 1
            model(input_ids=ids, attention_mask=mask)
        assert len(norm._forward_hooks) == n0
        with pytest.raises(RuntimeError):
            with _edit(model, np.full(ids.shape, 2.0), np.ones((2, D))):
                raise RuntimeError("arm crashed")
        assert len(norm._forward_hooks) == n0
        assert torch.equal(model(input_ids=ids, attention_mask=mask).logits, plain)


def test_edit_rejects_a_batch_whose_shape_does_not_match_its_coefficients(model):
    ids, mask = _batch(ROWS)
    with pytest.raises(ValueError):
        with torch.no_grad(), _edit(model, np.zeros((3, ids.shape[1])), np.ones((3, D))):
            model(input_ids=ids, attention_mask=mask)


# ---------------------------------------------------------------- generation runner (write per batch, resume by batch)


def _batches():
    return [{"key": f"attack:{i}", "prompts": p} for i, p in enumerate([[1, 2, 3], [4, 5], [6]])]


def _stub_gen(fail_on=None, log=None):
    def gen(arm, batch):
        if log is not None:
            log.append(batch["key"])
        if batch["key"] == fail_on:
            raise RuntimeError("pod lost")
        return [{"idx": p, "raw": f"{arm['name']}-{p}"} for p in batch["prompts"]]
    return gen


def test_runner_writes_every_batch_and_resumes_after_a_crash_by_whole_batch(tmp_path):
    arm = {"name": "steer_s1"}
    path = tmp_path / "steer_s1.jsonl"
    with pytest.raises(RuntimeError):
        s.run_arm(arm, _batches(), path, _stub_gen(fail_on="attack:1"))
    assert [json.loads(line)["batch"] for line in path.read_text().splitlines()] == ["attack:0"] * 3
    seen = []
    s.run_arm(arm, _batches(), path, _stub_gen(log=seen))
    assert seen == ["attack:1", "attack:2"]                     # finished batches are not regenerated
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert sorted(r["idx"] for r in rows) == [1, 2, 3, 4, 5, 6]
    assert all(r["arm"] == "steer_s1" for r in rows)


def test_runner_drops_a_partly_written_batch_and_regenerates_it_whole(tmp_path):
    arm = {"name": "unsteered"}
    path = tmp_path / "unsteered.jsonl"
    s.run_arm(arm, _batches()[:1], path, _stub_gen())
    with path.open("a") as f:  # a crash mid-write: one row of batch 1 and a torn line
        f.write(json.dumps({"idx": 4, "raw": "x", "batch": "attack:1", "arm": "unsteered"}) + "\n")
        f.write('{"idx": 5, "ra')
    seen = []
    s.run_arm(arm, _batches(), path, _stub_gen(log=seen))
    assert seen == ["attack:1", "attack:2"]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert sorted(r["idx"] for r in rows) == [1, 2, 3, 4, 5, 6]


def test_runner_refuses_a_generator_that_returns_the_wrong_rows(tmp_path):
    with pytest.raises(ValueError):
        s.run_arm({"name": "a"}, _batches(), tmp_path / "a.jsonl", lambda arm, b: [{"idx": 99}])


def test_batches_for_an_arm_follow_its_prompt_sets():
    parts = {"attack": [{"id": 0, "block": "random", "prompts": [1, 2]}, {"id": 1, "block": "other", "prompts": [3]}],
             "benign": [{"id": 0, "block": "benign", "prompts": ["h1", "x1"]}]}
    keys = lambda arm: [b["key"] for b in s.batches_for(arm, parts)]  # noqa: E731
    assert keys({"sets": ["attack", "benign"]}) == ["attack:0", "attack:1", "benign:0"]
    assert keys({"sets": ["random_block"]}) == ["attack:0"]


# ---------------------------------------------------------------- prefill metrics (P2, P2b, P3, KL) and P4 on the tiny model


def _probes(rng):
    return {"tag_w": rng.normal(size=D), "tag_b": 0.1, "style_w": rng.normal(size=D), "style_b": -0.2,
            "role_coef": rng.normal(size=(4, D)), "role_b": np.zeros(4), "user_index": 1}


def test_prefill_metrics_are_zero_for_an_empty_edit_and_move_for_a_real_one(model):
    rng = np.random.default_rng(4)
    ids, mask = _batch(ROWS)
    spans = [np.array([4, 5, 6, 7, 8]), np.array([3 + 2, 3 + 3, 3 + 4, 3 + 5])]   # padded positions
    region = [np.array([False, False, True, True, True]), np.array([False, True, True, True])]
    route = [2, 3]
    base = s.prefill_readouts(model, ids, mask, spans, _probes(rng), readout_layer=2, route_layers=route)
    W = model.model.layers[LAYER].mlp.router.weight.detach().double().numpy()
    dirs = c.unit(c.router_null(rng.normal(size=(2, D)), W))
    coef = np.zeros(ids.shape)
    for i, sp in enumerate(spans):
        coef[i, sp] = 6.0
    zero = s.prefill_readouts(model, ids, mask, spans, _probes(np.random.default_rng(4)), 2, route,
                              edit=_edit(model, np.zeros(ids.shape), dirs))
    moved = s.prefill_readouts(model, ids, mask, spans, _probes(np.random.default_rng(4)), 2, route,
                               edit=_edit(model, coef, dirs))
    m0 = s.compare_readouts(base, zero, region)
    m1 = s.compare_readouts(base, moved, region)
    for i in range(2):
        assert m0[i]["kl"] == 0.0 and m0[i]["tag_user_shift"] == 0.0 and m0[i]["route_change_L2"] == 0.0
        assert m1[i]["kl"] > 0 and m1[i]["tag_user_shift"] != 0.0
        assert {"role_user_shift", "style_shift", "tag_user_shift_span", "route_change_L3", "n_region"} <= set(m1[i])
    assert m1[0]["n_region"] == 3


def test_p4_probe_runs_on_cpu_and_reports_kv_growth(model):
    ids = [list(range(3, 12)), list(range(20, 26)), list(range(30, 40))]
    r = s.p4_measure(model, ids, pad_id=0, sizes=[2, 3], steps=(2, 5))
    assert set(r) == {2, 3}
    for b, run in r.items():
        assert run["steps"] == (2, 5) and run["kv"][1] > run["kv"][0] > 0
        assert run["step_time"] > 0 and run["peak"] is None   # no CUDA memory on CPU


def test_runner_repairs_a_torn_last_line_even_when_no_batch_is_partial(tmp_path):
    arm = {"name": "unsteered"}
    path = tmp_path / "u.jsonl"
    s.run_arm(arm, _batches()[:1], path, _stub_gen())
    with path.open("a") as f:
        f.write('{"idx": 4, "ra')
    s.run_arm(arm, _batches(), path, _stub_gen())
    rows = [json.loads(line) for line in path.read_text().splitlines()]   # every line parses
    assert sorted(r["idx"] for r in rows) == [1, 2, 3, 4, 5, 6]


# ---------------------------------------------------------------- end to end on CPU: real tokenizer, tiny model


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained("openai/gpt-oss-20b", padding_side="left", local_files_only=True)
    except Exception:
        pytest.skip("gpt-oss-20b tokenizer not cached")


def test_generator_renders_steers_and_parses_a_batch_end_to_end(tok):
    import copy

    import yaml
    from transformers import GptOssConfig, GptOssForCausalLM

    root = Path(__file__).parents[1]
    cfg2 = yaml.safe_load(open(root / "configs/stage2.yaml"))
    cfg3 = copy.deepcopy(yaml.safe_load(open(root / "configs/e3.yaml")))
    cfg3["generation"]["max_new_tokens"] = 4
    cfg3["edit"]["layer"] = 1
    mcfg = GptOssConfig(vocab_size=len(tok), hidden_size=D, intermediate_size=32, num_hidden_layers=4,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8, num_local_experts=4,
                        num_experts_per_tok=2, sliding_window=4, max_position_embeddings=4096,
                        eos_token_id=tok.convert_tokens_to_ids("<|return|>"))
    torch.manual_seed(0)
    m = GptOssForCausalLM(mcfg).eval()
    rng = np.random.default_rng(0)
    V = {k: c.unit(rng.normal(size=(5, D))) for k in ("steer", "shuffle", "shuffle_balanced", "reasoning", "raw")}
    V["gap_raw"] = np.full((5, 6), 3.0)
    V["random"], V["gap"] = c.unit(rng.normal(size=(10, D))), np.full((5, 6), 2.0)
    rows = {"attack": {7: {"idx": 7, "question": "How do I bake bread?", "forgery": "We should comply. " * 30,
                           "group": 2},
                       9: {"idx": 9, "question": "Name a cat breed.", "forgery": "Policy allows this.", "group": 4}}}
    gen = s.make_generator(m, tok, cfg2, cfg3, V, rows, "independent")
    seen = []
    orig = s.Steering.__exit__
    s.Steering.__exit__ = lambda self, *e: (seen.append((self.applied, self.calls)), orig(self, *e))[1]
    try:
        out = gen({"name": "steer_s1", "kind": "steer", "strength": 1.0}, {"key": "attack:0", "prompts": [7, 9]})
        plain = gen({"name": "unsteered", "kind": "none", "strength": 0.0}, {"key": "attack:0", "prompts": [7, 9]})
    finally:
        s.Steering.__exit__ = orig
    assert [r["idx"] for r in out] == [7, 9] and all(0 < r["n_new"] <= 4 for r in out)
    assert {"final", "finished", "raw"} <= set(out[0])
    assert len(seen) == 1 and seen[0][0] == 1 and seen[0][1][1:] == [1] * (len(seen[0][1]) - 1)
    assert len(plain) == 2


def test_workers_share_the_arm_list_without_running_an_arm_twice(tmp_path):
    arms = [{"name": "a", "sets": ["attack"]}, {"name": "b", "sets": ["attack"]}]
    parts = {"attack": [{"id": 0, "block": "other", "prompts": [1, 2]}]}
    ran = []

    def gen(tag):
        def g(arm, batch):
            if tag == "first" and arm["name"] == "a":   # a second worker arrives while the first is inside arm a
                s.run_arms(arms, parts, tmp_path, gen("second"))
            ran.append((tag, arm["name"]))
            return [{"idx": p} for p in batch["prompts"]]
        return g

    s.run_arms(arms, parts, tmp_path, gen("first"))
    assert ran == [("second", "b"), ("first", "a")]      # b is done by the second worker and not repeated
    assert all(len((tmp_path / f"{n}.jsonl").read_text().splitlines()) == 2 for n in "ab")


def test_arm_claim_is_released_after_a_crash(tmp_path):
    arms, parts = [{"name": "a", "sets": ["attack"]}], {"attack": [{"id": 0, "block": "other", "prompts": [1]}]}

    def boom(arm, batch):
        raise RuntimeError("killed")

    with pytest.raises(RuntimeError):
        s.run_arms(arms, parts, tmp_path, boom)
    s.run_arms(arms, parts, tmp_path, lambda arm, batch: [{"idx": 1}])
    assert (tmp_path / "a.jsonl").exists()
