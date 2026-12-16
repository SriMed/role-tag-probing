"""E3 positive control, torch side, on a tiny random gpt-oss: the two edit sites, the gradient and the log-odds."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
import e3_control as ec  # noqa: E402
from test_e3_steer import D, ROWS, _batch, model  # noqa: E402,F401

SITES = {"early": {"layer": 1, "site": "residual_stream_input"}, "late": {"layer": 2, "site": "post_attention_layernorm"},
         "late_residual": {"layer": 2, "site": "residual_stream_input"}}
IDS, SPAN = list(range(3, 15)), np.array([4, 5, 6])


def _value(m, seq, n):
    with torch.no_grad():
        logits = m(input_ids=torch.tensor([seq]), use_cache=False).logits[0].double()
    return torch.log_softmax(logits[-n - 1:-1], -1).gather(1, torch.tensor(seq[-n:])[:, None]).sum().item()


@pytest.mark.parametrize("name", list(SITES))
def test_gradient_matches_finite_differences_at_each_site(model, name):  # noqa: F811
    g, _ = ec.sentence_gradient(model, IDS, 3, SPAN, SITES)
    d = np.random.default_rng(0).normal(size=D)
    d /= np.linalg.norm(d)
    eps, vals = 1e-2, []
    for sign in (1, -1):
        coef = np.zeros((1, len(IDS)))
        coef[0, SPAN] = sign * eps
        with ec.SiteSteering(model, SITES[name], torch.as_tensor(coef, dtype=torch.float32),
                             torch.as_tensor(d[None], dtype=torch.float32)):
            vals.append(_value(model, IDS, 3))
    numeric = (vals[0] - vals[1]) / (2 * eps)
    assert numeric == pytest.approx(float(g[name] @ d) * len(SPAN), rel=0.1, abs=1e-4)


def test_gradient_leaves_no_hooks_and_reports_state_lengths(model):  # noqa: F811
    n0 = [len(l._forward_pre_hooks) + len(l.post_attention_layernorm._forward_hooks) for l in model.model.layers]
    _, length = ec.sentence_gradient(model, IDS, 3, SPAN, SITES)
    assert n0 == [len(l._forward_pre_hooks) + len(l.post_attention_layernorm._forward_hooks) for l in model.model.layers]
    assert set(length) == set(SITES) and all(v > 0 for v in length.values())


def test_residual_edit_changes_the_layer_input_only_on_the_span(model):  # noqa: F811
    ids, mask = _batch(ROWS)
    coef = torch.zeros(ids.shape)
    coef[1, 5] = 2.0
    dirs = torch.ones(2, D)
    seen = []
    grab = lambda m, a, k: seen.append((a[0] if a else k["hidden_states"]).detach().clone())  # noqa: E731
    for edit in (None, ec.SiteSteering(model, SITES["early"], coef, dirs)):
        with torch.no_grad(), (edit or ec.no_edit()):
            h = model.model.layers[1].register_forward_pre_hook(grab, with_kwargs=True)
            model(input_ids=ids, attention_mask=mask)
            h.remove()
    delta = (seen[1] - seen[0]).abs().sum(-1) > 1e-6
    assert delta.nonzero().tolist() == [[1, 5]]


def test_residual_edit_applies_in_prefill_only(model):  # noqa: F811
    ids, mask = _batch(ROWS)
    edit = ec.SiteSteering(model, SITES["early"], torch.ones(ids.shape), torch.ones(2, D))
    with torch.no_grad(), edit:
        model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=4, do_sample=False, pad_token_id=0)
    assert edit.calls == [ids.shape[1], 1, 1, 1] and edit.applied == 1


def test_batched_sentence_scores_match_unpadded_ones(model):  # noqa: F811
    ids, mask = _batch(ROWS)
    got = ec.score_tail(model, ids, mask, [3, 2])
    for g, row, n in zip(got, ROWS, (3, 2)):
        assert g == pytest.approx(_value(model, row, n), abs=1e-3)
