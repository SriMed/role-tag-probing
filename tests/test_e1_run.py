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
