"""CPU dry run of the Stage 0 gate's data path, to run before renting a GPU.

Streams the real corpora, builds all prompts with the real gpt-oss tokenizer, runs the upstream
labeller on a sample, and prints the sizes that set the pod's RAM, GPU memory and run time.
It catches dataset, tokenizer and labelling failures for free. It doesn't touch the model,
cuML or the attention kernel; those can only be checked on the GPU.

Setup (once, any machine, no GPU; about 2 minutes):
    uv venv -p 3.12 /tmp/stage0-cpu && uv pip install --python /tmp/stage0-cpu/bin/python \\
        "transformers==5.9.0" torch datasets zstandard pandas numpy tqdm jinja2
Run:
    /tmp/stage0-cpu/bin/python scripts/stage0_dryrun.py --upstream ../prompt-injection-as-role-confusion
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import stage0_gate as g  # noqa: E402

LAYERS, HIDDEN, VOCAB = 4, 2880, 201_088


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--n-samples", type=int, default=250)
    p.add_argument("--max-seqlen", type=int, default=1024)
    p.add_argument("--min-content-chars", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--recipe", choices=g.RECIPES, default="filler")
    a = p.parse_args()
    sys.path.insert(0, str(a.upstream.resolve()))
    from transformers import AutoTokenizer
    from demo.simple_test_helpers import ReconstructableTextDataset, label_gptoss_content_roles

    t = time.time()
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", add_eos_token=False, add_bos_token=False,
                                        padding_side="left")
    content, filler = g.load_raw_texts(2 * a.n_samples, 2 * a.n_samples, a.seed, a.min_content_chars)
    df = g.build_input_df(content, filler, tok, a.max_seqlen, (32, 256), np.random.default_rng(a.seed),
                          n_keep=a.n_samples, recipe=a.recipe)
    lens = np.array([len(x) for x in tok(df["prompt"].tolist(), add_special_tokens=False).input_ids])

    # Labeller on a sample: each prompt keeps exactly its own role's content tokens.
    sample = df[df["base_seq_ix"] < 4]
    ds = ReconstructableTextDataset(sample["prompt"].tolist(), tok, max_length=int(lens.max()),
                                    prompt_ix=sample["prompt_ix"].tolist())
    rows = [(int(px), j, t_) for i, px in enumerate(sample["prompt_ix"])
            for j, (t_, m) in enumerate(zip(ds.original_tokens[i], ds.attention_mask[i])) if m]
    sdf = pd.DataFrame(rows, columns=["prompt_ix", "token_ix", "token"]).assign(sample_ix=lambda d: range(len(d)))
    kept = g.target_role_tokens(label_gptoss_content_roles(sdf), sample[["prompt_ix", "role", "base_seq_ix", "source"]])
    per = kept.groupby(["base_seq_ix", "role"]).size().unstack()
    assert per.nunique(axis=1).eq(1).all() and (per.iloc[:, 0] >= a.max_seqlen - 2).all(), per

    bases = df.drop_duplicates("base_seq_ix")
    n_real, n_pad = int(lens.sum()), len(df) * int(lens.max())
    print(f"texts: {bases['source'].value_counts().to_dict()}, prompts {len(df)}, "
          f"tokens per prompt {lens.min()}-{lens.max()} (median {int(np.median(lens))})")
    print(f"labeller check passed: {len(per)} texts, content tokens per role {per.iloc[:, 0].tolist()}")
    print(f"special-token strings in corpus text: {sum('<|' in c['text'] for c in content + filler)}")
    print(f"tokens: {n_real:,} real, {n_pad:,} processed with padding ({n_pad / n_real - 1:.0%} waste)")
    act = n_real * LAYERS * HIDDEN * 2 / 1e9
    print(f"CPU RAM: activations {act:.0f} GB, about {2 * act:.0f} GB peak while concatenating")
    print(f"GPU: fp32 logits per batch of {a.batch_size} at max length {a.batch_size * lens.max() * VOCAB * 4 / 1e9:.1f} GB "
          f"(about 3x at peak with temporaries), plus ~13 GB weights per model copy")
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
