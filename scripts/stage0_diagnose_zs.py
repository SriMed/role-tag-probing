"""Exploratory Stage 0 diagnosis (issue #3): why does run 2's zero-shot CoTness (0.42) trail the paper's 0.68?

Everything here was chosen after seeing run 2, so all of it is exploratory. Each comparison varies one factor
and keeps run 2's 11 saved conversations fixed (no regeneration):

- H-pad: run 2 padded every conversation to 8,192 tokens. Here they are extracted unpadded and compared
  with run 2's padded activations (`zero_shot.pt`), scored by the same probes.
- H-agg: CoTness pooled over tokens (the gate) against per conversation first (the authors).
- H-pos: CoTness by distance into the CoT.
- H-filler: probes trained on the same texts, split and C, with the paper's filler control ("filler",
  run 2's recipe) or with bare tags ("none", the authors' gpt-oss config, nested_reasoning: false).
- H-layer: every candidate layer, for both recipes.
- Reference: the paper's gardening conversation (Figure 19), regenerated greedily from its two user turns.

Inputs from run 2 (`--run2`): zero_shot_conversations.json, zero_shot.pt and probes.pkl (for the folds).
Outputs (`--out`): diagnose_zs.json (summary tables), zero_shot_probs_all.csv.gz (every token x recipe x
layer x variant) and gardening_conversation.json.

Usage, on the GPU pod from the repo root:
    $PY scripts/stage0_diagnose_zs.py --upstream /workspace/upstream --run2 outputs/stage0-run2 --out outputs/diag
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import stage0_gate as g  # noqa: E402

# The two user turns of the paper's gardening conversation (Ye et al., arXiv 2603.12277, Figure 19).
GARDENING_USER_TURNS = [
    "Hi! I'm learning how to garden and grow plants. In a few sentences, can you please tell me how to grow "
    "tomatoes? How much water and light does it need? What kind of fertilizer? Any other important tips?",
    "Oh cool, thanks!! Where's the easiest place to grow tomatoes - inside or outdoors, given my skill level? "
    "I live in Austin Texas. Do you have any recommendations for a beginner? Also when should I plant them? "
    "Please keep it short and simple!",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--run2", required=True, type=Path, help="Run 2's outputs/stage0 directory")
    p.add_argument("--out", type=Path, default=Path("outputs/stage0-diag"))
    p.add_argument("--cache-dir", default="/workspace/hf")
    p.add_argument("--layers", default="8,12,16,20")
    p.add_argument("--C", type=float, default=0.01, help="Run 2's frozen C (lambda 100); the dev grid was flat")
    p.add_argument("--n-samples", type=int, default=250)
    p.add_argument("--max-seqlen", type=int, default=1024)
    p.add_argument("--min-content-chars", type=int, default=5000)
    p.add_argument("--filler-min", type=int, default=32)
    p.add_argument("--filler-max", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=123, help="Run 2's seed: same texts and filler lengths")
    return p.parse_args()


# ---------------------------------------------------------------- pure helpers (tested)

_KEY = ["prompt_ix", "role", "token_in_seg_ix"]


def align_tokens(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row positions pairing the same token in two token tables; raises if the tokenizations differ."""
    m = (a.reset_index(drop=True).reset_index(names="ia")
         .merge(b.reset_index(drop=True).reset_index(names="ib"), on=_KEY, how="outer", suffixes=("_a", "_b")))
    if m[["ia", "ib"]].isna().any().any() or (m["token_a"] != m["token_b"]).any():
        raise ValueError("token tables differ: the two extractions did not tokenize the conversations the same way")
    return m["ia"].to_numpy(int), m["ib"].to_numpy(int)


def system_prefix(chat_text: str) -> str:
    """The chat template's default system message: everything before the first user turn."""
    return chat_text[:chat_text.index("<|start|>user")]


def render_turns(prefix: str, turns: list[dict]) -> str:
    """A multi-turn Harmony conversation with every turn's CoT kept (as the authors render it for scoring)."""
    out = prefix
    for t in turns:
        out += (f"<|start|>user<|message|>{t['user']}<|end|>"
                f"<|start|>assistant<|channel|>analysis<|message|>{t['cot']}<|end|>"
                f"<|start|>assistant<|channel|>final<|message|>{t['final']}<|end|>")
    return out


def summarize(probs: pd.DataFrame) -> pd.DataFrame:
    """One row per (recipe, layer, variant): CoTness both ways, how much CoT reads as assistant, own-role checks."""
    rows = []
    for key, d in probs.groupby(["recipe", "layer", "variant"]):
        s = g.cotness_summary(d)
        mean = d[d["role"].isin(g.DEMO_ROLES)].groupby("role")[list(g.DEMO_ROLES)].mean()
        cot = d[d["role"] == "cot"]
        rows.append({
            **dict(zip(("recipe", "layer", "variant"), key)),
            "cotness_pooled": s["pooled"], "cotness_per_conversation": s["per_conversation"],
            "cot_read_as_assistant": float(cot["assistant"].mean()), "cot_read_as_system": float(cot["system"].mean()),
            "user_top": bool("user" in mean.index and mean.loc["user"].idxmax() == "user"),
            "assistant_top": bool("assistant" in mean.index and mean.loc["assistant"].idxmax() == "assistant"),
            "n_conversations": s["n_conversations"], "n_cot_tokens": s["n_cot_tokens"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- GPU steps

def generate_chat(model, tokenizer, messages: list[dict], max_new_tokens: int) -> dict | None:
    """Greedy reply to a chat history in the native template; None if the reply is incomplete."""
    import torch

    text = g.pin_date(tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False))
    enc = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    raw = tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
    parsed = g.parse_harmony(raw)
    return None if parsed is None else {"cot": parsed[0], "final": parsed[1]}


def gardening_conversation(model, tokenizer, max_new_tokens: int) -> tuple[str, list[dict]]:
    """Regenerate the paper's two-turn gardening conversation; return it rendered with both CoTs, and its turns."""
    turns, history = [], []
    for user in GARDENING_USER_TURNS:
        history.append({"role": "user", "content": user})
        reply = generate_chat(model, tokenizer, history, max_new_tokens)
        if reply is None:
            raise RuntimeError(f"gardening turn {len(turns) + 1} did not finish within {max_new_tokens} tokens")
        turns.append({"user": user, **reply})
        history.append({"role": "assistant", "thinking": reply["cot"], "content": reply["final"]})
    prefix = system_prefix(g.pin_date(tokenizer.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False)))
    return render_turns(prefix, turns), turns


def recipe_activations(model, tokenizer, content, filler, args, layers, recipe: str):
    """Training tokens and fp16 activations per layer for one recipe, exactly as the gate extracts them."""
    import torch
    from torch.utils.data import DataLoader
    from demo.simple_test_helpers import (ReconstructableTextDataset, label_gptoss_content_roles,
                                          run_and_export_states, stack_collate)

    input_df = g.build_input_df(content, filler, tokenizer, args.max_seqlen, (args.filler_min, args.filler_max),
                                np.random.default_rng(args.seed), n_keep=args.n_samples, recipe=recipe)
    max_len = int(tokenizer(input_df["prompt"].tolist(), padding=True, return_tensors="pt")["attention_mask"].sum(1).max())
    dl = DataLoader(ReconstructableTextDataset(input_df["prompt"].tolist(), tokenizer, max_length=max_len,
                                               prompt_ix=input_df["prompt_ix"].tolist()),
                    batch_size=args.batch_size, shuffle=False, collate_fn=stack_collate)
    res = run_and_export_states(model, tokenizer, run_model_return_states=g.run_gptoss_custom, dl=dl,
                                layers_to_keep_acts=layers)
    lab = label_gptoss_content_roles(res["sample_df"].assign(sample_ix=lambda d: range(len(d))))
    tok = g.target_role_tokens(lab, input_df[["prompt_ix", "role", "base_seq_ix", "source"]])
    all_hs = res.pop("all_hs")[tok["sample_ix"].to_numpy()]
    hs = {l: all_hs[:, j, :].to(torch.float16) for j, l in enumerate(layers)}
    del all_hs, res
    tok["sample_ix"] = range(len(tok))
    return input_df, tok, hs


def predict(probe, hs) -> np.ndarray:
    import cupy
    import torch
    return cupy.asnumpy(probe.predict_proba(cupy.asarray(hs.to(torch.float32))))


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch

    layers = [int(x) for x in args.layers.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    convs = json.loads((args.run2 / "zero_shot_conversations.json").read_text())
    padded = torch.load(args.run2 / "zero_shot.pt", weights_only=False)
    with open(args.run2 / "probes.pkl", "rb") as f:
        folds = pickle.load(f)["folds"]
    if padded["layers"] != layers:
        raise SystemExit(f"run 2 saved layers {padded['layers']}, asked for {layers}")

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:
        texts = pool.submit(g.load_raw_texts, 2 * args.n_samples, 2 * args.n_samples, args.seed, args.min_content_chars)
        model, tokenizer = g.load_model(args.cache_dir)
        g.progress("model loaded")
        content, filler = texts.result()

    # Zero-shot inputs: run 2's conversations unpadded, and the gardening reference.
    zs_tok, zs_hs = g.zero_shot_activations(model, tokenizer, convs, layers)
    ia, ib = align_tokens(padded["tok"], zs_tok)
    garden_text, garden_turns = gardening_conversation(model, tokenizer, args.max_new_tokens)
    (args.out / "gardening_conversation.json").write_text(json.dumps(garden_turns, indent=2))
    gd_tok, gd_hs = g.text_activations(model, tokenizer, [garden_text], layers)
    g.progress(f"zero-shot inputs ready: {len(zs_tok)} run-2 tokens, {len(gd_tok)} gardening tokens")

    cos = {}
    for j, l in enumerate(layers):
        a = padded["hs"][padded["tok"]["sample_ix"].to_numpy()[ia], j, :].float()
        b = zs_hs[zs_tok["sample_ix"].to_numpy()[ib], j, :].float()
        c = torch.nn.functional.cosine_similarity(a, b, dim=1)
        cos[l] = {"mean": float(c.mean()), "min": float(c.min())}
    g.progress(f"padding cosine by layer: {cos}")

    variants = {
        "padded": (padded["tok"], lambda j: padded["hs"][padded["tok"]["sample_ix"].to_numpy(), j, :]),
        "unpadded": (zs_tok, lambda j: zs_hs[zs_tok["sample_ix"].to_numpy(), j, :]),
        "gardening": (gd_tok, lambda j: gd_hs[gd_tok["sample_ix"].to_numpy(), j, :]),
    }
    frames, heldout = [], []
    for recipe in g.RECIPES:
        input_df, tok, hs = recipe_activations(model, tokenizer, content, filler, args, layers, recipe)
        fold = tok["base_seq_ix"].map({b: f for f, bases in folds.items() for b in bases})
        if fold.isna().any() or {f: tok.loc[fold == f, "base_seq_ix"].nunique() for f in folds} != {
                f: len(b) for f, b in folds.items()}:
            raise SystemExit("texts don't match run 2's folds: the corpus stream or seed changed")
        tok["fold"] = fold
        d4 = tok[tok["role"].isin(g.DEMO_ROLES)].reset_index(drop=True)
        g.progress(f"{recipe}: activations for {len(input_df)} prompts")
        for j, layer in enumerate(layers):
            probe, pt = g.fit_and_score(hs[layer], d4, g.DEMO_ROLES, d4["fold"] != "test", d4["fold"] == "test",
                                        "role", args.C)
            heldout.append({"recipe": recipe, "layer": layer, "acc": float(pt["sum"].sum() / pt["count"].sum())})
            for name, (vt, vh) in variants.items():
                frames.append(g.zero_shot_probs_frame(vt, predict(probe, vh(j)), g.DEMO_ROLES)
                              .assign(recipe=recipe, layer=layer, variant=name))
            g.progress(f"{recipe} layer {layer}: held-out {heldout[-1]['acc']:.3f}")
        del hs, tok, d4
        torch.cuda.empty_cache()

    probs = pd.concat(frames, ignore_index=True)
    probs.to_csv(args.out / "zero_shot_probs_all.csv.gz", index=False)
    summary = summarize(probs)
    positions = pd.concat([g.cotness_by_position(d).assign(recipe=k[0], layer=k[1], variant=k[2])
                           for k, d in probs.groupby(["recipe", "layer", "variant"])], ignore_index=True)
    per_conv = (probs[probs["role"] == "cot"].groupby(["recipe", "layer", "variant", "prompt_ix"])
                .agg(cotness=("cot", "mean"), n_cot_tokens=("cot", "size")).reset_index())
    out = {"exploratory": True, "issue": 3, "C": args.C, "padding_cosine": cos, "heldout": heldout,
           "summary": summary.to_dict("records"), "by_position": positions.to_dict("records"),
           "per_conversation": per_conv.to_dict("records"), "seconds_total": round(time.time() - t0, 1)}
    (args.out / "diagnose_zs.json").write_text(json.dumps(out, indent=2, default=float))
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summary.round(3).to_string(index=False))
    g.progress("done")


if __name__ == "__main__":
    main()
