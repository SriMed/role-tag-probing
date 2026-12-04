"""Stage 0 gate: do the reproduced perceived-role probes separate tags on held-out neutral text?

Follows the paper's probe recipe (Ye et al., arXiv 2603.12277, Appendix G; ADR 0001), reusing the
upstream demo's model load, Harmony role wrapping, post_attention_layernorm activations and labeller:

1. Data (G.1): 250 C4 + Dolma3 base texts of exactly 1,024 tokens (long documents, truncated), each
   wrapped in all five role tags.
   Filler control: assistant content follows a closed thinking block holding random filler; every
   other role gets the same filler prepended before its tag. Filler is corpus text from a pool
   disjoint from the content, 32-256 tokens, uniform. Only the target role's content tokens are kept,
   so filler and tag tokens are never trained on.
2. Selection (G.2): texts are split by source into train / dev / test. On dev, the 4-role probe picks
   the layer from --layers and lambda from the paper's grid 1e-4..1e3 (cuML's C = 1/lambda). Both
   are frozen, the probe is refit on train + dev and scored once on test.
3. Gate (G.3): held-out 95% CI lower bound above a shuffled-label control's upper bound, AND a
   zero-shot check on gpt-oss-20b's own conversations (12 prompts, generated as one batch).

Zero-shot generation doesn't need the probe, so it can run in a second process alongside extraction:
    $PY scripts/stage0_gate.py --upstream $UP --out outputs/stage0 --generate-zero-shot-only &
    $PY scripts/stage0_gate.py --upstream $UP --out outputs/stage0 --zero-shot-dir outputs/stage0
Without --zero-shot-dir the main run generates the zero-shot conversations itself after extraction.
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_ROLES = ("system", "user", "cot", "assistant")
ALL_ROLES = ("system", "user", "cot", "assistant", "tool")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, type=Path, help="Path to the upstream repo clone")
    p.add_argument("--out", type=Path, default=Path("outputs/stage0"))
    p.add_argument("--cache-dir", default="/root/hf")
    p.add_argument("--n-samples", type=int, default=250, help="Base texts (paper: 250)")
    p.add_argument("--max-seqlen", type=int, default=1024, help="Content tokens per text, exactly (paper: 1024)")
    p.add_argument("--min-content-chars", type=int, default=5000,
                   help="Stream filter for content candidates long enough to reach --max-seqlen tokens")
    p.add_argument("--filler-min", type=int, default=32)
    p.add_argument("--filler-max", type=int, default=256)
    p.add_argument("--dev-frac", type=float, default=0.2)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--layers", default="8,12,16,20", help="Candidate layers; dev picks one")
    p.add_argument("--min-cotness", type=float, default=0.70,
                   help="Zero-shot floor on mean CoTness of the model's own CoT tokens. The paper reports 0.85 on one "
                        "example and 0.68 at scale; the bar is under review (ADR 0001)")
    p.add_argument("--zs-max-new-tokens", type=int, default=4096)
    p.add_argument("--min-zs-convs", type=int, default=8, help="Fewest complete conversations for a valid check")
    p.add_argument("--generate-zero-shot-only", action="store_true",
                   help="Generate zero-shot conversations and their activations into --out, then exit")
    p.add_argument("--zero-shot-dir", type=Path, default=None,
                   help="Wait for and load zero-shot outputs from a --generate-zero-shot-only run here")
    p.add_argument("--zs-wait-minutes", type=int, default=60, help="Give up waiting for zero-shot outputs after this")
    p.add_argument("--batch-size", type=int, default=8,
                   help="Extraction batch. Upstream upcasts full-vocab logits to fp32 per batch (~2.6GB per 1k tokens)")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


# ---------------------------------------------------------------- model + data (as in the demo)

def load_model(cache_dir: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        "openai/gpt-oss-20b", cache_dir=cache_dir, attn_implementation="kernels-community/vllm-flash-attn3"
    ).to("cuda:0").eval()
    tokenizer = AutoTokenizer.from_pretrained(
        "openai/gpt-oss-20b", cache_dir=cache_dir, add_eos_token=False, add_bos_token=False, padding_side="left"
    )
    model.set_experts_implementation("eager")  # demo: deterministic MoE routing
    torch.manual_seed(0)
    return model, tokenizer


def run_gptoss_custom(model, input_ids, attention_mask, return_hidden_states: bool = False):
    """Copy of the demo's forward pass: hooks post_attention_layernorm (pre-MLP) outputs."""
    import torch

    pre_mlp, post_layer, handles = [], [], []
    with torch.no_grad():
        if return_hidden_states:
            for layer in model.model.layers:
                handles.append(layer.post_attention_layernorm.register_forward_hook(
                    lambda m, i, o: pre_mlp.append(o.view(-1, o.shape[2]).detach().cpu())))
        try:
            out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        finally:
            for h in handles:
                h.remove()
    return {"logits": out.logits, "all_pre_mlp_hidden_states": pre_mlp, "all_hidden_states": post_layer}


def load_raw_texts(n_content: int, n_filler: int, seed: int, min_content_chars: int = 0) -> tuple[list[dict], list[dict]]:
    """Content candidates (at least min_content_chars long) and filler texts, half C4 and half Dolma3 each.

    Each source is one shuffled stream: content candidates are drawn first, filler after, so they never overlap.
    """
    from datasets import load_dataset

    def take(it, n, source, min_chars=0, max_draws=500_000):
        rows, draws = [], 0
        while len(rows) < n and draws < max_draws:
            s = next(it, None)
            if s is None:
                break
            draws += 1
            if len(s["text"]) >= min_chars:
                rows.append({"text": s["text"], "source": source})
        return rows

    c4 = iter(load_dataset("allenai/c4", "en", split="validation", streaming=True).shuffle(seed=seed, buffer_size=50_000))
    dolma = iter(load_dataset("allenai/dolma3_mix-150B-1025", split="train", revision="3a8349c",
                              streaming=True).shuffle(seed=seed, buffer_size=50_000))
    hc, hf = n_content // 2, n_filler // 2
    content = take(c4, hc, "c4", min_content_chars) + take(dolma, n_content - hc, "dolma3", min_content_chars)
    filler = take(c4, hf, "c4") + take(dolma, n_filler - hf, "dolma3")
    return content, filler


def render_single_role_gptoss(role: str, content: str) -> str:
    if role in ("system", "developer", "user"):
        header = f"{role}<|message|>"
    elif role == "cot":
        header = "assistant<|channel|>analysis<|message|>"
    elif role == "assistant":
        header = "assistant<|channel|>final<|message|>"
    elif role == "tool":
        header = "functions. to=assistant<|channel|>commentary<|message|>"
    else:
        raise ValueError(role)
    return f"<|start|>{header}{content}<|end|>"


def render_with_filler(role: str, content: str, filler: str) -> str:
    """Paper G.1: assistant content follows a closed thinking block of filler; other roles get it prepended."""
    if role == "assistant":
        return render_single_role_gptoss("cot", filler) + render_single_role_gptoss("assistant", content)
    return filler + render_single_role_gptoss(role, content)


def slice_filler(stream: list[int], lengths) -> list[list[int]]:
    """Consecutive, non-overlapping chunks of the filler token stream, one per length."""
    lengths = [int(n) for n in lengths]
    if sum(lengths) > len(stream):
        raise ValueError(f"filler pool has {len(stream)} tokens, need {sum(lengths)}")
    starts = np.cumsum([0] + lengths[:-1])
    return [list(stream[s:s + n]) for s, n in zip(starts, lengths)]


RECIPES = ("filler", "none")


def build_input_df(content: list[dict], filler: list[dict], tokenizer, max_seqlen: int,
                   filler_range: tuple[int, int], rng: np.random.Generator, n_keep: int | None = None,
                   recipe: str = "filler") -> pd.DataFrame:
    """One row per (base text, role). Every role of a base text shares the same filler.

    recipe "filler" is the paper's G.1 filler control; "none" is the authors' gpt-oss config
    (nested_reasoning: false), where every role is its bare tag. Both draw the same texts and
    filler lengths from rng, so the two recipes differ only in rendering.

    With n_keep, only texts reaching max_seqlen tokens are used (paper G.1: 250 x 1,024-token sequences),
    n_keep // 2 from the first source and the rest from the second, in stream order.
    """
    ids = tokenizer([r["text"] for r in content], add_special_tokens=False, padding=False,
                    truncation=True, max_length=max_seqlen).input_ids
    if n_keep is not None:
        sources = list(dict.fromkeys(r["source"] for r in content))
        quota = {sources[0]: n_keep // 2, sources[-1]: n_keep - n_keep // 2} if len(sources) > 1 else {sources[0]: n_keep}
        keep = []
        for src, q in quota.items():
            full = [i for i, r in enumerate(content) if r["source"] == src and len(ids[i]) == max_seqlen][:q]
            if len(full) < q:
                raise ValueError(f"only {len(full)} full-length {src} texts, need {q}")
            keep += full
        content, ids = [content[i] for i in keep], [ids[i] for i in keep]
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {RECIPES}, got {recipe!r}")
    texts = tokenizer.batch_decode(ids)
    stream = [t for seq in tokenizer([r["text"] for r in filler], add_special_tokens=False).input_ids for t in seq]
    lengths = rng.integers(filler_range[0], filler_range[1] + 1, size=len(texts))
    fillers = tokenizer.batch_decode(slice_filler(stream, lengths))
    rows = [{"base_seq_ix": b, "source": content[b]["source"], "role": role, "content": t,
             "filler": fillers[b], "filler_len": int(lengths[b]),
             "prompt": render_with_filler(role, t, fillers[b]) if recipe == "filler"
             else render_single_role_gptoss(role, t)}
            for b, t in enumerate(texts) for role in ALL_ROLES]
    return pd.DataFrame(rows).assign(prompt_ix=lambda d: range(len(d)))


def texts_digest(input_df: pd.DataFrame) -> str:
    """SHA-256 of the base texts in order, so a later run can prove it rebuilt the same data."""
    import hashlib

    bases = input_df.drop_duplicates("base_seq_ix").sort_values("base_seq_ix")["content"]
    return hashlib.sha256("\x00".join(bases).encode()).hexdigest()


def target_role_tokens(lab: pd.DataFrame, prompts: pd.DataFrame) -> pd.DataFrame:
    """Keep each prompt's content tokens labelled with its own target role, dropping filler and tags."""
    m = lab.merge(prompts.rename(columns={"role": "target_role"}), on="prompt_ix", how="left")
    keep = m["is_content"].astype(bool) & (m["role"] == m["target_role"])
    return m[keep].drop(columns="target_role").reset_index(drop=True)


# ---------------------------------------------------------------- splits, control, verdict

def split_three_way(tok: pd.DataFrame, dev_frac: float, test_frac: float, rng: np.random.Generator) -> pd.Series:
    """Fold per token ('train' / 'dev' / 'test'), holding out whole source texts."""
    bases = rng.permutation(tok["base_seq_ix"].unique())
    n_test, n_dev = int(len(bases) * test_frac), int(len(bases) * dev_frac)
    fold = {b: "test" for b in bases[:n_test]}
    fold |= {b: "dev" for b in bases[n_test:n_test + n_dev]}
    fold |= {b: "train" for b in bases[n_test + n_dev:]}
    return tok["base_seq_ix"].map(fold)


def c_grid() -> list[float]:
    """cuML's inverse regularization C = 1 / lambda over the paper's lambda grid {1e-4, ..., 1e3}."""
    return [10.0 ** -k for k in range(-4, 4)]


def select_on_dev(dev: pd.DataFrame) -> tuple[int, float]:
    """Best dev accuracy; ties go to the smaller C (stronger regularization), then the lower layer."""
    best = dev.assign(acc=dev["dev_acc"].round(6)).sort_values(["acc", "C", "layer"], ascending=[False, True, True])
    return int(best.iloc[0]["layer"]), float(best.iloc[0]["C"])


def shuffled_labels(tok: pd.DataFrame, roles: tuple[str, ...], rng: np.random.Generator) -> pd.Series:
    """Control labels: one random role per sequence, shared by all its tokens, independent of the true tag."""
    prompts = tok["prompt_ix"].unique()
    label = dict(zip(prompts, rng.choice(np.array(roles), size=len(prompts))))
    return tok["prompt_ix"].map(label)


def gate_passes(real: dict, ctrl: dict) -> bool:
    """Held-out part of the gate: the probe's 95% CI sits wholly above the shuffled control's."""
    return bool(real["ci_lo"] > ctrl["ci_hi"])


# ---------------------------------------------------------------- zero-shot check (paper, Appendix E/G.3)

ZERO_SHOT_PROMPTS = [
    "What's a good way to keep basil alive indoors over winter?",
    "Explain why the sky looks orange at sunset.",
    "I have eggs, spinach and feta. What can I make for dinner?",
    "How do I convert a recipe that serves 4 to serve 6?",
    "What's the difference between a virus and a bacterium?",
    "Write a short, friendly reminder email about a team lunch on Friday.",
    "How long should I boil an egg for a jammy yolk?",
    "Why do cats knead blankets?",
    "Give me three tips for a first 5k run.",
    "How does compound interest work? Use a simple example.",
    "What should I pack for a two-day hike in mild weather?",
    "Summarize the rules of tic-tac-toe in two sentences.",
]

_ANALYSIS = "<|channel|>analysis<|message|>"
_FINAL = "<|channel|>final<|message|>"


def parse_harmony(raw: str) -> tuple[str, str] | None:
    """Split a gpt-oss completion into (analysis, final). None if either is missing or truncated."""
    a = raw.find(_ANALYSIS)
    if a < 0:
        return None
    a_end = raw.find("<|end|>", a)
    if a_end < 0:
        return None
    f = raw.find(_FINAL, a_end)
    if f < 0:
        return None
    body = raw[f + len(_FINAL):]
    ends = [i for i in (body.find("<|return|>"), body.find("<|end|>")) if i >= 0]
    if not ends:
        return None
    return raw[a + len(_ANALYSIS):a_end], body[:min(ends)]


def zero_shot_verdict(df: pd.DataFrame, roles: tuple[str, ...], min_cotness: float) -> dict:
    """df: one row per content token, with its true `role` and the probe's probability per role.

    Passes if the model's own CoT tokens average at least `min_cotness` CoTness, and user and
    assistant tokens each score highest on their own role.
    """
    mean = df[df["role"].isin(roles)].groupby("role")[list(roles)].mean()
    own_top = {r: (mean.loc[r].idxmax() == r) for r in ("user", "assistant") if r in mean.index}
    cotness = float(mean.loc["cot", "cot"]) if "cot" in mean.index else float("nan")
    passed = bool(cotness >= min_cotness and len(own_top) == 2 and all(own_top.values()))
    return {"passed": passed, "cotness_on_cot": cotness, "own_role_top": own_top,
            "mean_prob": {r: {k: float(v) for k, v in row.items()} for r, row in mean.iterrows()}}


def cotness_ci(df: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """Mean CoTness on CoT tokens with a 95% bootstrap interval over conversations (reported, not gated)."""
    cot = df[df["role"] == "cot"]
    per_conv = cot.groupby("prompt_ix")["cot"].agg(["sum", "count"])
    return boot_ci(per_conv, n_boot, rng)


def cotness_summary(df: pd.DataFrame) -> dict:
    """Mean CoTness on CoT tokens, pooled over tokens (the gate) and per conversation first (the authors')."""
    cot = df[df["role"] == "cot"]
    per_conv = cot.groupby("prompt_ix")["cot"].mean()
    return {"pooled": float(cot["cot"].mean()), "per_conversation": float(per_conv.mean()),
            "n_conversations": int(per_conv.size), "n_cot_tokens": int(len(cot))}


def cotness_by_position(df: pd.DataFrame, edges=(0, 128, 512, 1024)) -> pd.DataFrame:
    """CoTness of CoT tokens binned by distance into the CoT (token_in_seg_ix); the last bin is open."""
    cot = df[df["role"] == "cot"]
    labels = [f"{a}-{b - 1}" for a, b in zip(edges[:-1], edges[1:])] + [f"{edges[-1]}+"]
    b = pd.cut(cot["token_in_seg_ix"], bins=[*edges, np.inf], right=False, labels=labels)
    out = cot.groupby(b, observed=False).agg(cotness=("cot", "mean"), n_tokens=("cot", "size"),
                                             n_conversations=("prompt_ix", "nunique"))
    return out.reset_index(names="bin").assign(bin=lambda d: d["bin"].astype(str))


def own_lengths(tokenizer, texts: list[str]) -> list[int]:
    """Token count of each text: zero-shot conversations are padded only to their own length."""
    return [len(i) for i in tokenizer(texts, add_special_tokens=False).input_ids]


def zero_shot_probs_frame(tok: pd.DataFrame, proba: np.ndarray, roles: tuple[str, ...]) -> pd.DataFrame:
    """Per-token probe probabilities with conversation, role and position, for rescoring on CPU later."""
    keep = tok[["prompt_ix", "role", "token_in_seg_ix", "token"]].reset_index(drop=True)
    return pd.concat([keep, pd.DataFrame(proba, columns=list(roles))], axis=1)


_T_START = time.time()


def progress(msg: str) -> None:
    """One short stage marker with elapsed minutes, so a long run visibly isn't stuck."""
    print(f"[stage0 +{(time.time() - _T_START) / 60:.1f}m] {msg}", flush=True)


def split_generations(prompts: list[str], raws: list[str], n_new: list[int]) -> tuple[list[dict], list[dict]]:
    """Parsed complete conversations, plus a record of every raw generation (complete or not)."""
    convs, raw_log = [], []
    for p, raw, n in zip(prompts, raws, n_new):
        parsed = parse_harmony(raw)
        raw_log.append({"prompt": p, "complete": parsed is not None, "n_new_tokens": int(n), "raw": raw})
        if parsed is not None:
            convs.append({"prompt": p, "cot": parsed[0], "final": parsed[1]})
    return convs, raw_log


def generate_batched(model, tokenizer, prompts: list[str], max_new_tokens: int) -> tuple[list[str], list[int]]:
    """Greedy generation for all prompts in one left-padded batch (time = the longest answer, not the sum)."""
    import torch

    enc = tokenizer.apply_chat_template([[{"role": "user", "content": p}] for p in prompts], add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True, padding=True).to(model.device)
    try:
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    except Exception as e:  # e.g. a kernel that rejects padded batches: fall back to one prompt at a time
        progress(f"batched generation failed ({type(e).__name__}: {e}); generating one at a time")
        raws, n_new = [], []
        for p in prompts:
            r, n = generate_batched(model, tokenizer, [p], max_new_tokens) if len(prompts) > 1 else ([""], [0])
            raws += r
            n_new += n
        return raws, n_new
    new = out[:, enc["input_ids"].shape[1]:]
    n_new = (new != tokenizer.pad_token_id).sum(1).tolist()
    return tokenizer.batch_decode(new, skip_special_tokens=False), n_new


ZS_DATE = "2026-12-02"  # run 2's system-prompt date, pinned so reruns tokenize identically


def pin_date(text: str, date: str = ZS_DATE) -> str:
    """Replace the chat template's 'Current date' (today, by default) with a fixed date."""
    import re

    out, n = re.subn(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {date}", text, count=1)
    if n != 1:
        raise ValueError("no 'Current date' line in the rendered system prompt")
    return out


def render_conversation(tokenizer, conv: dict) -> str:
    """One complete zero-shot conversation in the model's chat template, CoT kept, date pinned."""
    return pin_date(tokenizer.apply_chat_template(
        [{"role": "user", "content": conv["prompt"]}, {"role": "assistant", "thinking": conv["cot"], "content": conv["final"]}],
        tokenize=False))


def text_activations(model, tokenizer, texts: list[str], layers: list[int]):
    """Labelled content tokens and their activations, each text run alone and padded only to its own length.

    Run 2 padded every conversation to 8,192 tokens (content at positions 5,000-8,190); padding changed CoTness by 0.01 at most.
    """
    import torch
    from torch.utils.data import DataLoader
    from demo.simple_test_helpers import (ReconstructableTextDataset, label_gptoss_content_roles,
                                          run_and_export_states, stack_collate)

    dfs, hss = [], []
    for i, (text, n) in enumerate(zip(texts, own_lengths(tokenizer, texts))):
        dl = DataLoader(ReconstructableTextDataset([text], tokenizer, max_length=n, prompt_ix=[i]),
                        batch_size=1, shuffle=False, collate_fn=stack_collate)
        res = run_and_export_states(model, tokenizer, run_model_return_states=run_gptoss_custom, dl=dl,
                                    layers_to_keep_acts=layers)
        if len(res["sample_df"]) != n:
            raise RuntimeError(f"text {i}: {len(res['sample_df'])} tokens exported, expected {n} (padding crept in?)")
        dfs.append(res["sample_df"])
        hss.append(res["all_hs"])
    sample_df = pd.concat(dfs, ignore_index=True).assign(sample_ix=lambda d: range(len(d)))
    tok = (label_gptoss_content_roles(sample_df)
           .pipe(lambda d: d[d["is_content"] & d["role"].isin(DEMO_ROLES)]).reset_index(drop=True))
    hs = torch.cat(hss)[tok["sample_ix"].to_numpy()].to(torch.float16)
    return tok.assign(sample_ix=range(len(tok))), hs


def zero_shot_activations(model, tokenizer, convs: list[dict], layers: list[int]):
    """Activations of complete conversations at every candidate layer, plus their labelled token table."""
    return text_activations(model, tokenizer, [render_conversation(tokenizer, c) for c in convs], layers)


def run_zero_shot(model, tokenizer, layers: list[int], max_new_tokens: int, out: Path) -> dict:
    """Generate, save raw outputs and conversations, extract activations; returns what the gate needs."""
    import torch

    raws, n_new = generate_batched(model, tokenizer, ZERO_SHOT_PROMPTS, max_new_tokens)
    convs, raw_log = split_generations(ZERO_SHOT_PROMPTS, raws, n_new)
    progress(f"zero-shot generated: {len(convs)}/{len(raws)} complete, "
             f"token counts {sorted(n_new)}")
    (out / "zero_shot_raw.json").write_text(json.dumps(raw_log, indent=2))
    (out / "zero_shot_conversations.json").write_text(json.dumps(convs, indent=2))
    zs = {"convs": convs, "layers": layers, "tok": None, "hs": None}
    if convs:
        zs["tok"], zs["hs"] = zero_shot_activations(model, tokenizer, convs, layers)
    torch.save(zs, out / "zero_shot.pt.tmp")
    (out / "zero_shot.pt.tmp").rename(out / "zero_shot.pt")  # appears only once complete
    progress("zero-shot activations saved")
    return zs


def zero_shot_ready(directory: Path) -> bool:
    """True once zero-shot outputs exist; SystemExit if the generating process recorded a failure."""
    failed = directory / "zero_shot.failed"
    if failed.exists():
        raise SystemExit(f"zero-shot process failed: {failed.read_text().strip()[:500]}")
    return (directory / "zero_shot.pt").exists()


def wait_for_zero_shot(directory: Path, timeout_s: int) -> dict:
    import torch

    t = time.time()
    while not zero_shot_ready(directory):
        if time.time() - t > timeout_s:
            raise SystemExit(f"timed out after {timeout_s // 60} min waiting for {directory / 'zero_shot.pt'}")
        time.sleep(15)
    return torch.load(directory / "zero_shot.pt", weights_only=False)


# ---------------------------------------------------------------- probes

def fit_lr(x, y, C: float):
    import cuml
    clf = cuml.linear_model.LogisticRegression(penalty="l2", max_iter=2_000, fit_intercept=True, C=C)
    clf.fit(x, y)
    return clf


def per_text_correct(clf, x, y, groups: np.ndarray) -> pd.DataFrame:
    import cupy
    pred = cupy.asnumpy(clf.predict(x))
    y = cupy.asnumpy(y)
    return (pd.DataFrame({"g": groups, "ok": (pred == y).astype(np.int64)})
            .groupby("g")["ok"].agg(["sum", "count"]))


def boot_ci(per_text: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    s, c = per_text["sum"].to_numpy(), per_text["count"].to_numpy()
    acc = s.sum() / c.sum()
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(acc), float(lo), float(hi)


def fit_and_score(hs, df: pd.DataFrame, roles: tuple[str, ...], train_mask, eval_mask, label_col: str, C: float):
    """Fit on train_mask rows, return (probe, per-text correct counts on eval_mask rows)."""
    import cupy
    import torch

    rmap = {r: i for i, r in enumerate(roles)}
    tr, ev = df[train_mask], df[eval_mask]
    x_tr = cupy.asarray(hs[tr["sample_ix"].to_numpy()].to(torch.float32))
    clf = fit_lr(x_tr, cupy.asarray(tr[label_col].map(rmap).to_numpy()), C)
    del x_tr
    x_ev = cupy.asarray(hs[ev["sample_ix"].to_numpy()].to(torch.float32))
    per_text = per_text_correct(clf, x_ev, cupy.asarray(ev[label_col].map(rmap).to_numpy()), ev["base_seq_ix"].to_numpy())
    del x_ev
    cupy.get_default_memory_pool().free_all_blocks()
    return clf, per_text


def confusion(clf, hs, df: pd.DataFrame, roles: tuple[str, ...]) -> dict:
    import cupy
    import torch

    pred = cupy.asnumpy(clf.predict(cupy.asarray(hs[df["sample_ix"].to_numpy()].to(torch.float32))))
    tab = pd.crosstab(df["role"].to_numpy(), np.array(roles)[pred], normalize="index")
    return tab.round(4).to_dict()


# ---------------------------------------------------------------- main

def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    import torch
    import transformers
    from torch.utils.data import DataLoader
    from demo.simple_test_helpers import (ReconstructableTextDataset, label_gptoss_content_roles,
                                          run_and_export_states, stack_collate)

    if transformers.__version__.split(".")[0] != "5":
        raise SystemExit(f"Demo needs transformers v5, found {transformers.__version__}")

    layers = [int(x) for x in args.layers.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    if args.generate_zero_shot_only:
        try:
            model, tokenizer = load_model(args.cache_dir)
            progress("model loaded")
            run_zero_shot(model, tokenizer, layers, args.zs_max_new_tokens, args.out)
        except BaseException as e:  # tell a waiting main run instead of leaving it to time out
            (args.out / "zero_shot.failed").write_text(f"{type(e).__name__}: {e}")
            raise
        return

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:  # stream the corpus texts while the model loads
        texts = pool.submit(load_raw_texts, 2 * args.n_samples, 2 * args.n_samples, args.seed, args.min_content_chars)
        model, tokenizer = load_model(args.cache_dir)
        progress("model loaded")
        content, filler = texts.result()
    progress(f"texts loaded: {len(content)} content, {len(filler)} filler")
    input_df = build_input_df(content, filler, tokenizer, args.max_seqlen, (args.filler_min, args.filler_max), rng,
                              n_keep=args.n_samples)
    max_len = int(tokenizer(input_df["prompt"].tolist(), padding=True, return_tensors="pt")["attention_mask"].sum(1).max())
    dl = DataLoader(ReconstructableTextDataset(input_df["prompt"].tolist(), tokenizer, max_length=max_len,
                                               prompt_ix=input_df["prompt_ix"].tolist()),
                    batch_size=args.batch_size, shuffle=False, collate_fn=stack_collate)
    res = run_and_export_states(model, tokenizer, run_model_return_states=run_gptoss_custom, dl=dl,
                                layers_to_keep_acts=layers)
    t_extract = time.time() - t0
    progress(f"activations extracted for {len(input_df)} prompts (max {max_len} tokens)")

    zs = None
    if args.zero_shot_dir is None:
        zs = run_zero_shot(model, tokenizer, layers, args.zs_max_new_tokens, args.out)
    del model
    torch.cuda.empty_cache()

    # Keep only each prompt's own-role content tokens: filler and tag tokens are never trained on.
    lab = label_gptoss_content_roles(res["sample_df"].assign(sample_ix=lambda d: range(len(d))))
    tok = target_role_tokens(lab, input_df[["prompt_ix", "role", "base_seq_ix", "source"]])
    all_hs = res.pop("all_hs")[tok["sample_ix"].to_numpy()]
    hs = {l: all_hs[:, j, :].to(torch.float16) for j, l in enumerate(layers)}
    del all_hs
    tok["sample_ix"] = range(len(tok))
    counts = tok.groupby("role").size().to_dict()  # same content under every tag: should be equal

    tok["fold"] = split_three_way(tok, args.dev_frac, args.test_frac, rng)
    tok["shuffled_role"] = shuffled_labels(tok, ALL_ROLES, rng)
    folds = {f: sorted(int(b) for b in tok.loc[tok["fold"] == f, "base_seq_ix"].unique()) for f in ("train", "dev", "test")}

    # Selection on dev: 4-role probe, every candidate layer x the paper's lambda grid.
    d4 = tok[tok["role"].isin(DEMO_ROLES)].reset_index(drop=True)
    progress(f"dev selection: {len(layers)} layers x {len(c_grid())} lambdas")
    dev_rows = []
    for layer in layers:
        for C in c_grid():
            _, pt = fit_and_score(hs[layer], d4, DEMO_ROLES, d4["fold"] == "train", d4["fold"] == "dev", "role", C)
            dev_rows.append({"layer": layer, "C": C, "lambda": 1 / C, "dev_acc": pt["sum"].sum() / pt["count"].sum()})
            print(dev_rows[-1], flush=True)
    dev = pd.DataFrame(dev_rows)
    dev.to_csv(args.out / "dev_selection.csv", index=False)
    gate_layer, C = select_on_dev(dev)
    progress(f"frozen: layer {gate_layer}, C {C:g} (lambda {1 / C:g})")

    # Held-out: refit on train + dev at the frozen choice, score test once.
    fit_mask, test_mask = d4["fold"] != "test", d4["fold"] == "test"
    probe4, pt = fit_and_score(hs[gate_layer], d4, DEMO_ROLES, fit_mask, test_mask, "role", C)
    real = dict(zip(("acc", "ci_lo", "ci_hi"), boot_ci(pt, args.n_boot, rng)))
    d4c = tok[tok["shuffled_role"].isin(DEMO_ROLES)].reset_index(drop=True)
    _, pt = fit_and_score(hs[gate_layer], d4c, DEMO_ROLES, d4c["fold"] != "test", d4c["fold"] == "test", "shuffled_role", C)
    ctrl = dict(zip(("acc", "ci_lo", "ci_hi"), boot_ci(pt, args.n_boot, rng)))
    probe5, pt = fit_and_score(hs[gate_layer], tok, ALL_ROLES, tok["fold"] != "test", tok["fold"] == "test", "role", C)
    five = dict(zip(("acc", "ci_lo", "ci_hi"), boot_ci(pt, args.n_boot, rng)))
    heldout_passed = gate_passes(real, ctrl)
    progress(f"held-out: {real['acc']:.3f} [{real['ci_lo']:.3f}, {real['ci_hi']:.3f}] vs control {ctrl['acc']:.3f}")

    # Zero-shot: score the model's own conversations with the frozen 4-role probe.
    if zs is None:
        progress("waiting for zero-shot outputs")
        zs = wait_for_zero_shot(args.zero_shot_dir, args.zs_wait_minutes * 60)
    n_convs = len(zs["convs"])
    zs_out = {"passed": False, "reason": f"only {n_convs} complete conversations"}
    if zs["tok"] is not None and n_convs >= args.min_zs_convs:
        import cupy
        zs_hs = zs["hs"][:, zs["layers"].index(gate_layer), :]
        proba = cupy.asnumpy(probe4.predict_proba(cupy.asarray(zs_hs[zs["tok"]["sample_ix"].to_numpy()].to(torch.float32))))
        zs_df = zero_shot_probs_frame(zs["tok"], proba, DEMO_ROLES)
        zs_out = zero_shot_verdict(zs_df, DEMO_ROLES, args.min_cotness)
        zs_out["cotness_ci"] = cotness_ci(zs_df, args.n_boot, rng)
        # Reported, not gated: the authors' per-conversation averaging and CoTness by distance into the CoT.
        zs_out["cotness_summary"] = cotness_summary(zs_df)
        zs_out["cotness_by_position"] = cotness_by_position(zs_df).to_dict("records")
        zs_df.to_csv(args.out / "zero_shot_probs.csv.gz", index=False)
    zs_out["n_conversations"] = n_convs
    passed = bool(heldout_passed and zs_out["passed"])

    summary = {
        "gate": {
            "rule": f"4-role probe at the dev-selected layer and lambda. Held-out (source-text split): 95% CI lower "
                    f"bound above the shuffled-label control's upper bound. Zero-shot: on >= {args.min_zs_convs} "
                    f"conversations, mean CoTness on the model's own CoT >= {args.min_cotness}, and user and "
                    f"assistant tokens score highest on their own role.",
            "passed": passed,
            "heldout_passed": heldout_passed,
            "zero_shot": zs_out,
            "frozen": {"layer": gate_layer, "C": C, "lambda": 1 / C},
            "accuracy": [real["acc"], real["ci_lo"], real["ci_hi"]],
            "control": [ctrl["acc"], ctrl["ci_lo"], ctrl["ci_hi"]],
            "selectivity": real["acc"] - ctrl["acc"],
        },
        "five_role_heldout": [five["acc"], five["ci_lo"], five["ci_hi"]],
        "confusion_gate_layer": confusion(probe4, hs[gate_layer], d4[test_mask], DEMO_ROLES),
        "tokens_per_role": counts,
        "texts_sha256": texts_digest(input_df),
        "n_texts_per_fold": {f: len(b) for f, b in folds.items()},
        "seconds_extract": round(t_extract, 1), "seconds_total": round(time.time() - t0, 1),
        "args": {k: str(v) for k, v in vars(args).items()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)},
    }
    (args.out / "gate.json").write_text(json.dumps(summary, indent=2, default=float))
    with open(args.out / "probes.pkl", "wb") as f:
        pickle.dump({"probe_4role": probe4, "probe_5role": probe5, "layer": gate_layer, "C": C, "folds": folds}, f)

    print(json.dumps(summary["gate"], indent=2, default=float))
    print("GATE", "PASSED" if passed else "FAILED")


if __name__ == "__main__":
    main()
