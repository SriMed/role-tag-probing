"""Stage 0 gate: do the reproduced perceived-role probes separate tags on held-out neutral text?

This follows the upstream demo notebook (demo/role-probe-demo.ipynb at the commit pinned in
stage0_setup.sh) step by step: same model load, same C4 + Dolma3 neutral text, same Harmony role
wrapping, same post_attention_layernorm activations with tag tokens dropped, same cuML logistic
regression. Four changes make it a gate rather than a demo:

1. Train/test is split by source text (base_seq_ix). The demo splits by prompt_ix, which is unique
   per (text, tag) variant, so the same text appears in train under one tag and in test under
   another. Both splits are reported, so the size of the difference is visible.
2. A shuffled-label control: each sequence gets a random role label (all its tokens share it),
   and an identical probe is fit. Selectivity = accuracy - control accuracy.
3. 95% bootstrap intervals over held-out source texts.
4. A zero-shot check, the paper's second validity criterion (Appendix G.3): gpt-oss-20b answers a
   few benign prompts, and the probe must read its own CoT tokens as CoT (paper: 85% CoTness,
   Appendix E) and identify the user and assistant tokens.

Gate = held-out probe's CI above the control's AND zero-shot check passes. Accuracy itself is
reported, not thresholded: the paper gives no held-out number to compare against.

The gate verdict uses only the pre-set gate layer (12, the demo's TEST_LAYER_IX) and the demo's
4-role probe, so no layer is selected after seeing results. A 5-role probe that adds the tool tag
is also reported, because the protocol's replication set uses tool tags.

Run on the GPU box with the upstream venv, from anywhere:
    $UPSTREAM/.venv/bin/python scripts/stage0_gate.py --upstream $UPSTREAM --out outputs/stage0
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
    p.add_argument("--cache-dir", default="/workspace/hf")
    p.add_argument("--n-samples", type=int, default=300, help="Source texts (demo uses 150; paper 250-400)")
    p.add_argument("--max-seqlen", type=int, default=512)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--layers", default="0,4,8,12,16,20")
    p.add_argument("--gate-layer", type=int, default=12)
    p.add_argument("--min-cotness", type=float, default=0.70,
                   help="Zero-shot floor on mean CoTness of the model's own CoT tokens (paper: 0.85)")
    p.add_argument("--zs-max-new-tokens", type=int, default=1024)
    p.add_argument("--min-zs-convs", type=int, default=8, help="Fewest complete conversations for a valid check")
    p.add_argument("--C", type=float, default=5.0e-3, help="Demo's logistic regression C")
    p.add_argument("--batch-size", type=int, default=32)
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


def load_raw_texts(n_samples: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    def take(ds, n, source):
        it, rows = iter(ds), []
        for _ in range(n):
            s = next(it, None)
            if s is None:
                break
            rows.append({"text": s["text"], "source": source})
        return rows

    c4 = load_dataset("allenai/c4", "en", split="validation", streaming=True).shuffle(seed=seed, buffer_size=50_000)
    dolma = load_dataset("allenai/dolma3_mix-150B-1025", split="train", revision="3a8349c",
                         streaming=True).shuffle(seed=seed, buffer_size=50_000)
    half = n_samples // 2
    return take(c4, half, "c4") + take(dolma, n_samples - half, "dolma3")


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


def build_input_df(raw: list[dict], tokenizer, max_seqlen: int) -> pd.DataFrame:
    ids = tokenizer([r["text"] for r in raw], add_special_tokens=False, padding=False,
                    truncation=True, max_length=max_seqlen).input_ids
    texts = tokenizer.batch_decode(ids)
    rows = [{"base_seq_ix": b, "source": raw[b]["source"], "role": role,
             "prompt": render_single_role_gptoss(role, t)}
            for b, t in enumerate(texts) for role in ALL_ROLES]
    return pd.DataFrame(rows).assign(prompt_ix=lambda d: range(len(d)))


# ---------------------------------------------------------------- splits, control, verdict

def split_by_source(tok: pd.DataFrame, test_frac: float, rng: np.random.Generator) -> pd.Series:
    """Test mask holding out whole source texts, so every tagged copy of a text sits on one side."""
    bases = tok["base_seq_ix"].unique()
    test = rng.choice(bases, size=max(1, int(len(bases) * test_frac)), replace=False)
    return tok["base_seq_ix"].isin(test)


def split_by_prompt(tok: pd.DataFrame, test_frac: float, rng: np.random.Generator) -> pd.Series:
    """The demo's split: holds out (text, tag) variants, so a text's other tags can sit in train."""
    prompts = tok["prompt_ix"].unique()
    test = rng.choice(prompts, size=max(1, int(len(prompts) * test_frac)), replace=False)
    return tok["prompt_ix"].isin(test)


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


_T_START = time.time()


def progress(msg: str) -> None:
    """One short stage marker with elapsed minutes, so a long run visibly isn't stuck."""
    print(f"[stage0 +{(time.time() - _T_START) / 60:.1f}m] {msg}", flush=True)


def generate_conversations(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[dict]:
    import torch

    convs = []
    for i, p in enumerate(prompts, 1):
        ids = tokenizer.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                            return_tensors="pt", return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        n_new = out.shape[1] - ids["input_ids"].shape[1]
        raw = tokenizer.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
        parsed = parse_harmony(raw)
        progress(f"zero-shot {i}/{len(prompts)}: {n_new} tokens, {'complete' if parsed else 'incomplete, dropped'}")
        if parsed is None:
            continue
        cot, final = parsed
        convs.append({"prompt": p, "cot": cot, "final": final, "text": tokenizer.apply_chat_template(
            [{"role": "user", "content": p}, {"role": "assistant", "thinking": cot, "content": final}],
            tokenize=False)})
    return convs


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


def run_probe(hs, df: pd.DataFrame, roles: tuple[str, ...], train_mask, test_mask, label_col: str,
              group_col: str, C: float, n_boot: int, rng) -> tuple[dict, object]:
    import cupy
    import torch

    rmap = {r: i for i, r in enumerate(roles)}
    tr, te = df[train_mask], df[test_mask]
    x_tr = cupy.asarray(hs[tr["sample_ix"].to_numpy()].to(torch.float32))
    x_te = cupy.asarray(hs[te["sample_ix"].to_numpy()].to(torch.float32))
    y_tr = cupy.asarray(tr[label_col].map(rmap).to_numpy())
    y_te = cupy.asarray(te[label_col].map(rmap).to_numpy())
    clf = fit_lr(x_tr, y_tr, C)
    acc, lo, hi = boot_ci(per_text_correct(clf, x_te, y_te, te[group_col].to_numpy()), n_boot, rng)
    del x_tr, x_te
    cupy.get_default_memory_pool().free_all_blocks()
    return {"acc": acc, "ci_lo": lo, "ci_hi": hi, "n_train_tok": len(tr), "n_test_tok": len(te)}, clf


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
    assert args.gate_layer in layers, "gate layer must be among extracted layers"
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    model, tokenizer = load_model(args.cache_dir)
    progress("model loaded")
    input_df = build_input_df(load_raw_texts(args.n_samples, args.seed), tokenizer, args.max_seqlen)
    max_len = int(tokenizer(input_df["prompt"].tolist(), padding=True, return_tensors="pt")["attention_mask"].sum(1).max())
    dl = DataLoader(ReconstructableTextDataset(input_df["prompt"].tolist(), tokenizer, max_length=max_len,
                                               prompt_ix=input_df["prompt_ix"].tolist()),
                    batch_size=args.batch_size, shuffle=False, collate_fn=stack_collate)
    res = run_and_export_states(model, tokenizer, run_model_return_states=run_gptoss_custom, dl=dl,
                                layers_to_keep_acts=layers)
    t_extract = time.time() - t0
    progress(f"activations extracted for {len(input_df)} prompts")

    # Zero-shot conversations: generate, then extract their activations while the model is loaded.
    convs = generate_conversations(model, tokenizer, ZERO_SHOT_PROMPTS, args.zs_max_new_tokens)
    (args.out / "zero_shot_conversations.json").write_text(json.dumps(convs, indent=2))
    zs_tok, zs_hs = None, None
    if convs:
        zs_dl = DataLoader(ReconstructableTextDataset([c["text"] for c in convs], tokenizer, max_length=8192,
                                                      prompt_ix=list(range(len(convs)))),
                           batch_size=1, shuffle=False, collate_fn=stack_collate)
        zs_res = run_and_export_states(model, tokenizer, run_model_return_states=run_gptoss_custom, dl=zs_dl,
                                       layers_to_keep_acts=[args.gate_layer])
        zs_hs = zs_res["all_hs"][:, 0, :].to(torch.float16)
        zs_tok = (label_gptoss_content_roles(zs_res["sample_df"].assign(sample_ix=lambda d: range(len(d))))
                  .pipe(lambda d: d[d["is_content"] & d["role"].isin(DEMO_ROLES)]).reset_index(drop=True))
    progress(f"zero-shot activations extracted ({len(convs)} complete conversations)")
    del model
    torch.cuda.empty_cache()

    sample_df = res["sample_df"].assign(sample_ix=lambda d: range(len(d)))
    all_hs = res.pop("all_hs")
    hs = {l: all_hs[:, j, :].to(torch.float16) for j, l in enumerate(layers)}
    del all_hs
    tok = (label_gptoss_content_roles(sample_df)
           .pipe(lambda d: d[d["is_content"] & d["role"].notna()])
           .merge(input_df[["prompt_ix", "base_seq_ix", "source"]], on="prompt_ix", how="left")
           .reset_index(drop=True))

    # Sanity: same content under every tag means equal token counts per role.
    counts = tok.groupby("role").size().to_dict()

    # Splits. Source-text split (the gate) and the demo's per-variant split (for comparison).
    tok["test_src"] = split_by_source(tok, args.test_frac, rng)
    tok["test_demo"] = split_by_prompt(tok, 0.1, rng)
    tok["shuffled_role"] = shuffled_labels(tok, ALL_ROLES, rng)
    bases = tok["base_seq_ix"].unique()
    test_bases = set(tok.loc[tok["test_src"], "base_seq_ix"].unique())

    progress(f"fitting probes: 2 role sets x {len(layers)} layers x 3 fits")
    rows, probes = [], {}
    for roles_name, roles in (("4role_demo", DEMO_ROLES), ("5role_with_tool", ALL_ROLES)):
        d = tok[tok["role"].isin(roles)].reset_index(drop=True)
        d_ctrl = d[d["shuffled_role"].isin(roles)].reset_index(drop=True)
        src_test, ctrl_test, demo_test = d["test_src"], d_ctrl["test_src"], d["test_demo"]
        for layer in layers:
            for split, label, frame, test_mask, group in (
                ("source_text", "role", d, src_test, "base_seq_ix"),
                ("source_text", "shuffled_role", d_ctrl, ctrl_test, "base_seq_ix"),
                ("demo_prompt_ix", "role", d, demo_test, "prompt_ix"),
            ):
                r, clf = run_probe(hs[layer], frame, roles, ~test_mask, test_mask, label, group,
                                   args.C, args.n_boot, rng)
                rows.append({"roles": roles_name, "layer": layer, "split": split, "labels": label, **r})
                print(rows[-1], flush=True)
                if split == "source_text" and label == "role":
                    probes[(roles_name, layer)] = clf

    results = pd.DataFrame(rows)
    results.to_csv(args.out / "probe_accuracy.csv", index=False)

    def get(roles, layer, split, labels):
        return results.query("roles == @roles and layer == @layer and split == @split and labels == @labels").iloc[0]

    real = get("4role_demo", args.gate_layer, "source_text", "role")
    ctrl = get("4role_demo", args.gate_layer, "source_text", "shuffled_role")
    heldout_passed = gate_passes(real, ctrl)

    zs = {"passed": False, "reason": f"only {len(convs)} complete conversations"}
    if zs_tok is not None and len(convs) >= args.min_zs_convs:
        import cupy
        clf = probes[("4role_demo", args.gate_layer)]
        proba = cupy.asnumpy(clf.predict_proba(cupy.asarray(zs_hs[zs_tok["sample_ix"].to_numpy()].to(torch.float32))))
        zs_df = pd.concat([zs_tok[["prompt_ix", "role"]].reset_index(drop=True),
                           pd.DataFrame(proba, columns=list(DEMO_ROLES))], axis=1)
        zs = zero_shot_verdict(zs_df, DEMO_ROLES, args.min_cotness)
        zs["cotness_ci"] = cotness_ci(zs_df, args.n_boot, rng)
    zs["n_conversations"] = len(convs)
    passed = bool(heldout_passed and zs["passed"])

    gate_test = tok[tok["role"].isin(DEMO_ROLES) & tok["base_seq_ix"].isin(test_bases)]
    summary = {
        "gate": {
            "rule": f"4-role probe at layer {args.gate_layer}. Held-out (source-text split): 95% CI lower bound "
                    f"above the shuffled-label control's upper bound. Zero-shot: on >= {args.min_zs_convs} "
                    f"conversations, mean CoTness on the model's own CoT >= {args.min_cotness}, and user and "
                    f"assistant tokens score highest on their own role.",
            "passed": passed,
            "heldout_passed": heldout_passed,
            "zero_shot": zs,
            "accuracy": [real.acc, real.ci_lo, real.ci_hi],
            "control": [ctrl.acc, ctrl.ci_lo, ctrl.ci_hi],
            "selectivity": real.acc - ctrl.acc,
        },
        "confusion_gate_layer": confusion(probes[("4role_demo", args.gate_layer)], hs[args.gate_layer], gate_test, DEMO_ROLES),
        "tokens_per_role": counts,
        "n_source_texts": int(len(bases)), "n_test_texts": len(test_bases),
        "seconds_extract": round(t_extract, 1), "seconds_total": round(time.time() - t0, 1),
        "args": {k: str(v) for k, v in vars(args).items()},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)},
    }
    (args.out / "gate.json").write_text(json.dumps(summary, indent=2, default=float))
    with open(args.out / "probes.pkl", "wb") as f:
        pickle.dump({"probes": probes, "layers": layers, "test_bases": sorted(int(b) for b in test_bases)}, f)

    print(json.dumps(summary["gate"], indent=2, default=float))
    print("GATE", "PASSED" if passed else "FAILED")


if __name__ == "__main__":
    main()
