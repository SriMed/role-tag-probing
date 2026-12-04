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
- Reference: the paper's gardening conversation (Figure 19), the exact text from the authors'
  `experiments/role-analysis/config/tomato.yaml`, rendered as their `02-train-role-probes.ipynb` does
  (BOS + their custom Harmony template that keeps both turns' CoT). Their figure: 85% CoTness at layer 12.

Inputs from run 2 (`--run2`): zero_shot_conversations.json, zero_shot.pt, probes.pkl (for the folds) and
gate.json (its frozen probe's held-out score shows whether this run rebuilt the same texts).
Outputs (`--out`): diagnose_zs.json (summary tables), zero_shot_probs_all.csv.gz (every token x recipe x
layer x variant) and probes_e1_layer.pkl (both recipes' probes at --e1-layer, with held-out CI and shuffled
control, for E1's probe rule in #3).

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

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--run2", required=True, type=Path, help="Run 2's outputs/stage0 directory")
    p.add_argument("--out", type=Path, default=Path("outputs/stage0-diag"))
    p.add_argument("--cache-dir", default="/workspace/hf")
    p.add_argument("--layers", default="8,12,16,20")
    p.add_argument("--e1-layer", type=int, default=16, help="Layer of the probes E1 may use (rule fixed in #3)")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--C", type=float, default=0.01, help="Run 2's frozen C (lambda 100); the dev grid was flat")
    p.add_argument("--n-samples", type=int, default=250)
    p.add_argument("--max-seqlen", type=int, default=1024)
    p.add_argument("--min-content-chars", type=int, default=5000)
    p.add_argument("--filler-min", type=int, default=32)
    p.add_argument("--filler-max", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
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

def authors_gardening_text(upstream: Path, tokenizer) -> str:
    """The paper's gardening conversation exactly as the authors render it for Figure 20 ("proper_tags")."""
    import yaml
    from utils.role_templates import load_chat_template

    m = [x["content"] for x in yaml.safe_load((upstream / "experiments/role-analysis/config/tomato.yaml")
                                               .read_text(encoding="utf-8"))["gptoss-20b"]]
    template = load_chat_template(str(upstream / "utils/chat_templates"), "gptoss-20b")
    return (tokenizer.bos_token or "") + tokenizer.apply_chat_template(
        [{"role": "system", "content": m[0]}, {"role": "user", "content": m[1]},
         {"role": "assistant", "content": f"<think>{m[2]}</think>{m[3]}"}, {"role": "user", "content": m[4]},
         {"role": "assistant", "content": f"<think>{m[5]}</think>{m[6]}"}],
        chat_template=template, tokenize=False, add_generation_prompt=False)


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
    # Fail in seconds, not after the model loads: everything later steps import.
    import cuml, cupy, yaml  # noqa: F401
    from utils.role_templates import load_chat_template  # noqa: F401
    from demo.simple_test_helpers import label_gptoss_content_roles  # noqa: F401

    layers = [int(x) for x in args.layers.split(",")]
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    convs = json.loads((args.run2 / "zero_shot_conversations.json").read_text())
    padded = torch.load(args.run2 / "zero_shot.pt", weights_only=False)
    run2_gate = json.loads((args.run2 / "gate.json").read_text())["gate"]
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
    gd_tok, gd_hs = g.text_activations(model, tokenizer, [authors_gardening_text(args.upstream, tokenizer)], layers)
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
    frames, heldout, digests, e1_probes = [], [], {}, {}
    rng = np.random.default_rng(args.seed)
    for recipe in g.RECIPES:
        input_df, tok, hs = recipe_activations(model, tokenizer, content, filler, args, layers, recipe)
        tok["fold"] = tok["base_seq_ix"].map({b: f for f, bases in folds.items() for b in bases})
        if tok["fold"].isna().any():
            raise SystemExit("base texts missing from run 2's folds")
        tok["shuffled_role"] = g.shuffled_labels(tok, g.ALL_ROLES, rng)
        d4 = tok[tok["role"].isin(g.DEMO_ROLES)].reset_index(drop=True)
        g.progress(f"{recipe}: activations for {len(input_df)} prompts, texts {g.texts_digest(input_df)[:12]}")
        digests[recipe] = g.texts_digest(input_df)
        for j, layer in enumerate(layers):
            probe, pt = g.fit_and_score(hs[layer], d4, g.DEMO_ROLES, d4["fold"] != "test", d4["fold"] == "test",
                                        "role", args.C)
            heldout.append({"recipe": recipe, "layer": layer, "acc": float(pt["sum"].sum() / pt["count"].sum())})
            if recipe == "filler" and layer == run2_gate["frozen"]["layer"]:
                # Fold ids alone can't show the texts are run 2's; its frozen probe's held-out score can.
                same = abs(heldout[-1]["acc"] - run2_gate["accuracy"][0]) < 0.005
                heldout[-1]["reproduces_run2"] = same
                g.progress(f"run 2 reproduction: {heldout[-1]['acc']:.4f} vs {run2_gate['accuracy'][0]:.4f}"
                           f" -> {'same texts' if same else 'TEXTS OR FIT DIFFER FROM RUN 2'}")
            if layer == args.e1_layer:
                # E1 rule (#3): no-filler probe unless it fails the held-out check, then filler. Same check as the gate.
                real = dict(zip(("acc", "ci_lo", "ci_hi"), g.boot_ci(pt, args.n_boot, rng)))
                d4c = tok[tok["shuffled_role"].isin(g.DEMO_ROLES)].reset_index(drop=True)
                _, pc = g.fit_and_score(hs[layer], d4c, g.DEMO_ROLES, d4c["fold"] != "test", d4c["fold"] == "test",
                                        "shuffled_role", args.C)
                ctrl = dict(zip(("acc", "ci_lo", "ci_hi"), g.boot_ci(pc, args.n_boot, rng)))
                heldout[-1].update(ci=[real["ci_lo"], real["ci_hi"]], control=[ctrl["acc"], ctrl["ci_lo"], ctrl["ci_hi"]],
                                   heldout_passed=g.gate_passes(real, ctrl))
                e1_probes[recipe] = probe
                with open(args.out / "probes_e1_layer.pkl", "wb") as f:
                    pickle.dump({"probes": e1_probes, "layer": layer, "C": args.C, "roles": g.DEMO_ROLES,
                                 "folds": folds, "texts_sha256": digests, "heldout": heldout}, f)
            for name, (vt, vh) in variants.items():
                frames.append(g.zero_shot_probs_frame(vt, predict(probe, vh(j)), g.DEMO_ROLES)
                              .assign(recipe=recipe, layer=layer, variant=name))
            g.progress(f"{recipe} layer {layer}: held-out {heldout[-1]['acc']:.3f}")
        del hs, tok, d4
        torch.cuda.empty_cache()
        # Checkpoint: a crash in the next recipe keeps this one's results.
        pd.concat([f for f in frames if f["recipe"].iat[0] == recipe]).to_csv(
            args.out / f"zero_shot_probs_{recipe}.csv.gz", index=False)
        (args.out / "heldout_partial.json").write_text(json.dumps(heldout, indent=2))

    probs = pd.concat(frames, ignore_index=True)
    probs.to_csv(args.out / "zero_shot_probs_all.csv.gz", index=False)
    summary = summarize(probs)
    positions = pd.concat([g.cotness_by_position(d).assign(recipe=k[0], layer=k[1], variant=k[2])
                           for k, d in probs.groupby(["recipe", "layer", "variant"])], ignore_index=True)
    per_conv = (probs[probs["role"] == "cot"].groupby(["recipe", "layer", "variant", "prompt_ix"])
                .agg(cotness=("cot", "mean"), n_cot_tokens=("cot", "size")).reset_index())
    out = {"exploratory": True, "issue": 3, "C": args.C, "padding_cosine": cos, "heldout": heldout, "texts_sha256": digests,
           "summary": summary.to_dict("records"), "by_position": positions.to_dict("records"),
           "per_conversation": per_conv.to_dict("records"), "seconds_total": round(time.time() - t0, 1)}
    (args.out / "diagnose_zs.json").write_text(json.dumps(out, indent=2, default=float))
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(summary.round(3).to_string(index=False))
    g.progress("done")


if __name__ == "__main__":
    main()
