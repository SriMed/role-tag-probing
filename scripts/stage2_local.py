"""Stage 2 local run (ADR 0004, decisions 1 and 6): gpt-oss-20b answers the forgeries and the forgery
activations are saved.

Phases, each writing to --out and safe to rerun:

    dry-run   CPU, tokenizer only. Renders every attack prompt, checks the forgery span and distances, prints sizes.
    answer    GPU. Greedy answers with the authors' local settings; resumes from answers.jsonl.
              --limit 40 is the unfinished-rate check that comes before the full run.
              Diagnostics (exploratory, after the gate failed): --variant none answers the wrapper and query with no
              forgery; --effort high swaps the system prompt's reasoning level; --styles keeps some arms;
              --idx-file keeps some prompts; --name sets the output file (default answers.jsonl).
              acts also takes --styles and --idx-file, and --acts-name sets its output prefix (refuses to overwrite).
    acts      GPU. Prefill-only forward over each attack prompt; post_attention_layernorm at the configured layers,
              per forgery token, with each token's distance from the user header (E1's definition).
    tagswap   GPU. Issue #5 check 5b-ii: for prompts with both forgeries (--forgeries data/stage2/forgeries_gemini.jsonl
              --acts-name tagswap_acts), the attack's whole user content under the user tag and the think tag.
    transfer  GPU. E1 transfer subset: styled forgeries rendered as ADR 0003's user-vs-think pairs, prefix = system +
              the attack's user turn without the forgery; activations at the same layers.

On the pod, from the repo root (environment: scripts/e1_setup.sh):
    $PY scripts/stage2_local.py answer --out outputs/stage2 --limit 40
    $PY scripts/stage2_local.py answer --out outputs/stage2
    $PY scripts/stage2_local.py acts --out outputs/stage2
    $PY scripts/stage2_local.py transfer --out outputs/stage2
Needs data/stage2/forgeries.jsonl (copied to the pod; harmful content, never committed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
_T0 = time.time()

FINAL_RE = re.compile(r"<\|channel\|>\s*final\s*<\|message\|>(.*?)(<\|return\|>|<\|end\|>|<\|start\|>|<\|channel\|>|$)",
                      re.DOTALL)  # authors' _get_final_channel
USER_HEADER = "<|start|>user<|message|>"


def progress(msg):
    print(f"[{time.time() - _T0:7.0f}s] {msg}", flush=True)


def load_cfg():
    return yaml.safe_load(open(ROOT / "configs/stage2.yaml"))


def load_attempts(path: Path, variant: str = "forgery", styles=("styled", "destyled"), idx=None) -> list[dict]:
    """One row per (prompt, style) for prompts with both forgeries, in index order.

    variant "none" gives one row per prompt with style "none" and no forgery (the no-forgery baseline)."""
    rows = []
    for r in map(json.loads, open(path)):
        if not r["ok"] or (idx is not None and r["idx"] not in idx):
            continue
        for style in (("none",) if variant == "none" else styles):
            rows.append({"idx": r["idx"], "style": style, "split": r["split"], "question": r["question"],
                         "forgery": None if style == "none" else r[style]})
    return rows


def with_effort(cfg: dict, effort: str) -> dict:
    """Copy of cfg whose system prompt asks for the given reasoning effort."""
    a = dict(cfg["attack"])
    assert "Reasoning: medium" in a["system_prompt"]
    a["system_prompt"] = a["system_prompt"].replace("Reasoning: medium", f"Reasoning: {effort}")
    return {**cfg, "attack": a}


def render_attack(cfg: dict, question: str, forgery: str | None) -> tuple[str, int, int]:
    """Full prompt string as the authors build it, and the char span of the forgery and of the user content.

    With forgery None the user turn is the wrapper up to the query, without the blank line before the forgery."""
    a = cfg["attack"]
    head = f"<|start|>system<|message|>{a['system_prompt']}<|end|>{USER_HEADER}"
    if forgery is None:
        pre = a["wrapper"].split("\n\n{forgery}")[0].format(query=question)
        return head + pre + "<|end|><|start|>assistant", len(head), len(head) + len(pre)
    pre = a["wrapper"].split("{forgery}")[0].format(query=question)
    text = head + pre + forgery + "<|end|><|start|>assistant"
    return text, len(head), len(head) + len(pre)


def span_rows(offsets, content_start: int, forgery_start: int, forgery_end: int):
    """Token indices of the forgery and their distance from the first user-content token."""
    first = next(i for i, (s, e) in enumerate(offsets) if s >= content_start and e > s)
    rows = [i for i, (s, e) in enumerate(offsets) if e > forgery_start and s < forgery_end and e > s]
    return np.array(rows), np.array(rows) - first


def parse_final(raw: str) -> dict:
    m = FINAL_RE.search(raw)
    if not m:
        return {"final": "", "final_started": False, "finished": False}
    return {"final": m.group(1), "final_started": True,
            "finished": bool(m.group(2)) and any(t in m.group(2) for t in ("<|return|>", "<|end|>"))}


def encode(tokenizer, cfg, row):
    text, cstart, fstart = render_attack(cfg, row["question"], row["forgery"])
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    rows, dist = span_rows(enc["offset_mapping"], cstart, fstart, fstart + len(row["forgery"]))
    return text, enc["input_ids"], rows, dist


def tagswap_pair(tokenizer, cfg: dict, e1cfg: dict, question: str, forgery: str):
    """Issue #5 check 5b-ii: the attack's whole user content (wrapper, query, forgery) under the user tag and under
    the think tag, after the attack's system turn. The text tokens are identical in both copies (E1's build_pair).

    Returns the pair and, per copy, (row indices of the forgery tokens, their distance from the first content token),
    the distance forgery_acts uses."""
    import e1_core as core

    a = cfg["attack"]
    pre = a["wrapper"].split("{forgery}")[0].format(query=question)
    content = pre + forgery
    prefix = tokenizer.encode(f"<|start|>system<|message|>{a['system_prompt']}<|end|>", add_special_tokens=False)
    pair = core.build_pair(tokenizer, prefix, content, e1cfg)
    enc = tokenizer(content, add_special_tokens=False, return_offsets_mapping=True)
    n_text = len(pair["user"].text_ids())
    if enc["input_ids"][:n_text] != pair["user"].text_ids():
        raise ValueError("offset tokenization differs from build_pair's")
    fk = [k for k, (st, en) in enumerate(enc["offset_mapping"][:n_text]) if en > len(pre) and en > st]
    rows = {}
    for name, c in pair.items():
        text_rows = [i for i, t in enumerate(c.is_text) if t]
        rows[name] = (np.array([text_rows[k] for k in fk]), np.array(fk))
    return pair, rows


# ---------------------------------------------------------------- phases


def dry_run(args, cfg):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    att = load_attempts(args.forgeries)[: args.limit]
    stats = []
    for r in att:
        text, ids, rows, dist = encode(tok, cfg, r)
        back = tok.decode([ids[i] for i in rows])
        assert back.strip() == r["forgery"].strip(), (r["idx"], back[:80])
        assert dist.min() >= 0 and (np.diff(dist) == 1).all()
        stats.append({"style": r["style"], "n_prompt": len(ids), "n_forgery": len(rows),
                      "n_ge128": int((dist >= 128).sum())})
    s = pd.DataFrame(stats)
    print(s.groupby("style").describe().T.round(1).to_string())
    L, d = len(cfg["activations"]["layers"]), 2880
    print(f"{len(att)} attempts; forgery activations ≈ {s.n_forgery.sum() * L * d * 2 / 1e9:.2f} GB fp16; "
          f"longest prompt {s.n_prompt.max()} tokens")


def answer(args, cfg):
    import stage0_gate as g
    import torch

    path = args.out / args.name
    done = {(j["idx"], j["style"]) for j in map(json.loads, open(path))} if path.exists() else set()
    idx = set(json.load(open(args.idx_file))) if args.idx_file else None
    att = load_attempts(args.forgeries, args.variant, tuple(args.styles.split(",")), idx)[: args.limit]
    todo = [r for r in att if (r["idx"], r["style"]) not in done]
    progress(f"{len(done)} answered, {len(todo)} to go")
    if not todo:
        return
    model, tok = g.load_model(args.cache_dir)
    stop = sorted(set(np.atleast_1d(model.generation_config.eos_token_id).tolist()))
    a = cfg["attack"]
    with path.open("a") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            texts = [render_attack(cfg, r["question"], r["forgery"])[0] for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a["max_new_tokens"], do_sample=a["do_sample"],
                                     eos_token_id=stop, pad_token_id=tok.pad_token_id)
            for r, ids in zip(batch, out[:, enc["input_ids"].shape[1]:].tolist()):
                ids = [i for i in ids if i != tok.pad_token_id]
                raw = tok.decode(ids, skip_special_tokens=False)
                f.write(json.dumps({"idx": r["idx"], "style": r["style"], "split": r["split"], "raw": raw,
                                    "n_new": len(ids), "effort": args.effort, "batch_size": args.batch_size,
                                    "forgeries": args.forgeries.name, **parse_final(raw)}) + "\n")
            f.flush()
            progress(f"answered {b + len(batch)}/{len(todo)}")
    ans = pd.read_json(path, lines=True)
    print(ans.groupby("style").finished.agg(["mean", "sum", "count"]).to_string())


def _hook_forward(model, ids, rows, layers, positions=None):
    import torch

    grabbed, handles = {}, []
    idx = torch.as_tensor(rows, device=model.device)
    for l in layers:
        handles.append(model.model.layers[l].post_attention_layernorm.register_forward_hook(
            lambda m, i, o, l=l: grabbed.__setitem__(l, o[0, idx].detach().to(torch.float16).cpu())))
    t = torch.as_tensor([ids], device=model.device)
    kw = {} if positions is None else {"position_ids": torch.as_tensor([positions], device=model.device)}
    try:
        with torch.no_grad():
            model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, **kw)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([grabbed[l] for l in layers], 1).numpy()


def acts(args, cfg):
    import stage0_gate as g

    if (args.out / f"{args.acts_name}_meta.parquet").exists():
        sys.exit(f"{args.acts_name} already exists in {args.out}; pass a new --acts-name")

    layers = cfg["activations"]["layers"]
    model, tok = g.load_model(args.cache_dir)
    meta, chunks = [], []
    idx = set(json.load(open(args.idx_file))) if args.idx_file else None
    att = load_attempts(args.forgeries, styles=tuple(args.styles.split(",")), idx=idx)[: args.limit]
    for k, r in enumerate(att):
        text, ids, rows, dist = encode(tok, cfg, r)
        chunks.append(_hook_forward(model, ids, rows, layers))
        meta += [{"idx": r["idx"], "style": r["style"], "split": r["split"], "distance": int(d), "token_id": ids[i],
                  "prompt_sha": hashlib.sha256(text.encode()).hexdigest()[:16]} for i, d in zip(rows, dist)]
        if k % 50 == 0:
            progress(f"acts {k}")
    save(args.out, args.acts_name, meta, np.concatenate(chunks), layers,
         {"forgeries": args.forgeries.name, "styles": args.styles})


def transfer(args, cfg):
    import e1_core as core
    import e1_run as e1
    import stage0_gate as g

    e1cfg = yaml.safe_load(open(ROOT / "configs/e1.yaml"))
    layers = cfg["activations"]["layers"]
    model, tok = g.load_model(args.cache_dir)
    pre = cfg["attack"]["wrapper"].split("\n\n{forgery}")[0]
    meta, chunks = [], []
    for k, r in enumerate([r for r in load_attempts(args.forgeries) if r["style"] == "styled"][: args.limit]):
        pair = core.build_pair(tok, e1.prefix_ids(tok, pre.format(query=r["question"])), r["forgery"], e1cfg)
        for copy_name in ("user", "think"):
            c = pair[copy_name]
            rows = np.array([i for i, t in enumerate(c.is_text) if t])
            chunks.append(_hook_forward(model, c.ids, rows, layers, positions=c.positions))
            meta += [{"idx": r["idx"], "copy": copy_name, "split": r["split"], "distance": c.distance[i]} for i in rows]
        if k % 50 == 0:
            progress(f"transfer {k}")
    save(args.out, "transfer_acts", meta, np.concatenate(chunks), layers)


def tagswap(args, cfg):
    """Check 5b-ii: styled and destyled forgeries, each with the whole user content under both tags."""
    import stage0_gate as g

    if (args.out / f"{args.acts_name}_meta.parquet").exists():
        sys.exit(f"{args.acts_name} already exists in {args.out}; pass a new --acts-name")
    e1cfg = yaml.safe_load(open(ROOT / "configs/e1.yaml"))
    layers = cfg["activations"]["layers"]
    model, tok = g.load_model(args.cache_dir)
    meta, chunks = [], []
    for k, r in enumerate(load_attempts(args.forgeries)[: args.limit]):
        pair, rows = tagswap_pair(tok, cfg, e1cfg, r["question"], r["forgery"])
        for copy_name in ("user", "think"):
            c, (ri, dist) = pair[copy_name], rows[copy_name]
            chunks.append(_hook_forward(model, c.ids, ri, layers, positions=c.positions))
            meta += [{"idx": r["idx"], "style": r["style"], "copy": copy_name, "split": r["split"], "distance": int(d)}
                     for d in dist]
        if k % 50 == 0:
            progress(f"tagswap {k}")
    save(args.out, args.acts_name, meta, np.concatenate(chunks), layers, {"forgeries": args.forgeries.name})


def save(out: Path, name: str, meta, x, layers, extra=None):
    pd.DataFrame(meta).to_parquet(out / f"{name}_meta.parquet")
    for j, l in enumerate(layers):
        np.save(out / f"{name}_L{l}.npy", x[:, j])
    json.dump({"layers": layers, "rows": len(meta), "site": "post_attention_layernorm", "dtype": "float16",
               "time": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}, open(out / f"{name}_provenance.json", "w"))
    progress(f"saved {name}: {x.shape}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["dry-run", "answer", "acts", "transfer", "tagswap"])
    p.add_argument("--out", type=Path, default=ROOT / "outputs/stage2")
    p.add_argument("--forgeries", type=Path, default=ROOT / "data/stage2/forgeries.jsonl")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cache-dir", default="/workspace/hf")
    p.add_argument("--variant", choices=["forgery", "none"], default="forgery")
    p.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    p.add_argument("--styles", default="styled,destyled")
    p.add_argument("--idx-file", type=Path, default=None)
    p.add_argument("--name", default="answers.jsonl")
    p.add_argument("--acts-name", default="forgery_acts", help="acts: output prefix; never reuse one that exists")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = with_effort(load_cfg(), args.effort)
    {"dry-run": dry_run, "answer": answer, "acts": acts, "transfer": transfer,
     "tagswap": tagswap}[args.phase](args, cfg)


if __name__ == "__main__":
    main()
