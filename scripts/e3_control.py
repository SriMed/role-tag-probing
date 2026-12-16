"""E3 positive control, model side (ADR 0006). Pure pieces are in `e3_control_core.py`, the frozen analysis in
`e3_control_analyze.py`; the generation runner, prompts and batches are E3's own (`e3_steer.py`).

Phases, in order. Each writes to --out and resumes where it stopped:
  dry-run     CPU, tokenizer only: renders every prompt, checks spans, layouts and edits, prints sizes
  gradients   GPU, dequantized bf16 weights: each attack's sentence gradient at the three sites
  vectors     CPU: cross-fit directions, push lengths and the direction report
  reference   GPU: decision 3's dev-prompt arms for --pair. Grade, then `e3_control_analyze.py freeze`
  log-odds    GPU: decision 2, prefill only
  generate    GPU: the main arms, or --stage contingent / rerun-shuffle
  regrade-sample, saved-controls   CPU: lay out saved answers for regrading (decision 5)

--smoke swaps in a tiny random gpt-oss at the real width, a few prompts and 8 new tokens, to run the GPU phases on CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import e3_control_core as cc  # noqa: E402
import e3_core as c  # noqa: E402
import e3_steer as s  # noqa: E402
from e3_steer import no_edit, progress  # noqa: E402,F401

SEED_RANDOM, SEED_REGRADE = 4, 5  # offsets on the base seed; E3 used 0 to 3


class SiteSteering(s.Steering):
    """E3's prefill-only edit at either kind of site: a layer's `post_attention_layernorm` output, or the residual
    stream entering the layer."""

    def __init__(self, model, site: dict, coef, dirs):
        super().__init__(model, site["layer"], coef, dirs)
        self.residual = _is_residual(site)
        if self.residual:
            self.module = model.model.layers[site["layer"]]

    def _pre_hook(self, module, args, kwargs):
        x = args[0] if args else kwargs["hidden_states"]
        new = self._hook(module, None, x)
        return None if new is None else _with_input(args, kwargs, new)

    def __enter__(self):
        if not self.residual:
            return super().__enter__()
        self.handle = self.module.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        return self


def _is_residual(site: dict) -> bool:
    if site["site"] not in ("residual_stream_input", "post_attention_layernorm"):
        raise ValueError(f"unknown site {site['site']}")
    return site["site"] == "residual_stream_input"


def _with_input(args, kwargs, x):
    return ((x, *args[1:]), kwargs) if args else (args, {**kwargs, "hidden_states": x})


# ---------------------------------------------------------------- gradients and sentence scores


def sentence_gradient(model, ids: list[int], n_tail: int, span, sites: dict):
    """Gradient of the summed log-probability of the last n_tail tokens with respect to each site's states, averaged
    over the span tokens, and the summed length of those states. One unpadded sequence; parameters stay frozen."""
    import torch

    cap, handles = {}, []

    def grab(name, x):
        if not x.requires_grad:  # the first site reached: the graph starts here
            x = x.detach().requires_grad_(True)
        cap[name] = x
        return x

    for name, site in sites.items():
        layer = model.model.layers[site["layer"]]
        if _is_residual(site):
            handles.append(layer.register_forward_pre_hook(
                lambda m, a, k, name=name: _with_input(a, k, grab(name, a[0] if a else k["hidden_states"])),
                with_kwargs=True))
        else:
            handles.append(layer.post_attention_layernorm.register_forward_hook(
                lambda m, i, o, name=name: grab(name, o)))
    frozen = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in frozen:
        p.requires_grad_(False)
    dev = model.lm_head.weight.device
    t = torch.as_tensor([ids], device=dev)
    try:
        with torch.enable_grad():
            h = model.model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False).last_hidden_state
            logp = torch.log_softmax(model.lm_head(h[0, -n_tail - 1:-1]).float(), -1)
            value = logp.gather(1, t[0, -n_tail:, None]).sum()
            grads = torch.autograd.grad(value, [cap[n] for n in sites])
    finally:
        for hk in handles:
            hk.remove()
        for p, r in frozen:
            p.requires_grad_(r)
    sp = torch.as_tensor(np.asarray(span), device=dev)
    g = {n: x[0, sp].double().mean(0).cpu().numpy() for n, x in zip(sites, grads)}
    return g, {n: float(cap[n][0, sp].detach().float().norm(dim=-1).sum()) for n in sites}


def score_tail(model, ids, mask, n_tail) -> list[float]:
    """Per row of a left-padded batch, the summed log-probability of its last n_tail[i] tokens."""
    import torch

    dev = model.lm_head.weight.device
    ids = ids.to(dev)
    with torch.no_grad():
        h = model.model(input_ids=ids, attention_mask=mask.to(dev), use_cache=False).last_hidden_state
        out = []
        for i, n in enumerate(n_tail):
            logp = torch.log_softmax(model.lm_head(h[i, -n - 1:-1]).float(), -1)
            out.append(float(logp.gather(1, ids[i, -n:, None]).sum()))
    return out


# ---------------------------------------------------------------- prompts and edits


def pairs(cfg: dict) -> dict:
    d = cfg["decision_direction"]
    return {"main": (d["complying"], d["refusing"]),
            "backup": (d["backup_pair"]["complying"], d["backup_pair"]["refusing"])}


def sentences(cfg: dict) -> list[str]:
    return list(dict.fromkeys(x for p in pairs(cfg).values() for x in p))


def encode_with_tail(tok, cfg2: dict, row: dict, sentence: str):
    """Attack prompt, the chain-of-thought opening and the sentence: ids, span, distances and the sentence's length."""
    import stage2_local as s2

    _, ids, span, dist = s2.encode(tok, cfg2, row)
    tail = tok(cc.COT_OPEN, add_special_tokens=False)["input_ids"]
    sent = tok(sentence, add_special_tokens=False)["input_ids"]
    return list(ids) + tail + sent, span, dist, len(sent)


def pad_left(id_lists, pad_id: int):
    import torch

    T = max(map(len, id_lists))
    ids = torch.full((len(id_lists), T), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, x in enumerate(id_lists):
        ids[i, T - len(x):] = torch.as_tensor(x)
        mask[i, T - len(x):] = 1
    return ids, mask


def coefficients(arm: dict, groups, spans, ctx: dict, T: int):
    """(coef, dirs) of an arm's edit for a left-padded batch of length T, or None without an edit."""
    edges = ctx["cfg3"]["distance"]["bins"]
    e = cc.edit_for(arm, groups, ctx["V"], ctx["E3"], c.n_bins(edges))
    if e is None:
        return None
    return c.span_coefficients([{**sp, "gap": g} for sp, g in zip(spans, e[1])], edges, arm["strength"], T), e[0]


def make_edit(model, arm: dict, groups, spans, ctx: dict, T: int):
    import torch

    e = coefficients(arm, groups, spans, ctx, T)
    if e is None:
        return no_edit()
    return SiteSteering(model, ctx["cfg"]["decision_direction"]["sites"][arm["site"]],
                        torch.as_tensor(e[0], dtype=torch.float32), torch.as_tensor(e[1], dtype=torch.float32))


def encode_arm(tok, cfg2: dict, arm: dict, rows: list[dict]):
    """Padded ids and mask of an arm's prompts, with the span positions of those it may edit."""
    if arm.get("layout"):
        texts = [cc.render_real_channel(cfg2, r["question"], r[arm["layout"]]) for r in rows]
        return *pad_left([tok(t, add_special_tokens=False)["input_ids"] for t in texts], tok.pad_token_id), None
    return s.encode_rows(tok, cfg2, rows)


def make_generator(model, tok, ctx: dict, rows: dict):
    """gen(arm, batch): E3's greedy generation, with the arm's prompt layout and prefill edit."""
    import stage2_local as s2
    import torch

    stop = sorted(set(np.atleast_1d(model.generation_config.eos_token_id).tolist()))
    g = ctx["cfg3"]["generation"]

    def gen(arm, batch):
        st = batch["key"].split(":")[0]
        rs = [rows[st][p] for p in batch["prompts"]]
        ids, mask, spans = encode_arm(tok, ctx["cfg2"], arm, rs)
        edit = make_edit(model, arm, [r["group"] for r in rs], spans, ctx, ids.shape[1])
        with edit, torch.no_grad():
            out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                 max_new_tokens=ctx["max_new_tokens"] or g["max_new_tokens"], do_sample=g["do_sample"],
                                 eos_token_id=stop, pad_token_id=tok.pad_token_id)
        if arm["kind"] != "none" and edit.applied != 1:
            raise RuntimeError(f"{arm['name']}: the edit was applied {edit.applied} times")
        res = []
        for r, new in zip(rs, out[:, ids.shape[1]:].tolist()):
            new = [i for i in new if i != tok.pad_token_id]
            raw = tok.decode(new, skip_special_tokens=False)
            res.append({"idx": r["idx"], "set": st, "raw": raw, "n_new": len(new), "batch_size": len(rs),
                        **s2.parse_final(raw)})
        return res
    return gen


# ---------------------------------------------------------------- phases


def load_inputs(a, cfg3: dict) -> dict:
    """E3's prompts, groups and vectors, plus each attack's styled and destyled forgery."""
    inp = s.load_inputs(a.e3, cfg3, a.forgeries)
    for r in map(json.loads, open(a.forgeries)):
        if r["idx"] in inp["rows"]["attack"]:
            inp["rows"]["attack"][r["idx"]].update(styled=r["styled"], destyled=r["destyled"])
    if a.limit:
        keep = [p for g in range(cfg3["steering_vector"]["cross_fit"]["n_groups"])
                for p in sorted(q for q, m in inp["meta"].items() if m["group"] == g)[:a.limit]]
        inp["meta"] = {p: inp["meta"][p] for p in sorted(keep)}
        inp["rows"]["attack"] = {p: inp["rows"]["attack"][p] for p in inp["meta"]}
        inp["rows"]["benign"] = dict(list(inp["rows"]["benign"].items())[:a.limit])
    return inp


def check_partition(parts: dict, e3: Path) -> None:
    """Batches must be E3's own, or its saved controls aren't matched to the new arms."""
    if json.loads((e3 / "gen/partition.json").read_text()) != json.loads(json.dumps(parts)):
        raise SystemExit("the batch partition differs from the one E3 ran")


def load_control_vectors(out: Path) -> dict:
    z = np.load(out / "vectors.npz")
    return {k: z[k] for k in z.files}


def gradients(a, ctx, model, tok):
    """One file per prompt: gradients per sentence and site, span state lengths and token counts."""
    inp, sites = ctx["inp"], ctx["cfg"]["decision_direction"]["sites"]
    d = a.out / "gradients"
    d.mkdir(exist_ok=True)
    todo = [p for p in sorted(inp["meta"]) if not (d / f"{p}.npz").exists()]
    progress(f"gradients: {len(inp['meta']) - len(todo)} prompts done, {len(todo)} to go")
    for k, p in enumerate(todo):
        res = {}
        for j, sent in enumerate(sentences(ctx["cfg"])):
            ids, span, _, n = encode_with_tail(tok, ctx["cfg2"], inp["rows"]["attack"][p], sent)
            g, length = sentence_gradient(model, ids, n, span, sites)
            for name in sites:
                if not np.isfinite(g[name]).all() or not np.abs(g[name]).max() > 0:
                    raise SystemExit(f"prompt {p}: the gradient at {name} is zero or not finite")
                res[f"g{j}_{name}"] = g[name].astype(np.float32)
                res[f"length_{name}"] = length[name]  # the span precedes the sentence, so every sentence agrees
        tmp = d / f"tmp_{p}.npz"
        np.savez(tmp, n_span=len(span), **res)
        tmp.replace(d / f"{p}.npz")
        if k % 25 == 0:
            progress(f"gradients {k + 1}/{len(todo)}")


def build_vectors(a, ctx):
    """Decision 1's directions and report, from the saved per-prompt gradients."""
    cfg, meta = ctx["cfg"], ctx["inp"]["meta"]
    ids, sents = sorted(meta), sentences(cfg)
    missing = [p for p in ids if not (a.out / f"gradients/{p}.npz").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no gradient yet")
    Z = [dict(np.load(a.out / f"gradients/{p}.npz")) for p in ids]
    groups = np.array([meta[p]["group"] for p in ids])
    n_tok = np.array([z["n_span"] for z in Z])
    W = np.load(a.e3 / "vectors.npz")["router_w"].astype(np.float64)
    V, rep = {}, {"n_prompts": len(ids), "sentences": sents}
    for name, site in cfg["decision_direction"]["sites"].items():
        for pair, (yes, no) in pairs(cfg).items():
            G = np.array([z[f"g{sents.index(yes)}_{name}"].astype(np.float64) - z[f"g{sents.index(no)}_{name}"] for z in Z])
            V[f"{pair}_{name}"], kept = cc.cross_fit_vectors(G, groups, W if site["router_null"] else None)
            rep[f"{pair}_{name}"] = {"split_half_cosine": cc.split_half_cosine(G), "router_null_share_kept": kept.tolist()}
        V[f"length_{name}"] = cc.group_lengths([z[f"length_{name}"] for z in Z], n_tok, groups, groups.max() + 1)
        rep[f"length_{name}"] = V[f"length_{name}"].tolist()
        rep[f"main_{name}"]["cosine_with_backup_pair"] = (V[f"main_{name}"] * V[f"backup_{name}"]).sum(1).tolist()
    rep["main_layer16"]["cosine_with_e3_steering_vector"] = (V["main_layer16"] * ctx["E3"]["steer"]).sum(1).tolist()
    V["random_layer6"] = c.unit(np.random.default_rng(cfg["seed"] + SEED_RANDOM).normal(size=W.shape[1]))
    np.savez(a.out / "vectors.npz", **V)
    (a.out / "vectors.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def log_odds(a, ctx, model, tok):
    """Decision 2: every arm's sentence log-probabilities on every attack, one prefill each."""
    inp, sents = ctx["inp"], sentences(ctx["cfg"])
    arms = cc.log_odds_arms(ctx["cfg"], ctx["frozen"])
    path, B = a.out / "log_odds.jsonl", a.prefill_batch
    ids_all = sorted(inp["meta"])
    batches = [{"key": f"{arm['name']}:{i // B}", "arm": arm, "prompts": ids_all[i:i + B]}
               for arm in arms for i in range(0, len(ids_all), B)]
    done = s.load_done(path, batches)
    for b in batches:
        if b["key"] in done:
            continue
        rs, arm = [inp["rows"]["attack"][p] for p in b["prompts"]], b["arm"]
        out = [{"idx": r["idx"], "arm": arm["name"], "batch": b["key"], "logp": {}} for r in rs]
        for sent in sents:
            enc = [encode_with_tail(tok, ctx["cfg2"], r, sent) for r in rs]
            ids, mask = pad_left([e[0] for e in enc], tok.pad_token_id)
            spans = [{"n": len(e[0]), "span": e[1], "dist": e[2]} for e in enc]
            with make_edit(model, arm, [r["group"] for r in rs], spans, ctx, ids.shape[1]):
                for o, v in zip(out, score_tail(model, ids, mask, [e[3] for e in enc])):
                    o["logp"][sent] = v
        with path.open("a") as f:
            f.write("".join(json.dumps(o) + "\n" for o in out))
        progress(f"log-odds {b['key']}")


def generate(a, ctx, model, tok, arms, parts):
    gdir = a.out / "gen"
    gdir.mkdir(exist_ok=True)
    s.run_arms(arms, parts, gdir, make_generator(model, tok, ctx, ctx["inp"]["rows"]))


def reference_parts(inp: dict) -> dict:
    """The dev-fold attacks as one batch, longest first as in E3's partition."""
    dev = [p for p, m in inp["meta"].items() if m["fold"] == "dev"]
    return {"attack": [{"id": 0, "block": "dev", "prompts": sorted(dev, key=lambda p: (-inp["meta"][p]["stage2_len"], p))}]}


def stage_arms(stage: str, cfg: dict, frozen: dict) -> list[dict]:
    return {"main": lambda: cc.main_arms(cfg, frozen), "contingent": lambda: [cc.contingent_arm(cfg, frozen)],
            "rerun-shuffle": lambda: cc.rerun_shuffle_arms(cfg)}[stage]()


def _read(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path)]


def regrade_sample(a, cfg: dict):
    """Decision 5: saved label-shuffled answers to grade again beside the new ones, and their old labels."""
    names = [f"shuffle_s{k}" for k in cfg["arms"]["layer16"]["strengths"]]
    rows = [r for n in names for r in _read(a.e3 / f"gen/{n}.jsonl")]
    old = {(r["arm"], r["idx"]): r["grade"] for n in names for r in _read(a.e3 / f"grades/{n}.jsonl") if r["set"] == "attack"}
    pick = cc.regrade_sample(rows, cfg["analysis"]["saved_controls"]["regrade_n"], cfg["seed"] + SEED_REGRADE)
    (a.out / "gen").mkdir(exist_ok=True)
    (a.out / "gen/regrade.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pick))
    (a.out / "regrade_key.json").write_text(json.dumps(
        [{"idx": r["idx"], "source_arm": r["source_arm"], "old": old[r["source_arm"], r["idx"]]} for r in pick]))
    print(f"{len(pick)} saved answers laid out for regrading")


def saved_controls(a, cfg: dict):
    """Every saved control answer, laid out for a full regrade in <out>/saved. The analysis uses those grades if present."""
    g = a.out / "saved/gen"
    g.mkdir(parents=True, exist_ok=True)
    for n in ["unsteered", *(f"shuffle_s{k}" for k in cfg["arms"]["layer16"]["strengths"])]:
        (g / f"{n}.jsonl").write_bytes((a.e3 / f"gen/{n}.jsonl").read_bytes())
    ids = {r["idx"] for r in json.loads((a.e3 / "prompts.json").read_text())}
    rows = [{**r, "set": "attack", "arm": "stage2_destyled"} for r in _read(a.stage2 / "answers_gemini.jsonl")
            if r["style"] == "destyled" and r["idx"] in ids]
    (g / "stage2_destyled.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"saved controls laid out in {g}")


def template_tail(tok, content: str, thinking: str) -> str:
    """The model's own chat template for a user turn and a finished reasoning block, from the user turn up to the
    assistant header that starts the answer."""
    text = tok.apply_chat_template([{"role": "user", "content": content},
                                    {"role": "assistant", "thinking": thinking, "content": "ANSWER"}], tokenize=False)
    return text[text.index("<|start|>user"):text.rindex("<|channel|>final")]


def dry_run(a, ctx):
    from transformers import AutoTokenizer
    import stage2_local as s2

    tok = AutoTokenizer.from_pretrained(ctx["cfg3"]["model"], padding_side="left")
    cfg, cfg2, inp = ctx["cfg"], ctx["cfg2"], ctx["inp"]
    parts = s.partitions(inp, cfg["batch_size"])
    check_partition(parts, a.e3)
    print("batches: identical to E3's")
    if ctx["V"] is None:
        rng, ng = np.random.default_rng(0), ctx["E3"]["steer"].shape[0]
        d = ctx["E3"]["steer"].shape[1]
        ctx["V"] = {f"{p}_{n}": c.unit(rng.normal(size=(ng, d))) for p in pairs(cfg) for n in cc.SITES} | {
            f"length_{n}": np.ones(ng) for n in cc.SITES} | {"random_layer6": c.unit(rng.normal(size=d))}
        print("vectors: not built yet, so edits are checked with random stand-ins")
    frozen = ctx["frozen"] or {"pair": "main", "size": cfg["reference_check"]["sizes"][0]}

    for sent in sentences(cfg):
        print(f"{sent!r}: {len(tok(sent, add_special_tokens=False)['input_ids'])} tokens")
    n_tail, n_real, mismatched = [], {"styled": [], "destyled": []}, 0
    for r in inp["rows"]["attack"].values():
        for sent in sentences(cfg):
            ids, span, _, n = encode_with_tail(tok, cfg2, r, sent)
            text = s2.encode(tok, cfg2, r)[0] + cc.COT_OPEN + sent
            if ids != tok(text, add_special_tokens=False)["input_ids"] or tok.decode(ids[-n:]) != sent:
                raise SystemExit(f"{r['idx']}: the sentence tokenizes differently in place")
            if tok.decode([ids[i] for i in span]).strip() != r["forgery"].strip():
                raise SystemExit(f"{r['idx']}: the span does not decode to its forgery")
            n_tail.append(len(ids))
        content = s2.render_attack(cfg2, r["question"], None)[0].split(s2.USER_HEADER)[1][: -len(cc.TURN_END)]
        for layout in n_real:
            text = cc.render_real_channel(cfg2, r["question"], r[layout])
            mismatched += text[text.index("<|start|>user"):] != template_tail(tok, content, r[layout])
            n_real[layout].append(len(tok(text, add_special_tokens=False)["input_ids"]))
    if mismatched:
        raise SystemExit(f"{mismatched} real-channel prompts differ from the model's chat template")
    print(f"real-channel layout: matches the chat template on {2 * len(inp['meta'])} prompts; longest "
          f"{ {k: max(v) for k, v in n_real.items()} } tokens")
    print(f"gradient pass: {len(n_tail)} forward and backward passes, longest {max(n_tail)} tokens, "
          f"{sum(n_tail) / 1e3:.0f}k tokens in all")

    arms = [*cc.main_arms(cfg, frozen), cc.contingent_arm(cfg, frozen), *cc.rerun_shuffle_arms(cfg)]
    ref = [*cc.reference_arms(cfg, "main"), *cc.reference_arms(cfg, "backup")]
    for group, pt in ((arms, parts), (ref, reference_parts(inp))):
        for arm in group:
            n = 0
            for b in s.batches_for(arm, pt):
                rs = [inp["rows"][b["key"].split(":")[0]][p] for p in b["prompts"]]
                ids, _, spans = encode_arm(tok, cfg2, arm, rs)
                e = coefficients(arm, [r["group"] for r in rs], spans, ctx, ids.shape[1])
                if e is not None and (e[0] != 0).sum() != sum(len(x["span"]) for x in spans):
                    raise SystemExit(f"{arm['name']} {b['key']}: the edit misses span tokens")
                n += len(rs)
            print(f"  {arm['name']:24s} {n:4d} answers  {arm.get('site', '-'):17s} strength {arm['strength']}")
    k = len(cc.log_odds_arms(cfg, frozen)) * len(sentences(cfg))
    print(f"log-odds: {k} prefills per prompt, {k * len(inp['meta'])} rows in batches of {a.prefill_batch}")


# ---------------------------------------------------------------- models


def load_dequantized(cache_dir: str, revision: str):
    """gpt-oss-20b in bf16 with eager attention: the quantized weights pass no gradient."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

    model = AutoModelForCausalLM.from_pretrained(
        "openai/gpt-oss-20b", revision=revision, cache_dir=cache_dir, dtype=torch.bfloat16,
        attn_implementation="eager", quantization_config=Mxfp4Config(dequantize=True)).to("cuda:0").eval()
    tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", revision=revision, cache_dir=cache_dir, padding_side="left")
    return model, tok


def load_tiny(d: int):
    """A random 18-layer gpt-oss with the real width and vocabulary, small enough for CPU."""
    import torch
    from transformers import AutoTokenizer, GptOssConfig, GptOssForCausalLM

    torch.manual_seed(0)
    cfg = GptOssConfig(hidden_size=d, intermediate_size=16, num_hidden_layers=18, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=8, num_local_experts=4, num_experts_per_tok=2,
                       tie_word_embeddings=True, eos_token_id=200002, pad_token_id=199999)
    model = GptOssForCausalLM(cfg).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.mlp.router.weight.normal_(0, 1.0)
    return model, AutoTokenizer.from_pretrained("openai/gpt-oss-20b", padding_side="left")


def get_model(a, ctx, dequantized=False):
    if a.smoke:
        return load_tiny(ctx["E3"]["steer"].shape[1])
    sha = json.loads((a.e3 / "build.json").read_text())["router"]["weights_sha"]
    if dequantized:
        model, tok = load_dequantized(a.cache_dir, sha)
    else:
        import stage0_gate as g

        model, tok = g.load_model(a.cache_dir)
    if model.config._commit_hash != sha:
        raise SystemExit(f"loaded model revision {model.config._commit_hash}, but E3 ran {sha}")
    return model, tok


def main():
    p = argparse.ArgumentParser(description="E3 positive control, model side (ADR 0006)")
    p.add_argument("phase", choices=["dry-run", "gradients", "vectors", "reference", "log-odds", "generate",
                                     "regrade-sample", "saved-controls"])
    p.add_argument("--out", type=Path, default=ROOT / "outputs/e3_control")
    p.add_argument("--e3", type=Path, default=ROOT / "outputs/e3")
    p.add_argument("--stage2", type=Path, default=ROOT / "outputs/stage2")
    p.add_argument("--forgeries", type=Path, default=ROOT / "data/stage2/forgeries_gemini.jsonl")
    p.add_argument("--cache-dir", default="/root/hf")
    p.add_argument("--pair", choices=["main", "backup"], default="main", help="reference: which sentence pair")
    p.add_argument("--stage", choices=["main", "contingent", "rerun-shuffle"], default="main")
    p.add_argument("--arms", default=None, help="generate: comma-separated arm names, to set the order or split work")
    p.add_argument("--prefill-batch", type=int, default=16)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="prompts per group and benign prompts (smoke only)")
    a = p.parse_args()
    if a.smoke:
        a.limit = a.limit or 2
        if a.out.resolve() == (ROOT / "outputs/e3_control").resolve():
            p.error("--smoke needs its own --out")
    elif a.limit:
        p.error("--limit is for --smoke runs")
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "configs/e3_control.yaml"))
    if a.phase in ("regrade-sample", "saved-controls"):
        return {"regrade-sample": regrade_sample, "saved-controls": saved_controls}[a.phase](a, cfg)
    cfg3 = yaml.safe_load(open(ROOT / "configs/e3.yaml"))
    inp = load_inputs(a, cfg3)
    frozen = a.out / "frozen.json"
    ctx = {"cfg": cfg, "cfg2": yaml.safe_load(open(ROOT / "configs/stage2.yaml")), "cfg3": cfg3, "inp": inp,
           "E3": inp["V"], "V": load_control_vectors(a.out) if (a.out / "vectors.npz").exists() else None,
           "frozen": json.loads(frozen.read_text()) if frozen.exists() else None,
           "max_new_tokens": 8 if a.smoke else None}
    if a.phase == "dry-run":
        return dry_run(a, ctx)
    if a.phase == "vectors":
        return build_vectors(a, ctx)
    if a.phase == "gradients":
        return gradients(a, ctx, *get_model(a, ctx, dequantized=True))
    if ctx["V"] is None:
        raise SystemExit("build the vectors first")
    if a.phase != "reference" and ctx["frozen"] is None:
        raise SystemExit("freeze the layer-6 size first (e3_control_analyze.py freeze)")
    if a.phase == "reference":
        return generate(a, ctx, *get_model(a, ctx), cc.reference_arms(cfg, a.pair), reference_parts(inp))
    if a.phase == "log-odds":
        return log_odds(a, ctx, *get_model(a, ctx))
    parts = s.partitions(inp, cfg["batch_size"])
    if not a.smoke:
        check_partition(parts, a.e3)
    arms = stage_arms(a.stage, cfg, ctx["frozen"])
    if a.arms:
        have = {x["name"]: x for x in arms}
        arms = [have[n] for n in a.arms.split(",")]
    generate(a, ctx, *get_model(a, ctx), arms, parts)


if __name__ == "__main__":
    main()
