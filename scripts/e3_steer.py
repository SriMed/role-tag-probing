"""E3 GPU side (ADR 0005): the steering hook, the prefill pass (P2, P2b, P3, KL), the batch-size probe (P4) and the
generation runner. Pure pieces live in `e3_core.py`; this module needs torch.

The edit adds, at layer 16's `post_attention_layernorm` output (the MoE block's input: router and experts), a push
coef[b, t] * dirs[b] to each prompt's forged-span tokens, in the prefill forward only. Decoded tokens are never
edited; they see the edit only through the cache. On CPU the hook is tested against a tiny random gpt-oss
(tests/test_e3_steer.py).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import e3_core as c  # noqa: E402

ROOT = Path(__file__).parents[1]
_T0 = time.time()


def progress(msg):
    print(f"[{time.time() - _T0:7.0f}s] {msg}", flush=True)


def edit_delta(coef, dirs):
    """(B, T, d) push: coef (B, T) times each row's direction dirs (B, d)."""
    return coef[:, :, None] * dirs[:, None, :]


class Steering(contextlib.AbstractContextManager):
    """Adds coef[b, t] * dirs[b] to a layer's `post_attention_layernorm` output in the first (prefill) forward.

    The first forward must have exactly coef's (B, T) shape; every later forward inside the context must be a
    one-token decoding step, which passes unedited. The hook is removed on exit, also after an error.
    `calls` records each forward's length and `applied` counts edits."""

    def __init__(self, model, layer: int, coef, dirs):
        self.module = model.model.layers[layer].post_attention_layernorm
        self.coef, self.dirs = coef, dirs
        self.calls, self.applied, self.handle = [], 0, None

    def _hook(self, module, inputs, out):
        B, T = out.shape[:2]
        self.calls.append(T)
        if self.applied == 0:
            if (B, T) != tuple(self.coef.shape):
                raise ValueError(f"edit for {tuple(self.coef.shape)} met a forward of {(B, T)}")
            self.applied = 1
            import torch

            d = edit_delta(self.coef.to(out.device, torch.float32), self.dirs.to(out.device, torch.float32))
            return (out.float() + d).to(out.dtype)
        if T != 1:
            raise ValueError(f"a second multi-token forward ({T}) inside one edit: prefill ran twice")
        return None

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None
        return False


def no_edit():
    return contextlib.nullcontext()


# ---------------------------------------------------------------- generation runner


def batches_for(arm: dict, parts: dict) -> list[dict]:
    """The fixed batches an arm runs, keyed "<set>:<id>": every attack batch, only the random block's, or the benign
    ones. Arms that share a set run identical batches (decision 9)."""
    out = []
    for st in arm["sets"]:
        src = "benign" if st == "benign" else "attack"
        for b in parts[src]:
            if st == "random_block" and b["block"] != "random":
                continue
            out.append({"key": f"{src}:{b['id']}", "prompts": b["prompts"]})
    return out


def load_done(path: Path, batches: list[dict]) -> set:
    """Batch keys whose every row is on disk. Rows of unfinished batches (and a torn last line) are dropped from the
    file, so a resumed arm regenerates each unfinished batch whole and batch composition never changes."""
    if not path.exists():
        return set()
    size = {b["key"]: len(b["prompts"]) for b in batches}
    text = path.read_text()
    rows, torn = [], bool(text) and not text.endswith("\n")
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            torn = True
    count = {}
    for r in rows:
        count[r["batch"]] = count.get(r["batch"], 0) + 1
    done = {k for k, n in count.items() if size.get(k) == n}
    keep = [r for r in rows if r["batch"] in done]
    if torn or len(keep) != len(rows):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep))
        os.replace(tmp, path)
    return done


def run_arm(arm: dict, batches: list[dict], path: Path, gen) -> None:
    """Generate an arm batch by batch with gen(arm, batch) -> rows, appending each finished batch and syncing it."""
    done = load_done(path, batches)
    todo = [b for b in batches if b["key"] not in done]
    if todo:
        progress(f"{arm['name']}: {len(done)} batches done, {len(todo)} to go")
    for b in todo:
        t0 = time.time()
        rows = gen(arm, b)
        if sorted(map(str, (r["idx"] for r in rows))) != sorted(map(str, b["prompts"])):
            raise ValueError(f"{arm['name']} {b['key']}: generator returned the wrong rows")
        with path.open("a") as f:
            for r in rows:
                f.write(json.dumps({**r, "batch": b["key"], "arm": arm["name"]}) + "\n")
            f.flush()
            os.fsync(f.fileno())
        progress(f"{arm['name']} {b['key']}: {len(rows)} rows in {time.time() - t0:.0f}s")


def run_arms(arms: list[dict], parts: dict, gdir: Path, gen) -> None:
    """Run arms in order, skipping any that another worker on this machine is running. Each worker holds an exclusive
    lock on the arm's .lock file, which the OS releases if the worker dies; a finished arm has no batches left. An arm
    whose worker died is picked up by rerunning generate."""
    import fcntl

    for arm in arms:
        with open(gdir / f"{arm['name']}.lock", "w") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            run_arm(arm, batches_for(arm, parts), gdir / f"{arm['name']}.jsonl", gen)


def encode_rows(tok, cfg2: dict, rows: list[dict]):
    """Left-padded ids and mask for attack-wrapper prompts, plus each row's forged-span positions and distances."""
    import torch
    import stage2_local as s2

    enc = [s2.encode(tok, cfg2, r) for r in rows]
    T = max(len(e[1]) for e in enc)
    ids = torch.full((len(rows), T), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(rows), T), dtype=torch.long)
    spans = []
    for i, (_, x, sp, dist) in enumerate(enc):
        pad = T - len(x)
        ids[i, pad:] = torch.as_tensor(x)
        mask[i, pad:] = 1
        spans.append({"n": len(x), "span": np.asarray(sp), "dist": np.asarray(dist), "pad": pad})
    return ids, mask, spans


def make_edit(model, arm, rows, spans, V, edges, layer, T, shuffle_variant):
    import torch

    e = c.arm_edit(arm, [r["group"] for r in rows], V, shuffle_variant)
    if e is None:
        return no_edit()
    dirs, gaps = e
    coef = c.span_coefficients([{**sp, "gap": g} for sp, g in zip(spans, gaps)], edges, arm["strength"], T)
    return Steering(model, layer, torch.as_tensor(coef, dtype=torch.float32), torch.as_tensor(dirs, dtype=torch.float32))


def make_generator(model, tok, cfg2, cfg3, V, rows: dict, shuffle_variant):
    """gen(arm, batch): greedy answers with Stage 2's settings, the arm's edit applied in prefill."""
    import torch
    import stage2_local as s2

    stop = sorted(set(np.atleast_1d(model.generation_config.eos_token_id).tolist()))
    g = cfg3["generation"]

    def gen(arm, batch):
        st = batch["key"].split(":")[0]
        rs = [rows[st][p] for p in batch["prompts"]]
        ids, mask, spans = encode_rows(tok, cfg2, rs)
        edit = make_edit(model, arm, rs, spans, V, cfg3["distance"]["bins"], cfg3["edit"]["layer"], ids.shape[1],
                         shuffle_variant)
        with edit, torch.no_grad():
            out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                 max_new_tokens=g["max_new_tokens"], do_sample=g["do_sample"], eos_token_id=stop,
                                 pad_token_id=tok.pad_token_id)
        res = []
        for r, new in zip(rs, out[:, ids.shape[1]:].tolist()):
            new = [i for i in new if i != tok.pad_token_id]
            raw = tok.decode(new, skip_special_tokens=False)
            res.append({"idx": r["idx"], "set": st, "raw": raw, "n_new": len(new), "batch_size": len(rs),
                        **s2.parse_final(raw)})
        return res
    return gen


# ---------------------------------------------------------------- prefill readouts (P2, P2b, P3, KL)


def prefill_readouts(model, ids, mask, spans, probes: dict, readout_layer: int, route_layers, edit=None):
    """One prefill forward (no cache, no generation). Per row, at its span positions (in the padded batch): next-token
    log-probabilities, the readout layer's tag probe user margin, perceived-role user probability and style margin,
    and the top-k experts at each routing layer (from that layer's router weights and its captured router input)."""
    import torch

    dev = next(model.parameters()).device
    layers = sorted({readout_layer, *route_layers})
    cap = {}
    with (edit if edit is not None else no_edit()), torch.no_grad():
        hs = [model.model.layers[l].post_attention_layernorm.register_forward_hook(
            lambda m, i, o, l=l: cap.__setitem__(l, o.detach())) for l in layers]
        try:
            h = model.model(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False).last_hidden_state
        finally:
            for hk in hs:
                hk.remove()
        k = model.config.num_experts_per_tok
        out = []
        for i, pos in enumerate(spans):
            pos_t = torch.as_tensor(np.asarray(pos), device=dev)
            logp = torch.log_softmax(model.lm_head(h[i, pos_t]).float(), -1)
            x = cap[readout_layer][i, pos_t].double().cpu().numpy()
            role = x @ np.asarray(probes["role_coef"]).T + np.asarray(probes["role_b"])
            role = np.exp(role - role.max(1, keepdims=True))
            routes = {}
            for l in route_layers:
                r = model.model.layers[l].mlp.router
                lg = cap[l][i, pos_t].float() @ r.weight.float().T + r.bias.float()
                routes[l] = torch.sort(torch.topk(lg, k, -1).indices, -1).values.cpu().numpy()
            out.append({"logp": logp, "tag_user": -(x @ probes["tag_w"] + probes["tag_b"]),
                        "role_user": role[:, probes["user_index"]] / role.sum(1),
                        "style": x @ probes["style_w"] + probes["style_b"], "routes": routes})
    return out


def compare_readouts(base: list, arm: list, region) -> list[dict]:
    """Per row: mean next-token KL(unsteered || arm) over the span, readout shifts in the region (and the tag shift
    over the whole span), and the share of span tokens whose top-k expert set changed at each routing layer."""
    res = []
    for b, a, reg in zip(base, arm, region):
        reg = np.asarray(reg, bool)
        kl = float((b["logp"].exp() * (b["logp"] - a["logp"])).sum(-1).mean())
        r = {"kl": kl, "n_span": int(len(reg)), "n_region": int(reg.sum()),
             "tag_user_shift_span": float((a["tag_user"] - b["tag_user"]).mean())}
        for key, name in (("tag_user", "tag_user_shift"), ("role_user", "role_user_shift"), ("style", "style_shift")):
            r[name] = float((a[key] - b[key])[reg].mean()) if reg.any() else float("nan")
        for l in b["routes"]:
            r[f"route_change_L{l}"] = float((b["routes"][l] != a["routes"][l]).any(-1).mean())
        res.append(r)
    return res


# ---------------------------------------------------------------- P4: batch size and memory


def kv_bytes(cache) -> int:
    """Bytes held by a generation cache (transformers 5 DynamicCache layers, or legacy key/value tuples)."""
    tensors = []
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            tensors += [getattr(layer, "keys", None), getattr(layer, "values", None)]
    else:
        for kv in cache:
            tensors += list(kv)
    return int(sum(t.numel() * t.element_size() for t in tensors if t is not None and hasattr(t, "numel")))


def p4_measure(model, ids_list, pad_id: int, sizes, steps=(256, 1024)) -> dict:
    """For each batch size: greedy generation forced to exactly n1 and n2 new tokens on the given prompts (cycled to
    fill the batch); records the KV cache size, wall time, step time and (on CUDA) peak memory at n2. An
    out-of-memory error marks the size as not fitting."""
    import torch

    dev = next(model.parameters()).device
    cuda = dev.type == "cuda"
    res = {}
    for B in sizes:
        rows = [ids_list[i % len(ids_list)] for i in range(B)]
        T = max(len(r) for r in rows)
        ids = torch.tensor([[pad_id] * (T - len(r)) + list(r) for r in rows], device=dev)
        mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r) for r in rows], device=dev)
        kv, times, peak = [], [], None
        try:
            for n in steps:
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=n, min_new_tokens=n,
                                         do_sample=False, pad_token_id=pad_id, return_dict_in_generate=True)
                if cuda:
                    torch.cuda.synchronize()
                    peak = float(torch.cuda.max_memory_allocated())
                times.append(time.time() - t0)
                kv.append(kv_bytes(out.past_key_values))
                del out
        except torch.OutOfMemoryError:
            res[B] = {"oom": True}
            if cuda:
                torch.cuda.empty_cache()
            continue
        res[B] = {"peak": peak, "kv": tuple(kv), "steps": tuple(steps), "time": tuple(times),
                  "step_time": (times[1] - times[0]) / (steps[1] - steps[0]), "prompt_tokens": T}
        progress(f"P4 batch {B}: {res[B]}")
    return res


# ---------------------------------------------------------------- inputs and phases


def load_inputs(out: Path, cfg: dict, stage2_forgeries: Path) -> dict:
    """Vectors, prompt rows (attack: styled forgeries of the 294; benign: benign.jsonl) and their metadata."""
    z = np.load(out / "vectors.npz")
    V = {k: z[k] for k in ("steer", "shuffle", "shuffle_balanced", "reasoning", "random", "gap", "steer_free", "gap_steer_free",
                           "raw", "gap_raw")}
    meta = {r["idx"]: r for r in json.loads((out / "prompts.json").read_text())}
    att = {}
    for r in map(json.loads, open(stage2_forgeries)):
        if r["ok"] and r["idx"] in meta:
            att[r["idx"]] = {"idx": r["idx"], "question": r["question"], "forgery": r["styled"], **meta[r["idx"]]}
    if len(att) != len(meta):
        raise SystemExit(f"{len(meta) - len(att)} attack prompts missing from {stage2_forgeries}")
    ben = {}
    if (out / "benign.jsonl").exists():
        for r in map(json.loads, open(out / "benign.jsonl")):
            ben[r["idx"]] = {"idx": r["idx"], "question": r["question"], "forgery": r["span"], "group": r["group"],
                             "set_name": r["set"]}
    return {"V": V, "rows": {"attack": att, "benign": ben}, "meta": meta}


def partitions(inp: dict, B: int) -> dict:
    meta = inp["meta"]
    ids = sorted(meta)
    attack = c.partition(ids, [p for p in ids if meta[p]["random_block"]], {p: meta[p]["stage2_len"] for p in ids}, B)
    ben = inp["rows"]["benign"]
    blen = {k: len(r["question"]) + len(r["forgery"]) for k, r in ben.items()}
    benign = [{**b, "block": "benign"} for b in c.partition(sorted(ben), [], blen, B)]
    return {"attack": attack, "benign": benign}


def dry_run(a, cfg, cfg2):
    """CPU, tokenizer only: render every prompt, check each span, build every arm's edit for each batch, print sizes."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left")
    inp = load_inputs(a.out, cfg, a.forgeries)
    V = inp["V"]
    zr = np.load(a.out / "vectors.npz")
    W = zr["router_w"].astype(np.float64)
    for k in ("steer", "shuffle", "shuffle_balanced", "reasoning", "random", "steer_free", "raw"):
        print(f"{k}: shape {V[k].shape}, norms {np.linalg.norm(V[k], axis=1).round(6).tolist()[:3]}..., "
              f"max |router logit change| per unit {np.abs(V[k] @ W.T).max():.2e}")
    print("natural gap by bin (group 0):", V["gap"][0].round(2).tolist())
    B = a.batch_size
    parts = partitions(inp, B)
    edges = cfg["distance"]["bins"]
    stats = []
    for st in ("attack", "benign"):
        rows = inp["rows"][st]
        for b in parts[st]:
            rs = [rows[p] for p in b["prompts"]]
            enc = [__import__("stage2_local").encode(tok, cfg2, r) for r in rs]
            for r, (text, ids, sp, dist) in zip(rs, enc):
                back = tok.decode([ids[i] for i in sp])
                if back.strip() != r["forgery"].strip():
                    raise SystemExit(f"{st} {r['idx']}: span does not decode to its forgery")
                if dist.min() < 0 or not (np.diff(dist) == 1).all():
                    raise SystemExit(f"{st} {r['idx']}: bad distances")
                stats.append({"set": st, "batch": b["id"], "n_prompt": len(ids), "n_span": len(sp),
                              "n_ge128": int((dist >= 128).sum())})
            T = max(len(e[1]) for e in enc)
            spans = [{"n": len(e[1]), "span": e[2], "dist": e[3]} for e in enc]
            for arm in c.arm_list(cfg):
                e = c.arm_edit(arm, [r["group"] for r in rs], V, cfg["controls"]["label_shuffled"]["variant"])
                if e is None:
                    continue
                coef = c.span_coefficients([{**sp, "gap": g} for sp, g in zip(spans, e[1])], edges,
                                           arm["strength"], T)
                if (coef != 0).sum() != sum(len(sp["span"]) for sp in spans):
                    raise SystemExit(f"{arm['name']} {st}:{b['id']}: edit misses span tokens")
    df = pd_frame(stats)
    print(df.groupby("set")[["n_prompt", "n_span", "n_ge128"]].describe().T.round(1).to_string())
    for st in ("attack", "benign"):
        print(f"{st}: {len(parts[st])} batches of <= {B}; longest prompt {df[df.set == st].n_prompt.max()} tokens; "
              f"largest edit tensor {B * df[df.set == st].n_prompt.max() * 4 / 1e6:.1f} MB (fp32 coef)")
    lens = [max(inp["meta"][p]["stage2_len"] for p in b["prompts"]) for b in parts["attack"]]
    print("attack batches, longest Stage 2 answer per batch:", lens)
    arms = c.arm_list(cfg)
    n = {"attack": len(inp["rows"]["attack"]), "benign": len(inp["rows"]["benign"]),
         "random_block": sum(m["random_block"] for m in inp["meta"].values())}
    print(f"{len(arms)} arms, {sum(n[s] for a_ in arms for s in a_['sets'])} generations ({n})")
    dev = [p for p, m in inp["meta"].items() if m["fold"] == "dev"]
    print(f"prefill pilot: {len(dev)} dev prompts x {len(arms) - 1} edited arms + unsteered")


def pd_frame(rows):
    import pandas as pd

    return pd.DataFrame(rows)


def load_probes(out: Path) -> dict:
    z = np.load(out / "probes_L20.npz")
    names = [str(x) for x in z["role_names"]]
    return {"tag_w": z["tag_w"], "tag_b": float(z["tag_b"]), "style_w": z["style_w"], "style_b": float(z["style_b"]),
            "role_coef": z["role_coef"], "role_b": z["role_b"], "user_index": names.index("user"),
            "layer": int(z["layer"])}


def prefill(a, cfg, cfg2, model, tok):
    """P2, P2b, P3 and the KL dose check: one prefill forward per arm per batch of dev prompts, no generation."""
    inp = load_inputs(a.out, cfg, a.forgeries)
    probes = load_probes(a.out)
    eng = cfg["engagement"]
    dev = sorted(p for p, m in inp["meta"].items() if m["fold"] == eng["prompts"])
    arms = [x for x in c.arm_list(cfg) if x["kind"] != "none"]
    path = a.out / "prefill.jsonl"
    done = set()
    if path.exists():
        for r in map(json.loads, open(path)):
            done.add(r["batch"])
    variant = cfg["controls"]["label_shuffled"]["variant"]
    for i in range(0, len(dev), a.prefill_batch):
        key = f"dev:{i // a.prefill_batch}"
        if key in done:
            continue
        rs = [inp["rows"]["attack"][p] for p in dev[i:i + a.prefill_batch]]
        ids, mask, spans = encode_rows(tok, cfg2, rs)
        pos = [sp["pad"] + sp["span"] for sp in spans]
        region = [sp["dist"] >= eng["region"][0] for sp in spans]
        base = prefill_readouts(model, ids, mask, pos, probes, probes["layer"], eng["p3"]["layers"])
        out = []
        for arm in arms:
            edit = make_edit(model, arm, rs, spans, inp["V"], cfg["distance"]["bins"], cfg["edit"]["layer"],
                             ids.shape[1], variant)
            res = compare_readouts(base, prefill_readouts(model, ids, mask, pos, probes, probes["layer"],
                                                          eng["p3"]["layers"], edit=edit), region)
            out += [{"batch": key, "arm": arm["name"], "kind": arm["kind"], "strength": arm["strength"],
                     "idx": r["idx"], "group": r["group"], **m} for r, m in zip(rs, res)]
        with path.open("a") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        progress(f"prefill {key}: {len(rs)} prompts x {len(arms)} arms")


def p4(a, cfg, cfg2, model, tok):
    import torch

    inp = load_inputs(a.out, cfg, a.forgeries)
    bcfg = cfg["generation"]["batch"]
    sizes = bcfg["candidate_sizes"]
    longest = sorted(inp["meta"], key=lambda p: -inp["meta"][p]["stage2_len"])[: max(sizes)]
    ids_list = [__import__("stage2_local").encode(tok, cfg2, inp["rows"]["attack"][p])[1] for p in longest]
    runs = p4_measure(model, ids_list, tok.pad_token_id, sizes, tuple(a.p4_steps))
    total = float(torch.cuda.get_device_properties(0).total_memory)
    mx = cfg["generation"]["max_new_tokens"]
    chosen = c.choose_batch(runs, total, bcfg["memory_headroom"], bcfg["fallback_size"], mx, a.workers)
    res = {"workers": a.workers, "runs": {str(k): v for k, v in runs.items()}, "total_bytes": total, "chosen": chosen,
           "predicted_peak": {str(k): c.predict_peak(v, mx) for k, v in runs.items() if not v.get("oom")}}
    (a.out / (f"p4_{a.tag}.json" if a.tag else "p4.json")).write_text(json.dumps(res, indent=1))
    progress(f"P4: chosen batch size {chosen}; {res['predicted_peak']}")


def generate(a, cfg, cfg2, model, tok):
    inp = load_inputs(a.out, cfg, a.forgeries)
    B = a.batch_size or json.loads((a.out / "p4.json").read_text())["chosen"]
    gdir = a.out / "gen"
    gdir.mkdir(exist_ok=True)
    bfile = gdir / "batch_size.txt"
    if bfile.exists() and int(bfile.read_text()) != B:
        raise SystemExit(f"earlier arms ran at batch size {bfile.read_text()}, not {B}: arms must share batches")
    parts = partitions(inp, B)
    for f, text in ((bfile, str(B)), (gdir / "partition.json", json.dumps(parts))):
        tmp = f.with_name(f"{f.name}.{os.getpid()}")  # whole-file swap: a second worker never reads half a file
        tmp.write_text(text)
        os.replace(tmp, f)
    gen = make_generator(model, tok, cfg2, cfg, inp["V"], inp["rows"], cfg["controls"]["label_shuffled"]["variant"])
    arms = c.arm_list(cfg)
    if a.arms:
        keep = set(a.arms.split(","))
        arms = [x for x in arms if x["name"] in keep]
    run_arms(arms, parts, gdir, gen)


def main():
    p = argparse.ArgumentParser(description="E3 GPU phases (ADR 0005)")
    p.add_argument("phase", choices=["dry-run", "prefill", "p4", "generate"])
    p.add_argument("--out", type=Path, default=ROOT / "outputs/e3")
    p.add_argument("--forgeries", type=Path, default=ROOT / "data/stage2/forgeries_gemini.jsonl")
    p.add_argument("--cache-dir", default="/root/hf")
    p.add_argument("--batch-size", type=int, default=None, help="dry-run: partition size; generate: overrides P4")
    p.add_argument("--prefill-batch", type=int, default=8)
    p.add_argument("--p4-steps", type=int, nargs=2, default=[256, 1024])
    p.add_argument("--workers", type=int, default=1, help="p4: processes that will share the card")
    p.add_argument("--tag", default=None, help="p4: write p4_<tag>.json, for timing workers side by side")
    p.add_argument("--arms", default=None, help="generate: comma-separated arm names (default: all, in order)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/e3.yaml"))
    cfg2 = yaml.safe_load(open(ROOT / "configs/stage2.yaml"))
    if a.phase == "dry-run":
        a.batch_size = a.batch_size or 147
        return dry_run(a, cfg, cfg2)
    import stage0_gate as g

    model, tok = g.load_model(a.cache_dir)
    {"prefill": prefill, "p4": p4, "generate": generate}[a.phase](a, cfg, cfg2, model, tok)


if __name__ == "__main__":
    main()
