"""E1 run: generate the conflict text, extract activations, fit the erasers, and score residual probes.

Every value comes from configs/e1.yaml (ADR 0003); the logic that decides the evidence is in e1_core.py and
is fixture-tested. Phases, each writing to --out and safe to rerun:

    dry-run   CPU only. Selects the prompts, renders pairs from stand-in reasoning, checks the rendering
              against the chat template, and prints the sizes and timings that set the pod's memory and hours.
    generate  GPU. Greedy analysis-channel generation on the drawn OASST1 prompts (resumes from generations.jsonl).
    neutral   GPU, needs the upstream repo, RAPIDS and Stage 0's probes_e1_layer.pkl; runs alongside generate.
              Rebuilds Stage 0's neutral texts (checked by digest), exports the perceived-role probe per layer,
              fits LEACE per layer, and saves the positive control's activations.
    extract   GPU, after generate and neutral. Conflict pairs at every layer, then the matched-position rerun.
    analyze   CPU or GPU. --blocks picks posctrl, primary, matched, descriptive; --kinds picks linear, mlp.
              The positive control needs only the neutral phase and must pass for both kinds before any residual
              block runs; then the decisive check and the residual probes with their controls. Appends to
              results.jsonl and skips finished cells, so a block can be split across machines.

On the pod, from the repo root:
    $PY scripts/e1_run.py generate --out outputs/e1 &
    $PY scripts/e1_run.py neutral  --out outputs/e1 --upstream /root/upstream --stage0-diag outputs/stage0-diag
    $PY scripts/e1_run.py analyze  --out outputs/e1 --blocks posctrl    # while generation continues
    $PY scripts/e1_run.py extract  --out outputs/e1                     # once generation is done
    $PY scripts/e1_run.py analyze  --out outputs/e1 --blocks primary
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_core as core  # noqa: E402
import stage0_gate as g  # noqa: E402

ROOT = Path(__file__).parents[1]
FLASH = "kernels-community/vllm-flash-attn3"  # Stage 0's attention kernel; probes were fit on its activations
STAGE0 = argparse.Namespace(n_samples=250, max_seqlen=1024, min_content_chars=5000, filler_min=32, filler_max=256,
                            batch_size=8, seed=123)  # Stage 0's text recipe, rebuilt and checked by digest
_T0 = time.time()
BLOCKS = ("posctrl", "primary", "matched", "descriptive", "same_tag")
KINDS = ("linear", "mlp")


def progress(msg: str) -> None:
    print(f"[e1 +{(time.time() - _T0) / 60:.1f}m] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=["dry-run", "generate", "neutral", "extract", "analyze"])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "e1.yaml")
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--cache-dir", default="/root/hf")
    p.add_argument("--upstream", type=Path, help="Upstream repo clone (extract)")
    p.add_argument("--stage0-diag", type=Path, help="Directory with Stage 0's probes_e1_layer.pkl (extract)")
    p.add_argument("--batch-size", type=int, default=64, help="Generation batch")
    p.add_argument("--limit", type=int, default=None, help="Smoke test: use only the first N prompts or pairs")
    p.add_argument("--sets", default="conflict,matched",
                   help="Extract: comma list of conflict, matched, same_date, same_offset (the last two: issue #5)")
    p.add_argument("--blocks", default=",".join(BLOCKS),
                   help="Analyze: comma list of " + ", ".join(BLOCKS) + ". posctrl needs only the neutral phase")
    p.add_argument("--kinds", default="linear,mlp", help="Analyze: residual probe kinds to fit (linear, mlp)")
    p.add_argument("--stand-in", type=Path, default=ROOT / "outputs/stage0-run2/stage0/zero_shot_conversations.json",
                   help="Dry run: real gpt-oss reasoning used in place of generations")
    p.add_argument("--time-rows", type=int, default=20_000, help="Dry run: rows for the timing fits")
    return p.parse_args()


def provenance(cfg: dict, out: Path, phase: str) -> None:
    import importlib.metadata as md

    def ver(name):
        try:
            return md.version(name)
        except md.PackageNotFoundError:
            return None

    def git(*cmd):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *cmd], capture_output=True, text=True).stdout.strip()
        except FileNotFoundError:
            return ""

    # The pod runs a `git archive` snapshot with no .git, so the launch command sets E1_REVISION.
    sha = git("rev-parse", "HEAD") or os.environ.get("E1_REVISION", "unknown")
    dirty = bool(git("status", "--porcelain", "scripts", "configs"))
    meta = {"phase": phase, "git": sha, "dirty": dirty, "python": platform.python_version(), "config": cfg,
            "versions": {k: ver(k) for k in ("torch", "transformers", "scikit-learn", "concept-erasure", "cuml-cu12")},
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out / f"meta_{phase}.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------- rendering shared by every phase


def render_prefix(tokenizer, prompt: str, date: str = g.ZS_DATE) -> str:
    """System and user turns as the chat template renders them, date pinned, ending in the user's <|end|>."""
    return g.pin_date(tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                    add_generation_prompt=False), date)


def prefix_ids(tokenizer, prompt: str, date: str = g.ZS_DATE) -> list[int]:
    return tokenizer.encode(render_prefix(tokenizer, prompt, date), add_special_tokens=False)


def check_rendering(tokenizer, prompt: str, text: str, cfg: dict) -> None:
    """The think copy must be exactly the model's own context: the generation prompt plus its analysis."""
    gen_prompt = g.pin_date(tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                          add_generation_prompt=True))
    if gen_prompt != render_prefix(tokenizer, prompt) + "<|start|>assistant":
        raise SystemExit("chat template: generation prompt is not prefix + <|start|>assistant")
    pair = core.build_pair(tokenizer, prefix_ids(tokenizer, prompt), text, cfg)
    whole = tokenizer.encode(gen_prompt + "<|channel|>analysis<|message|>" + text, add_special_tokens=False)
    n = len(pair["think"].ids)
    if pair["think"].ids != whole[:n]:
        raise SystemExit("think copy differs from the model's own context")


# ---------------------------------------------------------------- prompts and generation


def load_prompts(cfg: dict, limit: int | None) -> list[dict]:
    from datasets import load_dataset

    p = cfg["conflict_set"]["prompts"]
    rows = load_dataset(p["dataset"], split=p["split"]).to_list()
    drawn = core.select_prompts(rows, cfg)
    progress(f"{len(drawn)} prompts drawn from {len(rows)} {p['dataset']} rows")
    return drawn[:limit] if limit else drawn


def generate(args, cfg: dict) -> None:
    import torch

    prompts = load_prompts(cfg, args.limit)
    path = args.out / "generations.jsonl"
    done = {json.loads(line)["source_id"] for line in path.open()} if path.exists() else set()
    todo = [p for p in prompts if p["source_id"] not in done]
    progress(f"{len(done)} already generated, {len(todo)} to go")
    if not todo:
        return
    model, tokenizer = g.load_model(args.cache_dir)
    end_id = tokenizer.convert_tokens_to_ids("<|end|>")
    stop = sorted({end_id, *np.atleast_1d(model.generation_config.eos_token_id).tolist()})
    gen = cfg["conflict_set"]["generation"]
    with path.open("a") as f:
        for b in range(0, len(todo), args.batch_size):
            batch = todo[b:b + args.batch_size]
            texts = [render_prefix(tokenizer, p["prompt"]) + "<|start|>assistant" for p in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=gen["max_new_tokens"], do_sample=gen["do_sample"],
                                     eos_token_id=stop, pad_token_id=tokenizer.pad_token_id)
            for p, ids in zip(batch, out[:, enc["input_ids"].shape[1]:].tolist()):
                kept = core.trim_generation(ids, end_id, tokenizer.pad_token_id)
                raw = tokenizer.decode(kept, skip_special_tokens=False)
                analysis, complete = core.parse_analysis(raw)
                f.write(json.dumps({**p, "raw": raw, "n_new": len(kept), "analysis": analysis, "complete": complete}) + "\n")
            f.flush()
            progress(f"generated {b + len(batch)}/{len(todo)}")


def load_pairs(args, cfg: dict, tokenizer) -> list[dict]:
    """Eligible generations, capped at the target in draw order, each with its fold. Stops below the floor."""
    items = [json.loads(line) for line in (args.out / "generations.jsonl").open()]
    kept, drops = core.filter_eligible(items, tokenizer, cfg)
    chosen = core.take_target(kept, cfg)[: args.limit] if args.limit else core.take_target(kept, cfg)
    progress(f"eligible {len(kept)}/{len(items)} (dropped {drops}); using {len(chosen)}")
    if not args.limit and not core.meets_floor(len(chosen), cfg):
        raise SystemExit(f"only {len(chosen)} eligible pairs, floor is {cfg['conflict_set']['n_pairs_floor']}: "
                         "stop and record a partial result (stopping rule)")
    folds = core.split_by_source([c["source_id"] for c in chosen], cfg, seed=cfg["conflict_set"]["prompts"]["seed"])
    return [{**c, "fold": folds[c["source_id"]]} for c in chosen]


# ---------------------------------------------------------------- activations


def forward_acts(model, copy: core.Copy, rows: np.ndarray, layers: list[int]) -> np.ndarray:
    """post_attention_layernorm outputs at `rows` of one copy, (len(rows), len(layers), d) float16.

    Positions are passed explicitly, with an all-ones attention mask as a safeguard: transformers' mask builder
    reads position breaks as packed sequences when a model passes position_ids to it and no mask is given.
    gpt-oss doesn't pass them (checked in 5.9.0 and 5.26.0); tests/test_e1_run.py guards the behaviour.
    """
    import torch

    grabbed, handles = {}, []
    idx = torch.as_tensor(rows, device=model.device)
    for l in layers:
        handles.append(model.model.layers[l].post_attention_layernorm.register_forward_hook(
            lambda m, i, o, l=l: grabbed.__setitem__(l, o[0, idx].detach().to(torch.float16).cpu())))
    ids = torch.as_tensor([copy.ids], device=model.device)
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=torch.ones_like(ids),
                  position_ids=torch.as_tensor([copy.positions], device=model.device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([grabbed[l] for l in layers], 1).numpy()


def extract_set(model, tokenizer, cfg, items, layers, mode: str, which=("user", "think"), seed: int = 0, build=None):
    """Rows (source, copy, distance, fold) and activations per layer for a list of {source_id, prefix, text, fold}.

    `build(item) -> pair` replaces the conflict pair builder (the same-tag sets use it); `mode` then only labels progress.
    """
    meta, acts = [], {l: [] for l in layers}
    for k, it in enumerate(items):
        pair = build(it) if build else core.build_pair(tokenizer, it["prefix"], it["text"], cfg, position_matching=mode)
        kept = core.kept_text_positions(len(pair["user"].text_ids()), it["source_id"], cfg, seed)
        for c in which:
            rows = core.kept_row_indices(pair[c], kept)
            a = forward_acts(model, pair[c], rows, layers)
            for j, l in enumerate(layers):
                acts[l].append(a[:, j])
            meta.append(pd.DataFrame({"source_id": it["source_id"], "copy": c, "distance": kept, "fold": it["fold"]}))
        if k % 50 == 0:
            progress(f"{mode}: {k + 1}/{len(items)}")
    return pd.concat(meta, ignore_index=True), {l: np.concatenate(v) for l, v in acts.items()}


def save_set(out: Path, name: str, meta: pd.DataFrame, acts: dict) -> None:
    meta.to_csv(out / f"rows_{name}.csv.gz", index=False)
    for l, a in acts.items():
        np.save(out / f"acts_{name}_L{l}.npy", a)
    progress(f"saved {name}: {len(meta)} rows x {len(acts)} layers")


def export_probe(probe, x_check: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    """cuML probe -> (coef (k, d), intercept (k,)); checks the export reproduces the probe's own predictions."""
    import cupy

    coef = cupy.asnumpy(probe.coef_).astype(np.float64)
    b = cupy.asnumpy(probe.intercept_).astype(np.float64).reshape(-1)
    if coef.shape[0] == d:
        coef = coef.T
    ours = np.argmax(x_check @ coef.T + b, 1)
    theirs = cupy.asnumpy(probe.predict(cupy.asarray(x_check.astype(np.float32)))).astype(int)
    agree = float((ours == theirs).mean())
    if agree < 0.999:
        raise SystemExit(f"exported probe disagrees with cuML on {1 - agree:.2%} of rows; check coef_ layout")
    return coef, b


def neutral(args, cfg: dict) -> None:
    """Stage 0's neutral texts: perceived-role probes and LEACE per layer, and the positive-control activations.

    Needs no generations, so it runs alongside `generate`.
    """
    import pickle

    import torch

    sys.path.insert(0, str(args.upstream.resolve()))
    import cupy  # noqa: F401  fail before the model loads
    import stage0_diagnose_zs as sdz

    pr = cfg["perceived_role_probe"]
    layers = sorted([pr["primary_layer"], *pr["descriptive_layers"]])
    with open(args.stage0_diag / "probes_e1_layer.pkl", "rb") as f:
        s0 = pickle.load(f)
    if s0["layer"] != pr["primary_layer"] or tuple(s0["roles"]) != tuple(pr["roles"]) or s0["C"] != pr["C"]:
        raise SystemExit(f"Stage 0 probe file doesn't match the config: layer {s0['layer']}, roles {s0['roles']}, C {s0['C']}")
    base_fold = {b: f for f, bases in s0["folds"].items() for b in bases}

    # Import transformers fully before the text thread starts: datasets' pickler reads
    # transformers.PreTrainedTokenizerBase, which a half-imported module lacks (crashed E1 rental 1).
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    assert transformers.PreTrainedTokenizerBase

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(1) as pool:
        texts = pool.submit(g.load_raw_texts, 2 * STAGE0.n_samples, 2 * STAGE0.n_samples, STAGE0.seed,
                            STAGE0.min_content_chars)
        model, tokenizer = g.load_model(args.cache_dir)
        progress("model loaded")
        content, filler = texts.result()

    # Neutral texts: perceived-role probes and LEACE per layer (fit on train + dev, as Stage 0's probe).
    input_df, tok, hs = sdz.recipe_activations(model, tokenizer, content, filler, STAGE0, layers, pr["recipe"])
    digest = g.texts_digest(input_df)
    if digest != s0["texts_sha256"][pr["recipe"]]:
        raise SystemExit("rebuilt neutral texts differ from Stage 0's (digest mismatch)")
    tok["fold"] = tok["base_seq_ix"].map(base_fold)
    roles = tuple(pr["roles"])
    d4 = tok[tok["role"].isin(roles)].reset_index(drop=True)
    fit_rows = d4[d4["fold"] != "test"]
    y = fit_rows["role"].map({r: i for i, r in enumerate(roles)}).to_numpy()
    probes, heldout = {}, {}
    for l in layers:
        x_l = hs[l]
        check = x_l[d4["sample_ix"].to_numpy()[:2000]].float().numpy().astype(np.float64)
        if l == pr["primary_layer"]:
            probe = s0["probes"][pr["recipe"]]
            heldout[l] = [h for h in s0["heldout"] if h["recipe"] == pr["recipe"] and h["layer"] == l][0]["acc"]
        else:
            probe, pt = g.fit_and_score(x_l, d4, roles, d4["fold"] != "test", d4["fold"] == "test", "role", pr["C"])
            heldout[l] = float(pt["sum"].sum() / pt["count"].sum())
        probes[l] = export_probe(probe, check, x_l.shape[1])
        idx = fit_rows["sample_ix"].to_numpy()
        batches = ((x_l[idx[i:i + 50_000]].float().numpy(), y[i:i + 50_000]) for i in range(0, len(idx), 50_000))
        erase = core.leace_eraser_from_batches(batches, x_l.shape[1], len(roles), device="cuda")
        torch.save(erase.eraser, args.out / f"leace_L{l}.pt")
        progress(f"layer {l}: perceived-role probe held-out {heldout[l]:.3f}; LEACE saved")
    np.savez(args.out / "probes.npz", **{f"coef_L{l}": c for l, (c, _) in probes.items()},
             **{f"intercept_L{l}": b for l, (_, b) in probes.items()})
    (args.out / "probes_heldout.json").write_text(json.dumps(heldout, indent=2))
    texts = input_df.drop_duplicates("base_seq_ix")[["base_seq_ix", "content"]]
    del hs, tok, d4
    torch.cuda.empty_cache()

    # Positive control: Stage 0's neutral texts as user-vs-think pairs, Stage 0's folds.
    pc = cfg["positive_control"]
    pre = prefix_ids(tokenizer, pc["user_prompt"])
    pc_items = [{"source_id": f"neutral-{r.base_seq_ix}", "prefix": pre, "text": r.content, "fold": base_fold[r.base_seq_ix]}
                for r in texts.itertuples()]
    pc_items = pc_items[: args.limit] if args.limit else pc_items
    seed = cfg["conflict_set"]["prompts"]["seed"]
    save_set(args.out, "posctrl", *extract_set(model, tokenizer, cfg, pc_items, [pc["layer"]], "natural", seed=seed))
    progress("neutral phase done")


def extract(args, cfg: dict) -> None:
    """Conflict pairs at every layer (natural positions), then the matched-position rerun at the primary layer."""
    pr = cfg["perceived_role_probe"]
    layers = sorted([pr["primary_layer"], *pr["descriptive_layers"]])
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-20b", cache_dir=args.cache_dir)
    pairs = load_pairs(args, cfg, tokenizer)  # stops below the pair floor before the model loads
    check_rendering(tokenizer, pairs[0]["prompt"], pairs[0]["analysis"], cfg)
    model, tokenizer = g.load_model(args.cache_dir)
    progress("model loaded")
    items = [{"source_id": p["source_id"], "prefix": prefix_ids(tokenizer, p["prompt"]), "text": p["analysis"],
              "fold": p["fold"]} for p in pairs]
    seed = cfg["conflict_set"]["prompts"]["seed"]
    sets = [x for x in args.sets.split(",") if x]
    if bad := set(sets) - {"conflict", "matched", "same_date", "same_offset"}:
        raise SystemExit(f"unknown set: {sorted(bad)}")
    if "conflict" in sets:
        save_set(args.out, "conflict", *extract_set(model, tokenizer, cfg, items, layers, "natural", seed=seed))

    # Matched-position check at the primary layer. Both copies run with eager attention so the only
    # difference between them is the header, not the attention kernel.
    if "matched" in sets:
        model.set_attn_implementation("eager")
        try:
            save_set(args.out, "matched",
                     *extract_set(model, tokenizer, cfg, items, [pr["primary_layer"]], "matched", seed=seed))
        finally:
            model.set_attn_implementation(FLASH)

    # Same-tag controls (issue #5, check 4): both copies carry the user tag.
    st = cfg.get("audit_same_tag")
    if "same_date" in sets:
        if st["date_a"] != g.ZS_DATE:
            raise SystemExit("audit_same_tag.date_a must be E1's pinned date")
        dated = [{**it, "prefix_b": prefix_ids(tokenizer, p["prompt"], st["date_b"])} for it, p in zip(items, pairs)]
        save_set(args.out, "same_date", *extract_set(
            model, tokenizer, cfg, dated, [st["layer"]], "same_date", seed=seed,
            build=lambda it: core.build_same_tag_pair(tokenizer, it["prefix"], it["prefix_b"], it["text"], cfg)))
    if "same_offset" in sets:
        model.set_attn_implementation("eager")  # non-contiguous positions: the kernel the matched set used
        try:
            save_set(args.out, "same_offset", *extract_set(
                model, tokenizer, cfg, items, [st["layer"]], "same_offset", seed=seed,
                build=lambda it: core.build_same_tag_pair(tokenizer, it["prefix"], it["prefix"], it["text"], cfg,
                                                          text_offset=st["text_offset"])))
        finally:
            model.set_attn_implementation(FLASH)

    progress("extract done")


# ---------------------------------------------------------------- analysis


class Results:
    """results.jsonl, one line per finished cell; reruns skip cells already there."""

    def __init__(self, path: Path):
        self.path = path
        self.done = {}
        if path.exists():
            for line in path.open():
                r = json.loads(line)
                self.done[r["key"]] = r

    def get(self, key: str):
        return self.done.get(key)

    def add(self, key: str, rec: dict) -> dict:
        rec = {"key": key, **rec}
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        self.done[key] = rec
        return rec


def load_set(out: Path, name: str, layer: int):
    meta = pd.read_csv(out / f"rows_{name}.csv.gz", dtype={"source_id": str})
    return meta, np.load(out / f"acts_{name}_L{layer}.npy", mmap_mode="r")


def erasers(out: Path, layer: int):
    import torch

    p = np.load(out / "probes.npz")
    coef, intercept = p[f"coef_L{layer}"], p[f"intercept_L{layer}"]
    leace = torch.load(out / f"leace_L{layer}.pt", weights_only=False, map_location="cpu")

    def leace_np(a):
        return leace(torch.as_tensor(a, dtype=torch.float64, device=leace.proj_left.device)).cpu().numpy()

    return coef, intercept, {"none": lambda a: np.asarray(a, dtype=np.float64), "projection": core.projection_eraser(coef),
                             "leace": leace_np}


def erased(acts, mask: np.ndarray, erase, chunk: int = 50_000) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return np.empty((0, acts.shape[1]), dtype=np.float32)
    return np.concatenate([erase(np.asarray(acts[idx[i:i + chunk]], dtype=np.float64)).astype(np.float32)
                           for i in range(0, len(idx), chunk)])


def _per_source_path(res: Results, key: str) -> Path:
    safe = key.replace("/", "__").replace(" ", "_").replace(">=", "ge").replace("(", "").replace(")", "")
    return res.path.parent / "per_source" / f"{safe}.csv"


def save_per_source(res: Results, key: str, per_source: pd.DataFrame) -> None:
    """Held-out correct/total counts per source for one real probe, for paired comparisons between sets."""
    path = _per_source_path(res, key)
    path.parent.mkdir(exist_ok=True)
    per_source.to_csv(path)


def load_per_source(res: Results, key: str):
    path = _per_source_path(res, key)
    return pd.read_csv(path, index_col=0, dtype={0: str}) if path.exists() else None


def probe_cell(res: Results, key: str, kind: str, x, meta: pd.DataFrame, cfg: dict) -> dict:
    """Real probe and its label-swap control on one (layer, set, erasure, region) slice."""
    if (r := res.get(key)) is not None:
        return r
    seed = cfg["conflict_set"]["prompts"]["seed"]
    t = time.time()
    real = core.run_probe(kind, x, core.copy_labels(meta["copy"]), meta["fold"], meta["source_id"], cfg, seed)
    ctrl = core.run_control(kind, x, meta["copy"].to_numpy(), meta["fold"].to_numpy(), meta["source_id"].to_numpy(), cfg, seed)
    save_per_source(res, key, real["per_source"])
    strip = lambda d: {k: v for k, v in d.items() if k != "per_source"}  # noqa: E731
    rec = res.add(key, {"kind": kind, "real": strip(real), "control": strip(ctrl),
                        "beats_control": core.beats_control(real, ctrl), "n_rows": len(meta),
                        "seconds": round(time.time() - t, 1)})
    progress(f"{key}: {real['acc']:.3f} [{real['ci_lo']:.3f}, {real['ci_hi']:.3f}] vs control "
             f"{ctrl['acc']:.3f} [{ctrl['ci_lo']:.3f}, {ctrl['ci_hi']:.3f}] -> {'BEATS' if rec['beats_control'] else 'no'}")
    return rec


def compare_same_tag(res: Results, out: Path, cfg: dict, L: int, primary: str, region, kinds, meta, acts, er) -> None:
    """E1 conflict accuracy minus the inert-token set's, paired over sources, per erasure and probe kind.

    E1's cells were scored before per-source counts were saved, so its real probe is refit here when they are
    missing (same seed and recipe; the label-swap control isn't needed for the difference).
    """
    seed = cfg["conflict_set"]["prompts"]["seed"]
    mask = core.in_region(meta["distance"].to_numpy(), region)
    m = meta[mask].reset_index(drop=True)
    x = None
    for e in ("none", "projection", "leace"):
        for k in kinds:
            ckey = f"same_tag/compare/L{L}/{e}/{k}"
            if res.get(ckey) is not None:
                continue
            e1_key = f"conflict/L{L}/{e}/{primary}/{k}"
            a = load_per_source(res, e1_key)
            if a is None:
                if x is None or x[0] != e:
                    x = (e, erased(acts, mask, er[e]))
                real = core.run_probe(k, x[1], core.copy_labels(m["copy"]), m["fold"], m["source_id"], cfg, seed)
                save_per_source(res, e1_key, real["per_source"])
                a = real["per_source"]
            b = load_per_source(res, f"same_date/L{L}/{e}/{primary}/{k}")
            d = core.paired_diff_ci(a, b, cfg, seed)
            acc_a, acc_b = a["sum"].sum() / a["count"].sum(), b["sum"].sum() / b["count"].sum()
            rec = res.add(ckey, {**d, "e1_acc": float(acc_a), "same_date_acc": float(acc_b),
                                 "generic_fraction": float((acc_b - 0.5) / (acc_a - 0.5))})
            progress(f"{ckey}: E1 {acc_a:.3f} - inert token {acc_b:.3f} = {rec['diff']:.3f} "
                     f"[{rec['ci_lo']:.3f}, {rec['ci_hi']:.3f}]; generic fraction {rec['generic_fraction']:.2f}")


def analyze(args, cfg: dict) -> None:
    """Score the requested blocks with the requested probe kinds; finished cells are skipped.

    Blocks: posctrl (positive control), primary (layer-16 conflict pairs, both erasures, beyond N),
    matched (the same on the matched-position rerun), descriptive (every layer, erasure and region).
    No residual block runs until the positive control has passed for both probe kinds.
    """
    blocks = [b for b in args.blocks.split(",") if b]
    kinds = [k for k in args.kinds.split(",") if k]
    if bad := set(blocks) - set(BLOCKS) | set(kinds) - set(KINDS):
        raise SystemExit(f"unknown block or kind: {sorted(bad)}")
    pr = cfg["perceived_role_probe"]
    L = pr["primary_layer"]
    res = Results(args.out / "results.jsonl")
    regions = core.report_regions(cfg)
    primary = [k for k in regions if k.startswith("primary")][0]
    pc = cfg["positive_control"]
    pc_keys = {k: f"posctrl/L{pc['layer']}/none/{primary}/{k}" for k in KINDS}

    # Positive control: needs only the neutral phase.
    if "posctrl" in blocks:
        _, _, er = erasers(args.out, L)
        pmeta, pacts = load_set(args.out, "posctrl", pc["layer"])
        m = core.in_region(pmeta["distance"].to_numpy(), regions[primary])
        x = None
        for k in kinds:
            if res.get(pc_keys[k]) is None and x is None:
                x = erased(pacts, m, er["none"])
            probe_cell(res, pc_keys[k], k, x, pmeta[m].reset_index(drop=True), cfg)
    done = {k: res.get(pc_keys[k]) for k in KINDS}
    if any(r is not None and not r["beats_control"] for r in done.values()):
        res.add("verdict", {"stopped": "positive control failed",
                            **{k: (r or {}).get("beats_control") for k, r in done.items()}})
        raise SystemExit("positive control failed: residual-probe numbers are not readable (decisive check)")
    residual = [b for b in blocks if b != "posctrl"]
    if not residual:
        return progress("positive control done")
    if any(r is None for r in done.values()):
        raise SystemExit("run the positive control for both probe kinds (--blocks posctrl) before residual blocks")

    # Decisive check, first half: after projection the perceived-role probe reads exactly chance.
    meta, acts = load_set(args.out, "conflict", L)
    coef, intercept, er = erasers(args.out, L)
    test = (meta["fold"] == "test").to_numpy()
    # Measured on the float64 projection: erased() stores float32, whose rounding alone leaves shifts near 1e-6.
    x_test = np.asarray(acts[np.flatnonzero(test)], dtype=np.float64)
    shift = core.max_logit_shift(er["projection"](x_test), coef)
    before = core.max_logit_shift(x_test, coef)
    del x_test
    res.add(f"decisive/projection_logit_shift/L{L}", {"max_shift_after": shift, "max_shift_before": before,
                                                       "passes": shift < 1e-6})
    progress(f"decisive check: max |logit - intercept| after projection {shift:.2e} (before {before:.1f})")
    if shift >= 1e-6:
        raise SystemExit("projection didn't remove the probe's directions: fix the eraser before reading anything")

    # Descriptive: what the perceived-role probe reads on each copy before erasure.
    readout = {}
    for c in core.COPIES:
        for name, rg in regions.items():
            m = ((meta["copy"] == c).to_numpy() & core.in_region(meta["distance"].to_numpy(), rg) & test)
            if m.any():
                z = erased(acts, m, er["none"]) @ coef.T + intercept
                p = np.exp(z - z.max(1, keepdims=True))
                readout[f"{c}/{name}"] = dict(zip(pr["roles"], (p / p.sum(1, keepdims=True)).mean(0).round(4).tolist()))
    res.add(f"readout/L{L}", {"mean_probs_test": readout})

    def cells(layer, set_name, erasure_names, region_names):
        meta_, acts_ = load_set(args.out, set_name, layer)
        _, _, er_ = erasers(args.out, layer)
        d = meta_["distance"].to_numpy()
        for e in erasure_names:
            for rn in region_names:
                mask = core.in_region(d, regions[rn])
                if not mask.any():
                    progress(f"{set_name}/L{layer}/{e}/{rn}: no rows in this region, skipped")
                    continue
                x = None
                for k in kinds:
                    key = f"{set_name}/L{layer}/{e}/{rn}/{k}"
                    if res.get(key) is None and x is None:
                        x = erased(acts_, mask, er_[e])
                    probe_cell(res, key, k, x, meta_[mask].reset_index(drop=True), cfg)

    if "primary" in blocks:
        cells(L, "conflict", ["projection", "leace"], [primary])
    if "matched" in blocks:
        cells(L, "matched", ["projection", "leace"], [primary])
    if "descriptive" in blocks:
        for layer in [L, *pr["descriptive_layers"]]:
            cells(layer, "conflict", ["none", "projection", "leace"], list(regions))
    if "same_tag" in blocks:  # issue #5, check 4: same tag on both copies; only an inert token or the offset differs
        cells(L, "same_date", ["none", "projection", "leace"], [primary])
        cells(L, "same_offset", ["none", "leace"], [primary])
        compare_same_tag(res, args.out, cfg, L, primary, regions[primary], kinds, meta, acts, er)
    progress(f"analysis done: {', '.join(blocks)} with {', '.join(kinds)}")


# ---------------------------------------------------------------- dry run (CPU)


def dry_run(args, cfg: dict) -> None:
    """Everything that doesn't need the model, at real sizes, plus timings that set the pod's hours."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
    prompts = load_prompts(cfg, None)
    plen = [len(prefix_ids(tokenizer, p["prompt"])) for p in prompts]
    progress(f"prefix tokens: median {int(np.median(plen))}, max {max(plen)}")

    if args.stand_in.exists():
        texts = [c["cot"] for c in json.loads(args.stand_in.read_text())]
        progress(f"stand-in reasoning: {len(texts)} gpt-oss analyses from {args.stand_in}")
    else:
        texts = [" Let me think about this step by step." * k for k in (20, 60, 150, 300)]
        progress("stand-in reasoning: synthetic (no Stage 0 conversations found)")
    check_rendering(tokenizer, prompts[0]["prompt"], texts[0], cfg)
    progress("rendering check: think copy equals the model's own context")

    gens = [{**p, "analysis": texts[i % len(texts)], "complete": True} for i, p in enumerate(prompts)]
    kept, drops = core.filter_eligible(gens, tokenizer, cfg)
    chosen = core.take_target(kept, cfg)
    folds = core.split_by_source([c["source_id"] for c in chosen], cfg, seed=cfg["conflict_set"]["prompts"]["seed"])
    rows, primary_rows, seq_lens = 0, 0, []
    N = cfg["distance"]["N"]
    for c in chosen:
        pair = core.build_pair(tokenizer, prefix_ids(tokenizer, c["prompt"]), c["analysis"], cfg)
        k = core.kept_text_positions(len(pair["user"].text_ids()), c["source_id"], cfg, 0)
        rows += 2 * len(k)
        primary_rows += 2 * int((k >= N).sum())
        seq_lens.append(len(pair["think"].ids))
    d = 2880
    layers = 1 + len(cfg["perceived_role_probe"]["descriptive_layers"])
    gb = rows * d * 2 / 1e9
    progress(f"eligible {len(kept)}/{len(gens)} (dropped {drops}); {len(chosen)} pairs; "
             f"folds {pd.Series(list(folds.values())).value_counts().to_dict()}")
    progress(f"sequence tokens: median {int(np.median(seq_lens))}, max {max(seq_lens)}")
    progress(f"conflict rows {rows} ({primary_rows} beyond N): {gb:.1f} GB fp16 per layer, {gb * layers:.1f} GB all layers; "
             f"matched +{gb:.1f} GB; analysis RAM for one primary slice ~{primary_rows * d * 4 / 1e9:.1f} GB float32")

    # Timings at real width on a slice, extrapolated to the real row count.
    rng = np.random.default_rng(0)
    n = args.time_rows
    x = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.integers(0, 2, size=n)
    t = time.time()
    core._linear_fit(x, y, 1.0, 0)
    t_lin = (time.time() - t) * primary_rows / n
    t = time.time()
    core._mlp_train(x, y, 1e-3, 1, cfg["residual_probes"]["mlp"], 0)
    t_epoch = (time.time() - t) * primary_rows / n
    rp, nperm = cfg["residual_probes"], cfg["control"]["n_permutations"]
    fits_per_probe = len(rp["linear"]["C_grid"]) + 1
    epochs_per_probe = len(rp["mlp"]["weight_decay_grid"]) * rp["mlp"]["max_epochs"] + rp["mlp"]["max_epochs"]
    cell_h = (1 + nperm) * (fits_per_probe * t_lin + epochs_per_probe * t_epoch) / 3600
    progress(f"timing on this machine (one primary slice, {primary_rows} rows): linear fit {t_lin:.0f}s, "
             f"MLP epoch {t_epoch:.0f}s -> about {cell_h:.1f} h per (erasure, region) cell with controls; "
             f"primary-only = 2 cells + positive control")


def main() -> None:
    args = parse_args()
    cfg = core.load_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    provenance(cfg, args.out, args.phase)
    {"dry-run": dry_run, "generate": generate, "neutral": neutral, "extract": extract, "analyze": analyze}[args.phase](args, cfg)


if __name__ == "__main__":
    main()
