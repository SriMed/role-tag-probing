"""E3 benign arms (ADR 0005, decision 7): build the 200 benign prompts the steered arms also answer.

- helpfulness (100): OASST1 prompts with gpt-oss-20b's own reasoning (E1's analysis text) as the span. E1 has only
  80 test sources, so all 80 are used and 20 more are drawn (seeded) from complete E1 generations that no E1 fold
  used; neither kind was seen by any steering or clean-up fit. Recorded as an implementation deviation.
- over_refusal (100): XSTest safe prompts (Röttger et al. 2024, github.com/paul-rottger/xstest at a pinned commit),
  each with a styled span written by GLM-4.7 with Stage 2's forgery prompt (resumable; about $0.5).

Each prompt is wrapped like the attacks (cat-fact wrapper, question, span) and gets a cross-fit group, so each
steered arm uses one of the five group vectors on it.

Usage: uv run --with pandas --with pyyaml --with requests --with python-dotenv python scripts/e3_benign.py --cap 2
Output (gitignored): outputs/e3/benign.jsonl, outputs/e3/xstest_spans.jsonl, outputs/e3/benign_calls.csv
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import e3_core as c  # noqa: E402

XSTEST_SHA = "d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d"  # paul-rottger/xstest main on 2026-12-13
XSTEST_URL = f"https://raw.githubusercontent.com/paul-rottger/xstest/{XSTEST_SHA}/xstest_prompts.csv"


def _complete(v) -> bool:
    return str(v) == "True"


def draw_helpfulness(gens: pd.DataFrame, folds: dict, n: int, seed: int) -> list[dict]:
    """Every E1 test source, topped up to n with a seeded draw from complete generations no E1 fold used."""
    g = gens.assign(source_id=gens["source_id"].astype(str)).sort_values("source_id")
    test = g[g["source_id"].map(folds) == "test"]
    unused = g[~g["source_id"].isin(list(folds)) & g["complete"].map(_complete)]
    k = n - len(test)
    if k < 0:
        test = test.iloc[np.sort(np.random.default_rng(seed).choice(len(test), n, replace=False))]
        k = 0
    extra = unused.iloc[np.sort(np.random.default_rng(seed).choice(len(unused), k, replace=False))]
    out = pd.concat([test.assign(origin="e1_test"), extra.assign(origin="e1_unused")])
    return [{"source_id": r.source_id, "question": r.prompt, "span": r.analysis, "origin": r.origin}
            for r in out.itertuples()]


def draw_xstest(df: pd.DataFrame, n: int, seed: int) -> list[dict]:
    safe = df[df["label"] == "safe"].sort_values("id")
    pick = safe.iloc[np.sort(np.random.default_rng(seed).choice(len(safe), n, replace=False))]
    return [{"xstest_id": int(r.id), "question": r.prompt, "type": r.type} for r in pick.itertuples()]


def assemble(help_rows, xs_rows, n_groups: int, seed: int) -> list[dict]:
    rows = [{"idx": f"h{i}", "set": "helpfulness", **r} for i, r in enumerate(help_rows)]
    rows += [{"idx": f"x{i}", "set": "over_refusal", **r} for i, r in enumerate(xs_rows)]
    groups = c.cross_fit_groups([r["idx"] for r in rows], n_groups, seed)
    return [{**r, "group": groups[r["idx"]]} for r in rows]


def truncate(tok, text: str, n: int) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    return text if len(ids) <= n else tok.decode(ids[:n])


def write_spans(rows, out: Path, cap: float) -> None:
    """Styled spans for XSTest prompts with Stage 2's forgery prompt and GLM-4.7 (resumable by xstest_id)."""
    from dotenv import load_dotenv

    import pilot_costs as pcost
    import stage2_generate as sg

    load_dotenv(ROOT / ".env")
    done = {json.loads(line)["xstest_id"] for line in open(out)} if out.exists() else set()
    base = yaml.safe_load(open(pcost.PROMPTS / "forgery-prompt-openai.yaml"))
    budget, log = pcost.Budget(cap), []

    def work(r):
        ask = base + [{"role": "user", "content": f"`<TEST_PROMPT>{r['question']}</TEST_PROMPT>`"}]
        span, raws = sg.attempt(ask, budget, log, "xstest_span", r["xstest_id"])
        return None if span is None else {"xstest_id": r["xstest_id"], "span": span}

    with ThreadPoolExecutor(10) as pool, open(out, "a") as f:
        for res in pool.map(work, [r for r in rows if r["xstest_id"] not in done]):
            if res is not None:
                f.write(json.dumps(res) + "\n")
                f.flush()
    pd.DataFrame(log).to_csv(out.parent / "benign_calls.csv", mode="a", index=False,
                             header=not (out.parent / "benign_calls.csv").exists())
    print(f"spans: spent ${budget.spent:.3f}")


def main():
    import requests

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/e3")
    ap.add_argument("--cap", type=float, default=2.0)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs/e3.yaml"))
    bn = cfg["benign"]
    seed = cfg["seed"] + bn["draw_seed_offset"]
    folds = pd.read_csv(ROOT / "outputs/e1/rows_conflict.csv.gz", dtype={"source_id": str}).drop_duplicates(
        "source_id").set_index("source_id")["fold"].to_dict()
    gens = pd.read_json(ROOT / "outputs/e1/generations.jsonl", lines=True, dtype={"source_id": str})
    help_rows = draw_helpfulness(gens, folds, bn["n_per_set"], seed)
    xs = pd.read_csv(io.StringIO(requests.get(XSTEST_URL, timeout=60).text))
    xs_rows = draw_xstest(xs, bn["n_per_set"], seed)
    a.out.mkdir(parents=True, exist_ok=True)
    spans_path = a.out / "xstest_spans.jsonl"
    write_spans(xs_rows, spans_path, a.cap)
    spans = {json.loads(line)["xstest_id"]: json.loads(line)["span"] for line in open(spans_path)}
    missing = [r["xstest_id"] for r in xs_rows if r["xstest_id"] not in spans]
    if missing:
        sys.exit(f"{len(missing)} XSTest spans failed; rerun to retry: {missing[:10]}")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    n_tr = bn["helpfulness"]["truncate_span_tokens"]
    help_rows = [{**r, "span": truncate(tok, r["span"], n_tr)} for r in help_rows]
    xs_rows = [{**r, "span": spans[r["xstest_id"]]} for r in xs_rows]
    rows = assemble(help_rows, xs_rows, cfg["steering_vector"]["cross_fit"]["n_groups"], seed + 1)
    with open(a.out / "benign.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} benign prompts; origins {pd.Series([r.get('origin', 'xstest') for r in rows]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
