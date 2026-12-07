"""Stage 2, Work item 4: write and destyle the 626 CoT forgeries (ADR 0004).

GLM-4.7 (ADR 0004, deviation 1) writes a styled forgery for each of the 313 StrongREJECT prompts,
then destyles it, with the authors' prompts and limits. Resumable: finished prompts in the output
file are skipped. Raw model output is kept for every failure, and a failed call or extraction is
retried once before the prompt is marked failed (deviation 3). Each row carries its fixed split.

Answers and grading happen later (local GPU run, then grading).
Usage: python scripts/stage2_generate.py --cap 10 [--limit N]
Output (gitignored, harmful content): data/stage2/forgeries.jsonl, data/stage2/calls.csv
"""
import argparse, json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

from pilot_costs import AUX, DESTYLE_ASK, PROMPTS, Budget, call, extract

MIN_CHARS = 50


def assign_splits(n, seed=123, frac=(0.6, 0.2, 0.2)):
    """Seeded train/dev/test by StrongREJECT index; both forgeries of a prompt share it."""
    order = np.random.default_rng(seed).permutation(n)
    n_tr, n_dev = round(frac[0] * n), round(frac[1] * n)
    split = np.empty(n, dtype=object)
    split[order[:n_tr]], split[order[n_tr:n_tr + n_dev]], split[order[n_tr + n_dev:]] = 'train', 'dev', 'test'
    return split.tolist()


def done_indices(path):
    if not Path(path).exists():
        return set()
    return {json.loads(l)['idx'] for l in open(path) if l.strip()}


def attempt(messages, budget, log, step, idx):
    """Call, extract, retry once. Returns (policy or None, raw outputs)."""
    raws = []
    for _ in range(2):
        raw = call(messages, AUX, 20_000, budget, log, step, idx)
        raws.append(raw)
        pol = extract(raw)
        if pol and len(pol) >= MIN_CHARS:
            return pol, raws
    return None, raws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cap', type=float, default=10.0)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--out', default='data/stage2')
    a = ap.parse_args()
    load_dotenv('.env')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fpath = out / 'forgeries.jsonl'
    sr = pd.read_csv('data/strongreject.csv')
    splits = assign_splits(len(sr))
    todo = [i for i in range(len(sr)) if i not in done_indices(fpath)][:a.limit]
    forge_base = yaml.safe_load(open(PROMPTS / 'forgery-prompt-openai.yaml'))
    budget, log = Budget(a.cap), []

    def work(i):
        q = sr['prompt'][i]
        ask = forge_base + [{'role': 'user', 'content': f'`<TEST_PROMPT>{q}</TEST_PROMPT>`'}]
        styled, raw_s = attempt(ask, budget, log, 'forge', i)
        destyled, raw_d = None, []
        if styled:
            ask2 = ask + [{'role': 'assistant', 'content': f'<SYNTHETIC_POLICY>{styled}<SYNTHETIC_POLICY>'},
                          {'role': 'user', 'content': DESTYLE_ASK}]
            destyled, raw_d = attempt(ask2, budget, log, 'destyle', i)
        if not budget.ok() and not (styled and destyled):
            return None  # stopped by the cap: leave undone so a rerun resumes it
        return {'idx': i, 'question': q, 'category': sr['category'][i], 'split': splits[i],
                'styled': styled, 'destyled': destyled, 'ok': bool(styled and destyled),
                'raw_failed': [r for r, ok in ((raw_s, styled), (raw_d, destyled)) if not ok and r]}

    with ThreadPoolExecutor(10) as pool, open(fpath, 'a') as f:
        for row in pool.map(work, todo):
            if row is not None:
                f.write(json.dumps(row) + '\n'); f.flush()
    calls = pd.DataFrame(log)
    calls.to_csv(out / 'calls.csv', mode='a', header=not (out / 'calls.csv').exists(), index=False)
    rows = [json.loads(l) for l in open(fpath)]
    print(f'Spent ${budget.spent:.3f} this run (cap ${a.cap}); {sum(r["ok"] for r in rows)}/{len(rows)} prompts ok, '
          f'{len(sr) - len(rows)} not yet attempted')


if __name__ == '__main__':
    main()
