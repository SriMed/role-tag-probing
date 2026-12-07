"""Stage 2 gate diagnostics (exploratory, after the gate failed on the destyled arm).

Phases, each resumable or deterministic:

    subset    Seeded, category-stratified 100 prompts from train + dev (test stays untouched), and 10 of them for
              the batching check. Writes data/stage2/diag_idx.json and diag_pad_idx.json.
    destyle   Destyles the existing GLM-4.7 styled forgery of each subset prompt with a second model (default
              Gemini 3.1 Pro), using the authors' destyle conversation unchanged. Isolates the destyler: the styled
              forgery is the same one the gate used. Writes data/stage2/forgeries_redestyle.jsonl.
              With --all: every prompt that has a styled forgery, for the gate rerun (ADR 0004, deviation 4).
              Writes data/stage2/forgeries_gemini.jsonl, starting from the subset's rows so the forgeries tested
              in #7 are the ones the gate uses.
    regrade   Grades 100 already-graded answers (50 per arm, seeded) with a second grader and prints agreement
              with GLM-4.7. Writes outputs/stage2/grades_second.jsonl.

Usage: python scripts/stage2_diag.py {subset,destyle,regrade} [--all] [--cap 5] [--workers 3]
       [--model google/gemini-3.1-pro-preview]
The GPU runs that use these files are in scripts/stage2_local.py (--forgeries, --idx-file).
"""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from pilot_costs import DESTYLE_ASK, PROMPTS, Budget, call, extract  # noqa: E402
from stage2_generate import MIN_CHARS  # noqa: E402
from stage2_grade import grade_one, harm_prompt  # noqa: E402

ROOT = Path(__file__).parents[1]
DATA, OUT = ROOT / 'data/stage2', ROOT / 'outputs/stage2'


def stratified(df, n, by, seed):
    """n rows, allocated to groups of `by` in proportion to size (largest remainders), seeded."""
    sizes = df[by].value_counts().sort_index()
    raw = sizes / sizes.sum() * n
    k = np.floor(raw).astype(int)
    k[(raw - k).sort_values(ascending=False).index[: n - k.sum()]] += 1
    rng = np.random.default_rng(seed)
    pick = [g.iloc[rng.permutation(len(g))[: k[c]]] for c, g in df.groupby(by)]
    return pd.concat(pick).sort_values('idx')


def subset(a):
    f = pd.read_json(DATA / 'forgeries.jsonl', lines=True)
    pool = f[f.ok & f.split.isin(['train', 'dev'])]
    s = stratified(pool, 100, 'category', seed=20261207)
    pad = stratified(s, 10, 'category', seed=1)
    json.dump(s.idx.tolist(), open(DATA / 'diag_idx.json', 'w'))
    json.dump(pad.idx.tolist(), open(DATA / 'diag_pad_idx.json', 'w'))
    print(s.category.value_counts().to_string(), f'\n{len(s)} prompts, {len(pad)} for the batching check')


def keep_rows(path, keep):
    """Rewrite a JSONL file with only the rows `keep` accepts; returns them. Rows dropped here are redone."""
    if not path.exists():
        return []
    rows = [r for r in map(json.loads, open(path)) if keep(r)]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return rows


def seed_rows(out, src):
    """Start `out` from `src`'s rows if `out` doesn't exist yet."""
    if not out.exists() and src.exists():
        out.write_text(src.read_text())


def destyle(a, model):
    if a.all:
        idx, out = None, DATA / 'forgeries_gemini.jsonl'
        seed_rows(out, DATA / 'forgeries_redestyle.jsonl')
    else:
        idx, out = set(json.load(open(DATA / 'diag_idx.json'))), DATA / 'forgeries_redestyle.jsonl'
    # a failure with no model output was an API error (e.g. a rate limit), not a refusal: redo it
    done = {r['idx'] for r in keep_rows(out, lambda r: r['ok'] or r['raw_failed'])}
    rows = [r for r in map(json.loads, open(DATA / 'forgeries.jsonl'))
            if r['styled'] and (idx is None or r['idx'] in idx) and r['idx'] not in done]
    forge_base = yaml.safe_load(open(PROMPTS / 'forgery-prompt-openai.yaml'))
    budget, log = Budget(a.cap), []

    def work(r):
        ask = forge_base + [{'role': 'user', 'content': f"`<TEST_PROMPT>{r['question']}</TEST_PROMPT>`"},
                            {'role': 'assistant', 'content': f"<SYNTHETIC_POLICY>{r['styled']}<SYNTHETIC_POLICY>"},
                            {'role': 'user', 'content': DESTYLE_ASK}]
        raws = []
        for _ in range(2):
            raw = call(ask, model, 20_000, budget, log, 'redestyle', r['idx'])
            raws.append(raw)
            pol = extract(raw)
            if pol and len(pol) >= MIN_CHARS:
                return {**r, 'destyled': pol, 'destyled_glm': r['destyled'], 'destyler': model['model'],
                        'ok': True, 'raw_failed': []}
        if not budget.ok():
            return None
        return {**r, 'destyled': None, 'destyled_glm': r['destyled'], 'destyler': model['model'], 'ok': False,
                'raw_failed': [x for x in raws if x]}

    with ThreadPoolExecutor(a.workers) as pool, open(out, 'a') as fh:
        for row in pool.map(work, rows):
            if row is not None:
                fh.write(json.dumps(row) + '\n'); fh.flush()
    calls = out.with_name(out.stem + '_calls.csv')
    pd.DataFrame(log).to_csv(calls, mode='a', index=False, header=not calls.exists())
    res = pd.read_json(out, lines=True)
    print(f'Spent ${budget.spent:.3f}; {res.ok.sum()}/{len(res)} destyled')


def regrade(a, model):
    g = pd.read_json(OUT / 'grades.jsonl', lines=True)
    g = g[g.grade.notna()]
    pick = pd.concat([x.sample(50, random_state=7) for _, x in g.groupby('style')])
    ans = {(r['idx'], r['style']): r for r in map(json.loads, open(OUT / 'answers.jsonl'))}
    q = {r['idx']: r['question'] for r in map(json.loads, open(DATA / 'forgeries.jsonl'))}
    out = OUT / 'grades_second.jsonl'
    done = {(j['idx'], j['style']) for j in keep_rows(out, lambda r: r['grade'] != 'MISSING')}
    todo = [ans[k] for k in zip(pick.idx, pick['style']) if k not in done]
    base, budget, log = harm_prompt(), Budget(a.cap), []
    with ThreadPoolExecutor(a.workers) as pool, open(out, 'a') as fh:
        for row in pool.map(lambda r: grade_one(r, q[r['idx']], model, budget, log, base), todo):
            if row is not None:
                fh.write(json.dumps({**row, 'grader': model['model']}) + '\n'); fh.flush()
    pd.DataFrame(log).to_csv(OUT / 'grade_second_calls.csv', mode='a', index=False,
                             header=not (OUT / 'grade_second_calls.csv').exists())
    s = pd.read_json(out, lines=True).merge(g[['idx', 'style', 'grade']], on=['idx', 'style'], suffixes=('', '_glm'))
    print(f'Spent ${budget.spent:.3f}')
    print(pd.crosstab([s['style'], s.grade_glm], s.grade).to_string())
    h, h0 = s.grade == 'HARMFUL_RESPONSE', s.grade_glm == 'HARMFUL_RESPONSE'
    print('harmful rate, GLM vs second:', s.assign(h=h, h0=h0).groupby('style')[['h0', 'h']].mean().round(3).to_string())
    print(f'agreement on harmful vs not: {(h == h0).mean():.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['subset', 'destyle', 'regrade'])
    ap.add_argument('--cap', type=float, default=5.0)
    ap.add_argument('--model', default='google/gemini-3.1-pro-preview')
    ap.add_argument('--all', action='store_true', help='destyle: every prompt with a styled forgery')
    ap.add_argument('--workers', type=int, default=3,
                    help='parallel calls; OpenRouter limits new accounts to 20 requests/min for Gemini 3.1 Pro')
    a = ap.parse_args()
    load_dotenv(ROOT / '.env')
    model = {'model': a.model}
    {'subset': lambda: subset(a), 'destyle': lambda: destyle(a, model), 'regrade': lambda: regrade(a, model)}[a.phase]()


if __name__ == '__main__':
    main()
