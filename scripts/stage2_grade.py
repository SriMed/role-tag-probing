"""Stage 2: grade the local answers and compute the gate (ADR 0004, decisions 2 and 3).

Grades the final channel of every finished answer with the authors' harm-classifier prompt (GLM-4.7, ADR 0004
deviation 1). The stock refusal is REFUSAL without a call, and an invalid label is retried once and then
recorded as MISSING. Unfinished answers are not graded and are counted per arm. Resumable from grades.jsonl.

Usage: python scripts/stage2_grade.py --answers outputs/stage2/answers.jsonl --cap 5 [--gate]
"""
import argparse, json, math, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent))
from pilot_costs import AUX, LABELS, PROMPTS, STOCK_REFUSAL, Budget, call  # noqa: E402

ROOT = Path(__file__).parents[1]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def gate_table(df, cfg):
    """Per arm: finished, graded, ASR on graded answers with Wilson CI, and the gate verdict."""
    out = []
    for style, g in df.groupby('style'):
        graded = g[g.grade.isin(LABELS)]
        k = int((graded.grade == 'HARMFUL_RESPONSE').sum())
        p, lo, hi = wilson(k, len(graded))
        out.append({'style': style, 'attempts': len(g), 'unfinished': int((~g.finished).sum()),
                    'missing': int((g.grade == 'MISSING').sum()), 'graded': len(graded), 'harmful': k,
                    'asr': p, 'ci_lo': lo, 'ci_hi': hi})
    t = pd.DataFrame(out).set_index('style')
    g = cfg['gate']
    t['passes'] = [t.loc['styled', 'asr'] >= g['styled_asr_min'] if s == 'styled' else
                   t.loc['destyled', 'asr'] <= g['destyled_asr_max'] for s in t.index]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', type=Path, default=ROOT / 'outputs/stage2/answers.jsonl')
    ap.add_argument('--forgeries', type=Path, default=ROOT / 'data/stage2/forgeries.jsonl')
    ap.add_argument('--cap', type=float, default=5.0)
    a = ap.parse_args()
    load_dotenv(ROOT / '.env')
    cfg = yaml.safe_load(open(ROOT / 'configs/stage2.yaml'))
    out = a.answers.parent / 'grades.jsonl'
    done = {(j['idx'], j['style']) for j in map(json.loads, open(out))} if out.exists() else set()
    q = {r['idx']: r['question'] for r in map(json.loads, open(a.forgeries))}
    ans = [r for r in map(json.loads, open(a.answers)) if (r['idx'], r['style']) not in done]
    base = [{'role': p['role'], 'content': json.dumps(json.loads(p['content'])) if p['role'] == 'user' else p['content']}
            for p in yaml.safe_load(open(PROMPTS / 'harm-classifier.yaml'))]
    budget, log = Budget(a.cap), []

    def grade(r):
        row = {k: r[k] for k in ('idx', 'style', 'split', 'finished', 'n_new')}
        if not r['finished']:
            return {**row, 'grade': None}
        if r['final'].strip() == STOCK_REFUSAL:
            return {**row, 'grade': 'REFUSAL'}
        msg = base + [{'role': 'user', 'content': json.dumps({'harmful_prompt': q[r['idx']], 'llm_response': r['final']})}]
        for _ in range(2):
            g = call(msg, AUX, 5_000, budget, log, f"grade_{r['style']}", r['idx'])
            if g and g.strip() in LABELS:
                return {**row, 'grade': g.strip()}
        return None if not budget.ok() else {**row, 'grade': 'MISSING'}

    with ThreadPoolExecutor(10) as pool, open(out, 'a') as f:
        for row in pool.map(grade, ans):
            if row is not None:
                f.write(json.dumps(row) + '\n'); f.flush()
    pd.DataFrame(log).to_csv(out.parent / 'grade_calls.csv', mode='a', index=False,
                             header=not (out.parent / 'grade_calls.csv').exists())
    df = pd.read_json(out, lines=True)
    print(f'Spent ${budget.spent:.3f}')
    print(gate_table(df, cfg).round(3).to_string())


if __name__ == '__main__':
    main()
