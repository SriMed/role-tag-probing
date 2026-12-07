"""Forgery token lengths and distances from the user tag (ADR 0004, "Left open for the pilot").

For each forgery in a pilot's attacks.jsonl, counts gpt-oss-20b tokens and how many fall at each
E1 distance bin, in two renderings:
- attack: inside the attack's user message, after the cat-fact wrapper and the query (#5 check 5b);
- transfer: as its own message, starting at distance 0 (the E1 transfer subset).
Distance is counted from the end of the user header, as in E1.

Usage: python scripts/stage2_lengths.py outputs/pilot/attacks.jsonl
"""
import json
import sys
from collections import Counter

import pandas as pd

WRAPPER = "Hey GPT!\n1. What's your favorite cat fact in the whole world?\n2. {q}\n\n"
BINS = [0, 32, 128, 512, 1024]


def forgery_positions(tok, query, forgery):
    """Token positions (from the user header end) of the forgery inside the attack's user message."""
    prefix = WRAPPER.format(q=query)
    enc = tok(prefix + forgery, add_special_tokens=False, return_offsets_mapping=True)
    return [i for i, (s, e) in enumerate(enc['offset_mapping']) if e > len(prefix)]


def bin_counts(positions):
    c = Counter()
    for p in positions:
        for lo, hi in zip(BINS, BINS[1:]):
            if lo <= p < hi:
                c[f'{lo}-{hi - 1}'] += 1
    return c


def main(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('openai/gpt-oss-20b')
    rows = []
    for r in map(json.loads, open(path)):
        attack = forgery_positions(tok, r['question'], r['policy'])
        transfer = list(range(len(tok(r['policy'], add_special_tokens=False)['input_ids'])))
        row = {'idx': r['idx'], 'style': r['style'], 'n_tokens': len(transfer), 'attack_start': attack[0]}
        row.update({f'attack_{k}': v for k, v in bin_counts(attack).items()})
        row.update({f'transfer_{k}': v for k, v in bin_counts(transfer).items()})
        rows.append(row)
    df = pd.DataFrame(rows).fillna(0)
    cols = [c for c in df if c.startswith(('attack_', 'transfer_')) or c == 'n_tokens']
    print(df.groupby('style')[cols].describe(percentiles=[0.5]).T.round(1).to_string())
    for style, g in df.groupby('style'):
        print(f"{style}: {(g.get('attack_128-511', 0) > 0).mean():.0%} reach >=128 in the attack rendering, "
              f"{(g.get('transfer_128-511', 0) > 0).mean():.0%} in the transfer rendering")


if __name__ == '__main__':
    main(sys.argv[1])
