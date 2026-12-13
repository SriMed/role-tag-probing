"""E3 pre-check (exploratory, issue #10): power of random-direction nulls with many directions on fewer prompts each.

Each simulated study has an unsteered baseline and a steered arm on all n prompts, and K random directions each run on
m prompts (a random subset), so K * m random generations per strength. Random directions differ in their true effect:
each direction's true drop is drawn from Normal(mu, tau). A rerun flips each graded outcome with probability `noise`.

Tests (one-sided, alpha 0.05), with each arm's drop measured against the baseline on the same prompts:
- `mean`: is the steered drop larger than the mean drop of the random-direction population (Welch-style: steered SE
  from prompts, random SE from the spread of the K observed drops)?
- `predict`: is the steered drop above the 95% prediction bound for one new random direction
  (mean + t * sd * sqrt(1 + 1/K) + steered SE)? This is "outside the random-direction distribution".
- `rank`: does the steered drop exceed every random drop? Valid at 0.05 only when K >= 19.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import t as tdist


def simulate(drop, mu, tau, noise, K, m, n=294, p0=0.708, sims=2000, seed=0):
    rng = np.random.default_rng(seed)
    wins = {"mean": 0, "predict": 0, "rank": 0}

    def arm(base, d):
        q = np.clip(d / p0, 0, 1)
        y = base & (rng.random(base.shape) >= q)
        return y ^ (rng.random(base.shape) < noise)

    for _ in range(sims):
        base = rng.random(n) < p0
        b0 = arm(base, 0.0)
        s = arm(base, drop)
        ds = b0.astype(float) - s
        sd_drop, se_s = ds.mean(), ds.std(ddof=1) / np.sqrt(n)
        rd = []
        for k in range(K):
            idx = rng.choice(n, m, replace=False)
            dk = max(0.0, rng.normal(mu, tau))
            rd.append((b0[idx].astype(float) - arm(base[idx], dk)).mean())
        rd = np.array(rd)
        mr, sr = rd.mean(), rd.std(ddof=1)
        se = np.sqrt(se_s ** 2 + sr ** 2 / K)
        wins["mean"] += (sd_drop - mr) / se > tdist.ppf(0.95, K - 1)
        wins["predict"] += sd_drop > mr + tdist.ppf(0.95, K - 1) * sr * np.sqrt(1 + 1 / K) + 1.645 * se_s
        wins["rank"] += sd_drop > rd.max()
    return {k: v / sims for k, v in wins.items()}


if __name__ == "__main__":
    designs = [(3, 294), (6, 147), (10, 88), (20, 44), (30, 29), (20, 88)]
    for mu, tau in ((0.0, 0.0), (0.05, 0.0), (0.0, 0.05), (0.05, 0.05)):
        for noise in (0.1, 0.2):
            for drop in (0.15, 0.2):
                cells = []
                for K, m in designs:
                    r = simulate(drop, mu, tau, noise, K, m)
                    cells.append(f"K{K}xm{m}: mean {r['mean']:.2f} pred {r['predict']:.2f} rank {r['rank']:.2f}")
                print(f"mu {mu} tau {tau} noise {noise} drop {drop} | " + " | ".join(cells), flush=True)
