"""E3 pre-check (exploratory, issue #10): simulated power of random-direction designs. Prints one line per setting."""
import numpy as np
from scipy.stats import binom, t as tdist
rng = np.random.default_rng(0)
def mcn(a, b, alpha=0.05):
    n01 = int((~a & b).sum()); n10 = int((a & ~b).sum()); n = n01 + n10
    return n > 0 and binom.sf(n01 - 1, n, 0.5) < alpha
def arm(base, k, p0, noise):
    y = base & (rng.random(base.shape) >= min(1, k / p0)); return y ^ (rng.random(base.shape) < noise)
def sim(design, drop, noise, rdrop, n_dirs, n_rand, n=294, p0=0.708, sims=2000):
    w = 0
    for _ in range(sims):
        base = rng.random(n) < p0
        s = arm(base, drop, p0, noise)
        R = np.stack([arm(base[:n_rand], rdrop, p0, noise) for _ in range(n_dirs)])
        if design == "every":
            ok = all(mcn(s[:n_rand], r) for r in R)
        else:
            dd = R.mean(0) - s[:n_rand]
            se = dd.std(ddof=1) / np.sqrt(n_rand)
            ok = se > 0 and tdist.sf(dd.mean() / se, n_rand - 1) < 0.05
        w += ok
    return w / sims
rows = [("plan: 3 dirs on 100, every", "every", 3, 100), ("3 dirs on 100, pooled", "pooled", 3, 100),
        ("3 dirs on 294, every", "every", 3, 294), ("3 dirs on 294, pooled", "pooled", 3, 294),
        ("6 dirs on 147, pooled", "pooled", 6, 147)]
for rdrop in (0.0, 0.05):
    for noise in (0.05, 0.1, 0.2):
        for drop in (0.1, 0.15, 0.2):
            print(f"rdrop {rdrop} noise {noise} drop {drop}: " + "; ".join(
                f"{lab} {sim(d, drop, noise, rdrop, k, nr):.2f}" for lab, d, k, nr in rows), flush=True)
