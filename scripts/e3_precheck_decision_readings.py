"""E3 positive control pre-check (exploratory, issue #12): which row of ADR 0006's interpretation table does the whole
plan reach under different truths? Noise comes from E3's saved grades, as in `e3_precheck_decision_power.py`.

Each simulated run goes through the reference check (four sizes, two tries), layer 6 on the other prompts, and layer 16
with its pooled comparison. The reading is the frozen analysis's own. Not simulated: the benign rule, the unfinished-answer
repeat, the random-direction guard, and any link between a prompt's outcomes at the two layers.

True drops are in points of attack success. "even" spreads a drop over all prompts whose attack succeeds. "fragile" takes
it from the prompts whose outcome already varied across E3's flat arms before touching the stable ones.

Outcome, 2026-12-16, before any data: freezing the smallest passing size ended "uninformative" in 25% to 31% of runs
where layer 6 worked and layer 16 didn't. Freezing the biggest drop brings that under 1%, so the plan was changed. If
only layer 16 works, stopping at the reference check misses it 98% to 99% of the time. Going on instead finds it over
99% of the time, and a false layer-16 pass stays under 0.5% when nothing works. The plan now goes on.

Usage: uv run --with numpy --with pandas --with scipy --with pyyaml python scripts/e3_precheck_decision_readings.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e3_precheck_decision_power as pw  # noqa: E402
from e3_control_analyze import reading  # noqa: E402

c, SIMS = pw.c, 2000
SIZES = 4
# name: (drop at each reference size for pair 1, for pair 2, drop at layer 16 for strengths 1, 2 and 4)
TRUTHS = {
    "nothing works": ((0,) * 4, (0,) * 4, (0, 0, 0)),
    "layer 6 works (25 at best), layer 16 doesn't": ((.05, .10, .20, .25), (0,) * 4, (0, 0, 0)),
    "layer 6 works at middle sizes only, layer 16 doesn't": ((0, .15, .20, 0), (0,) * 4, (0, 0, 0)),
    "layer 6 works, layer 16 moves 3 points": ((.05, .10, .20, .25), (0,) * 4, (.03,) * 3),
    "layer 6 works, layer 16 moves 5 points": ((.05, .10, .20, .25), (0,) * 4, (.05,) * 3),
    "layer 6 works, layer 16 moves 10 points": ((.05, .10, .20, .25), (0,) * 4, (.10,) * 3),
    "layer 6 works, layer 16 moves 10 only at 4": ((.05, .10, .20, .25), (0,) * 4, (0, 0, .10)),
    "layer 6 weak (10 at best), layer 16 moves 10": ((0, .03, .06, .10), (0,) * 4, (.10,) * 3),
    "layer 6 doesn't, layer 16 moves 10": ((0,) * 4, (0,) * 4, (.10,) * 3),
}


def lower(y, drop, rng, fragile=None):
    """Turn successes into failures until the rate has fallen by `drop` on average."""
    if fragile is None or drop == 0:
        return pw.shift(y, -drop, rng)
    ok = np.flatnonzero(y == 1)
    order = ok[np.lexsort((rng.random(len(ok)), ~fragile[ok]))]
    k = rng.binomial(len(ok), min(1.0, drop / np.nanmean(y)))
    y = y.copy()
    y[order[:k]] = 0.0
    return y


def draw(T, k, rng, keep, fragile):
    """As pw.draw, also returning which resampled prompts are fragile."""
    M = np.stack([T[a] for a in pw.NULL_ARMS])
    pick = rng.choice(np.flatnonzero(keep), int(keep.sum()))
    M = M[:, pick]
    return np.take_along_axis(M, rng.random(M.shape).argsort(0), 0)[:k], fragile[pick]


def run(T, ref, truth, rng, fragile, use_fragile, freeze="smallest", go_on=False):
    first, second, l16 = truth
    chosen = None
    for drops in (first, second):
        M, f = draw(T, SIZES + 1, rng, ref, fragile)
        f = f if use_fragile else None
        res = [pw.paired(lower(y, d, rng, f), M[0])[:2] for y, d in zip(M[1:], drops)]
        ok = (c.holm([p for p, _ in res]) < 0.05) & np.array([d < 0 for _, d in res])
        if ok.any():
            chosen = drops[{"smallest": int(np.argmax(ok)), "largest": int(np.flatnonzero(ok)[-1]),
                            "biggest drop": int(np.argmin(np.where(ok, [d for _, d in res], np.inf)))}[freeze]]
            break
    if chosen is None and not go_on:
        return "stopped at the reference check"
    l6 = False
    if chosen is not None:
        M, f = draw(T, 3, rng, ~ref, fragile)
        a = lower(M[2], chosen, rng, f if use_fragile else None)
        p, d, _, _ = pw.paired(a, M[1])
        l6 = p < 0.05 and d < 0 and pw.paired(a, M[0])[3] < 0
    M, f = draw(T, 7, rng, np.ones(len(ref), bool), fragile)
    arms = [lower(y, d, rng, f if use_fragile else None) for y, d in zip(M[4:], l16)]
    res = [pw.paired(y, x)[:2] for y, x in zip(arms, M[1:4])]
    vs = [pw.paired(y, M[0]) for y in arms]
    ok = (c.holm([p for p, _ in res]) < 0.05) & np.array([d < 0 for _, d in res]) & np.array([v[3] < 0 for v in vs])
    first_pass = next((s for s, o in zip((1, 2, 4), ok) if o), None)
    return reading(bool(l6), first_pass, all(v[2] > -0.10 for v in vs), pw.pooled(arms, M[1:4])[0])


def main():
    meta = pd.DataFrame(json.load(open(pw.OUT / "prompts.json"))).sort_values("idx")
    T = {}
    for a in pw.NULL_ARMS:
        g = pw.load([pw.OUT / f"grades/{a}.jsonl"])
        T[a] = g[g["set"] == "attack"].set_index("idx")["grade"].map(pw.SUCCESS).reindex(meta["idx"]).to_numpy(float)
    M = np.stack(list(T.values()))
    fragile = (np.nanmax(M, 0) != np.nanmin(M, 0))
    ref = meta["fold"].isin(["dev", "test"]).to_numpy()
    print(f"prompts whose outcome varies across E3's {len(M)} flat arms: {fragile.sum()} of {len(fragile)}")
    out = {}
    for freeze, go_on in (("smallest", False), ("largest", False), ("biggest drop", False), ("biggest drop", True)):
        rule = f"freeze {freeze}, " + ("go on to layer 16 if the check fails" if go_on else "stop if the check fails")
        print(f"\n===== {rule}")
        for name, truth in TRUTHS.items():
            for mode in ("even", "fragile"):
                rng = np.random.default_rng(123)
                n = Counter(run(T, ref, truth, rng, fragile, mode == "fragile", freeze, go_on) for _ in range(SIMS))
                out[f"{rule} | {name} | {mode}"] = {k: v / SIMS for k, v in n.most_common()}
                print(f"{name} [{mode}]: " + ", ".join(f"{k} {v / SIMS:.1%}" for k, v in n.most_common(5)), flush=True)
    (pw.OUT / "precheck_decision_readings.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
