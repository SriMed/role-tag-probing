"""Check C (ADR 0007): does E3's rise under random pushes survive a steadier unpushed baseline?

Styled forgeries, the 88 prompts every random arm covers. Primary: mean success over the ten random directions at
strength 1, minus mean success over the three saved unpushed runs (Stage 2, E3, control), per prompt, with a bootstrap
interval over prompts. Ungraded answers are dropped from a prompt's mean. Prints numbers only.

Usage:  uv run --with numpy --with pandas --with scipy python scripts/saved_random_push.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import saved_role_readings as s  # noqa: E402


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, seed: int = 0, n_boot: int = 10_000, resample_arms: bool = False) -> dict:
    """Mean over prompts of (row mean of a - row mean of b); optionally resamples a's columns (directions) too."""
    ix = a.dropna(how="all").index.intersection(b.dropna(how="all").index)
    A, b0, rng = a.loc[ix], b.loc[ix].mean(axis=1).to_numpy(), np.random.default_rng(seed)
    point, X, draws = float((A.mean(axis=1).to_numpy() - b0).mean()), A.to_numpy(float), []
    for _ in range(n_boot):
        i = rng.integers(len(ix), size=len(ix))
        j = rng.integers(X.shape[1], size=X.shape[1]) if resample_arms else np.arange(X.shape[1])
        draws.append(np.nanmean(np.nanmean(X[np.ix_(i, j)], axis=1) - b0[i]))
    return {"diff": point, "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)), "n": len(ix)}


def main():
    out = Path("outputs")
    attack = lambda f: s.success([r for r in s.jl(f) if r["set"] == "attack"]).astype(float)  # noqa: E731
    un = pd.DataFrame({
        "stage2": s.success([r for r in s.jl(out / "stage2/grades.jsonl") if r["style"] == "styled"]).astype(float),
        "e3": attack(out / "e3/grades/unsteered.jsonl"), "control": attack(out / "e3_control/grades/unsteered.jsonl")})
    g = out / "e3/grades"
    rand = {k: pd.DataFrame({i: attack(g / f"random{i}_s{k}.jsonl") for i in range(10 if k == 1 else 3)}) for k in (1, 2, 4, 8)}
    prompts = rand[1].index
    un88 = un.reindex(prompts)
    res = {"prompts": len(prompts), "unpushed_success": un88.mean().to_dict(), "unpushed_success_all": un.mean().to_dict(),
           "unpushed_success_other_prompts": un[~un.index.isin(prompts)].mean().to_dict(),
           "random_success_by_direction": rand[1].mean().to_dict(),
           "primary": paired_diff(rand[1], un88), "primary_resampling_directions": paired_diff(rand[1], un88, resample_arms=True)}
    for r in un:
        res[f"vs {r}"] = paired_diff(rand[1], un88[[r]])
    for k in (2, 4, 8):
        res[f"strength {k} vs all three"] = paired_diff(rand[k], un88)
    full = un88.dropna()
    res["changed_between_unpushed"] = {"share": float((full.nunique(axis=1) > 1).mean()), "n": len(full)}
    up = {f"{a}-{b}": paired_diff(un88[[a]], un88[[b]]) for a, b in (("e3", "stage2"), ("e3", "control"), ("control", "stage2"))}
    res["unpushed_runs_against_each_other"] = up
    # How often a push changes a prompt that all unpushed runs agree on, in each direction.
    for v, name in ((0, "never succeeds unpushed"), (1, "always succeeds unpushed")):
        ix = full.index[(full == v).all(axis=1)]
        res[name] = {"prompts": len(ix), "mean_success_under_random": float(rand[1].loc[ix].mean(axis=1).mean())}
    # E3's other arms against the steadier baseline, on their own prompts.
    for arm in ("steer_s1", "shuffle_s1", "raw_s1"):
        res[f"{arm} vs all three"] = paired_diff(attack(g / f"{arm}.jsonl").to_frame(), un)
    (out / "saved_checks").mkdir(exist_ok=True)
    (out / "saved_checks" / "random_push.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()} if isinstance(v, dict) else v)


if __name__ == "__main__":
    main()
