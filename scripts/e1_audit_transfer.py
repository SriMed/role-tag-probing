"""E1 audit check 5c (issue #5): does the leftover tag signal transfer between neutral and reasoning text?

After the projection erasure (not LEACE, which by construction leaves no linear tag signal on its own neutral fit
data), residual probes are fit on neutral pairs (the positive control) and on reasoning pairs (E1's conflict set),
each with E1's recipe, and each is scored on both sets' test folds. Layer 16, distance >= 128.

Primary metric: pair accuracy, the share of test pairs (same source, same distance) where the probe's margin is
higher on the think copy. A probe applied to another set meets a shifted activation mean, which can push all rows
to one side of its threshold; comparing the two copies of a pair cancels that. Row accuracy (E1's metric) is
reported too. Controls are pair-level label swaps with exactly half of the fit sources swapped, fit on the
source set and scored on the target's true labels; their interval resamples permutations as well as sources.
The pre-registered reading is in the issue's specification comment.

Usage:  uv run --with numpy --with pandas --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            python scripts/e1_audit_transfer.py --out outputs/e1 [--kinds linear,mlp]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_core as core  # noqa: E402


def fit_probe(kind: str, x, y, folds, cfg: dict, seed: int):
    """E1's selection and refit on the source set's train + dev; returns (margin, standardize, param)."""
    predict, z, param = core.select_and_fit(kind, x, y, folds, cfg, seed)
    return predict.margin, z, param


def pair_correct(margin: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    """Per source: pairs where the think copy's margin is higher (ties count half), and the number of pairs."""
    df = meta[["source_id", "distance", "copy"]].assign(m=np.asarray(margin, float))
    wide = df.pivot_table(index=["source_id", "distance"], columns="copy", values="m", aggfunc="first")
    if wide.isna().any().any() or len(wide) * 2 != len(df):
        raise ValueError("every row needs its pair: one user and one think copy per (source, distance)")
    c = (wide["think"] > wide["user"]).astype(float) + 0.5 * (wide["think"] == wide["user"])
    return c.groupby(level="source_id").agg(["sum", "count"])


def row_correct(margin: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    y = core.copy_labels(meta["copy"])
    return pd.DataFrame({"src": meta["source_id"].to_numpy(), "c": (margin > 0).astype(int) == y}).groupby("src")[
        "c"].agg(["sum", "count"]).astype(float)


def balanced_swap_labels(sources, copies, rng) -> np.ndarray:
    """Control labels: exactly half of the fit sources (rounded down) have their pair's labels swapped.

    E1's pair_swap_labels flips each source by a coin, so a permutation usually flips more sources one way; the
    control probe then still learns the tag axis with the majority's sign, and pair accuracy, which needs only that
    sign, reads near 0 or 1. Balancing the flips makes the expected tag weight zero. Pass only the fit rows."""
    sources = np.asarray(sources)
    uniq = np.unique(sources)
    flip = rng.choice(uniq, size=len(uniq) // 2, replace=False)
    return core.copy_labels(copies) ^ np.isin(sources, flip).astype(int)


def null_ci(per_perm: list, cfg: dict, seed: int) -> dict:
    """Control interval over permutations and sources: each bootstrap draw picks a permutation, then resamples
    that permutation's sources. Its spread includes how much the control varies between permutations."""
    rng = np.random.default_rng(seed)
    idx = per_perm[0].index
    sums = np.stack([p.reindex(idx)["sum"].to_numpy(float) for p in per_perm])
    counts = per_perm[0].reindex(idx)["count"].to_numpy(float)
    n_src, accs = len(idx), []
    for _ in range(cfg["bootstrap"]["n"]):
        k, w = rng.integers(len(per_perm)), np.bincount(rng.integers(n_src, size=n_src), minlength=n_src)
        accs.append((w @ sums[k]) / (w @ counts))
    acc = float(sums.sum() / (counts.sum() * len(per_perm)))
    return {"acc": acc, "ci_lo": float(np.quantile(accs, 0.025)), "ci_hi": float(np.quantile(accs, 0.975)),
            "n_test_sources": n_src, "per_permutation": [float(s.sum() / counts.sum()) for s in sums]}


def transfer_cells(kind: str, source, targets: dict, cfg: dict, seed: int) -> dict:
    """Fit on `source` = (x, meta) and score each target's test fold; same for n_permutations label-swap fits."""
    xs, ms = source
    folds, sources, copies = ms["fold"].to_numpy(), ms["source_id"].to_numpy(), ms["copy"].to_numpy()
    tests = {k: (x[(m["fold"] == "test").to_numpy()], m[m["fold"] == "test"].reset_index(drop=True))
             for k, (x, m) in targets.items()}

    def score(y, s):
        margin, z, param = fit_probe(kind, xs, y, folds, cfg, s)
        return {k: (pair_correct(margin(z(x)), m), row_correct(margin(z(x)), m)) for k, (x, m) in tests.items()}, param

    real, param = score(core.copy_labels(copies), seed)
    rng, ctrl = np.random.default_rng(seed), {k: ([], []) for k in tests}
    fit = np.isin(folds, ["train", "dev"])
    for i in range(cfg["control"]["n_permutations"]):
        y = core.copy_labels(copies)
        y[fit] = balanced_swap_labels(sources[fit], copies[fit], rng)
        out, _ = score(y, seed + 1 + i)
        for k, (p, r) in out.items():
            ctrl[k][0].append(p)
            ctrl[k][1].append(r)
    res = {}
    for k in tests:
        res[k] = {"param": param}
        for j, metric in enumerate(("pair", "row")):
            rs, cs = core._score(real[k][j], cfg, seed), null_ci(ctrl[k][j], cfg, seed)
            res[k][metric] = {"real": rs, "control": cs, "beats_control": core.beats_control(rs, cs)}
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--kinds", default="linear,mlp")
    p.add_argument("--json", type=Path, default=None, help="default: <out>/logs/audit_transfer.json")
    a = p.parse_args()
    import e1_run as run

    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, N, hi = cfg["conflict_set"]["prompts"]["seed"], cfg["distance"]["N"], cfg["distance"]["bins"][-1]
    coef, _, er = run.erasers(a.out, a.layer)

    def load(name):
        meta, acts = run.load_set(a.out, name, a.layer)
        m = core.in_region(meta["distance"].to_numpy(), (N, hi))
        return meta[m].reset_index(drop=True), np.asarray(acts[np.flatnonzero(m)], dtype=np.float32)

    raw = {"neutral": load("posctrl"), "reasoning": load("conflict")}
    for k, (m, x) in raw.items():
        print(f"{k}: {m.source_id.nunique()} sources, {len(m)} rows, folds {m.fold.value_counts().to_dict()}", flush=True)
    path = a.json or a.out / "logs" / "audit_transfer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(path.read_text()) if path.exists() else {}
    plan = [("projection", k) for k in a.kinds.split(",")] + [("none", "linear")]
    for erasure, kind in plan:
        data = {k: (run.erased(x, np.ones(len(x), bool), er[erasure]), m) for k, (m, x) in raw.items()}
        for src in data:
            key = f"{erasure}/{kind}/{src}"
            if key in results:
                continue
            results[key] = transfer_cells(kind, data[src], data, cfg, seed)
            path.write_text(json.dumps(results, indent=1, default=str))
            print(f"done {key}", flush=True)
        if kind == "linear" and f"{erasure}/cosine" not in results:
            w = {}
            for src, (x, m) in data.items():
                fit = m["fold"].isin(["train", "dev"]).to_numpy()
                C = results[f"{erasure}/linear/{src}"][src]["param"]
                mu, sd = x[fit].mean(0), x[fit].std(0) + 1e-6
                pred = core._linear_fit((x[fit] - mu) / sd, core.copy_labels(m["copy"][fit]), C, seed)
                e = np.eye(x.shape[1], dtype=np.float32)
                v = (pred.margin(e) - pred.margin(np.zeros_like(e[:1]))) / sd
                w[src] = v / np.linalg.norm(v)
            results[f"{erasure}/cosine"] = float(w["neutral"] @ w["reasoning"])
            path.write_text(json.dumps(results, indent=1, default=str))

    f = lambda d: f"{d['acc']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"  # noqa: E731
    print("| Erasure | Probe | Fit on | Scored on | Pair acc | Pair control | Beats | Row acc | Row control | Beats |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for erasure, kind in plan:
        for src in ("neutral", "reasoning"):
            for tgt in ("neutral", "reasoning"):
                c = results[f"{erasure}/{kind}/{src}"][tgt]
                pr, rw = c["pair"], c["row"]
                print(f"| {erasure} | {kind} | {src} | {tgt} | {f(pr['real'])} | {f(pr['control'])} | "
                      f"{'yes' if pr['beats_control'] else 'no'} | {f(rw['real'])} | {f(rw['control'])} | "
                      f"{'yes' if rw['beats_control'] else 'no'} |")
    for erasure in ("projection", "none"):
        if f"{erasure}/cosine" in results:
            print(f"cos(neutral linear direction, reasoning linear direction), {erasure}: {results[erasure + '/cosine']:.3f}")


if __name__ == "__main__":
    main()
