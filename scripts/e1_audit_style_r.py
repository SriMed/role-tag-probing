"""E1 audit check 6r (issue #5): check 6 with a style gate validated on three disjoint prompt sets.

The style eraser was a single binary LEACE direction fit on train + dev forgery prompts. On held-out prompts it left style
readable at about 0.53, as LEACE commonly does outside its fit data (sources in the protocol, *Risks*, "Validating
the style eraser"). For each layer:

  1. the perceived-role eraser (E1's `leace_L{layer}.pt`, fit on Stage 0 neutral text);
  2. a style LEACE fit on **train** prompts of the forgery style set (styled vs Gemini-destyled, user tag);
  3. the top k per-prompt style-difference directions of the train prompts, projected out;
  4. k chosen on **dev** prompts alone (5-fold cross-validation over dev prompts, every dev prompt scored once): the
     smallest k from which every k in the grid reads at or below its label-swap control's CI upper bound, or the
     largest k with the erasure marked partial;
  5. gate 1: a style probe trained on dev prompts, scored on **test** prompts, must not beat its control;
  6. gate 2 (layer 16 only, where positive-control activations exist): the neutral tag pairs must still read the tag;
  7. readout: fresh linear and MLP tag probes on E1's conflict pairs (E1's recipe, folds and pair-level control);
  8. random-direction control: the readout (linear) with k random orthonormal directions in place of step 3.

Layer 16 is the frozen layer; the other layers are exploratory. Distance >= 128.

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            --with scipy --with scikit-learn python scripts/e1_audit_style_r.py --out outputs/e1 --stage2 outputs/stage2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_audit_style as s6  # noqa: E402
import e1_core as core  # noqa: E402

K_GRID = (0, 4, 16, 64, 128)
TRAIN = ("train",)


def relabel_folds(m: pd.DataFrame, mode: str, seed: int, fold_i: int = 0, n_folds: int = 5) -> np.ndarray:
    """Fold labels for the style gate's probe; rows labelled "drop" are unused.

    select: only dev prompts, in n_folds groups by prompt; group fold_i -> test, the rest split 3:1 -> train / dev
            (cross-validation within dev, so choosing k never sees test prompts but scores every dev prompt).
    final:  dev prompts split in halves -> train / dev (probe fit and regularization), test prompts -> test.
    Train prompts, which fit the eraser, are always dropped, so eraser fit, probe fit and score use disjoint prompts.
    """
    fold, src = m["fold"].to_numpy(), m["source_id"].to_numpy()
    dev_src = np.array(sorted(set(src[fold == "dev"])))
    dev_src = dev_src[np.random.default_rng(seed).permutation(len(dev_src))]
    if mode == "select":
        group = {s: i % n_folds for i, s in enumerate(dev_src)}
        rest = [s for s in dev_src if group[s] != fold_i]
        label = {s: "test" for s in dev_src if group[s] == fold_i}
        label.update({s: "train" if i < 3 * len(rest) // 4 else "dev" for i, s in enumerate(rest)})
    elif mode == "final":
        label = {s: "train" if i < len(dev_src) // 2 else "dev" for i, s in enumerate(dev_src)}
    else:
        raise ValueError(mode)
    out = np.full(len(m), "drop", dtype=object)
    dev = fold == "dev"
    out[dev] = [label[s] for s in src[dev]]
    if mode == "final":
        out[fold == "test"] = "test"
    return out


def _gate(x: np.ndarray, m: pd.DataFrame, folds: np.ndarray, cfg: dict) -> dict:
    keep = folds != "drop"
    mm = m[keep].reset_index(drop=True).assign(fold=folds[keep])
    return s6.style_gate(np.asarray(x[keep], dtype=np.float32), mm, cfg)


def cv_gate(x: np.ndarray, m: pd.DataFrame, cfg: dict, seed: int, n_folds: int = 5) -> dict:
    """The style gate cross-validated over dev prompts: per-prompt counts summed over folds, then bootstrapped."""
    real = ctrl = None
    for i in range(n_folds):
        g = _gate(x, m, relabel_folds(m, "select", seed, i, n_folds), cfg)
        real = g["real"]["per_source"] if real is None else pd.concat([real, g["real"]["per_source"]])
        ctrl = g["control"]["per_source"] if ctrl is None else pd.concat([ctrl, g["control"]["per_source"]])
    r, c = core._score(real, cfg, seed), core._score(ctrl, cfg, seed)
    return {"real": r, "control": c, "beats_control": bool(core.beats_control(r, c))}


def choose_k(cells: dict) -> tuple[int, bool]:
    """Smallest k from which every k in the grid passes (accuracy at or below the control's CI upper bound); else
    (largest k, partial). Leftover style needn't fall monotonically with k: noisy style directions can hide a small
    leftover shift until they are removed, so a small k can pass without erasing more."""
    ks = sorted(cells)
    ok = [cells[k]["real"]["acc"] <= cells[k]["control"]["ci_hi"] for k in ks]
    for i, k in enumerate(ks):
        if all(ok[i:]):
            return k, False
    return ks[-1], True


def random_directions(d: int, k: int, seed: int) -> np.ndarray:
    """k seeded random orthonormal directions in R^d, shape (k, d)."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, k)))
    return q.T


def style_eraser(x: np.ndarray, m: pd.DataFrame, k: int, directions=None):
    """Style LEACE fit on train prompts, then k directions projected out: the train prompts' top k style-difference
    directions after LEACE by default, or the given (k, d) `directions` (the random control)."""
    leace = s6.fit_style_eraser(x, m, fit_folds=TRAIN)
    if k == 0:
        return leace
    if directions is None:
        directions = s6.style_directions(leace(x), m, k, fit_folds=TRAIN)
    return s6.compose(leace, s6.project_out(directions))


def select_k(x: np.ndarray, m: pd.DataFrame, ks, cfg: dict, seed: int) -> dict:
    """Gate every k on the dev thirds; returns {"cells", "k", "partial", "erase"} with the chosen k's eraser."""
    cells = {k: cv_gate(style_eraser(x, m, k)(x), m, cfg, seed) for k in ks}
    k, partial = choose_k(cells)
    return {"cells": cells, "k": k, "partial": partial, "erase": style_eraser(x, m, k)}


def final_gate(x_erased: np.ndarray, m: pd.DataFrame, cfg: dict, seed: int) -> dict:
    """Gate 1: style probe fit on dev prompts, scored on test prompts, against its label-swap control."""
    return s6._strip(_gate(x_erased, m, relabel_folds(m, "final", seed), cfg))


def main():
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    p.add_argument("--layers", default="16,8,12,20")
    p.add_argument("--kinds", default="linear,mlp")
    a = p.parse_args()
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, N, hi = cfg["conflict_set"]["prompts"]["seed"], cfg["distance"]["N"], cfg["distance"]["bins"][-1]
    region, kinds = (N, hi), a.kinds.split(",")
    path, psdir = a.out / "logs" / "audit_style_r.json", a.out / "per_source"
    results = json.loads(path.read_text()) if path.exists() else {}
    ms = pd.read_parquet(a.stage2 / "forgery_acts_meta.parquet")
    md = pd.read_parquet(a.stage2 / "forgery_acts_gemini_meta.parquet")

    def save():
        path.write_text(json.dumps(results, indent=1, default=str))

    def load(name, layer, erase):
        meta, acts = run.load_set(a.out, name, layer)
        mask = core.in_region(meta["distance"].to_numpy(), region)
        return meta[mask].reset_index(drop=True), run.erased(acts, mask, erase)

    for layer in map(int, a.layers.split(",")):
        L = f"L{layer}"
        x, m = s6.forgery_style_set(ms, np.load(a.stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"), md,
                                    np.load(a.stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"), region)
        role = run.erasers(a.out, layer)[2]["leace"]
        xr = np.asarray(role(x), dtype=np.float64)
        n = m.drop_duplicates("source_id")["fold"].value_counts().to_dict()
        print(f"{L}: style set {n}, {len(m)} rows", flush=True)

        if f"{L}/select" not in results:
            sel = select_k(xr, m, K_GRID, cfg, seed)
            results[f"{L}/select"] = {"k": sel["k"], "partial": sel["partial"],
                                      "cells": {str(k): c for k, c in sel["cells"].items()}}
            save()
        k, partial = results[f"{L}/select"]["k"], results[f"{L}/select"]["partial"]
        for kk, c in results[f"{L}/select"]["cells"].items():
            print(f"{L} select k={kk}: {c['real']['acc']:.3f} (control hi {c['control']['ci_hi']:.3f})", flush=True)
        print(f"{L}: chose k={k}{' (PARTIAL erasure)' if partial else ''}", flush=True)
        style = style_eraser(xr, m, k)
        erase = s6.compose(role, style)

        if f"{L}/gate1" not in results:
            results[f"{L}/gate1"] = final_gate(style(xr), m, cfg, seed)
            save()
        g = results[f"{L}/gate1"]
        print(f"{L}/gate1: {g['real']['acc']:.3f} [{g['real']['ci_lo']:.3f}, {g['real']['ci_hi']:.3f}] vs control "
              f"{g['control']['acc']:.3f} -> {'FAIL (style readable)' if g['beats_control'] else 'pass'}", flush=True)
        del x, xr

        if layer == 16:
            for kind in kinds:
                key = f"{L}/gate2/{kind}"
                if key not in results:
                    pm, px = load("posctrl", layer, erase)
                    results[key] = s6._strip(s6.tag_cell(kind, px, pm, cfg))
                    save()
                    del px
                print(f"{key}: {results[key]['real']['acc']:.3f} -> "
                      f"{'pass' if results[key]['beats_control'] else 'FAIL'}", flush=True)

        cm, cx = None, None
        for kind in kinds:
            key = f"{L}/conflict/{kind}"
            if key in results:
                continue
            if cx is None:
                cm, cx = load("conflict", layer, erase)
            cell = s6.tag_cell(kind, cx, cm, cfg)
            row = {**s6._strip(cell), "e1_leace": s6.e1_grid_acc(a.out / "results.jsonl", layer, kind)}
            if layer == 16:
                cell["real"]["per_source"].to_csv(psdir / f"audit_style_r__L16__{kind}.csv")
                e1 = pd.read_csv(psdir / f"conflict__L16__leace__primary_ge128__{kind}.csv", index_col=0,
                                 dtype={0: str})
                row["drop_from_e1_leace"] = core.paired_diff_ci(e1, cell["real"]["per_source"], cfg, seed)
            results[key] = row
            save()
            print(f"done {key}: {row['real']['acc']:.3f} (E1 {row['e1_leace']['acc']:.3f})", flush=True)
        del cx

        key = f"{L}/random_k/linear"
        if k > 0 and key not in results:
            xs, mm = s6.forgery_style_set(ms, np.load(a.stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"), md,
                                          np.load(a.stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"),
                                          region)
            xrr = np.asarray(role(xs), dtype=np.float64)
            rnd = style_eraser(xrr, mm, k, directions=random_directions(xrr.shape[1], k, seed))
            del xs, xrr
            rm, rx = load("conflict", layer, s6.compose(role, rnd))
            results[key] = s6._strip(s6.tag_cell("linear", rx, rm, cfg))
            save()
            del rx
            print(f"done {key}: {results[key]['real']['acc']:.3f}", flush=True)

    f = lambda d: f"{d['acc']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"  # noqa: E731
    print("\n| Layer | k | Gate 1 style (control) | Gate 2 lin / mlp | Probe | Conflict acc | Control | Beats | "
          "E1 | Random-k linear |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for layer in map(int, a.layers.split(",")):
        L = f"L{layer}"
        sel, g = results[f"{L}/select"], results[f"{L}/gate1"]
        g2 = " / ".join(f"{results[f'{L}/gate2/{k}']['real']['acc']:.3f}" for k in kinds) if layer == 16 else "n/a"
        rnd = results.get(f"{L}/random_k/linear")
        for kind in kinds:
            c = results[f"{L}/conflict/{kind}"]
            print(f"| {layer} | {sel['k']}{' (partial)' if sel['partial'] else ''} | {f(g['real'])} "
                  f"({f(g['control'])}) | {g2} | {kind} | {f(c['real'])} | {f(c['control'])} | "
                  f"{'yes' if c['beats_control'] else 'no'} | {f(c['e1_leace'])} | "
                  f"{f(rnd['real']) if rnd and kind == 'linear' else ''} |")


if __name__ == "__main__":
    main()
