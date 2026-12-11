"""E1 audit check 6d (issue #5): does E1's tag readout fall as style is erased more strongly?

Check 6r showed that a held-out style gate can't reach control here. Style is very strong (0.995 readable on new
prompts), and the style direction estimated from 177 train prompts misses about 10% of the true shift, which new prompts
share. So the pass/fail gate is replaced by a dose-response test. For each layer, after the perceived-role eraser (E1's
`leace_L{layer}.pt`, fit on Stage 0 neutral text), a style LEACE is fit on **train** forgery prompts (styled vs
Gemini-destyled, user tag) and applied at strength alpha:  x' = x - alpha * (x - eraser(x)).

For each alpha, both measured on prompts the eraser never saw:
  style left   fraction of the styled-minus-destyled mean gap remaining on dev and on test prompts; style-probe
               accuracy with check 6r's dev cross-validated gate (label-swap control)
  tag          fresh tag probes on E1's conflict pairs (E1's recipe, folds and pair-level control): linear at every
               alpha, MLP at alpha 0 and 1; paired bootstrap of the change from alpha 0, over conflict sources

Alpha 0 is E1's perceived-role-eraser cell. Layer 16 is the frozen layer; others are exploratory. Distance >= 128.

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            --with scipy --with scikit-learn python scripts/e1_audit_style_dose.py --out outputs/e1 --stage2 outputs/stage2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_audit_style as s6  # noqa: E402
import e1_audit_style_r as r  # noqa: E402
import e1_core as core  # noqa: E402

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
MLP_ALPHAS = (0.0, 1.0)


def dose_eraser(eraser, alpha: float):
    """Apply `eraser` at strength alpha: x - alpha * (x - eraser(x))."""
    def erase(a):
        a = np.asarray(a, dtype=np.float64)
        return a if alpha == 0 else a - alpha * (a - eraser(a))
    return erase


def _gap(x: np.ndarray, m: pd.DataFrame, folds) -> np.ndarray:
    sel, y = m["fold"].isin(folds).to_numpy(), m["y"].to_numpy()
    return x[sel & (y == 1)].mean(0) - x[sel & (y == 0)].mean(0)


def gap_fraction(x_erased: np.ndarray, x_raw: np.ndarray, m: pd.DataFrame, folds=("dev",)) -> float:
    """Norm of the styled-minus-destyled mean gap after erasure over its norm before, on the given folds' rows."""
    return float(np.linalg.norm(_gap(x_erased, m, folds)) / np.linalg.norm(_gap(x_raw, m, folds)))


def main():
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    p.add_argument("--layers", default="16,8,12,20")
    a = p.parse_args()
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, region = cfg["conflict_set"]["prompts"]["seed"], (cfg["distance"]["N"], cfg["distance"]["bins"][-1])
    path, psdir = a.out / "logs" / "audit_style_dose.json", a.out / "per_source"
    res = json.loads(path.read_text()) if path.exists() else {}
    ms = pd.read_parquet(a.stage2 / "forgery_acts_meta.parquet")
    md = pd.read_parquet(a.stage2 / "forgery_acts_gemini_meta.parquet")

    def save():
        path.write_text(json.dumps(res, indent=1, default=str))

    for layer in map(int, a.layers.split(",")):
        L = f"L{layer}"
        x, m = s6.forgery_style_set(ms, np.load(a.stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"), md,
                                    np.load(a.stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"), region)
        role = run.erasers(a.out, layer)[2]["leace"]
        xr = np.asarray(role(x), dtype=np.float64)
        del x
        full = r.style_eraser(xr, m, 0)
        for alpha in ALPHAS:
            key = f"{L}/a{alpha}/style"
            if key not in res:
                xe = dose_eraser(full, alpha)(xr)
                res[key] = {"gap_dev": gap_fraction(xe, xr, m, ("dev",)), "gap_test": gap_fraction(xe, xr, m, ("test",)),
                            **s6._strip(r.cv_gate(xe, m, cfg, seed))}
                save()
                del xe
            s = res[key]
            print(f"{L} alpha={alpha}: style gap left dev {s['gap_dev']:.3f} test {s['gap_test']:.3f}; style probe "
                  f"{s['real']['acc']:.3f} (control hi {s['control']['ci_hi']:.3f})", flush=True)
        del xr

        meta, acts = run.load_set(a.out, "conflict", layer)
        mask = core.in_region(meta["distance"].to_numpy(), region)
        cm = meta[mask].reset_index(drop=True)
        base = {}
        for alpha in ALPHAS:
            kinds = ["linear"] + (["mlp"] if alpha in MLP_ALPHAS else [])
            if all(f"{L}/a{alpha}/tag/{k}" in res for k in kinds) and alpha != 0.0:
                continue
            cx = run.erased(acts, mask, s6.compose(role, dose_eraser(full, alpha)))
            for kind in kinds:
                key, ps = f"{L}/a{alpha}/tag/{kind}", psdir / f"audit_style_dose__{L}__a{alpha}__{kind}.csv"
                if key in res and ps.exists():
                    cell_ps = pd.read_csv(ps, index_col=0, dtype={0: str})
                else:
                    cell = s6.tag_cell(kind, cx, cm, cfg)
                    cell_ps = cell["real"]["per_source"]
                    cell_ps.to_csv(ps)
                    res[key] = s6._strip(cell)
                if alpha == 0.0:
                    base[kind] = cell_ps
                elif "change_from_a0" not in res[key]:
                    res[key]["change_from_a0"] = core.paired_diff_ci(base[kind], cell_ps, cfg, seed)
                save()
                c = res[key]
                ch = c.get("change_from_a0")
                print(f"{key}: {c['real']['acc']:.3f} (control {c['control']['acc']:.3f})"
                      + (f", drop from alpha 0 {ch}" if ch else ""), flush=True)
            del cx
        del acts


if __name__ == "__main__":
    main()
