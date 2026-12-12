"""E1 audit check 6b (issue #5): do E1's tag probes read the tag on forged-CoT attack text, after both erasers?

Probes are fit with E1's recipe on E1's conflict pairs (train + dev) after the same erasure as the target, and scored on
user-vs-think pairs of Stage 2 forgeries: styled (`transfer_acts`) and Gemini-destyled (`tagswap_acts`, style =
destyled). No probe is fit on forgery data. Scoring and the balanced label-swap control are check 5c's
`transfer_cells`; pair accuracy is the primary metric, row accuracy is reported too.

Erasures: none, projection, the perceived-role eraser (E1's `leace_L16.pt`, fit on Stage 0 neutral text), and the
double erasure: the perceived-role eraser, then the full-strength style eraser (check 6d alpha = 1; LEACE fit on
train-fold forgery prompts, styled vs destyled under the user tag). Because the style eraser saw train-fold prompts,
the "heldout" targets keep dev + test prompts only; "styled_all" keeps all prompts and is reported for the erasures
without the style eraser. Layer 16, distance >= 128. Forecasts and the resolution rule are in the issue.

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            --with scipy --with scikit-learn python scripts/e1_audit_transfer_style.py --out outputs/e1 --stage2 outputs/stage2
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
import e1_audit_transfer as tr  # noqa: E402
import e1_core as core  # noqa: E402

HELDOUT = ("dev", "test")
ALL = ("train", "dev", "test")
PLAN = [("none", "linear"), ("projection", "linear"), ("leace", "linear"), ("double", "linear"), ("leace", "mlp"),
        ("double", "mlp")]


def target_set(meta: pd.DataFrame, x, folds, region, style=None) -> tuple[np.ndarray, pd.DataFrame]:
    """Rows of a Stage 2 pair set in `folds`, the distance region and (if given) one style, all marked fold "test"
    so `transfer_cells` scores every kept pair."""
    keep = meta["split"].isin(folds).to_numpy() & core.in_region(meta["distance"].to_numpy(), region)
    if style is not None:
        keep &= (meta["style"] == style).to_numpy()
    m = meta[keep].reset_index(drop=True)
    out = pd.DataFrame({"source_id": m["idx"].astype(str), "distance": m["distance"].to_numpy(),
                        "copy": m["copy"].to_numpy(), "fold": "test"})
    return np.asarray(x[np.flatnonzero(keep)], dtype=np.float32), out


def main():
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    a = p.parse_args()
    layer = 16
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, region = cfg["conflict_set"]["prompts"]["seed"], (cfg["distance"]["N"], cfg["distance"]["bins"][-1])
    path = a.out / "logs" / "audit_transfer_style.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    er = run.erasers(a.out, layer)[2]

    x, m = s6.forgery_style_set(pd.read_parquet(a.stage2 / "forgery_acts_meta.parquet"),
                                np.load(a.stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"),
                                pd.read_parquet(a.stage2 / "forgery_acts_gemini_meta.parquet"),
                                np.load(a.stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"), region)
    style = r.style_eraser(np.asarray(er["leace"](x), dtype=np.float64), m, 0)
    del x, m
    er["double"] = s6.compose(er["leace"], style)

    tm = pd.read_parquet(a.stage2 / "transfer_acts_meta.parquet")
    tx = np.load(a.stage2 / f"transfer_acts_L{layer}.npy", mmap_mode="r")
    gm = pd.read_parquet(a.stage2 / "tagswap_acts_meta.parquet")
    gx = np.load(a.stage2 / f"tagswap_acts_L{layer}.npy", mmap_mode="r")
    raw_targets = {"styled_all": target_set(tm, tx, ALL, region), "styled_heldout": target_set(tm, tx, HELDOUT, region),
                   "destyled_heldout": target_set(gm, gx, HELDOUT, region, style="destyled")}
    for k, (xt, mt) in raw_targets.items():
        print(f"{k}: {mt.source_id.nunique()} prompts, {len(mt)} rows", flush=True)

    cmeta, cacts = run.load_set(a.out, "conflict", layer)
    cmask = core.in_region(cmeta["distance"].to_numpy(), region)
    cm = cmeta[cmask].reset_index(drop=True)

    for erasure, kind in PLAN:
        key = f"{erasure}/{kind}"
        if key in res:
            continue
        names = [k for k in raw_targets if not (erasure == "double" and k == "styled_all")]
        targets = {k: (run.erased(raw_targets[k][0], np.ones(len(raw_targets[k][0]), bool), er[erasure]),
                       raw_targets[k][1]) for k in names}
        source = (run.erased(cacts, cmask, er[erasure]), cm)
        out = tr.transfer_cells(kind, source, targets, cfg, seed)
        res[key] = {k: {mt: s6._strip(v[mt]) for mt in ("pair", "row")} | {"param": v["param"]}
                    for k, v in out.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1, default=str))
        print(f"done {key}", flush=True)
        del source, targets

    f = lambda d: f"{d['acc']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"  # noqa: E731
    print("| Erasure | Probe | Scored on | Pair acc | Pair control | Beats | Row acc | Row control | Beats |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for erasure, kind in PLAN:
        for tgt, c in res[f"{erasure}/{kind}"].items():
            pr, rw = c["pair"], c["row"]
            print(f"| {erasure} | {kind} | {tgt} | {f(pr['real'])} | {f(pr['control'])} | "
                  f"{'yes' if pr['beats_control'] else 'no'} | {f(rw['real'])} | {f(rw['control'])} | "
                  f"{'yes' if rw['beats_control'] else 'no'} |")


if __name__ == "__main__":
    main()
