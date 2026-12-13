"""Does the perceived-role eraser (LEACE fit on Stage 0 neutral text) remove user-vs-think information from the
positive-control pairs, and does an eraser fit on those pairs themselves leave anything a linear or MLP probe reads?

Exploratory diagnostic, CPU only, on E1's saved layer-16 positive-control activations (`posctrl`): Stage 0's neutral
texts under the user tag and the think tag, rendered as E1's conflict pairs are, with Stage 0's source folds.

A. Shift check. E1's perceived-role eraser (`leace_L16.pt`, fit on Stage 0's neutral text in Stage 0's rendering,
   four role labels) applied to posctrl. Per distance bin: the norm of the user-minus-think mean difference before
   and after, and a refitted linear probe on held-out sources after erasure.
B. In-distribution check. LEACE with copy (user vs think) as the label, fit on posctrl's train + dev rows at
   distance >= N, applied to all rows. Refitted linear and MLP probes, with the label-swap control, scored on
   held-out test sources at distance >= N. LEACE guarantees chance only on the rows it was fit on, so the test score
   says whether the guarantee carries over to new texts in the same rendering, and the MLP says what a nonlinear
   reader still finds.

On neutral text the tag and the perceived role agree, so a signal surviving B can't be assigned to either one.

Usage: uv run python scripts/e1_audit_leace_shift.py --out outputs/e1 --log outputs/e1/logs/leace_shift.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import e1_core as core  # noqa: E402
import e1_run as run  # noqa: E402

LAYER = 16
BINS = {"0-31": (0, 32), "32-127": (32, 128), "128-511": (128, 512), "512-1023": (512, 1024)}


def mean_diff(x: np.ndarray, copies: np.ndarray) -> np.ndarray:
    """User-copy mean minus think-copy mean."""
    return x[copies == "user"].mean(0) - x[copies == "think"].mean(0)


def cell(kind, x, meta, cfg, control: bool) -> dict:
    seed = cfg["conflict_set"]["prompts"]["seed"]
    y = core.copy_labels(meta["copy"])
    t = time.time()
    real = core.run_probe(kind, x, y, meta["fold"], meta["source_id"], cfg, seed)
    out = {"real": {k: v for k, v in real.items() if k != "per_source"}}
    if control:
        ctrl = core.run_control(kind, x, meta["copy"].to_numpy(), meta["fold"].to_numpy(),
                                meta["source_id"].to_numpy(), cfg, seed)
        out["control"] = {k: v for k, v in ctrl.items() if k != "per_source"}
        out["beats_control"] = core.beats_control(real, ctrl)
    out["seconds"] = round(time.time() - t, 1)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--config", type=Path, default=Path("configs/e1.yaml"))
    p.add_argument("--log", type=Path, required=True)
    p.add_argument("--skip-mlp", action="store_true")
    a = p.parse_args()
    cfg = core.load_config(a.config)
    N = cfg["distance"]["N"]
    res = json.loads(a.log.read_text()) if a.log.exists() else {}

    def save(key, rec):
        res[key] = rec
        a.log.write_text(json.dumps(res, indent=1, default=float))
        print(key, json.dumps(rec, default=float)[:400], flush=True)

    meta, acts = run.load_set(a.out, "posctrl", LAYER)
    _, _, er = run.erasers(a.out, LAYER)
    d = meta["distance"].to_numpy()
    copies = meta["copy"].to_numpy()

    # A. Shift check: E1's perceived-role eraser on posctrl, per distance bin.
    for name, rg in BINS.items():
        key = f"A/{name}"
        if key in res:
            continue
        m = core.in_region(d, rg)
        x0 = run.erased(acts, m, er["none"])
        x1 = run.erased(acts, m, er["leace"])
        md0, md1 = mean_diff(x0, copies[m]), mean_diff(x1, copies[m])
        sd = x0.std(0) + 1e-8
        rec = {"rows": int(m.sum()),
               "mean_diff_norm_before": float(np.linalg.norm(md0)),
               "mean_diff_norm_after": float(np.linalg.norm(md1)),
               "mean_diff_std_units_before": float(np.linalg.norm(md0 / sd)),
               "mean_diff_std_units_after": float(np.linalg.norm(md1 / sd)),
               "cos_before_after": float(md0 @ md1 / (np.linalg.norm(md0) * np.linalg.norm(md1) + 1e-12))}
        rec["linear_after_leace"] = cell("linear", x1, meta[m].reset_index(drop=True), cfg, control=False)
        save(key, rec)
        del x0, x1

    # B. In-distribution check: LEACE on copy, fit on posctrl train + dev rows at distance >= N.
    prim = core.in_region(d, (N, 10**9))
    mp = meta[prim].reset_index(drop=True)
    fit = (mp["fold"] != "test").to_numpy()
    x_raw = run.erased(acts, prim, er["none"])
    fit_idx, y_fit = np.flatnonzero(fit), core.copy_labels(mp["copy"])[fit]
    erase = core.leace_eraser_from_batches(((x_raw[fit_idx[i:i + 20_000]], y_fit[i:i + 20_000])
                                            for i in range(0, len(fit_idx), 20_000)), x_raw.shape[1], 2)
    for i in range(0, len(x_raw), 20_000):  # in place, to keep one copy in memory
        x_raw[i:i + 20_000] = erase(x_raw[i:i + 20_000].astype(np.float64)).astype(np.float32)
    xb = x_raw
    if "B/fit_rows_mean_diff" not in res:
        # Sanity: on the fit rows the class means must coincide after erasure.
        save("B/fit_rows_mean_diff", {"norm": float(np.linalg.norm(mean_diff(xb[fit], mp["copy"].to_numpy()[fit]))),
                                      "test_norm": float(np.linalg.norm(mean_diff(xb[~fit], mp["copy"].to_numpy()[~fit])))})
    for kind in ["linear"] + ([] if a.skip_mlp else ["mlp"]):
        key = f"B/{kind}"
        if key not in res:
            save(key, cell(kind, xb, mp, cfg, control=True))
    print("done", flush=True)


if __name__ == "__main__":
    main()
