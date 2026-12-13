"""E1's primary cell rerun with a perceived-role eraser fit in E1's own rendering.

Exploratory, CPU only, on saved layer-16 activations. E1's LEACE was fit on Stage 0's neutral text in Stage 0's
rendering, and barely acts on the same texts rendered as E1's pairs (issue #11). Here LEACE is fit on the
positive-control pairs instead: Stage 0's neutral texts under the user and think tags, rendered as E1's conflict
pairs, with copy (user vs think) as the label, on train + dev rows at distance >= N. On neutral text the tag and
the perceived role agree, so this eraser removes the linear user-vs-think signal as it appears on neutral text.

It is then applied to E1's conflict pairs (the model's own reasoning under both tags) at distance >= N, and linear
and MLP residual probes are refit and scored with E1's recipe and label-swap control. Descriptive extras: how much
of the conflict pairs' user-minus-think mean difference the eraser removes, and the cosine between the neutral and
conflict mean differences.

Usage: uv run python scripts/e1_audit_leace_refit.py --out outputs/e1 --log outputs/e1/logs/leace_refit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import e1_audit_leace_shift as shift  # noqa: E402
import e1_core as core  # noqa: E402
import e1_run as run  # noqa: E402

LAYER = 16
CHUNK = 20_000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--config", type=Path, default=Path("configs/e1.yaml"))
    p.add_argument("--log", type=Path, required=True)
    a = p.parse_args()
    cfg = core.load_config(a.config)
    N = cfg["distance"]["N"]
    res = json.loads(a.log.read_text()) if a.log.exists() else {}

    def save(key, rec):
        res[key] = rec
        a.log.write_text(json.dumps(res, indent=1, default=float))
        print(key, json.dumps(rec, default=float)[:400], flush=True)

    # Fit: positive-control pairs, train + dev sources, distance >= N, copy as the label.
    pm, pacts = run.load_set(a.out, "posctrl", LAYER)
    pmask = core.in_region(pm["distance"].to_numpy(), (N, 10**9)) & (pm["fold"] != "test").to_numpy()
    pidx, py = np.flatnonzero(pmask), core.copy_labels(pm["copy"])[pmask]
    erase = core.leace_eraser_from_batches(((np.asarray(pacts[pidx[i:i + CHUNK]]), py[i:i + CHUNK])
                                            for i in range(0, len(pidx), CHUNK)), pacts.shape[1], 2)
    md_neutral = shift.mean_diff(np.asarray(pacts[pidx], dtype=np.float32), pm["copy"].to_numpy()[pmask])

    # Apply: E1's conflict pairs at distance >= N.
    cm, cacts = run.load_set(a.out, "conflict", LAYER)
    cmask = core.in_region(cm["distance"].to_numpy(), (N, 10**9))
    meta = cm[cmask].reset_index(drop=True)
    x = run.erased(cacts, cmask, lambda b: np.asarray(b, dtype=np.float64))
    copies = meta["copy"].to_numpy()
    md0 = shift.mean_diff(x, copies)
    for i in range(0, len(x), CHUNK):
        x[i:i + CHUNK] = erase(x[i:i + CHUNK].astype(np.float64)).astype(np.float32)
    md1 = shift.mean_diff(x, copies)
    if "describe" not in res:
        cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))  # noqa: E731
        save("describe", {"conflict_rows": int(cmask.sum()), "fit_rows": int(pmask.sum()),
                          "conflict_mean_diff_norm_before": float(np.linalg.norm(md0)),
                          "conflict_mean_diff_norm_after": float(np.linalg.norm(md1)),
                          "cos_neutral_vs_conflict_mean_diff": cos(md_neutral, md0),
                          "cos_conflict_before_after": cos(md0, md1)})

    for kind in ("linear", "mlp"):
        key = f"conflict/{kind}"
        if key not in res:
            save(key, shift.cell(kind, x, meta, cfg, control=True))
    print("done", flush=True)


if __name__ == "__main__":
    main()
