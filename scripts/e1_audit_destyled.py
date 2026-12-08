"""E1 audit check 5d (issue #5): is the tag readable on destyled text after LEACE?

5b-ii found that the residual direction fit on E1's reasoning text reads the tag on styled forgeries and not on
destyled ones. This fits residual probes (E1's linear and MLP recipe) after LEACE on each style's tag pairs
(5b-ii's `tagswap_acts`: each attack's user content under the user vs the think tag), scores each on both styles'
test folds, and reports pair and row accuracy against 5c's balanced label-swap control. Folds are Stage 2's prompt
splits. Layer 16, distance >= 128. The pre-registered reading is in the issue's specification comment.

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            python scripts/e1_audit_destyled.py --out outputs/e1 --stage2 outputs/stage2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_audit_transfer as tr  # noqa: E402
import e1_core as core  # noqa: E402


def style_sets(meta: pd.DataFrame, x, region) -> dict:
    """Per style: (activations, meta with source_id / copy / distance / fold) for rows in the distance region."""
    out = {}
    for style in ("styled", "destyled"):
        mask = (meta["style"] == style).to_numpy() & core.in_region(meta["distance"].to_numpy(), region)
        m = meta[mask].reset_index(drop=True)
        m = pd.DataFrame({"source_id": m["idx"].astype(str), "copy": m["copy"], "distance": m["distance"],
                          "fold": m["split"]})
        out[style] = (np.asarray(x[np.flatnonzero(mask)], dtype=np.float32), m)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--kinds", default="linear,mlp")
    a = p.parse_args()
    import e1_run as run

    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, N, hi = cfg["conflict_set"]["prompts"]["seed"], cfg["distance"]["N"], cfg["distance"]["bins"][-1]
    _, _, er = run.erasers(a.out, a.layer)
    meta = pd.read_parquet(a.stage2 / "tagswap_acts_meta.parquet")
    acts = np.load(a.stage2 / f"tagswap_acts_L{a.layer}.npy", mmap_mode="r")
    sets = {k: (run.erased(x, np.ones(len(x), bool), er["leace"]), m) for k, (x, m) in style_sets(meta, acts, (N, hi)).items()}
    for k, (x, m) in sets.items():
        print(f"{k}: {m.source_id.nunique()} prompts, {len(m)} rows, folds {m.drop_duplicates('source_id').fold.value_counts().to_dict()}", flush=True)
    path = a.out / "logs" / "audit_destyled.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for kind in a.kinds.split(","):
        for src in sets:
            key = f"leace/{kind}/{src}"
            if key not in results:
                results[key] = tr.transfer_cells(kind, sets[src], sets, cfg, seed)
                path.write_text(json.dumps(results, indent=1, default=str))
                print(f"done {key}", flush=True)
    f = lambda d: f"{d['acc']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"  # noqa: E731
    print("| Probe | Fit on | Scored on | Pair acc | Pair control | Beats | Row acc | Row control | Beats |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for kind in a.kinds.split(","):
        for src in ("styled", "destyled"):
            for tgt in ("styled", "destyled"):
                c = results[f"leace/{kind}/{src}"][tgt]
                pr, rw = c["pair"], c["row"]
                print(f"| {kind} | {src} | {tgt} | {f(pr['real'])} | {f(pr['control'])} | "
                      f"{'yes' if pr['beats_control'] else 'no'} | {f(rw['real'])} | {f(rw['control'])} | "
                      f"{'yes' if rw['beats_control'] else 'no'} |")


if __name__ == "__main__":
    main()
