"""E1 audit item 8 (issue #5, exploratory): is there a tag signal on destyled forgery text after both erasers?

Check 6b-t found that E1's probes don't read the tag on destyled forgeries. That leaves two readings: no tag signal
there, or one in a direction E1's probe (fit on reasoning text) misses. Here residual probes are fit on destyled
forgery pairs themselves (Stage 2 `tagswap_acts`, user vs think copy of the same destyled forgery), with E1's recipe
and its pair-level label-swap control, and scored with E1's row accuracy. Styled pairs get the same procedure as a
reference.

Cross-fitting: the 294 prompts shared with the style set are split into 5 seeded groups. For each group, the style
eraser (LEACE, styled vs destyled forgeries under the user tag) is fit on the other four groups' prompts, the probe is
selected on one of the other groups (dev) and fit on the remaining three plus dev, and the held-out group is scored.
So every prompt is scored once, by an eraser and a probe that never saw it. The perceived-role eraser (E1's
`leace_L16.pt`) was fit on Stage 0 neutral text. Erasures: none, perceived-role, and double (perceived-role, then
style). Layer 16, distance >= 128.

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            --with scipy --with scikit-learn python scripts/e1_audit_destyled_probe.py --out outputs/e1 --stage2 outputs/stage2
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

N_GROUPS = 5
PLAN = [("destyled", "double", "linear"), ("styled", "double", "linear"), ("destyled", "leace", "linear"),
        ("destyled", "none", "linear"), ("styled", "leace", "linear"), ("destyled", "double", "mlp"),
        ("styled", "double", "mlp")]


def crossfit_groups(ids, n_groups: int, seed: int) -> dict:
    """Seeded assignment of each id to one of n_groups groups of near-equal size."""
    ids = sorted(set(map(str, ids)))
    perm = np.random.default_rng(seed).permutation(len(ids))
    return {ids[j]: int(i % n_groups) for i, j in enumerate(perm)}


def fold_labels(groups: np.ndarray, test_group: int, n_groups: int) -> np.ndarray:
    """Per row: "test" for the held-out group, "dev" for the next group, "train" for the rest."""
    groups = np.asarray(groups)
    return np.where(groups == test_group, "test", np.where(groups == (test_group + 1) % n_groups, "dev", "train"))


def style_fit_folds(m: pd.DataFrame, groups: dict, test_group: int) -> pd.DataFrame:
    """The style set's meta with fold "train" for prompts outside the test group and "drop" for the rest."""
    g = m["source_id"].astype(str).map(groups)
    return m.assign(fold=np.where(g.notna() & (g != test_group), "train", "drop"))


def crossfit_cell(kind: str, x: np.ndarray, m: pd.DataFrame, erase_for, groups: dict, n_groups: int, cfg: dict,
                  seed: int) -> dict:
    """E1's probe and pair-level label-swap control, cross-fitted over prompt groups.

    `groups` maps source id to group and must be the assignment the erasers were fit with; `erase_for(g, x)` returns
    x erased with the eraser for held-out group g (fit without group g's prompts)."""
    if not set(m["source_id"].astype(str)) <= set(groups):
        raise ValueError("every target source needs a group")
    g_rows = m["source_id"].astype(str).map(groups).to_numpy()
    sources, copies = m["source_id"].to_numpy(), m["copy"].to_numpy()
    real_ps = ctrl_ps = None
    params = []
    for g in range(n_groups):
        folds = fold_labels(g_rows, g, n_groups)
        xg = erase_for(g, x)
        real = core.run_probe(kind, xg, core.copy_labels(copies), folds, sources, cfg, seed)
        ctrl = core.run_control(kind, xg, copies, folds, sources, cfg, seed)
        params.append(real["param"])
        real_ps = real["per_source"] if real_ps is None else pd.concat([real_ps, real["per_source"]])
        ctrl_ps = ctrl["per_source"] if ctrl_ps is None else pd.concat([ctrl_ps, ctrl["per_source"]])
        del xg
    rs, cs = core._score(real_ps, cfg, seed), core._score(ctrl_ps, cfg, seed)
    return {"real": rs, "control": cs, "beats_control": bool(core.beats_control(rs, cs)), "params": params}


def main():
    import e1_run as run

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    a = p.parse_args()
    layer = 16
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    seed, region = cfg["conflict_set"]["prompts"]["seed"], (cfg["distance"]["N"], cfg["distance"]["bins"][-1])
    path = a.out / "logs" / "audit_destyled_probe.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    role = run.erasers(a.out, layer)[2]["leace"]

    xs, ms = s6.forgery_style_set(pd.read_parquet(a.stage2 / "forgery_acts_meta.parquet"),
                                  np.load(a.stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"),
                                  pd.read_parquet(a.stage2 / "forgery_acts_gemini_meta.parquet"),
                                  np.load(a.stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"), region)
    xs = np.asarray(role(xs), dtype=np.float64)
    shared = set(ms["source_id"])

    gm = pd.read_parquet(a.stage2 / "tagswap_acts_meta.parquet")
    gx = np.load(a.stage2 / f"tagswap_acts_L{layer}.npy", mmap_mode="r")
    targets = {}
    for style in ("destyled", "styled"):
        keep = ((gm["style"] == style) & gm["idx"].astype(str).isin(shared)).to_numpy() & core.in_region(
            gm["distance"].to_numpy(), region)
        mm = gm[keep].reset_index(drop=True)
        meta = pd.DataFrame({"source_id": mm["idx"].astype(str), "distance": mm["distance"], "copy": mm["copy"]})
        raw = np.asarray(gx[np.flatnonzero(keep)], dtype=np.float32)
        targets[style] = (raw, run.erased(raw, np.ones(len(raw), bool), role), meta)
        print(f"{style}: {meta.source_id.nunique()} prompts, {len(meta)} rows", flush=True)

    groups = crossfit_groups(sorted(shared), N_GROUPS, seed)
    style_er = {g: r.style_eraser(xs, style_fit_folds(ms, groups, g), 0) for g in range(N_GROUPS)}
    del xs

    def erase_for(style, erasure):
        raw, rx, _ = targets[style]
        if erasure == "none":
            return lambda g, x: raw
        if erasure == "leace":
            return lambda g, x: rx
        return lambda g, x: run.erased(rx, np.ones(len(rx), bool), style_er[g])

    for style, erasure, kind in PLAN:
        key = f"{style}/{erasure}/{kind}"
        if key in res:
            continue
        m = targets[style][2]
        res[key] = crossfit_cell(kind, targets[style][0], m, erase_for(style, erasure), groups, N_GROUPS, cfg,
                                 seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(res, indent=1, default=str))
        c = res[key]
        print(f"{key}: {c['real']['acc']:.3f} [{c['real']['ci_lo']:.3f}, {c['real']['ci_hi']:.3f}] control "
              f"{c['control']['acc']:.3f} [{c['control']['ci_lo']:.3f}, {c['control']['ci_hi']:.3f}] "
              f"beats {c['beats_control']}", flush=True)


if __name__ == "__main__":
    main()
