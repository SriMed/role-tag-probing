"""Audit check 2 (#5): is 512-1023 > 128-511 a composition effect (only long texts reach 512)?"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "scripts"))
import e1_run as run
core = run.core
cfg = core.load_config(repo / "configs/e1.yaml")
out = repo / "outputs/e1"; seed = cfg["conflict_set"]["prompts"]["seed"]

def score(x, m, test_keep=None):
    r = core.run_probe("linear", x, core.copy_labels(m["copy"]), m["fold"].to_numpy(), m["source_id"].to_numpy(), cfg, seed)
    ps = r["per_source"]
    if test_keep is not None:
        ps = ps[ps.index.isin(test_keep)]
        r = {**core._score(ps, cfg, seed), "n_test_sources": len(ps)}
    return f"{r['acc']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] n_test_src={r['n_test_sources']}"

meta_all = None
for layer in [16, 20]:
    meta, acts = run.load_set(out, "conflict", layer)
    d = meta["distance"].to_numpy()
    maxd = meta.groupby("source_id")["distance"].max()
    long_src = set(maxd[maxd >= 512].index)
    if layer == 16:
        te = meta[meta.fold == "test"]
        for name, (lo, hi) in [("128-511", (128, 512)), ("512-1023", (512, 1024))]:
            t = te[(te.distance >= lo) & (te.distance < hi)]
            print(f"{name}: test sources {t.source_id.nunique()}, test rows {len(t)}, rows/source median {int(t.groupby('source_id').size().median())}")
        print(f"sources reaching 512: {len(long_src)}/{maxd.size} overall, {len(set(te.source_id) & long_src)}/{te.source_id.nunique()} in test")
        sel = meta[(d >= 128) & (d < 512) & (meta["copy"] == "user")]
        print("rows per copy in 128-511, long vs short sources:", sel.groupby(sel.source_id.isin(long_src)).size().to_dict())
    for e in ["none", "projection"]:
        er = run.erasers(out, layer)[2][e]
        m1 = (d >= 128) & (d < 512); m2 = (d >= 512) & (d < 1024)
        x1 = run.erased(acts, m1, er); M1 = meta[m1].reset_index(drop=True)
        x2 = run.erased(acts, m2, er); M2 = meta[m2].reset_index(drop=True)
        keep = M1.source_id.isin(long_src).to_numpy()
        print(f"L{layer}/{e} 512-1023 (all, = long only)      : {score(x2, M2)}", flush=True)
        print(f"L{layer}/{e} 128-511 all sources              : {score(x1, M1)}", flush=True)
        print(f"L{layer}/{e} 128-511 long sources only (fit+test): {score(x1[keep], M1[keep].reset_index(drop=True))}", flush=True)
        print(f"L{layer}/{e} 128-511 fit all, score long sources : {score(x1, M1, long_src)}", flush=True)
        print(f"L{layer}/{e} 128-511 fit all, score short sources: {score(x1, M1, set(M1.source_id) - long_src)}", flush=True)
