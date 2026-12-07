"""Audit check 1 (#5): rebuild every pair and confirm both copies carry identical token ids at every probed row,
and that the saved row metadata lines up with the rows the extraction would have selected."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / "scripts"))
import e1_run as run
core = run.core
from transformers import AutoTokenizer

cfg = core.load_config(repo / "configs/e1.yaml")
out = repo / "outputs/e1"
tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
args = argparse.Namespace(out=out, limit=None)
pairs = run.load_pairs(args, cfg, tok)
seed = cfg["conflict_set"]["prompts"]["seed"]
edges = cfg["distance"]["bins"]
report = {}
for name, mode in [("conflict", "natural"), ("matched", "matched")]:
    meta = pd.read_csv(out / f"rows_{name}.csv.gz", dtype={"source_id": str})
    expected, mism, nrows, lenbad, posbad = [], np.zeros(len(edges) - 1, int), np.zeros(len(edges) - 1, int), 0, 0
    for p in pairs:
        pair = core.build_pair(tok, run.prefix_ids(tok, p["prompt"]), p["analysis"], cfg, position_matching=mode)
        kept = core.kept_text_positions(len(pair["user"].text_ids()), p["source_id"], cfg, seed)
        ru, rt = core.kept_row_indices(pair["user"], kept), core.kept_row_indices(pair["think"], kept)
        lenbad += (len(ru) != len(kept)) + (len(rt) != len(kept))
        iu, it = np.array(pair["user"].ids)[ru], np.array(pair["think"].ids)[rt]
        du, dt = np.array(pair["user"].distance)[ru], np.array(pair["think"].distance)[rt]
        assert (du == kept).all() and (dt == kept).all()
        if mode == "matched":
            posbad += int((np.array(pair["user"].positions)[ru] != np.array(pair["think"].positions)[rt]).sum())
        b = np.digitize(kept, edges[1:-1])
        np.add.at(nrows, b, 1)
        np.add.at(mism, b, (iu != it).astype(int))
        for c in ("user", "think"):
            expected.append(pd.DataFrame({"source_id": p["source_id"], "copy": c, "distance": kept, "fold": p["fold"]}))
    exp = pd.concat(expected, ignore_index=True)
    same = len(exp) == len(meta) and (exp.reset_index(drop=True) == meta.reset_index(drop=True)).all().all()
    report[name] = dict(pairs=len(pairs), rows_saved=len(meta), rows_expected=len(exp), meta_matches=bool(same),
                        len_mismatch_copies=lenbad, position_mismatch_rows=posbad,
                        id_mismatch_by_bin={f"{lo}-{hi-1}": f"{m}/{n}" for lo, hi, m, n in zip(edges[:-1], edges[1:], mism, nrows)})
    print(name, report[name], flush=True)
