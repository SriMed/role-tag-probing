"""E3 pre-check (exploratory, issue #10): do candidate shared-direction steering vectors (mean user-minus-think over other text types, after the perceived-role eraser, equal weight per type) point along the tag gap on styled-forgery test pairs?"""
import sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from pathlib import Path
import e1_core as core, e1_run as run, e1_generality as gen, e3_precheck as pc
cfg = core.load_config(Path("configs/e1.yaml")); seed = cfg["conflict_set"]["prompts"]["seed"]
x, m, _ = gen.load_types(Path("outputs/e1"), Path("outputs/stage2"), 16, seed)
role = run.erasers(Path("outputs/e1"), 16)[2]["leace"]
x = run.erased(x, np.ones(len(x), bool), role)
mm = m.rename(columns={"prompt": "p"}).assign(prompt=m["source_id"])
def vec(types, folds=("train","dev")):
    k = (mm["type"].isin(types) & mm["fold"].isin(folds)).to_numpy()
    d, km = pc.paired_diffs(x[k], mm[k].reset_index(drop=True))
    # equal weight per type
    return np.mean([d[(km["prompt"].str[0] == t).to_numpy()].mean(0) for t in types], axis=0)
kS = ((mm["type"] == "S") & (mm["fold"] == "test")).to_numpy()
dS, kmS = pc.paired_diffs(x[kS], mm[kS].reset_index(drop=True))
thinkS = x[kS & (mm["copy"] == "think").to_numpy()]
vS = vec(["S"])
for types in (["S"], ["N","R"], ["N","R","D"], ["R"], ["R","D"], ["D"], ["N"]):
    v = vec(types); vh = pc.unit(v); proj = dS @ vh
    pp = pd.Series(proj).groupby(kmS["prompt"].to_numpy()).mean()
    print("+".join(types), f"cos with S-vector {pc.cos(v, vS):+.2f}; S test: gap/spread {proj.mean()/(thinkS@vh).std():+.2f}, rows positive {(proj>0).mean():.2f}, prompts positive {(pp>0).mean():.2f}")
