"""Exploratory Stage 0 diagnosis: why are the demo's probe accuracies low and uneven?

Run after the gate, on the same pod. Everything here is exploratory (chosen after seeing results).
It was written for run 1's demo-recipe gate and imports helpers from it, so it doesn't run against the
current paper-recipe stage0_gate.py. To rerun it, put `git show cd87d37:scripts/stage0_gate.py` beside it.
Results are in issue #1 and ADR 0001.
Checks, cheapest first, each against a stated prediction:
  1. Probe fit: refit layer-12 activations raw (demo), standardized (cuML), and with scikit-learn
     on CPU. If the fit is failing, standardized / CPU fits jump well above the raw fit.
  2. Padding: layer-12 activations for prompts run alone vs inside a left-padded batch. If the
     attention kernel ignores the padding mask, content-token activations differ materially.
  3. Labels: token-by-token role labels for one source text under each tag.
Also prints activation scale at the probed site (outlier dimensions would explain a failing fit).

Usage (on the GPU box, from the repo root):
  /workspace/upstream/.venv/bin/python scripts/stage0_diagnose.py --upstream /workspace/upstream
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import stage0_gate as g  # noqa: E402

_T0 = time.time()


def progress(msg: str) -> None:
    print(f"[diagnose +{(time.time() - _T0) / 60:.1f}m] {msg}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/stage0/diagnose.json"))
    p.add_argument("--n-samples", type=int, default=150)
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    sys.path.insert(0, str(a.upstream.resolve()))
    import cuml
    import cupy
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from torch.utils.data import DataLoader
    from demo.simple_test_helpers import (ReconstructableTextDataset, label_gptoss_content_roles,
                                          run_and_export_states, stack_collate)

    out: dict = {}
    rng = np.random.default_rng(a.seed)
    model, tok = g.load_model("/workspace/hf")
    progress("model loaded")
    input_df = g.build_input_df(g.load_raw_texts(a.n_samples, a.seed), tok, 512)

    # ---- 2. padding: alone vs in a left-padded batch (first 6 prompts, mixed lengths)
    probe_prompts = input_df["prompt"].tolist()[:6]
    alone = []
    for pr in probe_prompts:
        enc = tok([pr], return_tensors="pt").to("cuda:0")
        r = g.run_gptoss_custom(model, enc["input_ids"], enc["attention_mask"], return_hidden_states=True)
        alone.append(r["all_pre_mlp_hidden_states"][a.layer].float())
    enc = tok(probe_prompts, return_tensors="pt", padding=True).to("cuda:0")
    r = g.run_gptoss_custom(model, enc["input_ids"], enc["attention_mask"], return_hidden_states=True)
    batched = r["all_pre_mlp_hidden_states"][a.layer].float().view(len(probe_prompts), -1, alone[0].shape[1])
    pad = []
    for i, x in enumerate(alone):
        y = batched[i, -x.shape[0]:, :]  # left padding: real tokens are the last len(x)
        cos = torch.nn.functional.cosine_similarity(x, y, dim=1)
        pad.append({"n_tokens": int(x.shape[0]), "min_cos": float(cos.min()), "mean_cos": float(cos.mean()),
                    "max_abs_diff": float((x - y).abs().max()), "max_abs": float(x.abs().max())})
    out["padding"] = pad
    progress(f"padding check: min cosine {min(d['min_cos'] for d in pad):.4f}")

    # ---- 3. labels for one source text under each tag
    one = input_df[input_df["base_seq_ix"] == 0]
    dl1 = DataLoader(ReconstructableTextDataset(one["prompt"].tolist(), tok, max_length=600,
                                                prompt_ix=one["prompt_ix"].tolist()),
                     batch_size=8, shuffle=False, collate_fn=stack_collate)
    r1 = run_and_export_states(model, tok, run_model_return_states=g.run_gptoss_custom, dl=dl1,
                               layers_to_keep_acts=[a.layer])
    lab = label_gptoss_content_roles(r1["sample_df"].assign(sample_ix=lambda d: range(len(d))))
    cols = [c for c in ("prompt_ix", "token", "role", "is_content") if c in lab.columns]
    out["labels_example"] = {str(pix): lab[lab["prompt_ix"] == pix][cols].head(10).astype(str).to_dict("records")
                             for pix in one["prompt_ix"]}
    out["labels_counts"] = lab.groupby(["prompt_ix", "role"], dropna=False).size().astype(int).reset_index() \
        .astype(str).to_dict("records")
    progress("labels dumped")

    # ---- 1. probe fit variants on the gate's source-text split, one layer
    max_len = int(tok(input_df["prompt"].tolist(), padding=True, return_tensors="pt")["attention_mask"].sum(1).max())
    dl = DataLoader(ReconstructableTextDataset(input_df["prompt"].tolist(), tok, max_length=max_len,
                                               prompt_ix=input_df["prompt_ix"].tolist()),
                    batch_size=32, shuffle=False, collate_fn=stack_collate)
    res = run_and_export_states(model, tok, run_model_return_states=g.run_gptoss_custom, dl=dl,
                                layers_to_keep_acts=[a.layer])
    del model
    torch.cuda.empty_cache()
    progress("activations extracted")
    sdf = res["sample_df"].assign(sample_ix=lambda d: range(len(d)))
    hs = res["all_hs"][:, 0, :].float().numpy()
    t = (label_gptoss_content_roles(sdf).pipe(lambda d: d[d["is_content"] & d["role"].isin(g.DEMO_ROLES)])
         .merge(input_df[["prompt_ix", "base_seq_ix"]], on="prompt_ix", how="left").reset_index(drop=True))
    test = g.split_by_source(t, 0.2, rng).to_numpy()
    X = hs[t["sample_ix"].to_numpy()]
    y = t["role"].map({r: i for i, r in enumerate(g.DEMO_ROLES)}).to_numpy()
    absmax = np.abs(X).max(0)
    out["scale"] = {"feature_absmax_top5": np.sort(absmax)[-5:].round(1).tolist(),
                    "feature_absmax_median": float(np.median(absmax)), "row_norm_mean": float(np.linalg.norm(X, axis=1).mean()),
                    "n_train": int((~test).sum()), "n_test": int(test.sum()),
                    "test_class_counts": np.bincount(y[test], minlength=4).tolist()}
    Xtr, Xte, ytr, yte = X[~test], X[test], y[~test], y[test]
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    fits = {}

    def cu(xtr, xte, C):
        m = cuml.linear_model.LogisticRegression(penalty="l2", max_iter=2_000, fit_intercept=True, C=C)
        m.fit(cupy.asarray(xtr), cupy.asarray(ytr))
        return float((cupy.asnumpy(m.predict(cupy.asarray(xte))) == yte).mean())

    def sk(xtr, xte, C):
        m = LogisticRegression(C=C, max_iter=3_000)
        m.fit(xtr, ytr)
        return float(m.score(xte, yte))

    fits["cuml_raw_C0.005 (demo)"] = cu(Xtr, Xte, 5e-3)
    fits["cuml_std_C0.005"] = cu(Ztr, Zte, 5e-3)
    fits["cuml_std_C1"] = cu(Ztr, Zte, 1.0)
    fits["sklearn_raw_C0.005"] = sk(Xtr, Xte, 5e-3)
    fits["sklearn_std_C1"] = sk(Ztr, Zte, 1.0)
    out["fits_layer"] = a.layer
    out["fits"] = fits
    progress("fits: " + ", ".join(f"{k}={v:.3f}" for k, v in fits.items()))

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out[k] for k in ("padding", "scale", "fits")}, indent=2))


if __name__ == "__main__":
    main()
