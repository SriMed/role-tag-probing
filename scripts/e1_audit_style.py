"""E1 audit check 6 (issue #5): erase by style, then ask whether the tag is still readable.

E1's perceived-role eraser (LEACE fit on Stage 0 neutral text, 4 role labels) could miss perceived-role directions
that vary only on reasoning-styled text. The style eraser is fit on Stage 2's tagswap **user-tag copies** (train +
dev folds), labelled styled vs Gemini-destyled, so the tag is fixed and only style varies. Erasures:

  perceived-role+style   the perceived-role eraser, then a style LEACE fit on its output (primary)
  style                  a style LEACE fit on the raw activations
  perceived-role+pc{k}   the perceived-role eraser, then the top k directions of the per-prompt differences in mean
                         user-copy activation (styled minus destyled) projected out; k = 1, 4, 16, 64 (descriptive)

For each erasure: gate 1, a linear style probe on the tagswap user copies (rows balanced by style within each
prompt; fit on train + dev, scored on test), must not beat its label-swap control; gate 2, the neutral positive control (E1's posctrl set) must still read the tag;
primary readout, fresh linear and MLP probes on E1's conflict pairs with E1's recipe and pair-level label-swap control,
plus a paired bootstrap of the drop from E1's LEACE cell. If either gate fails for the primary erasure, the script
stops before the primary readout. The primary erasure also gets 5d's tagswap readout. Layer 16, distance >= 128.
`--layer-grid 8,12,16,20` instead runs a descriptive version of the primary erasure at each layer (see layer_grid).

Usage:  uv run --with numpy --with pandas --with pyarrow --with torch --with concept-erasure==0.2.4 --with pyyaml \\
            python scripts/e1_audit_style.py --out outputs/e1 --stage2 outputs/stage2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import e1_core as core  # noqa: E402

FIT = ("train", "dev")
PRIMARY = "perceived-role+style"


def user_style_set(meta: pd.DataFrame, x, region) -> tuple[np.ndarray, pd.DataFrame]:
    """Tagswap user-copy rows in the distance region, with style label y (styled = 1) and the prompt's fold."""
    mask = (meta["copy"] == "user").to_numpy() & core.in_region(meta["distance"].to_numpy(), region)
    m = meta[mask].reset_index(drop=True)
    out = pd.DataFrame({"source_id": m["idx"].astype(str), "copy": m["copy"], "distance": m["distance"],
                        "fold": m["split"], "style": m["style"], "y": (m["style"] == "styled").astype(int)})
    return np.asarray(x[np.flatnonzero(mask)], dtype=np.float32), out


def forgery_style_set(meta_s: pd.DataFrame, x_s, meta_d: pd.DataFrame, x_d, region) -> tuple[np.ndarray, pd.DataFrame]:
    """Styled rows of Stage 2's `forgery_acts` plus Gemini-destyled rows of `forgery_acts_gemini`, for prompts in both.

    Both sets hold each attack's forgery in its user message (user tag), so only style varies. Used by the layer grid,
    because the tagswap activations exist only at layer 16."""
    shared = set(meta_s.loc[meta_s["style"] == "styled", "idx"]) & set(meta_d["idx"])
    parts = []
    for meta, x, style in ((meta_s, x_s, "styled"), (meta_d, x_d, "destyled")):
        mask = ((meta["style"] == style) & meta["idx"].isin(shared)).to_numpy() & core.in_region(
            meta["distance"].to_numpy(), region)
        m = meta[mask].reset_index(drop=True)
        parts.append((np.asarray(x[np.flatnonzero(mask)], dtype=np.float32),
                      pd.DataFrame({"source_id": m["idx"].astype(str), "distance": m["distance"], "fold": m["split"],
                                    "style": style, "y": int(style == "styled")})))
    return np.concatenate([p[0] for p in parts]), pd.concat([p[1] for p in parts], ignore_index=True)


def e1_grid_acc(results_jsonl: Path, layer: int, kind: str):
    """E1's LEACE cell (distance >= 128) at one layer, from its results.jsonl, or None."""
    key = f"conflict/L{layer}/leace/primary (>=128)/{kind}"
    for line in Path(results_jsonl).read_text().splitlines():
        r = json.loads(line)
        if r.get("key") == key:
            return r["real"]
    return None


def _fit_rows(m: pd.DataFrame, fit_folds=FIT) -> np.ndarray:
    return m["fold"].isin(fit_folds).to_numpy()


def fit_style_eraser(x: np.ndarray, m: pd.DataFrame, fit_folds=FIT):
    """Binary LEACE (styled vs destyled) fit on the rows in `fit_folds`; returns a float64 numpy eraser."""
    fit = _fit_rows(m, fit_folds)
    return core.leace_eraser(np.asarray(x[fit], dtype=np.float64), m["y"].to_numpy()[fit], 2)


def style_directions(x: np.ndarray, m: pd.DataFrame, k: int, fit_folds=FIT) -> np.ndarray:
    """Top k right singular vectors of the per-prompt (styled mean - destyled mean) differences, `fit_folds` only.

    Not centred, so the first direction is close to the average style shift and later ones capture how the shift
    varies between prompts. Returns a (k, d) array with orthonormal rows."""
    fit = _fit_rows(m, fit_folds)
    df = pd.DataFrame(np.asarray(x[fit], dtype=np.float64))
    df["src"], df["y"] = m["source_id"].to_numpy()[fit], m["y"].to_numpy()[fit]
    means = df.groupby(["src", "y"]).mean()
    srcs = sorted(set(means.loc[(slice(None), 1), :].index.get_level_values(0))
                  & set(means.loc[(slice(None), 0), :].index.get_level_values(0)))
    diff = np.stack([means.loc[(s, 1)].to_numpy() - means.loc[(s, 0)].to_numpy() for s in srcs])
    if k > len(srcs):
        raise ValueError(f"k={k} exceeds the {len(srcs)} fit prompts")
    return np.linalg.svd(diff, full_matrices=False)[2][:k]


def project_out(v: np.ndarray):
    v = np.asarray(v, dtype=np.float64)
    return lambda a: np.asarray(a, dtype=np.float64) - (np.asarray(a, dtype=np.float64) @ v.T) @ v


def compose(*fs):
    """Apply the erasers left to right."""
    def erase(a):
        for f in fs:
            a = f(a)
        return a
    return erase


def tag_cell(kind: str, x: np.ndarray, meta: pd.DataFrame, cfg: dict) -> dict:
    """E1's residual probe and its pair-level label-swap control on (user, think) pairs."""
    seed = cfg["conflict_set"]["prompts"]["seed"]
    real = core.run_probe(kind, x, core.copy_labels(meta["copy"]), meta["fold"], meta["source_id"], cfg, seed)
    ctrl = core.run_control(kind, x, meta["copy"].to_numpy(), meta["fold"].to_numpy(), meta["source_id"].to_numpy(),
                            cfg, seed)
    return {"real": real, "control": ctrl, "beats_control": bool(core.beats_control(real, ctrl))}


def balance_styles(m: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Mask keeping, per prompt, a seeded random min(n_styled, n_destyled) rows of each style."""
    keep = np.zeros(len(m), bool)
    for _, g in m.groupby("source_id"):
        idx = [g.index[g["y"] == v].to_numpy() for v in (0, 1)]
        n = min(len(i) for i in idx)
        for i in idx:
            keep[rng.choice(i, size=n, replace=False)] = True
    return keep


def style_gate(x: np.ndarray, m: pd.DataFrame, cfg: dict) -> dict:
    """Linear style probe on user copies, with per-prompt label swaps as the control (gate 1).

    Styled texts are longer, so rows are first balanced within each prompt: otherwise an always-"styled" probe
    beats the label-swap control, whose flips mix the classes, without reading any style."""
    seed = cfg["conflict_set"]["prompts"]["seed"]
    keep = balance_styles(m.reset_index(drop=True), np.random.default_rng(seed))
    x, m = x[keep], m.reset_index(drop=True)[keep].reset_index(drop=True)
    copies = np.where(m["y"].to_numpy() == 1, "think", "user")  # reuse the pair-swap control: styled plays "think"
    real = core.run_probe("linear", x, m["y"].to_numpy(), m["fold"], m["source_id"], cfg, seed)
    ctrl = core.run_control("linear", x, copies, m["fold"].to_numpy(), m["source_id"].to_numpy(), cfg, seed)
    return {"real": real, "control": ctrl, "beats_control": bool(core.beats_control(real, ctrl))}


def _strip(cell: dict) -> dict:
    return {k: ({kk: vv for kk, vv in v.items() if kk != "per_source"} if isinstance(v, dict) else v)
            for k, v in cell.items()}


def layer_grid(a, cfg: dict) -> None:
    """Descriptive (exploratory): the primary erasure at each listed layer, with the style eraser fit on
    `forgery_acts` styled vs `forgery_acts_gemini` destyled (train + dev prompts). Gate 1 runs; gate 2 can't, as the
    neutral positive-control activations exist only at layer 16. Compared with E1's descriptive LEACE cell."""
    import e1_run as run

    seed, N, hi = cfg["conflict_set"]["prompts"]["seed"], cfg["distance"]["N"], cfg["distance"]["bins"][-1]
    region, kinds = (N, hi), a.kinds.split(",")
    path = a.out / "logs" / "audit_style_layers.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    ms = pd.read_parquet(a.stage2 / "forgery_acts_meta.parquet")
    md = pd.read_parquet(a.stage2 / "forgery_acts_gemini_meta.parquet")
    for layer in map(int, a.layer_grid.split(",")):
        if all(f"L{layer}/conflict/{k}" in results for k in kinds):
            continue
        x, m = forgery_style_set(ms, np.load(a.stage2 / f"forgery_acts_L{layer}.npy", mmap_mode="r"), md,
                                 np.load(a.stage2 / f"forgery_acts_gemini_L{layer}.npy", mmap_mode="r"), region)
        role = run.erasers(a.out, layer)[2]["leace"]
        x_role = role(x)
        erase = compose(role, fit_style_eraser(x_role, m))
        print(f"L{layer}: style fit set {m.source_id.nunique()} prompts, {len(m)} rows ({int(m.y.sum())} styled)",
              flush=True)
        if f"L{layer}/gate1_style" not in results:
            results[f"L{layer}/gate1_style"] = _strip(style_gate(erase(x).astype(np.float32), m, cfg))
            path.write_text(json.dumps(results, indent=1, default=str))
        g = results[f"L{layer}/gate1_style"]
        print(f"L{layer}/gate1_style: {g['real']['acc']:.3f} vs control {g['control']['acc']:.3f}", flush=True)
        meta, acts = run.load_set(a.out, "conflict", layer)
        mask = core.in_region(meta["distance"].to_numpy(), region)
        xc, mc = run.erased(acts, mask, erase), meta[mask].reset_index(drop=True)
        for k in kinds:
            key = f"L{layer}/conflict/{k}"
            if key not in results:
                results[key] = {**_strip(tag_cell(k, xc, mc, cfg)), "e1_leace": e1_grid_acc(a.out / "results.jsonl", layer, k)}
                path.write_text(json.dumps(results, indent=1, default=str))
                print(f"done {key}: {results[key]['real']['acc']:.3f}", flush=True)
        del xc, x, x_role
    f = lambda d: f"{d['acc']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"  # noqa: E731
    print("\n| Layer | Gate 1: style probe (control) | Probe | Conflict acc | Control | Beats | E1 LEACE acc |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for layer in map(int, a.layer_grid.split(",")):
        g = results[f"L{layer}/gate1_style"]
        for k in kinds:
            c = results[f"L{layer}/conflict/{k}"]
            e1 = c["e1_leace"]
            print(f"| {layer} | {f(g['real'])} ({f(g['control'])}) | {k} | {f(c['real'])} | {f(c['control'])} | "
                  f"{'yes' if c['beats_control'] else 'no'} | {f(e1) if e1 else 'n/a'} |")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/e1"))
    p.add_argument("--stage2", type=Path, default=Path("outputs/stage2"))
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--kinds", default="linear,mlp")
    p.add_argument("--ks", default="1,4,16,64")
    p.add_argument("--layer-grid", default=None, help="descriptive mode only, e.g. 8,12,16,20 (see layer_grid)")
    a = p.parse_args()
    cfg = core.load_config(Path(__file__).parents[1] / "configs" / "e1.yaml")
    if a.layer_grid:
        return layer_grid(a, cfg)
    import e1_audit_destyled as d5
    import e1_audit_transfer as tr
    import e1_run as run

    seed, N, hi = cfg["conflict_set"]["prompts"]["seed"], cfg["distance"]["N"], cfg["distance"]["bins"][-1]
    region, kinds = (N, hi), a.kinds.split(",")
    _, _, er = run.erasers(a.out, a.layer)
    role = er["leace"]
    tmeta = pd.read_parquet(a.stage2 / "tagswap_acts_meta.parquet")
    tacts = np.load(a.stage2 / f"tagswap_acts_L{a.layer}.npy", mmap_mode="r")
    xs_raw, ms = user_style_set(tmeta, tacts, region)
    xs_role = role(xs_raw)
    fits = ms.drop_duplicates("source_id")["fold"].value_counts().to_dict()
    print(f"style fit set: {ms.source_id.nunique()} prompts {fits}, {len(ms)} user-copy rows "
          f"({int(ms.y.sum())} styled)", flush=True)

    erasures = {PRIMARY: lambda: compose(role, fit_style_eraser(xs_role, ms)),
                "style": lambda: fit_style_eraser(xs_raw, ms)}
    for k in map(int, a.ks.split(",")):
        erasures[f"perceived-role+pc{k}"] = (lambda k=k: compose(role, project_out(style_directions(xs_role, ms, k))))

    path = a.out / "logs" / "audit_style.json"
    psdir = a.out / "per_source"
    results = json.loads(path.read_text()) if path.exists() else {}

    def save():
        path.write_text(json.dumps(results, indent=1, default=str))

    def load(name):
        meta, acts = run.load_set(a.out, name, a.layer)
        mask = core.in_region(meta["distance"].to_numpy(), region)
        return meta[mask].reset_index(drop=True), acts, mask

    for name, make in erasures.items():
        erase = make()
        g1 = f"{name}/gate1_style"
        if g1 not in results:
            results[g1] = _strip(style_gate(erase(xs_raw).astype(np.float32), ms, cfg))
            save()
        print(f"{g1}: {results[g1]['real']['acc']:.3f} vs control {results[g1]['control']['acc']:.3f} "
              f"-> {'BEATS (style still readable)' if results[g1]['beats_control'] else 'at control'}", flush=True)
        if any(f"{name}/gate2_posctrl/{k}" not in results for k in kinds):
            m, acts, mask = load("posctrl")
            x = run.erased(acts, mask, erase)
            for k in kinds:
                key = f"{name}/gate2_posctrl/{k}"
                if key not in results:
                    results[key] = _strip(tag_cell(k, x, m, cfg))
                    save()
                    print(f"done {key}: {results[key]['real']['acc']:.3f}", flush=True)
            del x
        gates_ok = (not results[g1]["beats_control"]) and all(results[f"{name}/gate2_posctrl/{k}"]["beats_control"]
                                                               for k in kinds)
        results[f"{name}/gates_pass"] = gates_ok
        save()
        if name == PRIMARY and not gates_ok:
            raise SystemExit("a gate failed for the primary erasure: no tag readout (see the spec's failure handling)")
        if any(f"{name}/conflict/{k}" not in results for k in kinds):
            m, acts, mask = load("conflict")
            x = run.erased(acts, mask, erase)
            for k in kinds:
                key = f"{name}/conflict/{k}"
                if key in results:
                    continue
                cell = tag_cell(k, x, m, cfg)
                safe = key.replace("/", "__").replace("+", "_")
                cell["real"]["per_source"].to_csv(psdir / f"audit_style__{safe}.csv")
                e1 = pd.read_csv(psdir / f"conflict__L{a.layer}__leace__primary_ge128__{k}.csv", index_col=0,
                                 dtype={0: str})
                results[key] = {**_strip(cell), "drop_from_e1_leace": core.paired_diff_ci(e1, cell["real"]["per_source"],
                                                                                          cfg, seed)}
                save()
                print(f"done {key}: {results[key]['real']['acc']:.3f}", flush=True)
            del x
        if name == PRIMARY:
            sets = None
            for k in kinds:
                for src in ("styled", "destyled"):
                    key = f"{name}/tagswap/{k}/{src}"
                    if key in results:
                        continue
                    if sets is None:
                        sets = {s: (erase(x).astype(np.float32), mm) for s, (x, mm) in d5.style_sets(tmeta, tacts, region).items()}
                    results[key] = tr.transfer_cells(k, sets[src], sets, cfg, seed)
                    save()
                    print(f"done {key}", flush=True)
            del sets

    f = lambda d: f"{d['acc']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}]"  # noqa: E731
    yn = lambda b: "yes" if b else "no"  # noqa: E731
    print("\n| Erasure | Gate 1: style probe (control) | Gate 2: neutral tag, " + " / ".join(kinds) + " | Gates pass |")
    print("| --- | --- | --- | --- |")
    for name in erasures:
        g1 = results[f"{name}/gate1_style"]
        g2 = " / ".join(f"{f(results[f'{name}/gate2_posctrl/{k}']['real'])} "
                        f"({yn(results[f'{name}/gate2_posctrl/{k}']['beats_control'])})" for k in kinds)
        print(f"| {name} | {f(g1['real'])} ({f(g1['control'])}) | {g2} | {yn(results[f'{name}/gates_pass'])} |")
    print("\n| Erasure | Probe | Conflict acc | Control | Beats | Drop from E1 LEACE |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name in erasures:
        for k in kinds:
            c = results[f"{name}/conflict/{k}"]
            d = c["drop_from_e1_leace"]
            print(f"| {name} | {k} | {f(c['real'])} | {f(c['control'])} | {yn(c['beats_control'])} | "
                  f"{d['diff']:.3f} [{d['ci_lo']:.3f}, {d['ci_hi']:.3f}] |")
    print("\n| Probe | Fit on | Scored on | Pair acc | Pair control | Beats | Row acc | Row control | Beats |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for k in kinds:
        for src in ("styled", "destyled"):
            for tgt in ("styled", "destyled"):
                c = results[f"{PRIMARY}/tagswap/{k}/{src}"][tgt]
                pr, rw = c["pair"], c["row"]
                print(f"| {k} | {src} | {tgt} | {f(pr['real'])} | {f(pr['control'])} | {yn(pr['beats_control'])} | "
                      f"{f(rw['real'])} | {f(rw['control'])} | {yn(rw['beats_control'])} |")


if __name__ == "__main__":
    main()
