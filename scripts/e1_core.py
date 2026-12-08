"""E1 core: the CPU-only logic that decides what enters E1's evidence (ADR 0003, configs/e1.yaml).

Builds matched user/think conflict pairs, assigns folds and distance regions, erases the perceived-role
directions (projection, LEACE), and fits and scores residual probes against a pair-level label-swap control.
Model loading and activation extraction live elsewhere, so everything here runs and is tested on a CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

COPIES = ("user", "think")


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------- 1. pair builder


@dataclass
class Copy:
    """One rendered copy of a pair. Per-token lists are aligned with ids; distance is -1 off the text."""

    ids: list[int]
    positions: list[int]
    is_text: list[bool]
    distance: list[int]

    def text_ids(self) -> list[int]:
        return [i for i, t in zip(self.ids, self.is_text) if t]

    def text_positions(self) -> list[int]:
        return [p for p, t in zip(self.positions, self.is_text) if t]


def _header_ids(tokenizer, template: str) -> list[int]:
    header, _, tail = template.partition("{text}")
    if tail:
        raise ValueError(f"template must end with {{text}}: {template!r}")
    return tokenizer.encode(header, add_special_tokens=False)


def _copy(prefix: list[int], header: list[int], text: list[int], shared: set[int], text_offset: int = 0) -> Copy:
    """Lay out prefix + header + text. Header tokens whose id is in `shared` reuse the previous position;
    text positions are shifted by `text_offset` (a gap after the header, with no extra tokens)."""
    ids = list(prefix) + header + text
    n_before = len(prefix) + len(header)
    positions, pos = [], -1
    for k, tok in enumerate(ids):
        in_header = len(prefix) <= k < n_before
        if not (in_header and tok in shared and positions):
            pos += 1
        positions.append(pos + (text_offset if k >= n_before else 0))
    is_text = [k >= n_before for k in range(len(ids))]
    distance = [k - n_before if t else -1 for k, t in enumerate(is_text)]
    return Copy(ids, positions, is_text, distance)


def build_pair(tokenizer, prefix_ids: list[int], text: str, cfg: dict, position_matching: str | None = None) -> dict:
    """Render one reasoning text under the user tag and the think tag after the same prefix.

    The text is tokenized once, on its own, so both copies carry identical text tokens; it is cut at
    the configured length. "natural" positions are what the model normally sees (the think header is
    longer); "matched" gives the configured think-header tokens their predecessor's position so the text
    sits at identical positions in both copies (Li et al.'s control).
    """
    r = cfg["conflict_set"]["rendering"]
    mode = position_matching or r["position_matching"]
    text_ids = tokenizer.encode(text, add_special_tokens=False)
    text_ids = text_ids[: cfg["conflict_set"]["eligibility"]["truncate_analysis_tokens"]]
    shared = set()
    if mode == "matched":
        shared = {i for t in r["matched_shared_position_tokens"] for i in tokenizer.encode(t, add_special_tokens=False)}
    elif mode != "natural":
        raise ValueError(mode)
    return {
        "user": _copy(prefix_ids, _header_ids(tokenizer, r["user_copy"]), text_ids, set()),
        "think": _copy(prefix_ids, _header_ids(tokenizer, r["think_copy"]), text_ids, shared),
    }


def build_same_tag_pair(tokenizer, prefix_a: list[int], prefix_b: list[int], text: str, cfg: dict,
                        text_offset: int = 0) -> dict:
    """Two user-tagged copies of one text, for the same-tag controls (issue #5, check 4).

    Copy "user" gets prefix_a; copy "think" gets prefix_b and text positions shifted by text_offset. The keys
    keep the conflict set's copy names so the analysis path is unchanged; both copies carry the user tag.
    The prefixes must have equal length, so a prefix difference never moves the text.
    """
    if len(prefix_a) != len(prefix_b):
        raise ValueError("same-tag prefixes must have the same length")
    r = cfg["conflict_set"]["rendering"]
    text_ids = tokenizer.encode(text, add_special_tokens=False)
    text_ids = text_ids[: cfg["conflict_set"]["eligibility"]["truncate_analysis_tokens"]]
    header = _header_ids(tokenizer, r["user_copy"])
    return {"user": _copy(prefix_a, header, text_ids, set()),
            "think": _copy(prefix_b, header, text_ids, set(), text_offset)}


# ---------------------------------------------------------------- 2. eligibility


def filter_eligible(items: list[dict], tokenizer, cfg: dict) -> tuple[list[dict], dict]:
    """Keep generations whose analysis channel is complete and has at least the minimum tokens.

    Each item has "analysis" (str or None) and "complete" (the analysis channel closed before the token
    budget ran out). Returns the kept items in input order and a count of drops by reason.
    """
    min_tokens = cfg["conflict_set"]["eligibility"]["min_analysis_tokens"]
    kept, drops = [], {"incomplete": 0, "too_short": 0}
    for it in items:
        if not it["complete"] or it["analysis"] is None:
            drops["incomplete"] += 1
        elif len(tokenizer.encode(it["analysis"], add_special_tokens=False)) < min_tokens:
            drops["too_short"] += 1
        else:
            kept.append(it)
    return kept, drops


def take_target(items: list[dict], cfg: dict) -> list[dict]:
    """The first n_pairs_target eligible items, in draw order."""
    return items[: cfg["conflict_set"]["n_pairs_target"]]


def meets_floor(n_pairs: int, cfg: dict) -> bool:
    return n_pairs >= cfg["conflict_set"]["n_pairs_floor"]


# ---------------------------------------------------------------- 3. split by source text


def split_by_source(source_ids, cfg: dict, seed: int) -> dict:
    """Assign each distinct source text to train/dev/test, so both copies of a pair share a fold."""
    sources = sorted(set(source_ids))
    order = np.random.default_rng(seed).permutation(len(sources))
    frac = cfg["conflict_set"]["split"]
    n_test = round(frac["test"] * len(sources))
    n_dev = round(frac["dev"] * len(sources))
    folds = {}
    for rank, k in enumerate(order):
        folds[sources[k]] = "test" if rank < n_test else "dev" if rank < n_test + n_dev else "train"
    return folds


def fold_of_rows(row_sources, folds: dict) -> list[str]:
    return [folds[s] for s in row_sources]


# ---------------------------------------------------------------- 4. distance regions


def report_regions(cfg: dict) -> dict:
    """Each distance bin, plus the pooled primary region from N to the last bin edge. Bounds are [lo, hi)."""
    edges = cfg["distance"]["bins"]
    regions = {f"{lo}-{hi - 1}": (lo, hi) for lo, hi in zip(edges[:-1], edges[1:])}
    n = cfg["distance"]["N"]
    regions[f"primary (>={n})"] = (n, edges[-1])
    return regions


def in_region(distance: np.ndarray, region: tuple[int, int]) -> np.ndarray:
    lo, hi = region
    return (distance >= lo) & (distance < hi)


def subsample_mask(sources: np.ndarray, distance: np.ndarray, cfg: dict, seed: int) -> np.ndarray:
    """Keep at most max_tokens_per_sequence_per_bin text positions per source and bin.

    Positions are drawn per source, not per row, so both copies of a pair keep the same text tokens and
    the copy label can't be confounded with which tokens were sampled. Non-text rows (distance -1) are dropped.
    """
    import zlib

    edges = cfg["distance"]["bins"]
    cap = cfg["distance"]["max_tokens_per_sequence_per_bin"]
    keep = np.zeros(len(distance), dtype=bool)
    for s in np.unique(sources):
        rows = sources == s
        rng = np.random.default_rng([seed, zlib.crc32(str(s).encode())])
        for lo, hi in zip(edges[:-1], edges[1:]):
            positions = np.unique(distance[rows & (distance >= lo) & (distance < hi)])
            if len(positions) > cap:
                positions = rng.choice(positions, size=cap, replace=False)
            keep |= rows & np.isin(distance, positions)
    return keep


# ---------------------------------------------------------------- 5. projection eraser


def projection_eraser(coef: np.ndarray, tol: float = 1e-8):
    """Return x -> x with the span of the probe's weight rows removed.

    Uses an orthonormal basis from the SVD, so rank-deficient rows remove only their true span. After
    erasure every logit equals its intercept, so the probe reads exactly chance by construction.
    """
    coef = np.asarray(coef, dtype=np.float64)
    _, s, vt = np.linalg.svd(coef, full_matrices=False)
    basis = vt[s > tol * s.max()]  # (rank, d)

    def erase(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return x - (x @ basis.T) @ basis

    erase.rank = len(basis)
    return erase


def max_logit_shift(x: np.ndarray, coef: np.ndarray) -> float:
    """Largest |x . w| over rows and weight vectors: how far any logit sits from its intercept."""
    return float(np.abs(np.asarray(x, dtype=np.float64) @ np.asarray(coef, dtype=np.float64).T).max())


# ---------------------------------------------------------------- 6. LEACE eraser


def leace_eraser(x: np.ndarray, labels: np.ndarray, n_classes: int):
    """Fit LEACE (EleutherAI concept-erasure) for a categorical concept; return a numpy x -> x' function."""
    return leace_eraser_from_batches([(x, labels)], x.shape[1], n_classes)


def leace_eraser_from_batches(batches, dim: int, n_classes: int, device: str = "cpu"):
    """LEACE fitted over an iterable of (activations, integer labels) batches, for data too big to hold at once.

    concept-erasure treats z as a vector concept, so labels are one-hot encoded: integer ids would erase
    only the linear trend in the id, not the roles. Statistics accumulate in float64.
    """
    import torch
    from concept_erasure import LeaceFitter

    fitter = LeaceFitter(dim, n_classes, device=device, dtype=torch.float64)
    eye = torch.eye(n_classes, dtype=torch.float64, device=device)
    for xb, yb in batches:
        fitter.update(torch.as_tensor(np.asarray(xb), dtype=torch.float64, device=device),
                      eye[torch.as_tensor(np.asarray(yb), device=device)])
    eraser = fitter.eraser

    def erase(a: np.ndarray) -> np.ndarray:
        return eraser(torch.as_tensor(a, dtype=torch.float64, device=device)).cpu().numpy()

    erase.eraser = eraser
    return erase


# ---------------------------------------------------------------- 7. pair-level label-swap control


def copy_labels(copies: np.ndarray) -> np.ndarray:
    """The residual probe's target: 0 for the user copy, 1 for the think copy."""
    copies = np.asarray(copies)
    if not np.isin(copies, COPIES).all():
        raise ValueError("unknown copy name")
    return (copies == "think").astype(int)


def pair_swap_labels(sources: np.ndarray, copies: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Control labels: each pair's two labels are swapped by one coin flip, so every pair still has one of each.

    A probe that beats this control reads the tag, not something that merely differs between pairs.
    """
    sources = np.asarray(sources)
    uniq, inv = np.unique(sources, return_inverse=True)
    flip = rng.integers(0, 2, size=len(uniq))[inv]
    return copy_labels(copies) ^ flip


# ---------------------------------------------------------------- 8. residual probes and scoring


def _stage0():
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    import stage0_gate

    return stage0_gate


def _standardize(fit_x: np.ndarray):
    mu, sd = fit_x.mean(0), fit_x.std(0) + 1e-6
    return lambda a: (a - mu) / sd


def _linear_fit(x, y, C: float, seed: int, max_iter: int = 500):
    """L2 logistic regression with sklearn's objective (C * sum of log-losses + ||w||^2 / 2), unpenalized bias.

    Written in torch with full-batch L-BFGS so it runs on the GPU at E1's size; divided through by C * n,
    which leaves the minimizer unchanged.
    """
    import torch

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xt = torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    yt = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=device)
    w = torch.zeros(xt.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=max_iter, tolerance_grad=1e-6, tolerance_change=1e-9,
                            history_size=20, line_search_fn="strong_wolfe")
    lam = 1.0 / (C * len(yt))

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + 0.5 * lam * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    w_, b_ = w.detach(), b.detach()

    def margin(a):
        with torch.no_grad():
            return (torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device) @ w_ + b_).cpu().numpy()

    def predict(a):
        return (margin(a) > 0).astype(np.int64)

    predict.margin = margin  # the logit, for threshold-free pair scoring (issue #5, check 5c)
    return predict


def _mlp_train(x, y, weight_decay: float, epochs: int, mcfg: dict, seed: int, x_dev=None, y_dev=None):
    """Train the MLP for `epochs` epochs; if dev data is given, also return dev accuracy after each epoch."""
    import torch

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layers, width = [], x.shape[1]
    for h in mcfg["hidden"]:
        layers += [torch.nn.Linear(width, h), torch.nn.ReLU()]
        width = h
    net = torch.nn.Sequential(*layers, torch.nn.Linear(width, 2)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=weight_decay)
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(seed)
    predict = lambda a: net(torch.as_tensor(a, dtype=torch.float32, device=device)).argmax(1).cpu().numpy()  # noqa: E731
    dev_acc = []
    for _ in range(epochs):
        net.train()
        for idx in torch.randperm(len(xt), generator=gen).to(device).split(mcfg.get("batch_size", 256)):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(xt[idx]), yt[idx]).backward()
            opt.step()
        if x_dev is not None:
            net.eval()
            with torch.no_grad():
                dev_acc.append(float((predict(x_dev) == y_dev).mean()))
    net.eval()

    def predict_nograd(a):
        with torch.no_grad():
            return predict(a)

    def margin(a):
        with torch.no_grad():
            out = net(torch.as_tensor(a, dtype=torch.float32, device=device))
            return (out[:, 1] - out[:, 0]).cpu().numpy()

    predict_nograd.margin = margin  # class-1 minus class-0 logit, for pair scoring (issue #5, check 5c)
    return predict_nograd, dev_acc


def run_probe(kind: str, x: np.ndarray, y: np.ndarray, folds: np.ndarray, sources: np.ndarray, cfg: dict,
              seed: int) -> dict:
    """Select regularization on dev, refit on train + dev, score test once with a bootstrap CI over sources.

    Test rows are used only for the final score. Features are standardized with the fitting rows' statistics.
    """
    import pandas as pd

    folds, sources, y = np.asarray(folds), np.asarray(sources), np.asarray(y)
    te = folds == "test"
    predict, z, param = select_and_fit(kind, x, y, folds, cfg, seed)
    correct = predict(z(x[te])) == y[te]
    per_source = pd.DataFrame({"src": sources[te], "c": correct}).groupby("src")["c"].agg(["sum", "count"])
    out = _score(per_source, cfg, seed)
    return {**out, "param": param, "per_source": per_source}


def select_and_fit(kind: str, x: np.ndarray, y: np.ndarray, folds: np.ndarray, cfg: dict, seed: int):
    """Select regularization on dev, refit on train + dev; returns (predict, standardize, param). Test rows unused."""
    folds, y = np.asarray(folds), np.asarray(y)
    tr, dv = folds == "train", folds == "dev"
    rp = cfg["residual_probes"]
    z = _standardize(x[tr])
    if kind == "linear":
        scores = {C: (_linear_fit(z(x[tr]), y[tr], C, seed)(z(x[dv])) == y[dv]).mean() for C in rp["linear"]["C_grid"]}
        param = max(scores, key=scores.get)
        fit = tr | dv
        z = _standardize(x[fit])
        predict = _linear_fit(z(x[fit]), y[fit], param, seed)
    elif kind == "mlp":
        m = rp["mlp"]
        best = None
        for wd in m["weight_decay_grid"]:
            _, curve = _mlp_train(z(x[tr]), y[tr], wd, m["max_epochs"], m, seed, z(x[dv]), y[dv])
            epoch = int(np.argmax(curve)) + 1
            if best is None or curve[epoch - 1] > best[0]:
                best = (curve[epoch - 1], wd, epoch)
        param = {"weight_decay": best[1], "epochs": best[2]}
        fit = tr | dv
        z = _standardize(x[fit])
        predict, _ = _mlp_train(z(x[fit]), y[fit], best[1], best[2], m, seed)
    else:
        raise ValueError(kind)
    return predict, z, param


def _score(per_source, cfg: dict, seed: int) -> dict:
    acc, lo, hi = _stage0().boot_ci(per_source, cfg["bootstrap"]["n"], np.random.default_rng(seed))
    return {"acc": acc, "ci_lo": lo, "ci_hi": hi, "n_test_sources": len(per_source)}


def run_control(kind: str, x: np.ndarray, copies: np.ndarray, folds: np.ndarray, sources: np.ndarray, cfg: dict,
                seed: int) -> dict:
    """The same probe refit on pair-level label swaps, n_permutations times.

    Each source's correct and total counts are summed over permutations before the bootstrap, so the CI
    resamples source texts, as for the real probe.
    """
    rng = np.random.default_rng(seed)
    total = None
    for k in range(cfg["control"]["n_permutations"]):
        y = pair_swap_labels(sources, copies, rng)
        ps = run_probe(kind, x, y, folds, sources, cfg, seed + 1 + k)["per_source"]
        total = ps if total is None else total.add(ps, fill_value=0)
    return {**_score(total, cfg, seed), "param": None, "per_source": total}


def beats_control(real: dict, ctrl: dict) -> bool:
    """Stage 0's rule: the probe's 95% CI lower bound is above the control's upper bound."""
    return _stage0().gate_passes(real, ctrl)


# ---------------------------------------------------------------- run helpers: prompts, parsing, kept positions


def select_prompts(rows, cfg: dict) -> list[dict]:
    """Filter OASST1 messages to first-turn English prompts and draw n_drawn of them, seeded.

    Rows are sorted by message id before the draw, so the result doesn't depend on load order. A row
    without a toxicity score is dropped: it can't be shown to pass the toxicity cap.
    """
    p = cfg["conflict_set"]["prompts"]
    f = p["filter"]
    ok = [r for r in rows
          if r["role"] == f["role"] and (r["parent_id"] is None) == f["root_message"] and r["lang"] == f["lang"]
          and r["deleted"] == f["deleted"] and r.get("tree_state") == f["tree_state"]
          and r.get("detoxify") and r["detoxify"]["toxicity"] <= f["max_detoxify_toxicity"]]
    ok.sort(key=lambda r: r["message_id"])
    order = np.random.default_rng(p["seed"]).permutation(len(ok))[: p["n_drawn"]]
    return [{"source_id": ok[i]["message_id"], "prompt": ok[i]["text"]} for i in order]


_ANALYSIS_HEADER = "<|channel|>analysis<|message|>"


def parse_analysis(raw: str) -> tuple[str | None, bool]:
    """(analysis text, closed) from a completion that starts after the generation prompt "<|start|>assistant".

    closed is True when the analysis message ended with <|end|> inside the token budget.
    """
    if not raw.startswith(_ANALYSIS_HEADER):
        return None, False
    body = raw[len(_ANALYSIS_HEADER):]
    end = body.find("<|end|>")
    return (body, False) if end < 0 else (body[:end], True)


def kept_text_positions(n_text: int, source: str, cfg: dict, seed: int) -> np.ndarray:
    """The text positions subsample_mask keeps for one source with n_text text tokens, in order."""
    return np.flatnonzero(subsample_mask(np.array([source] * n_text), np.arange(n_text), cfg, seed))


def trim_generation(ids, end_id: int, pad_id: int) -> list[int]:
    """New tokens up to and including the first <|end|>; otherwise everything except padding."""
    ids = list(ids)
    if end_id in ids:
        return ids[: ids.index(end_id) + 1]
    return [i for i in ids if i != pad_id]


def kept_row_indices(copy: Copy, kept_positions: np.ndarray) -> np.ndarray:
    """Indices into a copy's tokens for the kept text positions, in order."""
    want = set(int(k) for k in kept_positions)
    return np.array([i for i, (t, d) in enumerate(zip(copy.is_text, copy.distance)) if t and d in want], dtype=int)


def paired_diff_ci(per_source_a, per_source_b, cfg: dict, seed: int) -> dict:
    """Accuracy of A minus accuracy of B on the sources both scored, with a paired bootstrap over sources.

    Each per_source frame has "sum" (correct) and "count" columns indexed by source. Accuracy pools rows as
    stage0_gate.boot_ci does; one resample of sources is applied to both sets, so source difficulty cancels.
    """
    common = per_source_a.index.intersection(per_source_b.index)
    if len(common) == 0:
        raise ValueError("the two sets share no scored sources")
    a, b = per_source_a.loc[common], per_source_b.loc[common]
    sa, ca, sb, cb = (x.to_numpy(dtype=float) for x in (a["sum"], a["count"], b["sum"], b["count"]))
    diff = sa.sum() / ca.sum() - sb.sum() / cb.sum()
    idx = np.random.default_rng(seed).integers(0, len(common), size=(cfg["bootstrap"]["n"], len(common)))
    boots = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(diff), "ci_lo": float(lo), "ci_hi": float(hi), "n_sources": len(common)}
