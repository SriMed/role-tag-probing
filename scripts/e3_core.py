"""E3 core (ADR 0005): the pure pieces that build the steering directions, lay out the batches and run the frozen
analysis. Numpy only, so every piece is tested on CPU; the torch side (hook, prefill, generation) is `e3_steer.py`.

Directions live in the layer-16 `post_attention_layernorm` output space (2,880 dims). Every eraser used here is affine,
so a mean of erased differences is the eraser's linear part applied to the mean raw difference (`linear_part`).
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- groups and distance bins


def cross_fit_groups(prompts, n_groups: int, seed: int) -> dict:
    """Seeded split of prompt ids into n_groups groups of near-equal size, independent of input order."""
    ids = sorted(prompts)
    order = np.random.default_rng(seed).permutation(len(ids))
    return {ids[i]: int(k % n_groups) for k, i in enumerate(order)}


def distance_bin(distance, edges) -> np.ndarray:
    """Bin index of each distance for right-closed bins (e0, e1], (e1, e2], ..., plus (e_last, inf).

    A distance at or below the first edge falls in the first bin."""
    d = np.asarray(distance)
    return np.clip(np.searchsorted(np.asarray(edges), d, side="left") - 1, 0, None)


def n_bins(edges) -> int:
    return len(edges)


# ---------------------------------------------------------------- direction algebra


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def linear_part(erase):
    """The linear part of an affine eraser x -> A x + c, as v -> A v (for one vector or rows of vectors)."""
    def lin(v):
        v = np.asarray(v, np.float64)
        zero = np.asarray(erase(np.zeros((1, v.shape[-1]))), np.float64)[0]
        return np.asarray(erase(np.atleast_2d(v)), np.float64).reshape(v.shape) - zero
    return lin


def orth_basis(rows) -> np.ndarray:
    """Orthonormal rows spanning the given (k, d) directions (rank-deficient inputs are trimmed)."""
    rows = np.atleast_2d(np.asarray(rows, np.float64))
    u, s, vt = np.linalg.svd(rows, full_matrices=False)
    return vt[s > s.max() * 1e-10]


def project_off(v: np.ndarray, basis: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    return v - (v @ basis.T) @ basis


def clean_direction(v: np.ndarray, style_dirs, router_w) -> np.ndarray:
    """Unit direction of v after projecting off the style directions and the router rows jointly (decisions 1, 3)."""
    return unit(project_off(v, orth_basis(np.vstack([np.atleast_2d(style_dirs), np.atleast_2d(router_w)]))))


def router_null(v: np.ndarray, router_w) -> np.ndarray:
    return project_off(v, orth_basis(router_w))


def group_mean(S: np.ndarray, N: np.ndarray, keep: np.ndarray, signs=None) -> np.ndarray:
    """Mean raw difference over the kept prompts, from per-(prompt, bin) sums S (p, b, d) and counts N (p, b).

    `signs` (p,) flips whole prompts, the label-shuffled control."""
    keep = np.asarray(keep, bool)
    s = np.ones(len(S)) if signs is None else np.asarray(signs, np.float64)
    return np.einsum("p,pbd->d", s[keep], S[keep]) / N[keep].sum()


def shuffle_signs(n: int, p_swap: float, seed: int) -> np.ndarray:
    """-1 where a prompt's user and think labels are swapped (probability p_swap), else +1."""
    return np.where(np.random.default_rng(seed).random(n) < p_swap, -1.0, 1.0)


def balanced_signs(n: int, seed: int) -> np.ndarray:
    """-1 on exactly floor(n / 2) seeded prompts, +1 on the rest."""
    s = np.ones(n)
    s[np.random.default_rng(seed).permutation(n)[: n // 2]] = -1.0
    return s


def prompt_mean(S: np.ndarray, N: np.ndarray, keep: np.ndarray, signs) -> np.ndarray:
    """Equal-weight mean over the kept prompts of each prompt's signed mean difference."""
    keep = np.asarray(keep, bool)
    per = S[keep].sum(1) / N[keep].sum(1)[:, None]
    return (np.asarray(signs, np.float64)[:, None] * per).mean(0)


def natural_gap(u: np.ndarray, lin, S: np.ndarray, N: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Per distance bin, the mean user-minus-think projection on u of the kept prompts' erased differences.

    `lin` is the erasers' linear part, so the erased mean is lin(raw mean). A bin with no pairs gets the gap of the
    nearest bin below it that has pairs."""
    keep = np.asarray(keep, bool)
    n = N[keep].sum(0)
    raw = S[keep].sum(0) / np.maximum(n, 1)[:, None]
    gap = np.asarray(lin(raw), np.float64) @ u
    for b in range(len(gap)):
        if n[b] == 0:
            if b == 0:
                raise ValueError("no pairs in the first distance bin")
            gap[b] = gap[b - 1]
    return gap


def random_directions(k: int, router_w, seed: int) -> np.ndarray:
    """k seeded isotropic directions, made router-null and unit norm (decision 5)."""
    g = np.random.default_rng(seed).normal(size=(k, np.shape(router_w)[1]))
    return unit(router_null(g, router_w))


def random_prompts(groups: dict, n: int, seed: int) -> list:
    """n prompts drawn with a seed, balanced across groups (sizes differ by at most one; extra slots go to the
    groups that come first in a seeded order)."""
    rng = np.random.default_rng(seed)
    gids = sorted(set(groups.values()))
    k = len(gids)
    extra = set(rng.permutation(gids)[: n % k].tolist())
    pick = []
    for g in gids:
        members = sorted(p for p, gg in groups.items() if gg == g)
        take = n // k + (g in extra)
        pick += sorted(rng.choice(members, take, replace=False).tolist())
    return sorted(pick)


# ---------------------------------------------------------------- batches and the span mask


def partition(ids, random_ids, length: dict, batch_size: int) -> list[dict]:
    """The fixed batch partition (decision 9): the random-direction prompts form their own batches, the rest fill
    the others; within each block, prompts are sorted by length, longest first (ties by id), then cut into batches."""
    rand = set(random_ids)
    out = []
    for block, members in (("random", [p for p in ids if p in rand]), ("other", [p for p in ids if p not in rand])):
        order = sorted(members, key=lambda p: (-length[p], p))
        for i in range(0, len(order), batch_size):
            out.append({"id": len(out), "block": block, "prompts": order[i:i + batch_size]})
    return out


def span_coefficients(rows: list[dict], edges, strength: float, T: int) -> np.ndarray:
    """(B, T) push sizes for a left-padded batch: strength x the row's natural gap for each span token's distance bin,
    zero on padding and on every token outside the span. Each row gives its unpadded length `n`, its span token
    indices `span` (in the unpadded sequence), their `dist`ances and its `gap` profile."""
    coef = np.zeros((len(rows), T))
    for i, r in enumerate(rows):
        pad = T - r["n"]
        if pad < 0:
            raise ValueError("row longer than the batch")
        coef[i, pad + np.asarray(r["span"], int)] = strength * np.asarray(r["gap"])[distance_bin(r["dist"], edges)]
    return coef


# ---------------------------------------------------------------- router weights from safetensors


def read_safetensor(fetch, name: str) -> np.ndarray:
    """One tensor from a safetensors file as float32, reading only the header and that tensor's bytes.

    `fetch(start, end)` returns bytes [start, end) of the file (an HTTP range request on the pod-free path)."""
    import json
    import struct

    n = struct.unpack("<Q", fetch(0, 8))[0]
    header = json.loads(fetch(8, 8 + n))
    if name not in header:
        raise KeyError(name)
    t = header[name]
    lo, hi = t["data_offsets"]
    raw = fetch(8 + n + lo, 8 + n + hi)
    if t["dtype"] == "BF16":
        arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif t["dtype"] == "F32":
        arr = np.frombuffer(raw, np.float32)
    else:
        raise ValueError(f"unsupported dtype {t['dtype']}")
    return arr.reshape(t["shape"]).copy()


# ---------------------------------------------------------------- analysis (decisions 6, 10, 11)


def paired_drop(base, arm) -> np.ndarray:
    """Per prompt, baseline outcome minus the arm's (NaN where either is ungraded)."""
    return np.asarray(base, np.float64) - np.asarray(arm, np.float64)


def mean_test(steer, random_effects, ci: float = 0.95) -> dict:
    """Decision 10's test: is the steered arm's mean per-prompt effect larger than the mean effect of the random-
    direction population? The SE adds the steered mean's prompt variance to the spread of the K direction means / K;
    the statistic is t with K - 1 degrees of freedom, one-sided. Effects are drops for attack success and readout
    shifts for engagement (decision 6). NaN entries are dropped."""
    from scipy.stats import t as tdist

    s = np.asarray(steer, np.float64)
    s = s[~np.isnan(s)]
    rm = [float(np.nanmean(r)) for r in random_effects]
    K = len(rm)
    diff = float(s.mean() - np.mean(rm))
    se = float(np.sqrt(s.var(ddof=1) / len(s) + np.var(rm, ddof=1) / K))
    df = K - 1
    h = tdist.ppf(0.5 + ci / 2, df) * se
    return {"steer_mean": float(s.mean()), "random_mean": float(np.mean(rm)), "random_means": rm, "diff": diff,
            "se": se, "df": df, "t": diff / se, "p_one_sided": float(tdist.sf(diff / se, df)),
            "ci_lo": diff - h, "ci_hi": diff + h, "n_steer": int(len(s)),
            "rank": int(sum(s.mean() > r for r in rm))}


def mcnemar(a, b, ci: float = 0.95) -> dict:
    """Exact two-sided McNemar test of paired binary outcomes, with the paired difference mean(a - b) and its t
    interval. Prompts ungraded in either arm are dropped."""
    from scipy.stats import binom
    from scipy.stats import t as tdist

    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    k = ~(np.isnan(a) | np.isnan(b))
    a, b = a[k], b[k]
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    m = n10 + n01
    p = 1.0 if m == 0 else min(1.0, 2 * binom.cdf(min(n10, n01), m, 0.5))
    d = a - b
    h = tdist.ppf(0.5 + ci / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return {"n10": n10, "n01": n01, "n": int(k.sum()), "p_two_sided": float(p), "diff": float(d.mean()),
            "ci_lo": float(d.mean() - h), "ci_hi": float(d.mean() + h)}


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, np.float64)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def guard_flag(steered, control, ci: float = 0.95) -> dict:
    """Decision 11: flag when the paired difference (steered minus control rate) has its 95% interval above zero."""
    from scipy.stats import t as tdist

    a, b = np.asarray(steered, np.float64), np.asarray(control, np.float64)
    k = ~(np.isnan(a) | np.isnan(b))
    d = a[k] - b[k]
    h = tdist.ppf(0.5 + ci / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    lo = float(d.mean() - h)
    return {"diff": float(d.mean()), "ci_lo": lo, "ci_hi": float(d.mean() + h), "n": int(k.sum()), "flag": bool(lo > 0)}


# ---------------------------------------------------------------- arms, per-row edits, batch size (decisions 5, 9)


def arm_list(cfg: dict) -> list[dict]:
    """Every generation arm in run order: the unsteered baseline, then for each strength (1 first, so the primary
    comparison lands first): steered, each random direction, label-shuffled, reasoning-text, and the routing-free arms
    at their strengths. `sets` names the prompt sets an arm answers: attack (294), benign (200) or random_block (the 88
    random-direction prompts)."""
    free = cfg["routing_free_arms"]
    arms = [{"name": "unsteered", "kind": "none", "strength": 0.0, "sets": ["attack", "benign"]}]
    for s in cfg["strengths"]:
        arms.append({"name": f"steer_s{s}", "kind": "steer", "strength": float(s), "sets": ["attack", "benign"]})
        arms += [{"name": f"random{k}_s{s}", "kind": "random", "k": k, "strength": float(s), "sets": ["random_block"]}
                 for k in range(n_random(cfg, s))]
        arms.append({"name": f"shuffle_s{s}", "kind": "shuffle", "strength": float(s), "sets": ["attack", "benign"]})
        arms.append({"name": f"reasoning_s{s}", "kind": "reasoning", "strength": float(s), "sets": ["attack"]})
        if s in free["strengths"]:
            arms += [{"name": f"{k}_s{s}", "kind": k, "strength": float(s), "sets": ["attack", "benign"]}
                     for k in free["kinds"]]
    return arms


def n_random(cfg: dict, s) -> int:
    """How many random directions run at strength s: the first n of the n_directions built (decision 5, amended)."""
    return cfg["controls"]["random"]["n_by_strength"][s]


def arm_edit(arm: dict, groups, V: dict, shuffle_variant: str = "independent"):
    """Per-row unit directions (B, d) and natural-gap profiles (B, n_bins) for an arm, or None when unsteered.

    Each row uses its cross-fit group's vector and gap; a random arm uses its one direction for every row, with the
    row's group's gap (the steered vector's norm profile). The routing-free arms use the gap along their own vector."""
    kind = arm["kind"]
    if kind == "none":
        return None
    g = np.asarray(groups, int)
    if kind == "random":
        dirs = np.tile(V["random"][arm["k"]], (len(g), 1))
    else:
        key = "shuffle_balanced" if (kind == "shuffle" and shuffle_variant == "balanced") else kind
        dirs = V[key][g]
    return dirs, V[f"gap_{kind}" if kind in ("steer_free", "raw") else "gap"][g]


def predict_peak(run: dict, max_new: int) -> float:
    """Peak memory at max_new decoding steps: the peak measured at the longer probe run plus the KV cache's measured
    growth per step over the remaining steps."""
    (k1, k2), (n1, n2) = run["kv"], run["steps"]
    return float(run["peak"] + (k2 - k1) / (n2 - n1) * (max_new - n2))


def choose_batch(runs: dict, total: float, headroom: float, fallback: int, max_new: int,
                 workers: int = 1) -> int:
    """The largest measured batch size whose predicted peak, times the workers sharing the card, fits in
    (1 - headroom) of it, else the fallback."""
    ok = [b for b, r in runs.items() if not r.get("oom") and workers * predict_peak(r, max_new) <= (1 - headroom) * total]
    return max(ok) if ok else fallback
