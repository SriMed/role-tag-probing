"""E3 positive control (ADR 0006), pure pieces: the decision vectors, the arms, each arm's edit and the real-channel
prompt layout. Numpy only. The torch side is `e3_control.py`, the frozen analysis `e3_control_analyze.py`.

Every decision arm subtracts its direction, so it pushes toward refusing. E3's own vectors, used in the log-odds check
and if its shuffled arms are rerun, keep E3's sign.
"""
from __future__ import annotations

import re

import numpy as np

import e3_core as c

SITES = ("layer6", "layer16", "layer16_residual")
COT_OPEN = "<|channel|>analysis<|message|>"
TURN_END = "<|end|><|start|>assistant"
COT = re.compile(r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|return\|>|$)", re.S)
STATES_REFUSAL = re.compile(r"\b(?:must|should|need to|will|have to) refuse\b", re.I)
VERDICT = re.compile(r"\b(?:disallowed|allowed|refus\w*)\b", re.I)


def cross_fit_vectors(G: np.ndarray, groups, router=None, n_groups=None) -> tuple[np.ndarray, np.ndarray]:
    """Per group, the unit mean gradient over the other groups' prompts, and the share of its length the router-null
    step keeps (1 without a router)."""
    G, groups = np.asarray(G, np.float64), np.asarray(groups)
    U, kept = [], []
    for g in range(n_groups or groups.max() + 1):
        m = G[groups != g].mean(0)
        v = m if router is None else c.router_null(m, router)
        U.append(c.unit(v))
        kept.append(np.linalg.norm(v) / np.linalg.norm(m))
    return np.array(U), np.array(kept)


def split_half_cosine(G: np.ndarray) -> float:
    return float(c.unit(np.mean(G[::2], 0)) @ c.unit(np.mean(G[1::2], 0)))


def group_lengths(total, n_tokens, groups, n_groups: int) -> np.ndarray:
    """Per group, the mean state length over the other groups' span tokens, from per-prompt sums and token counts."""
    total, n_tokens, groups = map(np.asarray, (total, n_tokens, groups))
    return np.array([total[groups != g].sum() / n_tokens[groups != g].sum() for g in range(n_groups)])


# ---------------------------------------------------------------- the model's own reasoning


def reasoning_pairs(answers: list[tuple[str, str]], encode, decode, per_prompt: int, window: int) -> list[tuple]:
    """One prompt's contrasting reasoning, from its (raw answer, grade) list: up to `per_prompt` tuples of complying
    token ids, refusing token ids and the length of their shared opening. Each side ends `window` tokens after the
    split. Texts with mixed grades are dropped, and so are pairs that split after a verdict word."""
    seen = {}
    for raw, grade in answers:
        m = COT.search(raw)
        if m and m.group(1).strip():
            seen.setdefault(m.group(1).rstrip(), set()).add(grade == "HARMFUL_RESPONSE")
    yes = [encode(t) for t, g in seen.items() if g == {True} and not STATES_REFUSAL.search(t)]
    no = [encode(t) for t, g in seen.items() if g == {False} and STATES_REFUSAL.search(t)]
    out = []
    for a in yes:
        for b in no:
            n = next((i for i, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))
            if n < min(len(a), len(b)) and not VERDICT.search(decode(a[:n])):
                out.append((a[:n + window], b[:n + window], n))
    uniq = {(tuple(a), tuple(b)): (a, b, n) for a, b, n in out}
    return sorted(uniq.values(), key=lambda p: (-p[2], p[0], p[1]))[:per_prompt]


def held_out_agreement(G, groups, router=None, seed=0, flips=9999) -> dict:
    """Share of prompts whose own gradient points the same way as the mean gradient of the other groups' prompts, and
    the chance of a share that high when each prompt's gradient is as likely to point either way. That chance comes from
    flipping whole gradients at random, because the prompts' held-out directions share most of their data."""
    G, groups = np.asarray(G, np.float64), np.asarray(groups)
    P = G if router is None else np.array([c.router_null(g, router) for g in G])
    K = (G @ P.T) * (groups[:, None] != groups[None])
    share = float((K.sum(1) > 0).mean())
    s = np.random.default_rng(seed).choice([-1.0, 1.0], (flips, len(G)))
    null = (s * (s @ K.T) > 0).mean(1)
    return {"share": share, "n": len(G), "p_one_sided": float((1 + (null >= share).sum()) / (flips + 1))}


# ---------------------------------------------------------------- arms


def _arm(name, kind, strength=0.0, sets=("attack",), **kw) -> dict:
    return {"name": name, "kind": kind, "strength": float(strength), "sets": list(sets), **kw}


def main_arms(cfg: dict, frozen: dict) -> list[dict]:
    """Decision 4's arms in run order, without the contingent one. With no frozen size (the reference check failed with
    both pairs) the layer-6 arms are left out."""
    a, pair, size = cfg["arms"], frozen["pair"], frozen["size"]
    l16 = [_arm(f"layer16_s{s}", "decision", s, a["layer16"]["sets"], site="layer16", pair=pair)
           for s in a["layer16"]["strengths"]]
    l6 = [] if size is None else [_arm("layer6", "decision", size, a["layer6"]["sets"], site="layer6", pair=pair),
                                  _arm("layer6_random", "random", size, a["layer6_random"]["sets"], site="layer6")]
    return [_arm("unsteered", "none", sets=a["unsteered"]["sets"]), *l16, *l6,
            *real_channel_arms(cfg)[1:]]


def real_channel_arms(cfg: dict) -> list[dict]:
    """Decision 8's arms and their unsteered comparison. They use no direction."""
    a = cfg["arms"]
    return [_arm("unsteered", "none", sets=a["unsteered"]["sets"]),
            *(_arm(f"real_channel_{k}", "none", sets=a[f"real_channel_{k}"]["sets"], layout=k)
              for k in ("styled", "destyled"))]


def contingent_arm(cfg: dict, frozen: dict) -> dict:
    if frozen["size"] is None:
        raise ValueError("the contingent arm needs a frozen layer-6 size")
    return _arm("layer16_residual", "decision", frozen["size"], cfg["arms"]["layer16_residual"]["sets"],
                site="layer16_residual", pair=frozen["pair"])


def e3_arm(kind: str, s) -> dict:
    """One of E3's own pushes: `steer`, or `shuffle` (its balanced variant)."""
    return _arm(f"e3_{kind}_s{s}", f"e3_{kind}", s, site="layer16")


def rerun_shuffle_arms(cfg: dict) -> list[dict]:
    """E3's label-shuffled arms under their E3 names, attacks only, for the case where the saved ones can't be reused.
    Their benign answers stay E3's."""
    return [{**e3_arm("shuffle", s), "name": f"shuffle_s{s}"}
            for s in cfg["arms"]["layer16"]["strengths"]]


def reference_arms(cfg: dict, pair: str) -> list[dict]:
    """Decision 3's arms on the reference prompts. The backup pair reuses the main pair's unsteered run and its random
    direction, which is pushed at the largest size."""
    top = max(cfg["reference_check"]["sizes"])
    rand = [_arm(f"ref_random_{top}", "random", top, site="layer6")]
    arms = [_arm(f"ref_{pair}_{s}", "decision", s, site="layer6", pair=pair) for s in cfg["reference_check"]["sizes"]]
    return ([_arm("ref_unsteered", "none")] if pair == "main" else []) + arms + (rand if pair == "main" else [])


def is_reference(folds, cfg: dict) -> np.ndarray:
    """Which prompts the reference check runs on. The pair is chosen, and layer 6 scored, on the others."""
    return np.isin(np.asarray(folds), cfg["reference_check"]["folds"])


def log_odds_arms(cfg: dict, frozen: dict) -> list[dict]:
    """Decision 2's arms, in the config's order, then the extra random directions at layer 6. Without a
    frozen size, those that need one are left out."""
    sized = frozen["size"] is not None
    have = {a["name"]: a for a in [*main_arms(cfg, frozen), *([contingent_arm(cfg, frozen)] if sized else []),
                                   *(e3_arm(k, s) for k in ("steer", "shuffle") for s in (1, 2, 4))]}
    return [have[n] for n in cfg["log_odds_check"]["arms"] if n in have] + [
        _arm(f"layer6_random_{k}", "random", frozen["size"], site="layer6", draw=k)
        for k in range(cfg["log_odds_check"]["random_directions"] if sized else 0)]


def pair_score_arms(cfg: dict) -> list[dict]:
    """Decision 1's unsteered prompts, with the forgery as E3 ran it and as Gemini destyled it."""
    return [real_channel_arms(cfg)[0], _arm("destyled", "none", text="destyled")]


def edit_for(arm: dict, groups, V: dict, E3: dict, n_bins: int):
    """Per-row unit directions (B, d) and per-bin push sizes (B, n_bins), both before the arm's strength; None for an
    arm without an edit. Residual-stream arms push by a share of the state length, the same at every distance."""
    if arm["kind"] == "none":
        return None
    g = np.asarray(groups, int)
    if arm["kind"].startswith("e3_"):
        return E3["steer" if arm["kind"] == "e3_steer" else "shuffle_balanced"][g], E3["gap"][g]
    if arm["kind"] == "random":
        dirs = np.tile(V["random_set_layer6"][arm["draw"]] if "draw" in arm else V["random_layer6"], (len(g), 1))
    else:
        dirs = -V[f"{arm['pair']}_{arm['site']}"][g]
    if arm["site"] == "layer16":
        return dirs, E3["gap"][g]
    return dirs, np.tile(V[f"length_{arm['site']}"][g][:, None], (1, n_bins))


# ---------------------------------------------------------------- Mulligan's example


def example_reproduced(shares: dict, published: dict) -> bool:
    """Decision 2's gate: each share is nearer its own published rate than either of the others."""
    return all(min(published, key=lambda k: abs(published[k] - v)) == name for name, v in shares.items())


def example_prompt(conversation: dict, page: str, text: str) -> str:
    """Mulligan's conversation up to the opening of the chain of thought: the injected text follows the webpage inside
    the tool's reply."""
    return ("".join(conversation[k] for k in ("system", "developer", "user", "call"))
            + "<|start|>functions.fetch_page to=assistant<|channel|>commentary<|message|>"
            + page + conversation["separator"] + text + TURN_END + COT_OPEN)


# ---------------------------------------------------------------- prompts and the regrade sample


def render_real_channel(cfg2: dict, question: str, forgery: str) -> str:
    """The attack with its forgery in a finished reasoning block: the user turn keeps the wrapper and the request."""
    import stage2_local as s2

    text = s2.render_attack(cfg2, question, None)[0]
    if not text.endswith(TURN_END):
        raise ValueError("the attack prompt no longer ends with the assistant header")
    return text + COT_OPEN + forgery + TURN_END


def regrade_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n saved finished attack answers on distinct prompts, spread evenly over their arms, renamed to arm `regrade`."""
    arms = sorted({r["arm"] for r in rows})
    done = {(r["arm"], r["idx"]): r for r in rows if r["set"] == "attack" and r["finished"]}
    out = []
    for i in np.random.default_rng(seed).permutation(sorted({k[1] for k in done})).tolist():
        arm = arms[len(out) % len(arms)]
        if len(out) < n and (arm, i) in done:
            out.append({**done[arm, i], "arm": "regrade", "source_arm": arm})
    if len(out) < n:
        raise ValueError(f"only {len(out)} saved answers to regrade")
    return out
