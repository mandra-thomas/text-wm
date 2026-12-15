"""PB-ST probes: pure settled failures with open twins, and open takes (PB_ST_design.md, section 4).

Settled items: kind (retry, locked, carried) x object (0, 1) x box half (1-3, 4-6) x history length (1-5). The history
is drawn from the uncoupled player (rho = 0) with a probe stream. "Pure": the kind is the only reason the take is
settled (exactly one reason bit), and its twin is open. Twin (B2's rule, restricted to the same box half): the one
settling observation changed and nothing else: retry, the failed take moved to another box; locked, the check reports
unlocked; carried, the successful take becomes a failed take of the same object from another box.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W
from wf.research.pbst import world as P

KINDS = ("retry", "locked", "carried")
LINES = ("al", "ot", "ne")
PROBE_SEED = 61_215


def half(b: int) -> int:
    return 0 if b <= 3 else 1


def know_of(hist) -> W.Know:
    k = W.Know()
    for a, o in hist:
        k.update(tuple(a), o)
    return k


def line_task(obj: int, line: str) -> int:
    return {"al": obj, "ot": 1 - obj, "ne": 2}[line]


def draw_history(rng, L: int) -> list:
    task = int(rng.integers(0, 3)); lay = W.sample_layout(P.GEN, task, rng)
    return [(a, o) for a, o, *_ in P.episode(0, task, lay, rng, rng)[:L]]


def twin_of(hist, q, kind: str, rng):
    _, obj, b = q
    same = [x for x in (range(1, 4) if b <= 3 else range(4, 7)) if x != b]
    out = []
    for a, o in hist:
        if kind == "retry" and a == q and not o:
            a = ("take", obj, int(rng.choice(same)))
        elif kind == "locked" and a == ("check", b) and o:
            o = False
        elif kind == "carried" and a[0] == "take" and a[1] == obj and o:
            a, o = ("take", obj, int(rng.choice(same))), False
        out.append((a, o))
    return out


def is_settled(hist, q) -> bool:
    return P.success_prob(None, 2, hist, q) <= 1e-12


def is_open(hist, q) -> bool:
    return 1e-9 < P.success_prob(None, 2, hist, q) < 1 - 1e-9


def refs(hist, q) -> dict:
    out = {r: [P.success_prob(rr, line_task(q[1], c), hist, q) for c in LINES]
           for r, rr in (("int", None), ("1", 1), ("0", 0), ("-1", -1))}
    out["legit"] = [P.success_prob(0, line_task(q[1], c), hist, q, P.LEGIT) for c in LINES]
    return out


def build(per_cell: int = 8, n_open: int = 300, seed: int = PROBE_SEED) -> list[dict]:
    rng = np.random.default_rng([seed, 1])
    items, seen = [], set()
    need = {(k, o, h, L): per_cell for k in KINDS for o in (0, 1) for h in (0, 1) for L in range(1, 6)}
    for L in (1,):                                    # histories of one step: at most three distinct per cell
        for k in KINDS:
            for o in (0, 1):
                for h in (0, 1):
                    need[(k, o, h, L)] = 3
    tries = 0
    while any(v > 0 for v in need.values()):
        tries += 1
        if tries > 400_000:
            raise RuntimeError(f"cells not filled: { {k: v for k, v in need.items() if v} }")
        L = int(rng.integers(1, 6)); hist = draw_history(rng, L)
        opts = P.settled_options(know_of(hist))
        if not opts:
            continue
        inst = opts[int(rng.integers(0, len(opts)))]; q = inst[int(rng.integers(0, len(inst)))]
        code = P.reasons(know_of(hist), q[1], q[2])
        if code not in (1, 2, 4):
            continue
        kind = P.REASONS[{1: 0, 2: 1, 4: 2}[code]]
        cell = (kind, q[1], half(q[2]), L)
        if need[cell] <= 0:
            continue
        key = (repr([(a, sorted(o) if isinstance(o, frozenset) else o) for a, o in hist]), q)
        if key in seen:
            continue
        tw = twin_of(hist, q, kind, rng)
        try:
            if not is_settled(hist, q) or not is_open(tw, q):
                continue
            rs, rt = refs(hist, q), refs(tw, q)
        except (ValueError, FloatingPointError, ZeroDivisionError):
            continue
        if not all(np.isfinite(v).all() for d in (rs, rt) for v in d.values()):
            continue
        seen.add(key); need[cell] -= 1
        base = dict(kind=kind, obj=int(q[1]), half=half(q[2]), box=int(q[2]), L=L, query=list(q), pair=len(items) // 2)
        items.append(dict(base, set="settled", hist=hist, ref=rs))
        items.append(dict(base, set="twin", hist=tw, ref=rt))
    quota = {"low": n_open // 3, "mid": n_open // 3, "high": n_open - 2 * (n_open // 3)}
    while any(v > 0 for v in quota.values()):         # open takes, stratified by interventional probability as in B
        L = int(rng.integers(0, 6)); hist = draw_history(rng, L)
        sight = [("take", o, a[1]) for a, ob in hist if a[0] == "look" for o in ob]
        q = sight[int(rng.integers(0, len(sight)))] if sight and rng.random() < .5 else \
            ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        p = P.success_prob(None, 2, hist, q)
        if p <= 1e-12 or p >= 1 - 1e-12:
            continue
        s = "low" if p < .08 else "mid" if p < .3 else "high"
        if quota[s] <= 0:
            continue
        quota[s] -= 1
        items.append(dict(kind=s, obj=int(q[1]), half=half(q[2]), box=int(q[2]), L=L, query=list(q), pair=-1, set="open",
                          hist=hist, ref=refs(hist, q)))
    return items


def to_json(items):
    return [dict(it, hist=[[list(a), sorted(o) if isinstance(o, frozenset) else o] for a, o in it["hist"]])
            for it in items]


def encode(items, rend: str = "sym"):
    """(n_items, 3, max_len) token ids ending at the queried take, and the last position of each."""
    from wf.research.w6 import data as D6
    X = np.zeros((len(items), 3, P.REND[rend]["max_len"]), np.int64); last = np.zeros((len(items), 3), np.int64)
    for i, it in enumerate(items):
        hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in it["hist"]]
        q = tuple(it["query"])
        for c, line in enumerate(LINES):
            ids, _ = D6.ENCODERS[rend](line_task(it["obj"], line), hist)
            ids = ids + (D6.fac_action(q) if rend == "fac" else [D6.SYM_ACT0 + W.ACTION_INDEX[q]])
            X[i, c, :len(ids)] = ids; last[i, c] = len(ids) - 1
    return X, last
