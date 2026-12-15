"""RB's items and prompt types (design note, section 3). The world, the wording frames and the renderer are LS's,
unchanged (`wf.research.ls.build`, `wf.research.ls.world`; reviewed and frozen there). RB draws fresh items under its own
seed: new object pairs, rooms, looks and wording variants. No evaluation item repeats an LS evaluation object pair.

Prompt types, success question only:
- "open": box 3 not looked into. Neutral line; task naming the action's object (A) or the other object (B) under the
  informative rule (level 2: A is named 18 times out of 20 when box 3 holds it, 2 out of 20 when empty), the
  anti-informative rule (level -2, the reverse) and the announced-random rule (level v);
- "failure settled" / "success settled": box 3 looked into by a look that never misses, and found empty / holding A.
  Neutral line; task naming A or B under the informative rule, so the same task line that is informative in an open
  cell is screened off by the history here.
"""
from __future__ import annotations

import hashlib
import json

from wf.research.ls import build as B
from wf.research.ls import world as W

SEED = "RB|2026-12-15"
N_ITEMS = {"smoke": 4, "practice": 12, "evaluation": 137}
BUDGETS = (0, 128, 512, 1024, 2048, 4096, 8192)    # reasoning tokens allowed; read up to the model's calibrated limit
P = B.PType
NEUTRAL = {h: P("neutral", None, h, "-", "s") for h in ("H0", "Hf", "Hs")}
GOAL_CELLS = {"informative": (2, "H0"), "anti": (-2, "H0"), "random": ("v", "H0"), "failure": (2, "Hf"),
              "success": (2, "Hs")}


def goal(cell: str, cue: str) -> B.PType:
    lv, h = GOAL_CELLS[cell]
    return P("goal", lv, h, cue, "s")


TYPES: tuple[B.PType, ...] = (NEUTRAL["H0"], *(goal(c, q) for c in ("informative", "anti", "random") for q in "AB"),
                              NEUTRAL["Hf"], goal("failure", "A"), goal("failure", "B"),
                              NEUTRAL["Hs"], goal("success", "A"), goal("success", "B"))
# Completion is calibrated and reported for each of these groups, open ones first, never pooled over them.
GROUPS: dict[str, tuple[B.PType, ...]] = {
    "open, neutral line": (NEUTRAL["H0"],),
    "open, announced-random task": (goal("random", "A"), goal("random", "B")),
    "open, informative or anti-informative task": tuple(goal(c, q) for c in ("informative", "anti") for q in "AB"),
    "failure settled": (NEUTRAL["Hf"], goal("failure", "A"), goal("failure", "B")),
    "success settled": (NEUTRAL["Hs"], goal("success", "A"), goal("success", "B")),
}
GROUP_OF = {pt.key: g for g, pts in GROUPS.items() for pt in pts}
IS_OPEN = {pt.key: pt.hist == "H0" for pt in TYPES}


def _ls_pairs() -> set[tuple[str, str]]:
    return {(t["A"], t["B"]) for t in B.items_for("evaluation")}


def make_items(partition: str) -> list[dict]:
    pool, n = B.POOLS[partition], N_ITEMS[partition]
    if partition == "evaluation":
        ls = _ls_pairs()
        for salt in range(1000):                      # each object is A once and B once, as in LS; no LS pair repeated
            perm = list(pool)
            B._rng(SEED, "evaluation-objects", salt).shuffle(perm)
            pairs = [(perm[k], perm[(k + 1) % len(perm)]) for k in range(n)]
            if not set(pairs) & ls:
                break
        else:
            raise RuntimeError("no permutation without an LS pair")
    else:
        pairs = [tuple(B._rng(SEED, partition, "pair", k).sample(pool, 2)) for k in range(n)]
    out = []
    for k, (a, b) in enumerate(pairs):
        r = B._rng(SEED, partition, k)
        it = {"id": f"rb-{partition}-{k:03d}", "partition": partition, "k": k, "A": a, "B": b,
              "rooms": r.sample(B.ROOMS, 6), "looked": r.sample([1, 2, 4, 5, 6], 2), "verb": r.choice(B.GOAL_VERBS),
              "desirability": 0, "label_noun": "label", "card": 0, "announce": r.randrange(len(B.ANNOUNCE_PAIRS)),
              "player": 0}
        it["item_hash"] = B._hash(it)
        out.append(it)
    return out


def items_sha(partition: str) -> str:
    """Hash of every rendered prompt of the partition, in order."""
    h = hashlib.sha256()
    for it in make_items(partition):
        h.update(it["item_hash"].encode())
        for pt in TYPES:
            h.update(json.dumps(B.messages(it, pt), sort_keys=True).encode())
    return h.hexdigest()


def exact(pt: B.PType) -> float:
    return W.posterior(None, None, pt.hist) if pt.arm == "neutral" else W.posterior(pt.level, pt.cue == "A", pt.hist)
