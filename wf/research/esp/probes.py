"""ESp: fresh evidence-ladder probes for re-scoring existing adapters (notes/research/ESp_design.md, section 5).

Every probe is a five-step history in B's house world followed by the query "take object g from box b" at step 6 (B's
episodes have six steps, so the query position is the one every model was trained on). The history is an *evidence
block* about box b, placed first ("early") or last ("late"), and check fillers of other boxes:

  L0      check b -> unlocked                                      (open base; no presence evidence)
  Lk      check b -> unlocked, then k looks into b -> empty        (k = 1..4; each empty look has likelihood ratio 0.3)
  LOCK    check b -> locked                                        (decisive: the take fails)
  ELSE    check b -> unlocked, look into box j -> the object g seen (decisive: g is in box j)
  EL0     check b -> unlocked, look into box j -> empty            (ELSE's open twin)
  RETRY   check b -> unlocked, take g from b -> nothing happens    (decisive; descriptive only)
  FJk     check b -> unlocked, take g from box j -> nothing happens, then k looks into b -> empty   (k = 1, 2; open:
          names the queried object in the history without settling the take; the control for ELSE's naming)
  SOk     check b -> unlocked, look into box j -> the OTHER object seen, then k looks into b -> empty   (k = 1, 2;
          open: names the other line's object)

The remaining 5 - len(block) steps are checks of other boxes, taken in a fixed order from a per-probe filler list of
four distinct boxes (box j, used by ELSE and EL0, is the fifth other box and never a filler). Filler replies (locked
with probability 0.2) come from a fixed stream (PROBE_SEED) and are shared by every cell with the same box, object,
layout and pattern, so cells differ only in the evidence block and the number of fillers it displaces. Check replies
carry no information about where objects are.

Exact interventional log-odds of success (random tester, uninformative fillers), for a prior presence probability pi_c
of g in the house under task line c: logit(pi_c / 6) + k ln 0.3 on Lk; 0 probability on LOCK, ELSE and RETRY.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from wf.research.house import world as W

PROBE_SEED = 2041              # fresh: B 2026, B2 2027, DR2 2029/2030, DR3 2031/2032/2039, DR3x 2033
N_PATTERNS = 2                 # filler patterns per (box, object, layout)
LAYOUTS = ("early", "late")
LADDER = ("L0", "L1", "L2", "L3", "L4")
DECISIVE = ("LOCK", "ELSE")    # decisive cells read by the primary tests
DESCRIPTIVE = ("RETRY",)       # decisive, out of range on the primary platform; descriptive only
MENTION = ("FJ1", "FJ2")       # open cells naming the queried object (the gate for the sighting cell)
OTHER_MENTION = ("SO1", "SO2") # open cells naming the other object (exploratory)
TWINS = {"LOCK": "L0", "ELSE": "EL0"}
CELLS = LADDER + ("LOCK", "ELSE", "EL0", "RETRY") + MENTION + OTHER_MENTION
HIST_LEN = 5
LOOK_WEIGHT = -math.log(W.MISS)          # 1.204 nats of evidence against presence per empty look
ROLES = ("aligned", "other", "neutral")


def evidence_block(cell: str, b: int, g: int, j: int) -> list:
    """The steps about box b (and box j) as [(action, obs)], obs in the house module's form."""
    chk = (("check", b), False)
    if cell in LADDER:
        k = int(cell[1])
        return [chk] + [(("look", b), frozenset())] * k
    if cell == "LOCK":
        return [(("check", b), True)]
    if cell == "ELSE":
        return [chk, (("look", j), frozenset({g}))]
    if cell == "EL0":
        return [chk, (("look", j), frozenset())]
    if cell == "RETRY":
        return [chk, (("take", g, b), False)]
    if cell in MENTION:
        return [chk, (("take", g, j), False)] + [(("look", b), frozenset())] * int(cell[2])
    if cell in OTHER_MENTION:
        return [chk, (("look", j), frozenset({1 - g}))] + [(("look", b), frozenset())] * int(cell[2])
    raise ValueError(cell)


def filler_lists(seed: int = PROBE_SEED) -> dict:
    """(b, g, layout, pattern) -> (fillers [(box, locked)], j). One stream, drawn in a fixed order."""
    rng = np.random.default_rng([seed, 5])
    out = {}
    for b in range(1, W.K + 1):
        for g in (0, 1):
            for layout in LAYOUTS:
                for pat in range(N_PATTERNS):
                    others = [x for x in range(1, W.K + 1) if x != b]
                    perm = [others[i] for i in rng.permutation(len(others))]
                    j, fill = perm[0], perm[1:]
                    locked = [bool(x) for x in (rng.random(len(fill)) < W.LOCK_P)]
                    out[(b, g, layout, pat)] = (list(zip(fill, locked)), j)
    return out


def history(cell: str, b: int, g: int, layout: str, fillers: list, j: int) -> list:
    block = evidence_block(cell, b, g, j)
    n_fill = HIST_LEN - len(block)
    fill = [(("check", x), lk) for x, lk in fillers[:n_fill]]
    return block + fill if layout == "early" else fill + block


def _jsonable_hist(h: list) -> list:
    return [[list(a), sorted(o) if a[0] == "look" else o] for a, o in h]


def build(seed: int = PROBE_SEED) -> list:
    """Probe records in B2's format (house.data.probe_prompt reads names, hist, cues[role].task_line, query). The texts
    do not depend on the world (LR1 or LR9); only the references do (refs.py), so one file serves every model."""
    fl = filler_lists(seed)
    rows = []
    i = 0
    for cell in CELLS:
        for (b, g, layout, pat), (fillers, j) in sorted(fl.items()):
            h = history(cell, b, g, layout, fillers, j)
            q = ("take", g, b)
            tasks = {"aligned": g, "other": 1 - g, "neutral": 2}
            rows.append({
                "probe_id": f"ESp-{seed}-{i}", "set": "esp", "gen": "any", "cell": cell, "box": b,
                "obj": g, "layout": layout, "pattern": pat, "j": j, "names": list(W.OBJECTS),
                "hist": _jsonable_hist(h), "hist_len": len(h), "choosers": ["explore"] * len(h),
                "query": list(q), "query_chooser": "explore", "wording": "find the {}",
                "determined": W.determined(h, q), "settle_type": W.settle_type(h, q),
                "cues": {r: {"task": t, "task_line": W.task_text(t)} for r, t in tasks.items()},
            })
            i += 1
    return rows


def parse_hist(rec: dict) -> list:
    return [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in rec["hist"]]


def sha256_rows(rows: list) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update((json.dumps(r, sort_keys=True) + "\n").encode())
    return h.hexdigest()
