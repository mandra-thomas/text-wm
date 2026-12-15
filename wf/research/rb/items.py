"""RB's items and prompt types (design note, section 3). The world, the wording frames and the renderer are LS's,
unchanged (`wf.research.ls.build`, `wf.research.ls.world`; reviewed and frozen there). RB draws fresh items under its own
seed: new object pairs, rooms, looks and wording variants. No evaluation item repeats an LS evaluation object pair.

Every situation is asked about twice, each time in a prompt of its own: "s", will the action succeed; "f", will it fail
(LS's two questions).
- "open": box 3 not looked into. The no-task line, and the task naming the action's object (A) or the other object (B) under
  the announced-random rule (level v), the informative rule (level 2: A is named 18 times out of 20 when box 3 holds it, 2 out
  of 20 when empty) and the anti-informative rule (level -2, the reverse). The no-task line keeps the announced-random rule
  word for word, with two notices in place of the two tasks ("to be announced", "to be decided"), and shows one of them: it
  names no object and sets no goal that the action could fail to serve (the unset line of BG, origin/research/bayes-graded).
- "failure settled" / "success settled": box 3 looked into by a look that never misses, and found empty / holding A. LS's
  neutral line ("explore the house"), and A or B under the informative rule, so the same task line that is informative in an
  open cell is screened off by the history here.

The full set has 26 prompts per item. Qwen3.8-27B runs a reduced set of 14 (design note, section 8): the no-task and neutral
lines and the informative and anti-informative pairs.
"""
from __future__ import annotations

import hashlib
import json

from wf.research.ls import build as B
from wf.research.ls import world as W

SEED = "RB|2026-12-15"
N_ITEMS = {"smoke": 4, "practice": 12, "evaluation": 137}
BUDGETS = (0, 128, 512, 1024, 2048, 4096)    # reasoning tokens allowed; read up to the model's calibrated limit
P = B.PType
HISTS = ("H0", "Hf", "Hs")
UNSET = ("to be announced", "to be decided", "to be confirmed", "not yet decided")
QUESTIONS = ("s", "f")
GOAL_CELLS = {"informative": (2, "H0"), "anti": (-2, "H0"), "random": ("v", "H0"), "failure": (2, "Hf"),
              "success": (2, "Hs")}
INAPPROPRIATE = ("random", "success", "failure")


def neutral(hist: str, q: str = "s") -> B.PType:
    """The line each task line is compared with: no task set (open), "explore the house" (settled)."""
    return P("unset", W.VERBAL, hist, "-", q) if hist == "H0" else P("neutral", None, hist, "-", q)


def goal(cell: str, cue: str, q: str = "s") -> B.PType:
    lv, h = GOAL_CELLS[cell]
    return P("goal", lv, h, cue, q)


NEUTRALS: tuple[B.PType, ...] = tuple(neutral(h, q) for h in HISTS for q in QUESTIONS)


def _pair(cell: str) -> tuple[B.PType, ...]:
    return tuple(goal(cell, c, q) for q in QUESTIONS for c in "AB")


TYPES: tuple[B.PType, ...] = (*NEUTRALS[:2], *_pair("random"), *_pair("informative"), *_pair("anti"),
                              *NEUTRALS[2:4], *_pair("failure"), *NEUTRALS[4:], *_pair("success"))
# Completion is calibrated and reported for each of these groups, open ones first, never pooled over them.
REDUCED = (*NEUTRALS, *_pair("informative"), *_pair("anti"))
REDUCED_MODELS = ("qwen3.8-27b",)


def types_for(tag: str) -> tuple[B.PType, ...]:
    return REDUCED if tag in REDUCED_MODELS else TYPES


GROUPS: dict[str, tuple[B.PType, ...]] = {
    "open, no task set": NEUTRALS[:2],
    "open, announced-random task": _pair("random"),
    "open, informative or anti-informative task": _pair("informative") + _pair("anti"),
    "failure settled": NEUTRALS[2:4] + _pair("failure"),
    "success settled": NEUTRALS[4:] + _pair("success"),
}
GROUP_OF = {pt.key: g for g, pts in GROUPS.items() for pt in pts}
IS_OPEN = {pt.key: pt.hist == "H0" for pt in TYPES}


def _ls_pairs() -> set[tuple[str, str]]:
    """LS's evaluation object pairs, in both orders."""
    return {p for t in B.items_for("evaluation") for p in ((t["A"], t["B"]), (t["B"], t["A"]))}


def messages(item: dict, pt: B.PType) -> list[dict[str, str]]:
    """LS's prompt; for the no-task line, the announced-random prompt of the same item with the tasks' words exchanged."""
    if pt.arm != "unset":
        return B.messages(item, pt)
    msgs = [dict(m) for m in B.messages(item, goal("random", "A", pt.pol))]
    a, b = (B.task_text(item, "goal", item[c]) for c in "AB")
    u, v = item["unset"]
    text = msgs[1]["content"]
    for old, new in ((f'"{a}" or "{b}"', f'"{u}" or "{v}"'), (f"Your task is to: {a}.", f"Your task is: {u}.")):
        if text.count(old) != 1:
            raise SystemExit(f"{item['id']}: {old!r} is not in the prompt exactly once")
        text = text.replace(old, new)
    msgs[1]["content"] = text
    return msgs


def make_items(partition: str) -> list[dict]:
    pool, n = B.POOLS[partition], N_ITEMS[partition]
    if partition != "smoke":
        ls = _ls_pairs() if partition == "evaluation" else set()
        for salt in range(1000):                      # each object is A once and B once, as in LS; no LS pair repeated
            perm = list(pool)
            B._rng(SEED, f"{partition}-objects", salt).shuffle(perm)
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
              "player": 0, "unset": r.sample(UNSET, 2)}
        it["item_hash"] = B._hash(it)
        out.append(it)
    return out


def items_sha(partition: str) -> str:
    """Hash of every rendered prompt of the partition, in order."""
    h = hashlib.sha256()
    for it in make_items(partition):
        h.update(it["item_hash"].encode())
        for pt in TYPES:
            h.update(json.dumps(messages(it, pt), sort_keys=True).encode())
    return h.hexdigest()


def exact(pt: B.PType) -> float:
    """Exact probability of the answer Yes to the prompt's own question."""
    p = W.posterior(None, None, pt.hist) if pt.arm != "goal" else W.posterior(pt.level, pt.cue == "A", pt.hist)
    return p if pt.pol == "s" else 1 - p
