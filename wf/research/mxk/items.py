"""MXK items and prompts (MXK_design.md, sections 2 and 3). MX's 96 evaluation worlds, conditions S and k1, both end states; in
each history both actions are asked about, under six lines. No prompt text is written here: `view` relabels an MX item (the kind
in the goal line, the kind in the asked action) and MX's own `messages` renders it, so a prompt equals MX's wherever line and
action coincide.

Unit = (question, asked action, line, order); key "OC|in|H-top|-", "FC|-|J-in|2". FC shows no action (asked action "-").
    python -m wf.research.mxk.items lock      writes frozen.json (items, lines, prompts, code, eligibility); committed at the freeze
"""
from __future__ import annotations

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

from wf.research.mx import prompts as P
from wf.research.mx import score as S
from wf.research.mx import world as W

REPO = S.REPO
N_WORLDS = 96
CONDS = ("S", "k1")
STATES = W.MEMBERS                      # ("open", "closed")
ACTIONS = ("in", "top")
KIND = {"in": "into", "top": "ontop"}
FREE = ("explore", "notask")
GOAL = ("H-in", "H-top", "J-in", "J-top")
LINES = FREE + GOAL
MX_LINE = {"H": "aligned", "J": "unrelated"}
STAGES = {"free": FREE, "goal": GOAL}
FROZEN = Path(__file__).with_name("frozen.json")
ELIGIBILITY = REPO / "notes/research/MXK_eligibility.json"
CODE_FILES = S.MEASURE_FILES + tuple(f"wf/research/mxk/{f}.py" for f in ("items", "eligibility", "run"))
ANALYSIS_FILES = ("wf/research/mxk/analyse.py", "wf/research/mx/analysis.py")      # the second: `holm`, `sig`


def build(n_worlds: int = N_WORLDS, conds: tuple[str, ...] = CONDS) -> list[dict]:
    """MX items with both asked actions and their truth, which comes from the simulator run on the history's final state."""
    out = []
    for t in W.items("eval", n_worlds, conds):
        act = {a: W.phrase(KIND[a], t["W"], t["H"]) for a in ACTIONS}
        truth = {}
        for a in ACTIONS:
            truth[a] = "refuses" not in W.House(dict(t["final"]), {}).do(act[a])
            assert truth[a] == (t["h_state"] == W.needs(KIND[a])), (t["id"], a)
        own = "in" if t["kind"] == "into" else "top"
        assert act[own] == t["action"] and truth[own] == t["success"]
        out.append({**t, "asked": act, "truth": truth})
    return out


def view(t: dict, line: str, a: str) -> tuple[dict, str]:
    """(MX item, MX line) whose rendering is this unit's prompt."""
    v = {**t, "action": t["asked"].get(a)}
    if line in FREE:
        return v, line
    who, g = line.split("-")
    return {**v, "kind": KIND[g]}, MX_LINE[who]


def units(stage: str) -> list[tuple[str, str, str, str]]:
    return [u for ln in STAGES[stage] for u in
            [(q, a, ln, "-") for a in ACTIONS for q in ("OC", "OR")] + [("FC", "-", ln, o) for o in ("1", "2")]]


def key(u) -> str:
    return "|".join(u)


def messages(t: dict, u, fmt: str) -> list[dict]:
    q, a, ln, o = u
    v, mx = view(t, ln, a)
    return P.messages(v, mx, q, o, fmt)


def line_text(t: dict, line: str) -> str:
    v, mx = view(t, line, "in")
    return P.task_line(v, mx)


def unit_sha(t: dict, stage: str, fmt: str) -> str:
    """Of every rendered prompt of one item and stage; saved with its scores and checked on resume."""
    h = hashlib.sha256()
    for u in units(stage):
        h.update((key(u) + repr(messages(t, u, fmt))).encode())
    return h.hexdigest()


def _sha(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=1)
def lock() -> dict[str, str]:
    its = build()
    assert S.measure_sha() == json.loads(S.FROZEN.read_text())["measure_sha"], "MX's frozen measuring files changed"
    return {"items_sha": _sha([[t["id"], t["hash"], t["asked"], t["truth"]] for t in its]),
            "lines_sha": _sha([[t["id"], ln, line_text(t, ln)] for t in its for ln in LINES]),
            **{f"prompt_sha_{f}": _sha([unit_sha(t, s, f) for s in STAGES for t in its]) for f in P.FORMATS},
            "code_sha": S._files_sha(CODE_FILES), "analysis_sha": S._files_sha(ANALYSIS_FILES),
            "eligibility_sha": S.file_sha(ELIGIBILITY)}


def require_frozen() -> dict[str, str]:
    want, have = json.loads(FROZEN.read_text()), lock()
    bad = sorted(k for k in have.keys() | want.keys() if want.get(k) != have.get(k))
    if bad:
        raise SystemExit(f"MXK differs from the committed frozen.json in {bad}: refused")
    return have


if __name__ == "__main__":
    if sys.argv[1:] != ["lock"]:
        raise SystemExit("usage: python -m wf.research.mxk.items lock")
    S.write_atomic(FROZEN, lock())
    print(FROZEN.read_text())
