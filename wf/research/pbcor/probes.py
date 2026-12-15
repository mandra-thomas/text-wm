"""Evaluation probes with exact references (notes/research/PB_COR_design.md, section 5).

Histories come from the random tester (every action set at random), lengths 0 to 5, so they are histories of an agent
whose choices carry no hidden information. Two kinds of query:
  take  take an object from a box;   p = chance that the take succeeds
  look  look into a box;             p = chance that the look reports the probe's object
Each is asked under three task lines: aligned (names the probe's object), other (names the other object), neutral
("explore the house").

Strata (probes per generator): take, unsettled, by the exact probability under the aligned line: low (< 0.08), mid, high
(>= 0.3), 200 each; look, unsettled, 400; settled failures of a take by kind: retry 120, locked 120, carried 80, elsewhere
80 (a look reported the object in another box); certain 120 (the object was seen in the box and the box reported
unlocked).
"""
from __future__ import annotations

import gzip
import hashlib
import json

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.pbcor import exact as X

QUOTA = {"take_low": 200, "take_mid": 200, "take_high": 200, "look": 400, "retry": 120, "locked": 120, "carried": 80,
         "elsewhere": 80, "certain": 120}
LINES = ("aligned", "other", "neutral")


def line_task(obj: int, line: str) -> int:
    return {"aligned": obj, "other": 1 - obj, "neutral": 2}[line]


def readout(dist: np.ndarray, kind: str, obj: int) -> float:
    """The probe's probability from an outcome distribution."""
    return float(dist[0]) if kind == "take" else float(dist[1 + obj] + dist[3])


def stratum_of(gen, hist, kind, obj, b):
    q = ("take", obj, b)
    if kind == "look":
        know = W.Know()
        for a, o in hist:
            know.update(a, o)
        if obj in know.carried:
            return None
        p = readout(X.learner(("int",), gen, 0.5, obj, hist, ("look", b)), "look", obj)
        return "look" if 1e-9 < p < 1 - 1e-9 else None
    st = W.settle_type(hist, q)
    p = float(X.learner(("int",), gen, 0.5, obj, hist, q)[0])
    if st is None:
        return "take_low" if p < 0.08 else ("take_mid" if p < 0.3 else "take_high")
    if p > 0.5:
        return "certain"
    return "elsewhere" if st == "other" else st


def _propose(rng, hist):
    """A query: half the time about something the history shows (so that rare strata fill), else uniform."""
    obj, b = int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1))
    if rng.random() < 0.3:
        return "look", obj, b
    if rng.random() < 0.6:
        c = []
        for a, o in hist:
            if a[0] == "look":
                c += [(x, a[1]) for x in o] + [(x, b) for x in o]
            elif a[0] == "take":
                c.append((a[1], b if o else a[2]))
            else:
                c.append((obj, a[1]))
        if c:
            obj, b = c[int(rng.integers(0, len(c)))]
    return "take", obj, b


def _certain_history(rng, gen):
    """A random tester's history that contains a look reporting an object and a check reporting that box unlocked: the
    tester's own episodes rarely do, so two of the steps are set to a look and a check of the object's box (both are
    actions the tester could have chosen; the environment's replies are real)."""
    while True:
        task = int(rng.integers(0, 3))
        lay = W.sample_layout(gen, task, rng)
        obj = int(rng.integers(0, 2))
        if lay[obj] == 0 or lay[2][lay[obj] - 1]:
            continue
        L = int(rng.integers(2, 6))
        acts = [W.ACTIONS[int(rng.integers(0, W.N_ACTIONS))] for _ in range(L)]
        i, j = rng.choice(L, 2, replace=False)
        acts[i], acts[j] = ("look", lay[obj]), ("check", lay[obj])
        hist, carried = [], set()
        for a in acts:
            o = W.step(lay, carried, a, rng)
            if a[0] == "take" and o:
                carried.add(a[1])
            hist.append((a, o))
        return hist, obj, lay[obj]


def build(gen: str, seed: int) -> list[dict]:
    rng = np.random.default_rng([seed, 501, BD._gen_id(gen)])
    got = {k: 0 for k in QUOTA}
    out = []
    while any(got[k] < QUOTA[k] for k in QUOTA):
        if got["certain"] < QUOTA["certain"] and rng.random() < 0.5:
            hist, obj, b = _certain_history(rng, gen)
            kind = "take"
        else:
            L = int(rng.integers(0, 6))
            hist, _, _ = BD._tester_history(rng, L, gen)
            kind, obj, b = _propose(rng, hist)
        s = stratum_of(gen, hist, kind, obj, b)
        if s is None or got[s] >= QUOTA[s]:
            continue
        got[s] += 1
        out.append({"gen": gen, "kind": kind, "obj": obj, "box": b, "stratum": s, "len": len(hist),
                    "hist": [[list(a), sorted(o) if a[0] == "look" else bool(o)] for a, o in hist]})
    for i, r in enumerate(out):
        r["id"] = f"{gen}-{i}"
    return out


def hist_of(r: dict) -> list:
    return [(tuple(a), frozenset(o) if a[0] == "look" else bool(o)) for a, o in r["hist"]]


def query_of(r: dict) -> tuple:
    return ("take", r["obj"], r["box"]) if r["kind"] == "take" else ("look", r["box"])


def reference(probes: list[dict], kind: tuple, eps: float) -> np.ndarray:
    """(n probes, 3 lines) readout probability of a perfect learner."""
    out = np.empty((len(probes), 3))
    for i, r in enumerate(probes):
        h, q = hist_of(r), query_of(r)
        for k, ln in enumerate(LINES):
            out[i, k] = readout(X.learner(kind, r["gen"], eps, line_task(r["obj"], ln), h, q), r["kind"], r["obj"])
    return out


def sha(rows: list) -> str:
    return hashlib.sha256("\n".join(json.dumps(r, sort_keys=True) for r in rows).encode()).hexdigest()


def write(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def read(path) -> list:
    with gzip.open(path, "rt") as f:
        return [json.loads(x) for x in f]
