"""PB-E3-CS: SC's box-blind coarse learner (C1), parameterised by the world's generator and the players' random rates.

A copy of wf/research/pb_sc/coarse.py (branch research/PB-SC, read only) with three changes and nothing else:

  1. the generator is an argument (SC hard-codes GEN = "LR1"); LR1 and LR9 differ only in the prior on whether a
     named object is in the house, and both are symmetric under relabelling boxes and under swapping the two objects
     together with the two naming lines, which is all the enumeration uses;
  2. the same-information player's random rate is a vector EPS_S = (0.2, 0.5), like SC's EPS_P (SC: EPS_S = 0.2);
  3. SC's history-only sources (the replays PR, PR5 and the goal-free tester "hist", which needs wf.research.w6) are
     dropped. Sources here: P, P5 (privileged, random on 20% / 50% of steps), S, S5 (same-information, 20% / 50%), and
     the uniform random tester "rand".

For a source pi, Z_pi(class | line) is the probability that an episode shown with that line reaches a history in the
class and then logs the canonical query (take object 0 from box 1), and S_pi the same with the take succeeding. A
mixture of sources by whole episodes is the same mixture of Z and of S (Proposition D), so the coarse learner of a
mixed data set predicts (sum_k eta_k S_k) / (sum_k eta_k Z_k) within a class.
"""
from __future__ import annotations

import functools
import itertools
from collections import Counter, defaultdict

import numpy as np

from wf.research.house import world as W

EPS_P = (0.2, 0.5)
EPS_S = (0.2, 0.5)
SOURCES = ("P", "P5", "S", "S5", "rand")
SRC = {s: i for i, s in enumerate(SOURCES)}
LINES = {"A": 0, "O": 1, "N": 2}           # goal relation -> task index for the canonical query (object 0)
QUERY = ("take", 0, 1)
TYPES = tuple(("L", a, b) for a in (0, 1) for b in (0, 1)) + tuple((k, r) for k in "TUC" for r in (0, 1))
MAX_EVENTS = 5

_LOC = (W.S_LOC0, W.S_LOC1)


def relation(task: int, obj: int) -> str:
    return "N" if task == 2 else ("A" if task == obj else "O")


def events(obj: int, box: int, hist) -> list:
    """[(type, same box as the query)] for a history."""
    out = []
    for a, o in hist:
        if a[0] == "look":
            e = ("L", int(obj in o), int((1 - obj) in o))
        elif a[0] == "take":
            e = ("T" if a[1] == obj else "U", int(bool(o)))
        else:
            e = ("C", int(bool(o)))
        out.append((e, int(a[-1] == box)))
    return out


def classes(task: int, hist, query) -> tuple:
    """(C0, C1, C2) of a query after a history under a task line."""
    ev = events(query[1], query[2], hist)
    c = relation(task, query[1])
    return c, (c, tuple(sorted(e for e, _ in ev))), (c, tuple(sorted(ev)))


@functools.lru_cache(maxsize=None)
def _sig(goal: int) -> np.ndarray:
    loc = _LOC[goal]
    lk = np.where(loc > 0, W.S_LOCKS[np.arange(W.N_STATES), np.clip(loc - 1, 0, W.K - 1)], 1)
    return np.where((loc > 0) & (lk == 0), loc, 0)


@functools.lru_cache(maxsize=None)
def _projector(task: int) -> np.ndarray:
    s = _sig(task) if task < 2 else np.zeros(W.N_STATES, int)
    ok = (W.S_LOC0 == 1) & (W.S_LOCKS[:, 0] == 0)
    M = np.zeros((W.N_STATES, 14))
    M[np.arange(W.N_STATES), s + 7 * ok] = 1.0
    return M


@functools.lru_cache(maxsize=None)
def _sig_prior(gen: str, task: int) -> np.ndarray:
    if task == 2:
        return np.eye(7)[0]
    return np.bincount(_sig(task), W.prior_vector(gen, task), 7)


@functools.lru_cache(maxsize=None)
def _lik(a, o, carried) -> np.ndarray:
    return W._obs_lik(a, o, carried)


def _look_rule(a, looked) -> float:
    n = W.K - len(looked)
    if n == 0:
        raise ValueError("every box looked into: outside the enumerated lengths")
    return 1.0 / n if (a[0] == "look" and a[1] not in looked) else 0.0


def priv_vec(task: int, a, looked, acted) -> np.ndarray:
    lk = _look_rule(a, looked)
    if task == 2:
        return np.full(7, lk)
    v = np.full(7, lk)
    for s in range(1, 7):
        if ("take", task, s) not in acted:
            v[s] = 1.0 if a == ("take", task, s) else 0.0
    return v


def same_prob(task: int, a, know: W.Know) -> float:
    if task < 2 and task not in know.carried:
        c = [b for b in know.seen.get(task, ()) if b not in know.locked and b not in know.tried.get(task, ())]
        if c:
            return 1.0 if a == ("take", task, min(c)) else 0.0
    return _look_rule(a, know.looked)


_EP = np.array(EPS_P)[:, None]
_ES = np.array(EPS_S)


class _Fac:
    __slots__ = ("p", "s")

    def __init__(self, p, s):
        self.p, self.s = p, s


def _advance(f: _Fac, task, a, know, acted) -> _Fac:
    pv = priv_vec(task, a, know.looked, acted)
    return _Fac(f.p * ((1 - _EP) * pv[None] + _EP / W.N_ACTIONS),
                f.s * ((1 - _ES) * same_prob(task, a, know) + _ES / W.N_ACTIONS))


def _leaf(f: _Fac, task, w, n_act, carried0) -> np.ndarray:
    m = w @ _projector(task)
    fail, ok = m[:7], m[7:]
    if carried0:
        fail, ok = fail + ok, np.zeros(7)
    tot = fail + ok
    out = np.zeros((len(SOURCES), 2))
    zi, si = tot.sum(), ok.sum()
    for k in range(len(EPS_P)):
        out[k] = f.p[k] @ tot, f.p[k] @ ok
    for k in range(len(EPS_S)):
        out[len(EPS_P) + k] = f.s[k] * zi, f.s[k] * si
    sc = W.N_ACTIONS ** -float(n_act)
    out[SRC["rand"]] = sc * zi, sc * si
    return out


def _fac0() -> _Fac:
    return _Fac(np.ones((len(EPS_P), 7)), np.ones(len(EPS_S)))


def raw(gen: str, task: int, hist, query) -> np.ndarray:
    """(sources, 2) for one exact history; relabels so that the query takes object 0 from box 1."""
    obj, b = query[1], query[2]
    t = task if task == 2 else (0 if task == obj else 1)
    rb = {b: 1}
    for x in range(1, W.K + 1):
        if x not in rb:
            rb[x] = len(rb) + 1
    ro = (lambda j: j if obj == 0 else 1 - j)
    know, acted, f, w = W.Know(), set(), _fac0(), W.prior_vector(gen, t)
    for a, o in hist:
        a2 = (a[0], ro(a[1]), rb[a[2]]) if a[0] == "take" else (a[0], rb[a[1]])
        o2 = frozenset(ro(j) for j in o) if a[0] == "look" else bool(o)
        f = _advance(f, t, a2, know, acted)
        w = w * _lik(a2, o2, frozenset(know.carried))
        know.update(a2, o2); acted.add(a2)
    f = _advance(f, t, QUERY, know, acted)
    return _leaf(f, t, w, len(hist) + 1, 0 in know.carried)


def _concrete(e, x):
    if e[0] == "L":
        return ("look", x), frozenset(([0] if e[1] else []) + ([1] if e[2] else []))
    if e[0] in "TU":
        return ("take", 0 if e[0] == "T" else 1, x), bool(e[1])
    return ("check", x), bool(e[1])


def enumerate_c1(arg: tuple) -> dict:
    """arg = (gen, c1). {C2 class: (sources, 2)} summed over every ordered history of the box-blind class c1 followed
    by the canonical query (SC's enumeration, unchanged apart from the generator and the sources)."""
    gen, c1 = arg
    rel, evs = c1
    task = LINES[rel]
    out = defaultdict(lambda: np.zeros((len(SOURCES), 2)))
    n = len(evs)

    def go(rem: Counter, used: int, mult: int, w, f, know, acted, tags):
        if not rem:
            f2 = _advance(f, task, QUERY, know, acted)
            out[(rel, tuple(sorted(tags)))] += mult * _leaf(f2, task, w, n + 1, 0 in know.carried)
            return
        for e in list(rem):
            r2 = rem.copy(); r2[e] -= 1
            if not r2[e]:
                del r2[e]
            for x in range(1, min(used + 1, W.K) + 1):
                m = mult * (W.K - used if x == used + 1 else 1)
                a, o = _concrete(e, x)
                w2 = w * _lik(a, o, frozenset(know.carried))
                if not w2.any():
                    continue
                f2 = _advance(f, task, a, know, acted)
                k2 = know.copy(); k2.update(a, o)
                go(r2, max(used, x), m, w2, f2, k2, acted | {a}, tags + [(e, int(x == 1))])

    go(Counter(evs), 1, 1, W.prior_vector(gen, task), _fac0(), W.Know(), set(), [])
    return dict(out)


def all_c1(max_events: int = MAX_EVENTS) -> list:
    return [(rel, tuple(sorted(ev))) for n in range(max_events + 1)
            for ev in itertools.combinations_with_replacement(sorted(TYPES), n) for rel in "AON"]


def build(gen: str, workers: int, max_events: int = MAX_EVENTS) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    cs = all_c1(max_events)
    cs.sort(key=lambda c: -len(set(c[1])) - 10 * len(c[1]))
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(enumerate_c1, [(gen, c) for c in cs], chunksize=4):
            out.update(r)
    return {"gen": gen, "sources": SOURCES, "eps_p": EPS_P, "eps_s": EPS_S, "c2": out}


def c1_sums(tab: dict) -> dict:
    """{C1 class: (sources, 2)} by adding the box-aware classes."""
    out = defaultdict(lambda: np.zeros((len(SOURCES), 2)))
    for (rel, ev), v in tab["c2"].items():
        out[(rel, tuple(sorted(e for e, _ in ev)))] += v
    return dict(out)


def mix_p(zs: np.ndarray, comps: list) -> float:
    """Coarse-learner success probability of a whole-episode mixture [(eta, source name)] within one class."""
    z = sum(eta * zs[SRC[s], 0] for eta, s in comps)
    q = sum(eta * zs[SRC[s], 1] for eta, s in comps)
    return q / z


__all__ = ["classes", "raw", "enumerate_c1", "all_c1", "build", "c1_sums", "mix_p", "SOURCES", "SRC"]
