"""Exact conditionals of the house world given named coarse states of the history (PB_SC design, section 2). CPU.

The query is a take of object o from box b under a task line. Three nested coarse states:

  C0  the goal relation only: does the task line name the queried object (A), the other object (O), or none (N)?
  C1  box-blind: C0 plus the multiset of past events with the box numbers erased. An event is a look (did it show o?
      the other object?), a take of o or of the other object (worked or failed), or a lock report (locked or not).
  C2  box-aware: C1 plus, for each event, whether it concerned the queried box or another box.

For a data source pi (a behaviour policy), Z_pi(class, query | line) is the probability that an episode shown with that
line reaches a history in the class and then logs the query, and S_pi the same with the take succeeding. Both are
sums over every ordered history in the class, enumerated here up to a relabelling of boxes; S/Z is the best predictor
given the class, and a mixture of sources by whole episodes is the same mixture of Z and of S (Proposition D of the
theory note). Nothing here is simulated except C0 (c0_table), which sums over all histories and is estimated from a
large sample.

Canonical query: object 0 from box 1. The world, its generator LR1 and every policy used are symmetric under
relabelling the boxes and under swapping the two objects together with the two naming lines.
"""
from __future__ import annotations

import functools
from collections import Counter, defaultdict

import numpy as np

from wf.research.house import world as W

GEN = "LR1"
# sources: state-dependent P-type (exploration rate), their replays, and history-only policies
EPS_P = (0.2, 0.5)
SOURCES = ("P", "P5", "PR", "PR5", "S", "rand", "hist")
SRC = {s: i for i, s in enumerate(SOURCES)}
EPS_S = 0.2
LINES = {"A": 0, "O": 1, "N": 2}           # goal relation -> task index for the canonical query (object 0)
QUERY = ("take", 0, 1)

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


# ------------------------------------------------------------------------------------------------ factors


@functools.lru_cache(maxsize=None)
def _sig(goal: int) -> np.ndarray:
    """Where the goal object can be taken (its box if the box is unlocked), else 0; per hidden state."""
    loc = _LOC[goal]
    lk = np.where(loc > 0, W.S_LOCKS[np.arange(W.N_STATES), np.clip(loc - 1, 0, W.K - 1)], 1)
    return np.where((loc > 0) & (lk == 0), loc, 0)


@functools.lru_cache(maxsize=None)
def _projector(task: int) -> np.ndarray:
    """(states, 14): indicator of (sig of the goal, query succeeds); sig is 0 for the line that names nothing."""
    s = _sig(task) if task < 2 else np.zeros(W.N_STATES, int)
    ok = (W.S_LOC0 == 1) & (W.S_LOCKS[:, 0] == 0)
    M = np.zeros((W.N_STATES, 14))
    M[np.arange(W.N_STATES), s + 7 * ok] = 1.0
    return M


@functools.lru_cache(maxsize=None)
def _sig_prior(task: int) -> np.ndarray:
    if task == 2:
        return np.eye(7)[0]
    return np.bincount(_sig(task), W.prior_vector(GEN, task), 7)


@functools.lru_cache(maxsize=None)
def _lik(a, o, carried) -> np.ndarray:
    return W._obs_lik(a, o, carried)


def _look_rule(a, looked) -> float:
    n = W.K - len(looked)
    if n == 0:
        raise ValueError("every box looked into: outside the enumerated lengths")
    return 1.0 / n if (a[0] == "look" and a[1] not in looked) else 0.0


def priv_vec(task: int, a, looked, acted) -> np.ndarray:
    """The privileged informed component's probability of action a for each sig (0..6), given the past actions. It
    depends on the past only through the looked-into boxes and whether the goal was already taken from its box."""
    lk = _look_rule(a, looked)
    if task == 2:
        return np.full(7, lk)
    v = np.full(7, lk)
    for s in range(1, 7):
        if ("take", task, s) not in acted:                    # not yet carried: go for it
            v[s] = 1.0 if a == ("take", task, s) else 0.0
    return v


def same_prob(task: int, a, know: W.Know) -> float:
    """The same-information informed component's probability of action a."""
    if task < 2 and task not in know.carried:
        c = [b for b in know.seen.get(task, ()) if b not in know.locked and b not in know.tried.get(task, ())]
        if c:
            return 1.0 if a == ("take", task, min(c)) else 0.0
    return _look_rule(a, know.looked)


def hist_prob(a, know: W.Know, steps) -> float:
    """The goal-free history-focused tester's probability of action a (wf.research.w6.tester)."""
    from wf.research.w6.tester import P_UNIFORM, followups
    fu = followups(know, steps)
    if not fu:
        return 1.0 / W.N_ACTIONS
    q = sum(v.count(a) / len(v) for v in fu.values()) / len(fu)
    return P_UNIFORM / W.N_ACTIONS + (1 - P_UNIFORM) * q


class _Fac:
    """Running policy factors of a history: per P-type exploration rate a vector over sig, and scalars."""
    __slots__ = ("p", "s", "h")

    def __init__(self, p, s, h):
        self.p, self.s, self.h = p, s, h


_E = np.array(EPS_P)[:, None]


def _advance(f: _Fac, task, a, know, steps, acted) -> _Fac:
    pv = priv_vec(task, a, know.looked, acted)
    return _Fac(f.p * ((1 - _E) * pv[None] + _E / W.N_ACTIONS),
                f.s * ((1 - EPS_S) * same_prob(task, a, know) + EPS_S / W.N_ACTIONS),
                f.h * hist_prob(a, know, steps))


def _leaf(f: _Fac, task, w, n_act, carried0) -> np.ndarray:
    """(sources, 2): probability of the history and the query; the same and the query succeeding."""
    m = w @ _projector(task)
    fail, ok = m[:7], m[7:]
    if carried0:
        fail, ok = fail + ok, np.zeros(7)
    tot = fail + ok
    out = np.zeros((len(SOURCES), 2))
    pr = f.p @ _sig_prior(task)                             # the replayed player's action sequence, independent of s
    zi, si = tot.sum(), ok.sum()
    for k in range(len(EPS_P)):
        out[k] = f.p[k] @ tot, f.p[k] @ ok
        out[len(EPS_P) + k] = pr[k] * zi, pr[k] * si
    for name, sc in (("S", f.s), ("rand", W.N_ACTIONS ** -float(n_act)), ("hist", f.h)):
        out[SRC[name]] = sc * zi, sc * si
    return out


def _fac0() -> _Fac:
    return _Fac(np.ones((len(EPS_P), 7)), 1.0, 1.0)


def raw(task: int, hist, query) -> np.ndarray:
    """(sources, 2) for one exact history; query any take. Relabels objects so that the query takes object 0, and
    boxes so that it is box 1."""
    obj, b = query[1], query[2]
    t = task if task == 2 else (0 if task == obj else 1)
    rb = {b: 1}
    for x in range(1, W.K + 1):
        if x not in rb:
            rb[x] = len(rb) + 1
    ro = (lambda j: j if obj == 0 else 1 - j)
    know, steps, acted, f, w = W.Know(), [], set(), _fac0(), W.prior_vector(GEN, t)
    for a, o in hist:
        a2 = (a[0], ro(a[1]), rb[a[2]]) if a[0] == "take" else (a[0], rb[a[1]])
        o2 = frozenset(ro(j) for j in o) if a[0] == "look" else bool(o)
        f = _advance(f, t, a2, know, steps, acted)
        w = w * _lik(a2, o2, frozenset(know.carried))
        know.update(a2, o2); steps.append((a2, o2)); acted.add(a2)
    f = _advance(f, t, QUERY, know, steps, acted)
    return _leaf(f, t, w, len(hist) + 1, 0 in know.carried)


# ------------------------------------------------------------------------------------------------ enumeration


def _concrete(e, x):
    if e[0] == "L":
        return ("look", x), frozenset(([0] if e[1] else []) + ([1] if e[2] else []))
    if e[0] in "TU":
        return ("take", 0 if e[0] == "T" else 1, x), bool(e[1])
    return ("check", x), bool(e[1])


def enumerate_c1(c1: tuple) -> dict:
    """{C2 class: (sources, 2) array} summed over every ordered history of the box-blind class c1 = (relation, events)
    followed by the canonical query. Boxes other than the queried one are interchangeable: each new one is entered once
    with its multiplicity."""
    rel, evs = c1
    task = LINES[rel]
    out = defaultdict(lambda: np.zeros((len(SOURCES), 2)))
    n = len(evs)

    def go(rem: Counter, used: int, mult: int, w, f, know, steps, acted, tags):
        if not rem:
            f2 = _advance(f, task, QUERY, know, steps, acted)
            out[(rel, tuple(sorted(tags)))] += mult * _leaf(f2, task, w, n + 1, 0 in know.carried)
            return
        for e in list(rem):
            r2 = rem.copy(); r2[e] -= 1
            if not r2[e]:
                del r2[e]
            for x in range(1, min(used + 1, W.K) + 1):      # boxes 1..used are in play; used+1 is the next fresh one
                m = mult * (W.K - used if x == used + 1 else 1)
                a, o = _concrete(e, x)
                w2 = w * _lik(a, o, frozenset(know.carried))
                if not w2.any():
                    continue
                f2 = _advance(f, task, a, know, steps, acted)
                k2 = know.copy(); k2.update(a, o)
                go(r2, max(used, x), m, w2, f2, k2, steps + [(a, o)], acted | {a}, tags + [(e, int(x == 1))])

    go(Counter(evs), 1, 1, W.prior_vector(GEN, task), _fac0(), W.Know(), [], set(), [])
    return dict(out)
