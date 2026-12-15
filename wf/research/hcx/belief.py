"""A reference without hindsight: expected cost-to-go when unseen locations are unknown (CPU; no score, no reply).

The full-information oracle (``wf.research.hc.alf_oracle``) knows where every object is, so a sensible search of a likely
drawer counts as useless whenever the object is elsewhere. Here the decision maker knows only what the history reported.

Knowledge state. Receptacles whose contents the history reported are known; every other receptacle r holds an object of
the needed type with probability q(type, receptacle type), independently across receptacles, conditioned on the needed
number existing somewhere unreported. q is the share of receptacles of that type holding at least one such object in the
solvable games of the *train* split (shrunk towards the receptacle type's average over all object types with ``ALPHA`` = 2
pseudo-observations); no evaluation game enters it.

Cost. Searching r costs one action to go there (none if already there) and one to open it if it is closed. The search
visits receptacles in decreasing order of probability per action, which is optimal for independent boxes with a single
needed object; once everything needed is located the remaining cost is the oracle's full-information plan for that
located world. Two unknowns (two objects, or an object and the lamp) are searched in one sweep, ordered by the sum of
the two probabilities per action: an approximation, stated as such. Co-located receptacles are ignored in costs. For a
plain pick-and-place task the object is known not to stand at a target receptacle (the game would be over). The ratio
order ignores that opening the target or an appliance now also saves a later step, so V is an upper bound on the optimal
cost and a one-step gain can exceed 1; the reference action is the best one-step improvement on that search policy.

    Q(a) = 1 + E[V(state after a)],   G(a) = V(s) - E[V(state after a)],   regret(a) = max_b G(b) - G(a)

All of this is for actions that work; the expectation is over what the action would reveal.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np

from wf.research.hc import alf_oracle as O
from wf.research.hcx import transition as T

ALPHA = 2.0
Q_MIN = 1e-3


class Prior:
    """q(object type, receptacle type) from game records of one split."""

    def __init__(self, records: Iterable[dict]):
        n = defaultdict(int)
        k = defaultdict(int)
        types = set()
        self.games = 0
        for g in records:
            self.games += 1
            has = defaultdict(set)
            for o in g["objects"]:
                ot = o["type"].lower()
                types.add(ot)
                for r in o["in"]:
                    has[r].add(ot)
            for rid, r in g["receptacles"].items():
                rt = r["type"].lower()
                n[rt] += 1
                for ot in has.get(rid, ()):
                    k[(ot, rt)] += 1
        self.n, self.k, self.types = dict(n), dict(k), types
        self.base = {rt: sum(k.get((ot, rt), 0) for ot in types) / (len(types) * n[rt]) for rt in n}

    def q(self, ot: str, rt: str) -> float:
        n = self.n.get(rt, 0)
        b = self.base.get(rt, 0.01)
        return min(0.999, max(Q_MIN, (self.k.get((ot, rt), 0) + ALPHA * b) / (n + ALPHA)))


def read_train_records(path) -> list[dict]:
    with open(path) as f:
        return [g for g in (json.loads(x) for x in f) if g["split"] == "train" and g.get("solvable")]


@dataclass
class Know:
    """What the decision maker knows (the parts of the hidden state that the history has revealed)."""

    loc: str | None
    held: str | None  # None | "goal" | "other"
    held_tr: bool
    opened: frozenset
    lamp_on: bool
    reported: frozenset
    goals: tuple  # ((places), transformed) of every located goal object that is not held
    lamps: frozenset  # reported receptacles with a lamp of the target type

    def key(self):
        return (self.loc, self.held, self.held_tr, self.opened, self.lamp_on, self.reported, self.goals, self.lamps)


_TAKE = re.compile(r"take ([a-z]+) \d+ from (.+)")


def know_of(game: O.Game, st: O.HiddenState, admissible: Iterable[str] = ()) -> Know:
    """Knowledge after the history. The agent and the planner also see the admissible list: an admissible take of a goal
    object from a receptacle whose contents were not reported (two receptacles at one spot) locates that object."""
    rep = frozenset(r for r, _a, _b in st.observed)
    goals = []
    for i, o in enumerate(st.objs):
        if i == st.held or o.type != game.goal:
            continue
        pl = frozenset(o.places) & rep
        if pl:
            goals.append((tuple(sorted(pl)), o.transformed))
    for a in admissible:
        m = _TAKE.fullmatch(a.strip().lower())
        if m and m[1] == game.goal and m[2] not in rep:
            goals.append(((m[2],), False))
            rep = rep | {m[2]}
    held = None if st.held is None else ("goal" if st.objs[st.held].type == game.goal else "other")
    return Know(st.loc, held, bool(st.held is not None and st.objs[st.held].transformed), frozenset(st.opened),
                st.lamp_on, rep, tuple(sorted(goals)), frozenset(game.lamp_at) & rep)


@dataclass
class Believer:
    game: O.Game
    prior: Prior
    _c: dict = field(default_factory=dict)
    _v: dict = field(default_factory=dict)

    def __post_init__(self):
        self.g = replace(self.game, coloc={})
        self.q_goal = {r: self.prior.q(self.game.goal, t) for r, t in self.game.rtype.items()}
        if self.game.kind == "simple":  # a goal object standing at a target receptacle would have ended the game
            self.q_goal = {r: (0.0 if self.game.rtype[r] == self.game.target else q) for r, q in self.q_goal.items()}
        self.q_lamp = ({r: self.prior.q(self.game.target, t) for r, t in self.game.rtype.items()}
                       if self.game.kind == "look" else {})

    # full-information cost of the located world (known goals plus hypothetical ones)
    def located_cost(self, k: Know, extra_goals: tuple = (), extra_lamps: tuple = ()) -> int:
        key = (k.loc, k.held, k.held_tr, k.opened, k.lamp_on, k.goals, k.lamps, extra_goals, extra_lamps)
        if key not in self._c:
            objs = [O.Obj(self.g.goal, frozenset(p), None, tr) for p, tr in k.goals]
            objs += [O.Obj(self.g.goal, frozenset([r])) for r in extra_goals]
            held = None
            if k.held is not None:
                objs.append(O.Obj(self.g.goal if k.held == "goal" else "<other>", frozenset(), None, k.held_tr))
                held = len(objs) - 1
            st = O.HiddenState(loc=k.loc, held=held, held_name="x" if held is not None else None, opened=set(k.opened),
                               objs=objs, lamp_on=k.lamp_on)
            g = replace(self.g, lamp_at=set(k.lamps) | set(extra_lamps)) if self.g.kind == "look" else self.g
            self._c[key] = O.cost_to_go(g, st)
        return self._c[key]

    def inspect_cost(self, k: Know, r: str) -> int:
        return (0 if k.loc == r else 1) + (1 if self.g.openable.get(r) and r not in k.opened else 0)

    def needs(self, k: Know) -> tuple[int, int]:
        have = len(k.goals) + (k.held == "goal")
        return max(0, (2 if self.g.kind == "two" else 1) - have), int(self.g.kind == "look" and not k.lamps)

    def value(self, k: Know) -> float:
        kk = k.key()
        if kk not in self._v:
            self._v[kk] = self._value(k)
        return self._v[kk]

    def _value(self, k: Know) -> float:
        ng, nl = self.needs(k)
        if ng == 0 and nl == 0:
            return float(self.located_cost(k))
        un = [r for r in self.g.rtype if r not in k.reported]
        if not un:
            return float("inf")
        c = np.array([max(self.inspect_cost(k, r), 1e-6) for r in un], float)
        qg = np.array([self.q_goal[r] for r in un]) if ng else np.zeros(len(un))
        ql = np.array([self.q_lamp[r] for r in un]) if nl else np.zeros(len(un))
        order = sorted(range(len(un)), key=lambda i: (-(qg[i] + ql[i]) / c[i], un[i]))
        un = [un[i] for i in order]
        c, qg, ql = np.round(c[order]), qg[order], ql[order]
        cum = np.concatenate([[0.0], np.cumsum(c)])

        def first(q):
            p = q * np.concatenate([[1.0], np.cumprod(1 - q)[:-1]])
            return p / p.sum() if p.sum() > 0 else p

        tot = 0.0
        if ng + nl == 1:
            p = first(qg if ng else ql)
            if p.sum() <= 0:
                return float("inf")
            for i, r in enumerate(un):
                tot += p[i] * (cum[i] + (self.located_cost(k, (r,)) if ng else self.located_cost(k, (), (r,))))
            return float(tot)
        n = len(un)
        if ng == 2:  # two objects in two different receptacles
            if n < 2:
                return float("inf")
            lg = np.concatenate([[0.0], np.cumsum(np.log1p(-qg))])
            M = np.zeros((n, n))
            for j in range(1, n):
                for i in range(j):
                    M[i, j] = qg[i] / (1 - qg[i]) * qg[j] * np.exp(lg[j])
        else:  # one object and the lamp, found independently in the same sweep
            M = np.outer(first(qg), first(ql))
        if M.sum() <= 0:
            return float("inf")
        M = M / M.sum()
        for i in range(n):
            for j in range(n):
                if M[i, j] < 1e-9:
                    continue
                last = max(i, j)
                wasted = cum[last + 1] - c[i] - (c[j] if j != i else 0.0)
                lc = self.located_cost(k, (un[i], un[j])) if ng == 2 else self.located_cost(k, (un[i],), (un[j],))
                tot += M[i, j] * (wasted + lc)
        return float(tot)

    def found_probability(self, k: Know, r: str) -> tuple[float, float]:
        """P(a needed goal object is at r), P(the lamp is at r) given what is known (0 where not needed)."""
        ng, nl = self.needs(k)
        un = [x for x in self.g.rtype if x not in k.reported]

        def cond(q, need):
            qs = np.array([q[x] for x in un if x != r])
            none = float(np.prod(1 - qs)) if len(qs) else 1.0
            if q[r] == 0:
                return 0.0
            if need == 1:
                return q[r] / (1 - none * (1 - q[r]))
            one = none * float(np.sum(qs / (1 - qs))) if len(qs) else 0.0
            two = 1 - (none * (1 - q[r])) - (one * (1 - q[r]) + none * q[r])
            return q[r] * (1 - none) / two if two > 0 else 1.0

        return (cond(self.q_goal, ng) if ng else 0.0), (cond(self.q_lamp, 1) if nl else 0.0)

    def expected_after(self, st: O.HiddenState, k: Know, action: str, verb: str | None,
                       admissible: Iterable[str] = ()) -> float:
        """E[V] after a working action, over what it reveals."""
        s2 = T.step(self.game, st, action, verb)
        a = action.strip().lower()
        # an object located only through the admissible list stays located unless this action takes it
        k2 = know_of(self.game, s2, [x for x in admissible if x.strip().lower() != a and not a.startswith("take ")])
        r = None
        if a.startswith("go to ") and not self.g.openable.get(a[6:]):
            r = a[6:]
        elif a.startswith("go to ") and a[6:] in k2.opened:
            r = a[6:]
        elif a.startswith("open "):
            r = a[5:]
        if r is None or r in k.reported or r not in self.g.rtype:
            return self.value(k2)
        pg, pl = self.found_probability(k, r)
        base = replace(k2, reported=k.reported | {r})
        tot = 0.0
        for fg, wg in ((1, pg), (0, 1 - pg)):
            for fl, wl in ((1, pl), (0, 1 - pl)):
                w = wg * wl
                if w <= 1e-12:
                    continue
                kk = base
                if fg:
                    kk = replace(kk, goals=tuple(sorted(kk.goals + (((r,), False),))))
                if fl:
                    kk = replace(kk, lamps=kk.lamps | {r})
                v = self.value(kk)
                if not np.isfinite(v):
                    return float("inf")
                tot += w * v
        return tot

    def gains(self, st: O.HiddenState, actions: list[str], verb: str | None) -> tuple[float, list[float]]:
        k = know_of(self.game, st, actions)
        v = self.value(k)
        return v, [v - self.expected_after(st, k, a, verb, actions) for a in actions]
