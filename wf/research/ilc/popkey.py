"""Exact population version of the count learner that pools histories by summary (PB-ILC, step 2 and 3).

For a SAME-INFORMATION collector the policy factor does not depend on the hidden state, so

    P(history h | task) = [product of the policy's choice probabilities along h] * Z(h),   Z(h) = P(observations | do(actions)),

and Z, the exact success probability and the summary depend on h only through the MULTISET of its (action, observation)
pairs, each marked by whether the other object was already carried. Summing the policy factor over all orders is a
recursion on the last step:  g(M) = sum over the last element e of M of g(M - e) * pi(action of e | M - e).
The planners here depend on the history only through the summary (a learned predictor) or through the exact success
probability (the start predictor), both functions of M, so the recursion is exact. The expected number of times the
summary cell (kappa, take b) is filled in a round of N episodes is

    n(kappa, b) = N/3 * sum_{M with summary kappa} g(M) Z(M) pi(take b | M),

and the pooled logged success is the same sum weighted by the exact success probability at M.

Only histories in which the goal object is not yet carried matter (afterwards every goal take fails with certainty).
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np

from wf.research.house import world as W
from wf.research.iterated import planners as PL

MAXLEN = 5                      # six steps per episode: a take is queried after at most five
P_TASK = 1.0 / 3.0


def _elements(task: int, key: tuple) -> list:
    """Every (action, observation, other object carried before the step) allowed in a history with summary `key`."""
    looked, seen, tried, locked, unlocked, carried = key
    seen, tried, other = dict(seen), dict(tried), 1 - task
    oc = other in carried
    out = []
    for flag in ((False, True) if oc else (False,)):
        for b in looked:
            objs = [o for o in (0, 1) if b in seen.get(o, ())]
            for m in range(2 ** len(objs)):
                obs = frozenset(o for i, o in enumerate(objs) if m >> i & 1)
                if flag and other in obs:           # the other object is carried: a look cannot report it
                    continue
                out.append((("look", b), obs, flag))
        for o in (0, 1):
            for b in tried.get(o, ()):
                out.append((("take", o, b), False, flag))
        for b in locked:
            out.append((("check", b), True, flag))
        for b in unlocked:
            out.append((("check", b), False, flag))
    if oc:
        out += [(("take", other, b), True, False) for b in range(1, W.K + 1)]
    return out


def _is_success(e) -> bool:
    return e[0][0] == "take" and e[1] is True


def _sortkey(e):
    return (e[0][0], e[0][1:], tuple(sorted(e[1])) if isinstance(e[1], frozenset) else (int(e[1]),), e[2])


def order(M: tuple) -> list | None:
    """A representative history for the multiset: unflagged elements, then the other object's take, then flagged ones.
    None if the flags are inconsistent."""
    succ = [e for e in M if _is_success(e)]
    flagged = [e for e in M if e[2]]
    if len(succ) > 1 or (flagged and not succ):
        return None
    plain = [e for e in M if not e[2] and not _is_success(e)]
    return [(e[0], e[1]) for e in plain + succ + flagged]


def know_key(hist) -> tuple:
    k = W.Know()
    for a, o in hist:
        k.update(a, o)
    return W._know_key(k)


class Lattice:
    """Every history multiset needed to evaluate the learner on the given (task, history) points, closed under
    removal of the last step and under sharing a summary. Built once; evaluated for any sequence of policies."""

    def __init__(self, gen: str, points: list):
        self.gen = gen
        self.M: list = []                 # (task, multiset)
        self.idx: dict = {}
        self.hist: list = []              # representative history
        self.kidx: dict = {}              # (task, summary) -> index
        self.kap: list = []               # summary index of each multiset
        self.Z: list = []
        self.p: list = []                 # exact success of the six goal takes
        self.pred: list = []              # [(index of M - e, action index of e)]
        todo = []
        for task, hist in points:
            k = (task, know_key(hist))
            if k not in self.kidx:
                self.kidx[k] = len(self.kidx)
                todo.append(k)
        while todo:
            task, key = todo.pop()
            need = len(key[0]) + sum(len(v) for _, v in key[2]) + len(key[3]) + len(key[4]) + len(key[5])
            els = sorted(_elements(task, key), key=_sortkey)
            for L in range(need, MAXLEN + 1):
                for M in combinations_with_replacement(els, L):
                    h = order(M)
                    if h is None or know_key(h) != key:
                        continue
                    z = float(PL._posterior(gen, task, tuple(h)).sum())
                    if z <= 0:
                        continue
                    self._add(task, M, h, key, z, todo)
        self.kap = np.array(self.kap)
        self.Z = np.array(self.Z)
        self.p = np.array(self.p)
        self.size = np.array([len(m[1]) for m in self.M])
        self.by_size = [np.flatnonzero(self.size == s) for s in range(MAXLEN + 1)]
        for i, (task, M) in enumerate(self.M):
            pr = []
            has_flag = any(e[2] for e in M)
            succ = any(_is_success(e) for e in M)
            for e in set(M):
                if succ and ((has_flag and not e[2]) or (not has_flag and not _is_success(e))):
                    continue              # not a possible last step
                L = list(M)
                L.remove(e)
                pr.append((self.idx[(task, tuple(L))], W.ACTION_INDEX[e[0]]))
            self.pred.append(pr)

    def _add(self, task, M, h, key, z, todo):
        self.idx[(task, M)] = len(self.M)
        self.M.append((task, M))
        self.hist.append(tuple(h))
        self.kap.append(self.kidx[(task, key)])
        self.Z.append(z)
        self.p.append([PL.fast_interventional(self.gen, task, tuple(h), ("take", task, b)) for b in range(1, W.K + 1)])
        for e in set(M):
            L = list(M)
            L.remove(e)
            h2 = order(tuple(L))
            if h2 is None:
                continue
            k2 = (task, know_key(h2))
            if k2 not in self.kidx:
                self.kidx[k2] = len(self.kidx)
                todo.append(k2)

    # --------------------------------------------------------------------------------------------- evaluation
    def shifted(self, shift: float) -> np.ndarray:
        """The planted predictor on every multiset: exact log-odds of the goal takes moved by `shift` nats."""
        p = self.p
        with np.errstate(divide="ignore"):
            lo = np.log(p) - np.log1p(-p)
        q = 1 / (1 + np.exp(-(lo + shift)))
        return np.where((p > 0) & (p < 1), q, p)

    def rows(self, q: np.ndarray, planner: str, eps: float, temperature: float = 0.05, tau: float = 0.5,
             look_value: float = 0.2) -> np.ndarray:
        """Collector's 24 choice probabilities at every multiset, given the predictor's six goal-take values there."""
        if not hasattr(self, "_un"):                       # boxes not yet looked into, and the goal's take columns
            self._un = np.array([[b not in self._looked(i) for b in range(1, W.K + 1)] for i in range(len(self.M))])
            self._tk = np.array([[W.ACTION_INDEX[("take", t, b)] for b in range(1, W.K + 1)] for t, _ in self.M])
        n, un, nu = len(self.M), self._un, self._un.sum(1)
        look = np.array([W.ACTION_INDEX[("look", b)] for b in range(1, W.K + 1)])
        row = np.zeros((n, W.N_ACTIONS))
        if planner == "soft":
            x = np.full((n, W.N_ACTIONS), -np.inf)
            np.put_along_axis(x, self._tk, q / temperature, 1)
            with np.errstate(divide="ignore"):
                x[:, look] = np.where(un, look_value / temperature - np.log(np.maximum(nu, 1))[:, None], -np.inf)
            x = np.exp(x - x.max(1, keepdims=True))
            row = x / x.sum(1, keepdims=True)
        else:
            best = q.argmax(1)
            take = (q[np.arange(n), best] >= tau) | (nu == 0)
            a = np.where(take, self._tk[np.arange(n), best], look[un.argmax(1)])
            row[np.arange(n), a] = 1.0
        return eps / W.N_ACTIONS + (1 - eps) * row

    def _looked(self, i):
        return {a[1] for a, _ in self.hist[i] if a[0] == "look"}

    def reach(self, rows: np.ndarray) -> np.ndarray:
        """P(history multiset | task) under a policy given by its choice rows."""
        if not hasattr(self, "_pv"):                       # predecessor arrays per length
            self._pv = []
            for sz in range(1, MAXLEN + 1):
                t = [(i, j, a) for i in self.by_size[sz] for j, a in self.pred[i]]
                self._pv.append(np.array(t, dtype=int).reshape(-1, 3))
        g = np.zeros(len(self.M))
        g[self.by_size[0]] = 1.0
        for t in self._pv:
            np.add.at(g, t[:, 0], g[t[:, 1]] * rows[t[:, 1], t[:, 2]])
        return g * self.Z

    def counts(self, rows: np.ndarray, N: float) -> tuple[np.ndarray, np.ndarray]:
        """(expected takes, expected successes) per summary and box in a round of N episodes."""
        r = self.reach(rows)
        C = np.zeros((len(self.kidx), W.K))
        S = np.zeros((len(self.kidx), W.K))
        t = np.take_along_axis(rows, self._tk, 1) * r[:, None] * N * P_TASK
        np.add.at(C, self.kap, t)
        np.add.at(S, self.kap, t * self.p)
        return C, S

    def locate(self, task: int, hist) -> tuple[int, int]:
        """(multiset index, summary index) of a concrete history."""
        oc, M = False, []
        for a, o in hist:
            M.append((a, o, oc))
            if a[0] == "take" and a[1] == 1 - task and o:
                oc = True
        M = tuple(sorted(M, key=_sortkey))
        i = self.idx[(task, M)]
        return i, int(self.kap[i])


def population_loop(lat: Lattice, planner: str, eps: float, N: float, rho: float = 0.0, A: float = 0.0,
                    start: float = 0.0, prior_shift: float | None = None, rounds: int = 10, freeze: bool = False,
                    tau: float = 0.5, temperature: float = 0.05) -> dict:
    """The loop of house_dynamics.run_config with the exact expected counts of the summary-key learner. Returns the
    predictions on every multiset after each round, and the expected counts per round."""
    q0 = lat.shifted(start)
    prior = q0 if prior_shift is None else lat.shifted(prior_shift)
    q, qs, Cs = q0, [q0], []
    Ck = Sk = 0.0
    for _ in range(rounds):
        rows = lat.rows(q0 if freeze else q, planner, eps, temperature, tau)
        C, S = lat.counts(rows, N)
        Cs.append(C)
        Ck, Sk = rho * Ck + C, rho * Sk + S
        c, s = Ck[lat.kap], Sk[lat.kap]
        with np.errstate(divide="ignore", invalid="ignore"):
            new = (s + A * prior) / (c + A)
        q = np.where(c + A > 0, new, q)
        qs.append(q)
    return {"q": qs, "counts": Cs}
