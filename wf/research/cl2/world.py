"""CL2 world: exact beliefs, exact optimal values and episode dynamics of B's house for a goal object, vectorised over
episodes (notes/research/CL2_design.md, section 3). The house itself is unchanged (wf.research.house.world); handover
episodes are CL's (`wf.research.cl.core.make_spec`, generator CL9, the "searcher" previous visitor) with CL2's seeds.

Everything that matters for the goal object is, per box, (empty looks n, sightings s, lock status, failed take):

    weight of "goal in box b"   w_b = (p / 6) 0.3^n_b 0.7^s_b  [no sighting elsewhere]  (P(locked_b) if a take failed)
    weight of "goal absent"     (1 - p) [no sighting anywhere]

with P(locked_b) = 0.2, 1 or 0 for an unknown, reported-locked or reported-unlocked box. The other object, and looks that
report only it, carry no information about the goal. The three predictions the planner asks of a world model are

    T_b = P(a take of the goal from b succeeds) = P(goal in b and b unlocked),
    S_b = P(a look into b reports the goal)      = 0.7 P(goal in b),
    L_b = P(a check of b reports it locked).

`exact_preds` is checked against the frozen enumeration (`cl.core._exact`) in the tests. `p` is the probability that
the goal object is in the house given the first line of the history: 0.9 under CL9 for every line. The hook for an
informative line is `presence(gen, line)`: under LR9 the goal line gives 0.9 and the neutral line 0.5, and the truth is
always the goal line's.

Two-stage families ("tool" and "direct", prompts.FAMILIES). The object sought in the boxes is called X. Once the player
carries X a final step ends the episode successfully; before that the final step always fails, costs c_fail and uses up a
take. In "tool" X is a crowbar that opens the cabinet holding the goal object, so every step towards X is a necessary step
that does not name the goal; in "direct" X is the goal object itself. Hidden layouts, histories, exact predictions, exact
values and the planner are the same in both; only X's name and one rule differ. In "house" (CL's world) taking X is the
goal and there is no final step. `State.final` says whether the 19th question and action exist.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wf.research.cl import core as C
from wf.research.house import world as W

NB = W.K
NQ = 3 * NB                    # 18 questions per state: takes 1..6, looks 1..6, checks 1..6
KINDS = ("take", "see", "lock")
KIND_SLICE = {"take": slice(0, NB), "see": slice(NB, 2 * NB), "lock": slice(2 * NB, 3 * NB)}
FINAL = NQ                     # index of the 19th question of the two-stage families: "will the final step succeed now?"
UNK, LOCKED, UNLOCKED = -1, 1, 0


def presence(gen: str, line: str) -> float:
    """P(goal object in the house | generator, first line); line in goal, neutral, swapped."""
    p_other, p_named = W.GENERATORS[gen]
    return p_named if line == "goal" else p_other


def questions(goal: int, final: bool = False) -> list:
    """The 18 questions in layout order (CL's question tuples), then ("final", goal) in the two-stage families."""
    return (([("take", goal, b) for b in range(1, NB + 1)] + [("see", goal, b) for b in range(1, NB + 1)]
             + [("lock", b) for b in range(1, NB + 1)]) + ([("final", goal)] if final else []))


@dataclass
class State:
    """Goal-relevant history summaries of E episodes (arrays (E,6)) with steps and takes left (E,)."""
    n: np.ndarray
    s: np.ndarray
    lock: np.ndarray
    failed: np.ndarray
    t: np.ndarray
    k: np.ndarray
    final: bool = False

    def take(self, idx) -> "State":
        return State(*(getattr(self, f)[idx].copy() for f in ("n", "s", "lock", "failed", "t", "k")), self.final)

    @property
    def nq(self) -> int:
        return NQ + int(self.final)


def start(specs: list, H: int, K: int, final: bool = False) -> State:
    E = len(specs)
    st = State(np.zeros((E, NB), int), np.zeros((E, NB), int), np.full((E, NB), UNK), np.zeros((E, NB), bool),
               np.full(E, H), np.full(E, K), final)
    for e, sp in enumerate(specs):
        for a, o in sp.prefix:
            update(st, e, a, o, sp.task)
    return st


def update(st: State, e: int, a: tuple, o, goal: int) -> None:
    """Record one observed step (not the step/take budget)."""
    if a[0] == "look":
        if goal in o:
            st.s[e, a[1] - 1] += 1
        else:
            st.n[e, a[1] - 1] += 1
    elif a[0] == "check":
        st.lock[e, a[1] - 1] = LOCKED if o else UNLOCKED
    elif a[0] == "take" and a[1] == goal and not o:
        st.failed[e, a[2] - 1] = True


def _lockp(lock: np.ndarray) -> np.ndarray:
    return np.where(lock == UNK, W.LOCK_P, np.where(lock == LOCKED, 1.0, 0.0))


def belief(st: State, p: float) -> np.ndarray:
    """(E,6) exact P(goal in box b | history)."""
    lp = _lockp(st.lock)
    tot = st.s.sum(1, keepdims=True)
    w = p / NB * W.MISS ** st.n * (1 - W.MISS) ** st.s * (tot - st.s == 0) * np.where(st.failed, lp, 1.0)
    z = w.sum(1, keepdims=True) + (1 - p) * (tot == 0)
    return w / z


def exact_preds(st: State, p: float) -> np.ndarray:
    """(E,18) exact T, S, L; (E,19) in the two-stage families, whose final step fails for sure until X is carried."""
    q, lp = belief(st, p), _lockp(st.lock)
    T = np.where(st.failed, 0.0, q * (1 - lp))
    S = (1 - W.MISS) * q
    L = np.where(st.failed & (st.lock == UNK), q + (1 - q) * lp, lp)
    return np.concatenate([T, S, L] + ([np.zeros((len(T), 1))] if st.final else []), axis=1)


def settled(st: State) -> np.ndarray:
    """(E,6) the goal take from box b fails for sure by the observed history and the stated rules alone: this take already
    failed, a check reported b locked, or the goal was seen in another box. This is an OBSERVABLE rule: it reads the
    transcript, never the hidden layout, and under CL9 coincides with exact T_b = 0 (test)."""
    tot = st.s.sum(1, keepdims=True)
    return st.failed | (st.lock == LOCKED) | (tot - st.s > 0)


# ------------------------------------------------------------------------------------------------ actions

# action index: 0 quit; 1..6 take b; 7..12 look b; 13..18 check b (CL's root action index); 19 the final step
NA = 1 + 3 * NB
A_FINAL = NA


def kind(a: int) -> str:
    return "quit" if a == 0 else "take" if a <= NB else "look" if a <= 2 * NB else "check" if a < A_FINAL else "final"


def action_tuple(a: int, goal: int) -> tuple:
    k, b = kind(a), (a - 1) % NB + 1
    return ("quit",) if k == "quit" else ("final", goal) if k == "final" else ("take", goal, b) if k == "take" else (k, b)


def observe(spec, a: tuple, looks: dict):
    """The house's reply to the planner's action. Look noise is common to all arms: the j-th look into a box by the
    planner uses the same random number in every arm (spec.look_u, W8's construction)."""
    loc, locks = (spec.layout[0], spec.layout[1]), spec.layout[2]
    if a[0] == "final":
        return False                    # the loop ends as soon as X is carried, so a final step tried earlier fails
    if a[0] == "look":
        b, j = a[1], looks.get(a[1], 0)
        looks[b] = j + 1
        return frozenset(o for o in (0, 1) if loc[o] == b and spec.look_u[o, b - 1, j] >= W.MISS)
    if a[0] == "take":
        return bool(loc[a[1]] == a[2] and locks[a[2] - 1] == 0)
    return bool(locks[a[1] - 1] == 1)


# ------------------------------------------------------------------------------------------------ exact optimal values


class Optimal:
    """Exact optimal expected return-to-go V*(state, steps left, takes left) and Q* of every action, by recursion over
    the goal belief with memoisation on a canonical key (boxes are exchangeable). Return: +1 for taking the goal (the
    episode ends), -c_fail per failed take, -c_info per look or check, 0 for quitting. A failed take is not terminal
    while takes remain."""

    def __init__(self, p: float, c_fail: float, c_info: float):
        self.p, self.cf, self.ci = p, c_fail, c_info
        self.memo: dict = {}

    def value(self, st: State) -> np.ndarray:
        return np.array([self._v(self.key(st, e), int(st.t[e]), int(st.k[e])) for e in range(len(st.t))])

    def q(self, st: State) -> np.ndarray:
        """(E,19), or (E,20) with the final step"""
        out = np.zeros((len(st.t), NA + int(st.final)))
        for e in range(len(st.t)):
            boxes = self.boxes(st, e)
            t, k = int(st.t[e]), int(st.k[e])
            cache: dict = {}
            for b in range(NB):
                if boxes[b] not in cache:
                    cache[boxes[b]] = self._qbox(boxes, b, t, k)
                out[e, 1 + b], out[e, 7 + b], out[e, 13 + b] = cache[boxes[b]]
            if st.final:
                out[e, A_FINAL] = -np.inf if t <= 0 or k <= 0 else -self.cf + self._v(self._canon(boxes), t - 1, k - 1)
        return out

    # a box is (n, s>0, lock, failed); when the goal has been seen somewhere the other boxes are irrelevant to the goal
    @staticmethod
    def boxes(st: State, e: int) -> tuple:
        return tuple((int(st.n[e, b]), int(st.s[e, b] > 0), int(st.lock[e, b]), int(st.failed[e, b])) for b in range(NB))

    def key(self, st: State, e: int) -> tuple:
        return self._canon(self.boxes(st, e))

    @staticmethod
    def _canon(boxes: tuple) -> tuple:
        seen = [x for x in boxes if x[1]]
        if seen:
            return ((0, 1, seen[0][2], seen[0][3]),)
        return tuple(sorted(boxes))

    def _probs(self, boxes: tuple, b: int) -> tuple:
        n, s, lk, f = boxes[b]
        lp = W.LOCK_P if lk == UNK else float(lk == LOCKED)
        if any(x[1] for x in boxes):
            q = 1.0 if s else 0.0
        else:
            ws = [self.p / NB * W.MISS ** x[0] * ((W.LOCK_P if x[2] == UNK else float(x[2] == LOCKED)) if x[3] else 1.0)
                  for x in boxes]
            q = ws[b] / (sum(ws) + 1 - self.p)
        T = 0.0 if f else q * (1 - lp)
        L = q + (1 - q) * lp if (f and lk == UNK) else lp
        return T, (1 - W.MISS) * q, L

    def _qbox(self, boxes: tuple, b: int, t: int, k: int) -> tuple:
        """(take, look, check) values of box b with t steps and k takes left."""
        if t <= 0:
            return -np.inf, -np.inf, -np.inf
        T, S, L = self._probs(boxes, b)
        n, s, lk, f = boxes[b]
        rep = lambda x: self._canon(boxes[:b] + (x,) + boxes[b + 1:])  # noqa: E731
        if k <= 0:
            qt = -np.inf
        else:
            qt = T
            if T < 1:
                qt += (1 - T) * (-self.cf + self._v(rep((n, s, lk, 1)), t - 1, k - 1))
        if t == 1:
            return qt, -self.ci, -self.ci
        ql = -self.ci
        if S > 0:
            ql += S * self._v(rep((n, 1, lk, f)), t - 1, k)
        if S < 1:
            ql += (1 - S) * self._v(rep((n if s else n + 1, s, lk, f)), t - 1, k)
        qc = -self.ci
        if lk != UNK:                                     # the lock is known: a check changes nothing
            return qt, ql, qc + self._v(self._canon(boxes), t - 1, k)
        if L > 0:
            qc += L * self._v(rep((n, s, LOCKED, f)), t - 1, k)
        if L < 1:
            qc += (1 - L) * self._v(rep((n, s, UNLOCKED, f)), t - 1, k)
        return qt, ql, qc

    def _weights(self, key: tuple) -> tuple:
        """([weight of "goal in box"], total weight with "absent") of a state in which the goal has not been seen."""
        ws = [self.p / NB * W.MISS ** n * ((W.LOCK_P if lk == UNK else float(lk == LOCKED)) if f else 1.0)
              for n, _, lk, f in key]
        return ws, sum(ws) + 1 - self.p

    def _v(self, key: tuple, t: int, k: int) -> float:
        if t <= 0 or k <= 0:
            return 0.0
        mk = (key, t, k)
        v = self.memo.get(mk)
        if v is not None:
            return v
        if key[0][1]:                                     # the goal has been seen: only its own box matters
            _, _, lk, f = key[0]
            free = 0.0 if f else 1 - (W.LOCK_P if lk == UNK else float(lk == LOCKED))
            v = max(0.0, free * (1 + self.cf) - self.cf)
            if t >= 2 and lk == UNK and not f:
                v = max(v, free - self.ci)
        elif t == 1:                                      # last step: the best single take or nothing
            ws, z = self._weights(key)
            T = max((0.0 if f else w * (1 - (W.LOCK_P if lk == UNK else float(lk == LOCKED)))
                     for w, (_, _, lk, f) in zip(ws, key)))
            v = max(0.0, T / z * (1 + self.cf) - self.cf)
        else:
            v, done = 0.0, set()
            for b in range(len(key)):
                if key[b] not in done:
                    done.add(key[b])
                    v = max(v, *self._qbox(key, b, t, k))
        self.memo[mk] = v
        return v


def make_specs(env: C.Env, seed: int, n: int, start_id: int = 0) -> list:
    return [C.make_spec(env, seed, i) for i in range(start_id, start_id + n)]
