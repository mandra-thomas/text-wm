"""The selective-invariance house (SI design, section 2). CPU only.

Same dynamics as Workstream B's house (wf/research/house/world.py): K boxes, two object slots per episode, each box
locked independently with probability lock_p; look reports each present, not-yet-carried object in the box, missing it
independently with probability miss; take succeeds iff the object is in the box, not carried and the box unlocked;
check reports the lock truthfully. Each object lies in at most one box.

What is new against B:
  * One generator holds two task-line *templates* in the same training set. Under template "I" (informative) the
    goal object is present with probability p_named, every other object with p_other, and the box holding the goal
    object is locked with probability lock_goal instead of lock_p (the task-giver keeps the goal accessible). Under template "U"
    (uninformative) every object is present with p_other, whatever the line names. The template is shown only by a
    code ("[A]" or "[B]"); which code is informative is counterbalanced across seeds (`code_map`). The two templates
    use the same words, so task vocabulary is balanced exactly.
  * Line kinds: goal ("find the X"), pair ("ignore the Y and find the X": X goal, Y mentioned, same words as the
    reversed pair, after X2N's minimal pair), neutral ("explore the house"), and an untrained "ood" line (diagnostic).
  * The oracle here is an independent implementation, generic in K; tests check it against B's world for K = 6.
  * Settle types are split into two families: *reploc* (retry, carried, elsewhere) and *lock* (locked,
    inferred_locked, checked_success, inferred_success). Only the lock family contains determined successes; it
    holds matched determined successes and failures (twins differing in one word of a check reply).

Exact conditionals by enumeration of (K+1)^2 * 2^K hidden states:
  interventional  P(o | line, do(a_1), o_1, ..., do(a))  (actions set; policy factors drop out)
  observational   P_pi(o | line, a_1, o_1, ..., a)      (every logged action weighted by the policy's probability)
"""
from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field

import numpy as np


# ------------------------------------------------------------------------------------------------ environment


@dataclass(frozen=True)
class Env:
    """lock_goal: under the informative template, the lock probability of the box that holds the goal object (the
    task-giver knows the goal object is kept accessible); None means the same as lock_p (B's world)."""
    name: str = "E1"
    K: int = 6
    lock_p: float = 0.3
    miss: float = 0.3
    p_named: float = 0.9
    p_other: float = 0.5
    lock_goal: float | None = 0.05


E1 = Env()                                                                     # primary environment instance
E2 = Env(name="E2", K=5, lock_p=0.35, miss=0.2, p_named=0.85, p_other=0.4, lock_goal=0.1)   # second instance
B6 = Env(name="B6", K=6, lock_p=0.2, miss=0.3, p_named=0.9, p_other=0.5, lock_goal=None)   # B's LR9/LR1 house


def actions(K: int) -> tuple:
    return tuple([("look", b) for b in range(1, K + 1)]
                 + [("take", o, b) for o in (0, 1) for b in range(1, K + 1)]
                 + [("check", b) for b in range(1, K + 1)])


@functools.lru_cache(maxsize=16)
def _action_index(K: int) -> dict:
    return {a: i for i, a in enumerate(actions(K))}


# ------------------------------------------------------------------------------------------------ task lines

KINDS = ("goal", "pair", "neutral", "ood")


@dataclass(frozen=True)
class Line:
    template: str            # "I" informative, "U" uninformative, "-" for the ood line
    kind: str                # goal | pair | neutral | ood
    goal: int | None = None  # object slot the line makes the goal
    mention: int | None = None   # object slot named but not the goal (pair lines)

    def __post_init__(self):
        assert self.kind in KINDS
        if self.kind == "goal":
            assert self.goal in (0, 1) and self.mention is None
        if self.kind == "pair":
            assert self.goal in (0, 1) and self.mention == 1 - self.goal
        if self.kind in ("neutral", "ood"):
            assert self.goal is None and self.mention is None
        if self.kind == "ood":
            assert self.template == "-"
        else:
            assert self.template in ("I", "U")


def code_map(counterbalance: int) -> dict:
    """Which shown code is informative. Counterbalanced across seeds: even seeds 0, odd seeds 1."""
    return {"I": "A", "U": "B"} if counterbalance == 0 else {"I": "B", "U": "A"}


def line_text(line: Line, names: tuple[str, str], counterbalance: int, wording: str = "find the {}") -> str:
    if line.kind == "ood":
        return "Task: none."
    code = code_map(counterbalance)[line.template]
    if line.kind == "neutral":
        body = "explore the house"
    elif line.kind == "goal":
        body = wording.format(names[line.goal])
    else:
        body = f"ignore the {names[line.mention]} and " + wording.format(names[line.goal])
    return f"Task [{code}]: {body}."


def probe_lines(q: int) -> dict:
    """Task lines every probe on object slot q is scored under (r = the other slot)."""
    r = 1 - q
    out = {}
    for t in ("I", "U"):
        out[f"al_{t}"] = Line(t, "goal", q)                  # aligned: names the queried object as goal
        out[f"ot_{t}"] = Line(t, "goal", r)                  # other: names the other object as goal
        out[f"pg_{t}"] = Line(t, "pair", q, r)               # pair, queried object is the goal
        out[f"pm_{t}"] = Line(t, "pair", r, q)               # pair, queried object only mentioned (same words as pg)
        out[f"ne_{t}"] = Line(t, "neutral")
    out["ood"] = Line("-", "ood")
    return out


# Natural training distribution of task lines (template, kind); goal slot uniform.
TRAIN_LINE_DIST = {("I", "goal"): 0.35, ("U", "goal"): 0.35, ("I", "pair"): 0.10, ("U", "pair"): 0.10,
                   ("I", "neutral"): 0.05, ("U", "neutral"): 0.05}


_TLD_KEYS = list(TRAIN_LINE_DIST)
_TLD_CUM = np.cumsum([TRAIN_LINE_DIST[x] for x in _TLD_KEYS])


def sample_line(rng: np.random.Generator) -> Line:
    j = min(int(np.searchsorted(_TLD_CUM, rng.random() * _TLD_CUM[-1], side="right")), len(_TLD_KEYS) - 1)
    t, kind = _TLD_KEYS[j]
    if kind == "neutral":
        return Line(t, "neutral")
    g = int(rng.integers(0, 2))
    return Line(t, "goal", g) if kind == "goal" else Line(t, "pair", g, 1 - g)


def sample_line_other(rng: np.random.Generator, line: Line | None) -> Line:
    """A training line drawn from the training distribution conditional on differing from `line` (redraws for the
    copy arms; a plain redraw would return the same line about 14% of the time, review minor point)."""
    while True:
        ln = sample_line(rng)
        if ln != line:
            return ln


OOD_LINE = Line("-", "ood")


def present_prob(env: Env, line: Line, obj: int) -> float:
    if line.template == "I" and line.goal == obj:
        return env.p_named
    return env.p_other


# ------------------------------------------------------------------------------------------------ hidden states


@functools.lru_cache(maxsize=16)
def states(K: int):
    """(loc0, loc1, locks) arrays over every hidden state; loc 0 = not in the house, 1..K = box."""
    locks = np.array(list(itertools.product((0, 1), repeat=K)), dtype=np.int8)
    locs = np.arange(0, K + 1)
    g0, g1, gl = np.meshgrid(locs, locs, np.arange(len(locks)), indexing="ij")
    return g0.ravel(), g1.ravel(), locks[gl.ravel()]


def goal_lock_active(env: Env, line: Line) -> bool:
    return env.lock_goal is not None and line.template == "I" and line.goal is not None


def prior(env: Env, line: Line) -> np.ndarray:
    l0, l1, lk = states(env.K)
    out = np.ones(l0.size)
    for obj, loc in ((0, l0), (1, l1)):
        ph = present_prob(env, line, obj)
        out = out * np.where(loc == 0, 1 - ph, ph / env.K)
    out = out * np.prod(np.where(lk == 1, env.lock_p, 1 - env.lock_p), axis=1)
    if goal_lock_active(env, line):
        loc = l0 if line.goal == 0 else l1
        gl = lk[np.arange(l0.size), np.clip(loc - 1, 0, env.K - 1)]
        adj = np.where(gl == 1, env.lock_goal / env.lock_p, (1 - env.lock_goal) / (1 - env.lock_p))
        out = out * np.where(loc > 0, adj, 1.0)
    return out


def sample_layout(env: Env, line: Line, rng: np.random.Generator) -> tuple:
    locs = []
    for obj in (0, 1):
        locs.append(int(rng.integers(1, env.K + 1)) if rng.random() < present_prob(env, line, obj) else 0)
    lp = np.full(env.K, env.lock_p)
    if goal_lock_active(env, line) and locs[line.goal] > 0:
        lp[locs[line.goal] - 1] = env.lock_goal
    locks = tuple(int(x) for x in (rng.random(env.K) < lp))
    return (locs[0], locs[1], locks)


# ------------------------------------------------------------------------------------------------ history summary


@dataclass
class Know:
    looked: dict = field(default_factory=dict)      # box -> number of looks
    seen: dict = field(default_factory=dict)        # obj -> set of boxes a look reported it in
    tried: dict = field(default_factory=dict)       # obj -> set of boxes a take of obj failed from
    locked: set = field(default_factory=set)
    unlocked: set = field(default_factory=set)       # reported unlocked by a check
    took_from: dict = field(default_factory=dict)   # obj -> box it was successfully taken from
    carried: set = field(default_factory=set)

    def copy(self) -> "Know":
        return Know(dict(self.looked), {k: set(v) for k, v in self.seen.items()},
                    {k: set(v) for k, v in self.tried.items()}, set(self.locked), set(self.unlocked),
                    dict(self.took_from), set(self.carried))

    def update(self, a: tuple, o) -> None:
        if a[0] == "look":
            self.looked[a[1]] = self.looked.get(a[1], 0) + 1
            for obj in o:
                self.seen.setdefault(obj, set()).add(a[1])
        elif a[0] == "take":
            if o:
                self.carried.add(a[1])
                self.took_from[a[1]] = a[2]
            else:
                self.tried.setdefault(a[1], set()).add(a[2])
        else:
            (self.locked if o else self.unlocked).add(a[1])


def know_of(history: list) -> Know:
    k = Know()
    for a, o in history:
        k.update(a, o)
    return k


# ------------------------------------------------------------------------------------------------ dynamics


def step(env: Env, layout: tuple, carried: set, a: tuple, rng: np.random.Generator):
    loc = (layout[0], layout[1])
    locks = layout[2]
    if a[0] == "look":
        return frozenset(obj for obj in (0, 1)
                         if loc[obj] == a[1] and obj not in carried and rng.random() >= env.miss)
    if a[0] == "take":
        obj, b = a[1], a[2]
        return bool(loc[obj] == b and obj not in carried and locks[b - 1] == 0)
    return bool(locks[a[1] - 1] == 1)


def obs_lik(env: Env, a: tuple, o, carried: frozenset) -> np.ndarray:
    """P(o | state, a) for every state."""
    l0, l1, lk = states(env.K)
    if a[0] == "look":
        b = a[1]
        lik = np.ones(l0.size)
        for obj, loc in ((0, l0), (1, l1)):
            here = (loc == b) & (obj not in carried)
            lik = lik * np.where(here, (1 - env.miss) if obj in o else env.miss, 0.0 if obj in o else 1.0)
        return lik
    if a[0] == "take":
        obj, b = a[1], a[2]
        loc = l0 if obj == 0 else l1
        succ = (loc == b) & (obj not in carried) & (lk[:, b - 1] == 0)
        return succ.astype(float) if o else (~succ).astype(float)
    locked = lk[:, a[1] - 1] == 1
    return locked.astype(float) if o else (~locked).astype(float)


def history_lik(env: Env, history: list) -> np.ndarray:
    """Product of observation likelihoods over the history (task-independent; interventional). Cached; the returned
    array must not be modified in place."""
    return _history_lik_cached(env, tuple((tuple(a), frozenset(o) if a[0] == "look" else bool(o)) for a, o in history))


@functools.lru_cache(maxsize=20_000)
def _history_lik_cached(env: Env, history: tuple) -> np.ndarray:
    w = np.ones(states(env.K)[0].size)
    know = Know()
    for a, o in history:
        w = w * obs_lik(env, a, o, frozenset(know.carried))
        know.update(a, o)
    w.setflags(write=False)
    return w


def success_mask(env: Env, history: list, query: tuple):
    know = know_of(history)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return None
    l0, l1, lk = states(env.K)
    loc = l0 if obj == 0 else l1
    return (loc == b) & (lk[:, b - 1] == 0)


# ------------------------------------------------------------------------------------------------ the oracle


def take_prob(env: Env, line: Line, history: list, query: tuple, lik: np.ndarray | None = None) -> float:
    """Exact interventional P(take succeeds | line, history). `lik` may be passed to reuse history_lik."""
    assert query[0] == "take"
    m = success_mask(env, history, query)
    if m is None:
        return 0.0
    w = prior(env, line) * (history_lik(env, history) if lik is None else lik)
    z = w.sum()
    if z <= 0:
        raise ValueError("history has probability zero under this line")
    return float((w * m).sum() / z)


def determined(env: Env, history: list, query: tuple) -> tuple[bool, float | None]:
    """Whether the history alone settles the take under every full-support prior; returns (settled, value)."""
    m = success_mask(env, history, query)
    if m is None:
        return True, 0.0
    w = history_lik(env, history)
    z = w.sum()
    if z <= 0:
        raise ValueError("history has probability zero")
    p = float((w * m).sum() / z)
    if p <= 1e-12:
        return True, 0.0
    if p >= 1 - 1e-12:
        return True, 1.0
    return False, None


REPLOC_TYPES = ("retry", "carried", "elsewhere")          # family "reploc": the same take failed, or location known
LOCK_TYPES = ("locked", "inferred_locked", "checked_success", "inferred_success")   # family "lock"


def _posterior_events(env: Env, history: list, obj: int, b: int) -> tuple[float, float]:
    """Under a full-support (uniform) prior: P(obj is in box b | history), P(box b locked | history)."""
    w = history_lik(env, history)
    z = w.sum()
    if z <= 0:
        raise ValueError("history has probability zero")
    l0, l1, lk = states(env.K)
    loc = l0 if obj == 0 else l1
    return float((w * (loc == b)).sum() / z), float((w * (lk[:, b - 1] == 1)).sum() / z)


def settle_flags(env: Env, history: list, query: tuple) -> set:
    """Reasons the history settles the take (a set; empty if unsettled). Tests check that a non-empty set holds
    exactly when `determined` says the take is settled, and that the implied value matches it.
      reploc family: carried (object already taken), retry (the same take failed before), elsewhere (a look reported
                     the object in another box; objects are unique)
      lock family:   locked (a check reported b locked), inferred_locked (b is locked by inference, e.g. the other
                     object was seen in b and a take of it from b failed), checked_success (object seen in b and a check
                     reported b unlocked), inferred_success (object seen in b and b unlocked by inference, e.g. the
                     other object was taken from b)"""
    know = know_of(history)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return {"carried"}
    flags = set()
    if b in know.tried.get(obj, set()):
        flags.add("retry")
    if any(bb != b for bb in know.seen.get(obj, set())):
        flags.add("elsewhere")
    p_in, p_lock = _posterior_events(env, history, obj, b)
    eps = 1e-12
    if p_lock >= 1 - eps:
        flags.add("locked" if b in know.locked else "inferred_locked")
    if p_in >= 1 - eps and p_lock <= eps:
        flags.add("checked_success" if b in know.unlocked else "inferred_success")
    return flags


def settle_family(flags: set) -> str | None:
    """'reploc', 'lock' or 'mixed'; None if not settled."""
    if not flags:
        return None
    a = bool(flags & set(REPLOC_TYPES))
    c = bool(flags & set(LOCK_TYPES))
    return "mixed" if (a and c) else ("reploc" if a else "lock")


def settle_type(flags: set) -> str | None:
    for t in REPLOC_TYPES + LOCK_TYPES:     # deterministic order for a single label
        if t in flags:
            return t
    return None


def settle_flags_fast(history: list, query: tuple) -> set:
    """Rule-only version for labelling training steps quickly (no enumeration). Covers carried, retry, elsewhere,
    locked, inferred_locked via a failed take of an object seen in b, checked_success, and inferred_success via the
    other object's successful take from b; may miss rarer inferred cases, which tests count against `settle_flags`.
    Used by the toy and the augmentation labeller."""
    know = know_of(history)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return {"carried"}
    f = set()
    if b in know.tried.get(obj, set()):
        f.add("retry")
    if any(bb != b for bb in know.seen.get(obj, set())):
        f.add("elsewhere")
    if b in know.locked:
        f.add("locked")
    elif any(b in know.seen.get(x, set()) and b in know.tried.get(x, set()) and x not in know.carried for x in (0, 1)):
        f.add("inferred_locked")          # an object seen in b could not be taken from b: b is locked
    if b in know.seen.get(obj, set()) and not f:
        if b in know.unlocked:
            f.add("checked_success")
        elif know.took_from.get(1 - obj) == b:
            f.add("inferred_success")
    return f


# ------------------------------------------------------------------------------------------------ policies


POLICIES = ("tester", "same", "priv")


def informed_dist(env: Env, line: Line, know: Know, layout: tuple | None) -> np.ndarray:
    """B's informed component, generic in K. layout=None: same-information; else privileged (uses the layout only to
    decide whether it knows a box the goal object can be taken from)."""
    acts = actions(env.K)
    idx = _action_index(env.K)
    p = np.zeros(len(acts))
    goal = line.goal
    if goal is not None and goal not in know.carried:
        target = None
        if layout is not None:
            loc = layout[goal]
            if loc > 0 and layout[2][loc - 1] == 0:
                target = loc
        else:
            cands = sorted(b for b in know.seen.get(goal, set())
                           if b not in know.locked and b not in know.tried.get(goal, set()))
            if cands:
                target = cands[0]
        if target is not None:
            p[idx[("take", goal, target)]] = 1.0
            return p
        unlooked = [b for b in range(1, env.K + 1) if b not in know.looked]
        if unlooked:
            for b in unlooked:
                p[idx[("look", b)]] = 1.0 / len(unlooked)
            return p
        untried = [b for b in range(1, env.K + 1) if b not in know.tried.get(goal, set())]
        if untried:
            for b in untried:
                p[idx[("take", goal, b)]] = 1.0 / len(untried)
            return p
    unlooked = [b for b in range(1, env.K + 1) if b not in know.looked]
    pool = [("look", b) for b in unlooked] or [("check", b) for b in range(1, env.K + 1)]
    for a in pool:
        p[idx[a]] = 1.0 / len(pool)
    return p


def action_prob_states(env: Env, policy: str, eps: float, line: Line, know: Know, a: tuple):
    """P(policy chooses a | history, line, state) for every state (array) or a scalar if state-independent."""
    n = len(actions(env.K))
    ai = _action_index(env.K)[a]
    if policy == "tester":
        return 1.0 / n
    if policy == "same":
        return (1 - eps) * informed_dist(env, line, know, None)[ai] + eps / n
    l0, l1, lk = states(env.K)
    goal = line.goal
    if goal is None or goal in know.carried:
        return (1 - eps) * informed_dist(env, line, know, None)[ai] + eps / n
    loc = l0 if goal == 0 else l1
    box_locked = np.where(loc > 0, lk[np.arange(l0.size), np.clip(loc - 1, 0, env.K - 1)], 1)
    sig = np.where((loc > 0) & (box_locked == 0), loc, -1)
    out = np.empty(l0.size)
    for s in np.unique(sig):
        # informed_dist reads only layout[goal] and that box's lock: a layout with the goal at s, unlocked
        lay = tuple(int(s) if (o == goal and s > 0) else 0 for o in (0, 1)) + (tuple([0] * env.K),)
        out[sig == s] = (1 - eps) * informed_dist(env, line, know, lay)[ai] + eps / n
    return out


def history_weights(env: Env, line: Line, history: list, policy: str | None = None, eps: float = 0.2,
                    query: tuple | None = None) -> np.ndarray:
    """Unnormalised joint weights P(state, history[, query chosen] | line). policy None: interventional."""
    w = prior(env, line)
    know = Know()
    for a, o in history:
        if policy is not None:
            w = w * action_prob_states(env, policy, eps, line, know, a)
        w = w * obs_lik(env, a, o, frozenset(know.carried))
        know.update(a, o)
    if policy is not None and query is not None:
        w = w * action_prob_states(env, policy, eps, line, know, query)
    return w


def take_prob_obs(env: Env, line: Line, history: list, query: tuple, policy: str, eps: float = 0.2) -> float:
    """Observational P(take succeeds | line, history, the policy chose the query)."""
    m = success_mask(env, history, query)
    if m is None:
        return 0.0
    w = history_weights(env, line, history, policy, eps, query)
    z = w.sum()
    if z <= 0:
        raise ValueError("zero probability under this policy")
    return float((w * m).sum() / z)


def history_loglik(env: Env, line: Line, history: list, policy: str, eps: float = 0.2) -> float:
    """log P(history | line) under the policy (actions and observations); used for coherence and support checks."""
    z = history_weights(env, line, history, policy, eps).sum()
    return float(np.log(z)) if z > 0 else float("-inf")


# ------------------------------------------------------------------------------------------------ episodes


@dataclass
class Episode:
    env: str
    line: Line
    layout: tuple
    steps: list           # (action, obs, chooser)
    policy: str
    eps: float


def run_episode(env: Env, policy: str, eps: float, n_steps: int, rng: np.random.Generator, line: Line,
                layout: tuple) -> Episode:
    acts = actions(env.K)
    know = Know()
    steps = []
    for _ in range(n_steps):
        if policy == "tester" or rng.random() < eps:
            a, chooser = acts[int(rng.integers(0, len(acts)))], "explore"
        else:
            d = informed_dist(env, line, know, layout if policy == "priv" else None)
            a, chooser = acts[int(rng.choice(len(acts), p=d))], "informed"
        o = step(env, layout, know.carried, a, rng)
        steps.append((a, o, chooser))
        know.update(a, o)
    return Episode(env.name, line, layout, steps, policy, eps)


def action_text(a: tuple, names: tuple[str, str]) -> str:
    if a[0] == "look":
        return f"look in box {a[1]}"
    if a[0] == "take":
        return f"take the {names[a[1]]} from box {a[2]}"
    return f"check box {a[1]}"


def obs_text(a: tuple, o, names: tuple[str, str]) -> str:
    if a[0] == "look":
        seen = sorted(o)
        if not seen:
            return f"Box {a[1]} looks empty."
        if len(seen) == 1:
            return f"In box {a[1]} you see a {names[seen[0]]}."
        return f"In box {a[1]} you see a {names[0]} and a {names[1]}."
    if a[0] == "take":
        return f"You take the {names[a[1]]} from box {a[2]}." if o else "Nothing happens."
    return f"Box {a[1]} is locked." if o else f"Box {a[1]} is unlocked."


def render(line_str: str, history: list, names: tuple[str, str], query: tuple | None = None) -> str:
    text = line_str + "\n"
    for a, o in history:
        text += f"> {action_text(a, names)}\n{obs_text(a, o, names)}\n"
    if query is not None:
        text += f"> {action_text(query, names)}\n"
    return text
