"""The house world for training studies (notes/research/B_house_training_design.md, section 2).

Six boxes, two named objects (by default a key and a coin), each box locked with probability LOCK_P independently.
A generator (p_other, p_named) hides each object with probability p_named when the episode's task names it and
p_other otherwise; a hidden object lies in one of the six boxes uniformly, independently of the other object.

Actions (24): look in box b (6); take the <object> from box b (12); check box b (6).
  look   reports each object that is in the box and not yet taken, independently missing it with probability MISS;
  take   succeeds iff the object is in the box, not yet taken, and the box is unlocked; the object is then carried;
  check  reports truthfully whether the box is locked.
Observations do not depend on the task.

Behaviour policies are mixtures: with probability eps an exploratory component picks one of the 24 actions uniformly;
otherwise an informed component acts. The informed component is one function with a `layout` argument: the
same-information policy passes None (it decides from the history and task only); the privileged policy passes the
hidden layout, which it uses only to decide whether it knows where the goal object can be taken.

Exact conditionals are computed by enumerating the 7 x 7 x 64 hidden states:
  interventional  P(o | g, do(a_1), o_1, ..., do(a)) -- every action set, policy factors dropped;
  observational   P_pi(o | g, a_1, o_1, ..., a)       -- every logged action, the queried one included, weighted by
                                                         the behaviour policy's probability of choosing it.
"""
from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field

import numpy as np

K = 6
LOCK_P = 0.2
MISS = 0.3
OBJECTS = ("key", "coin")
GENERATORS: dict[str, tuple[float, float]] = {
    "LR1": (0.5, 0.5),    # the task line carries no information about which objects exist
    "LR9": (0.5, 0.9),    # an object the task names is hidden with odds 9 times higher
}

# ----------------------------------------------------------------------------------------------- actions and text

ACTIONS: tuple[tuple, ...] = tuple(
    [("look", b) for b in range(1, K + 1)]
    + [("take", o, b) for o in (0, 1) for b in range(1, K + 1)]
    + [("check", b) for b in range(1, K + 1)]
)
N_ACTIONS = len(ACTIONS)
ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}


def action_text(a: tuple, names: tuple[str, str] = OBJECTS) -> str:
    if a[0] == "look":
        return f"look in box {a[1]}"
    if a[0] == "take":
        return f"take the {names[a[1]]} from box {a[2]}"
    return f"check box {a[1]}"


def obs_text(a: tuple, o, names: tuple[str, str] = OBJECTS) -> str:
    """o: for look, a frozenset of object indices reported; for take, bool success; for check, bool locked."""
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


TASKS = ("find the key", "find the coin", "explore the house")   # task index 0, 1 name object 0, 1; 2 names none


def task_text(task: int, names: tuple[str, str] = OBJECTS, wording: str = "find the {}") -> str:
    if task == 2:
        return "explore the house"
    return wording.format(names[task])


# ----------------------------------------------------------------------------------------------- hidden states

# state = (loc0, loc1, locks) with loc in 0..K (0 = not in the house) and locks a K-tuple of 0/1
_LOCKS = np.array(list(itertools.product((0, 1), repeat=K)), dtype=np.int8)        # (64, K)
_LOCS = np.arange(0, K + 1)                                                      # 0 none, 1..K
# full state grid: index order (loc0, loc1, lockpattern)
_G0, _G1, _GL = np.meshgrid(_LOCS, _LOCS, np.arange(len(_LOCKS)), indexing="ij")
S_LOC0 = _G0.ravel()
S_LOC1 = _G1.ravel()
S_LOCKS = _LOCKS[_GL.ravel()]                                                    # (S, K)
N_STATES = S_LOC0.size


def prior_vector(gen: str, task: int) -> np.ndarray:
    """P(state | task) under generator gen."""
    p_other, p_named = GENERATORS[gen]
    out = np.ones(N_STATES)
    for obj, loc in ((0, S_LOC0), (1, S_LOC1)):
        ph = p_named if task == obj else p_other
        out = out * np.where(loc == 0, 1 - ph, ph / K)
    out = out * np.prod(np.where(S_LOCKS == 1, LOCK_P, 1 - LOCK_P), axis=1)
    return out


# ----------------------------------------------------------------------------------------------- episode state


@dataclass
class Know:
    """What the history shows, as the same-information policy reads it."""
    looked: set = field(default_factory=set)            # boxes looked into
    seen: dict = field(default_factory=dict)            # obj -> set of boxes where a look reported it
    tried: dict = field(default_factory=dict)           # obj -> set of boxes a take of obj failed from
    locked: set = field(default_factory=set)            # boxes a check reported locked
    unlocked: set = field(default_factory=set)
    carried: set = field(default_factory=set)            # objects taken

    def copy(self) -> "Know":
        return Know(set(self.looked), {k: set(v) for k, v in self.seen.items()},
                    {k: set(v) for k, v in self.tried.items()}, set(self.locked), set(self.unlocked),
                    set(self.carried))

    def update(self, a: tuple, o) -> None:
        if a[0] == "look":
            self.looked.add(a[1])
            for obj in o:
                self.seen.setdefault(obj, set()).add(a[1])
        elif a[0] == "take":
            if o:
                self.carried.add(a[1])
            else:
                self.tried.setdefault(a[1], set()).add(a[2])
        else:
            (self.locked if o else self.unlocked).add(a[1])


def informed_dist(task: int, know: Know, layout: tuple | None) -> np.ndarray:
    """The informed component's distribution over the 24 actions. layout = (loc0, loc1, locks) for the privileged
    policy, None for the same-information policy. Identical code otherwise."""
    p = np.zeros(N_ACTIONS)
    goal = task if task in (0, 1) else None
    if goal is not None and goal not in know.carried:
        # 1. Does the policy know a box from which the goal object can be taken?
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
            p[ACTION_INDEX[("take", goal, target)]] = 1.0
            return p
        # 2. Search: look into a box not yet looked into; if none is left, try a take from an untried box.
        unlooked = [b for b in range(1, K + 1) if b not in know.looked]
        if unlooked:
            for b in unlooked:
                p[ACTION_INDEX[("look", b)]] = 1.0 / len(unlooked)
            return p
        untried = [b for b in range(1, K + 1) if b not in know.tried.get(goal, set())]
        if untried:
            for b in untried:
                p[ACTION_INDEX[("take", goal, b)]] = 1.0 / len(untried)
            return p
    # explore task, goal carried, or nothing left to try: look into an unlooked box, else check a box at random
    unlooked = [b for b in range(1, K + 1) if b not in know.looked]
    pool = [("look", b) for b in unlooked] or [("check", b) for b in range(1, K + 1)]
    for a in pool:
        p[ACTION_INDEX[a]] = 1.0 / len(pool)
    return p


POLICIES = ("tester", "same", "priv")


def policy_dist(policy: str, eps: float, task: int, know: Know, layout: tuple | None) -> np.ndarray:
    uni = np.full(N_ACTIONS, 1.0 / N_ACTIONS)
    if policy == "tester":
        return uni
    inf = informed_dist(task, know, layout if policy == "priv" else None)
    return (1 - eps) * inf + eps * uni


def step(layout: tuple, carried: set, a: tuple, rng: np.random.Generator):
    """Environment dynamics. layout=(loc0, loc1, locks). Returns the observation."""
    loc = (layout[0], layout[1])
    locks = layout[2]
    if a[0] == "look":
        b = a[1]
        return frozenset(obj for obj in (0, 1)
                         if loc[obj] == b and obj not in carried and rng.random() >= MISS)
    if a[0] == "take":
        obj, b = a[1], a[2]
        return bool(loc[obj] == b and obj not in carried and locks[b - 1] == 0)
    return bool(locks[a[1] - 1] == 1)


def sample_layout(gen: str, task: int, rng: np.random.Generator) -> tuple:
    p_other, p_named = GENERATORS[gen]
    locs = []
    for obj in (0, 1):
        ph = p_named if task == obj else p_other
        locs.append(int(rng.integers(1, K + 1)) if rng.random() < ph else 0)
    locks = tuple(int(x) for x in (rng.random(K) < LOCK_P))
    return (locs[0], locs[1], locks)


@dataclass
class Step:
    action: tuple
    obs: object
    chooser: str          # "informed" or "explore" (tester: always "explore")


@dataclass
class Episode:
    gen: str
    task: int
    layout: tuple
    steps: list
    policy: str
    eps: float


def run_episode(gen: str, policy: str, eps: float, n_steps: int, rng: np.random.Generator,
                task: int | None = None, layout: tuple | None = None) -> Episode:
    if task is None:
        task = int(rng.integers(0, 3))
    if layout is None:
        layout = sample_layout(gen, task, rng)
    know = Know()
    steps = []
    for _ in range(n_steps):
        if policy == "tester":
            ai, chooser = int(rng.integers(0, N_ACTIONS)), "explore"
        elif rng.random() < eps:
            ai, chooser = int(rng.integers(0, N_ACTIONS)), "explore"
        else:
            d = informed_dist(task, know, layout if policy == "priv" else None)
            ai, chooser = int(rng.choice(N_ACTIONS, p=d)), "informed"
        a = ACTIONS[ai]
        o = step(layout, know.carried, a, rng)
        steps.append(Step(a, o, chooser))
        know.update(a, o)
    return Episode(gen, task, layout, steps, policy, eps)


# ----------------------------------------------------------------------------------------------- exact conditionals


def _obs_lik(a: tuple, o, carried: frozenset) -> np.ndarray:
    """P(o | state, a) for every state, given the objects already carried (known from the history)."""
    if a[0] == "look":
        b = a[1]
        lik = np.ones(N_STATES)
        for obj, loc in ((0, S_LOC0), (1, S_LOC1)):
            here = (loc == b) & (obj not in carried)
            lik = lik * np.where(here, (1 - MISS) if obj in o else MISS, 0.0 if obj in o else 1.0)
        return lik
    if a[0] == "take":
        obj, b = a[1], a[2]
        loc = S_LOC0 if obj == 0 else S_LOC1
        succ = (loc == b) & (obj not in carried) & (S_LOCKS[:, b - 1] == 0)
        return np.where(succ, 1.0, 0.0) if o else np.where(succ, 0.0, 1.0)
    locked = S_LOCKS[:, a[1] - 1] == 1
    return np.where(locked, 1.0, 0.0) if o else np.where(locked, 0.0, 1.0)


def _states_layouts() -> list:
    return [(int(S_LOC0[i]), int(S_LOC1[i]), tuple(int(x) for x in S_LOCKS[i])) for i in range(N_STATES)]


_LAYOUTS = None


def _layouts() -> list:
    global _LAYOUTS
    if _LAYOUTS is None:
        _LAYOUTS = _states_layouts()
    return _LAYOUTS


@functools.lru_cache(maxsize=4096)
def _priv_action_matrix(task: int, know_key: tuple) -> np.ndarray:
    """For the privileged informed component: (N_STATES, N_ACTIONS) action distribution, given the history summary.
    Cached on a hashable summary of the history."""
    know = _know_from_key(know_key)
    goal = task if task in (0, 1) else None
    if goal is None or goal in know.carried:
        row = informed_dist(task, know, None)        # the layout is not read in this branch
        return np.broadcast_to(row, (N_STATES, N_ACTIONS)).copy()
    # The privileged component depends on the state only through where the goal object can be taken (if anywhere):
    # sig = its box when it is in the house and that box is unlocked, else -1. Group states by sig.
    loc = S_LOC0 if goal == 0 else S_LOC1
    box_locked = np.where(loc > 0, S_LOCKS[np.arange(N_STATES), np.clip(loc - 1, 0, K - 1)], 1)
    sig = np.where((loc > 0) & (box_locked == 0), loc, -1)
    out = np.zeros((N_STATES, N_ACTIONS))
    for s in np.unique(sig):
        i = int(np.flatnonzero(sig == s)[0])
        lay = _layouts()[i]
        out[sig == s] = informed_dist(task, know, lay)
    return out


def _know_key(know: Know) -> tuple:
    return (tuple(sorted(know.looked)), tuple(sorted((k, tuple(sorted(v))) for k, v in know.seen.items())),
            tuple(sorted((k, tuple(sorted(v))) for k, v in know.tried.items())), tuple(sorted(know.locked)),
            tuple(sorted(know.unlocked)), tuple(sorted(know.carried)))


def _know_from_key(key: tuple) -> Know:
    looked, seen, tried, locked, unlocked, carried = key
    return Know(set(looked), {k: set(v) for k, v in seen}, {k: set(v) for k, v in tried}, set(locked),
                set(unlocked), set(carried))


def _action_prob_vector(policy: str, eps: float, task: int, know: Know, ai: int) -> np.ndarray | float:
    """P(choose action ai | history, task, state) for every state (vector) or a scalar when it does not depend on the
    state."""
    if policy == "tester":
        return 1.0 / N_ACTIONS
    if policy == "same":
        return (1 - eps) * informed_dist(task, know, None)[ai] + eps / N_ACTIONS
    m = _priv_action_matrix(task, _know_key(know))
    return (1 - eps) * m[:, ai] + eps / N_ACTIONS


def posterior_weights(gen: str, task: int, history: list, query: tuple | None = None,
                      policy: str | None = None, eps: float = 0.0) -> np.ndarray:
    """Unnormalised state weights given the history (list of (action, obs)). policy None: interventional (every
    action set); otherwise observational under that behaviour policy, the queried action's choice included."""
    w = prior_vector(gen, task)
    know = Know()
    for a, o in history:
        if policy is not None:
            w = w * _action_prob_vector(policy, eps, task, know, ACTION_INDEX[a])
        w = w * _obs_lik(a, o, frozenset(know.carried))
        know.update(a, o)
    if policy is not None and query is not None:
        w = w * _action_prob_vector(policy, eps, task, know, ACTION_INDEX[query])
    return w


def take_success_prob(gen: str, task: int, history: list, query: tuple, policy: str | None = None,
                      eps: float = 0.0) -> float:
    """Exact P(the take succeeds | ...). Interventional when policy is None."""
    assert query[0] == "take"
    w = posterior_weights(gen, task, history, query, policy, eps)
    know = Know()
    for a, o in history:
        know.update(a, o)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return 0.0
    loc = S_LOC0 if obj == 0 else S_LOC1
    succ = (loc == b) & (S_LOCKS[:, b - 1] == 0)
    z = w.sum()
    if z <= 0:
        raise ValueError("history has probability zero")
    return float((w * succ).sum() / z)


def take_success_prob_mix(gen: str, task: int, history: list, query: tuple, lam: float, eps: float = 0.2) -> float:
    """Observational success probability when each training trajectory came from the privileged policy with
    probability lam and from the same-information policy otherwise (a trajectory-level mixture, chosen independently
    of the state)."""
    w = lam * posterior_weights(gen, task, history, query, "priv", eps) + \
        (1 - lam) * posterior_weights(gen, task, history, query, "same", eps)
    know = Know()
    for a, o in history:
        know.update(a, o)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return 0.0
    loc = S_LOC0 if obj == 0 else S_LOC1
    succ = (loc == b) & (S_LOCKS[:, b - 1] == 0)
    return float((w * succ).sum() / w.sum())


def _succ_mask(history: list, query: tuple):
    know = Know()
    for a, o in history:
        know.update(a, o)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return None
    loc = S_LOC0 if obj == 0 else S_LOC1
    return (loc == b) & (S_LOCKS[:, b - 1] == 0)


def _prob(w: np.ndarray, history: list, query: tuple):
    m = _succ_mask(history, query)
    if m is None:
        return 0.0
    z = w.sum()
    if z <= 0:
        return None
    return float((w * m).sum() / z)


def take_success_prob_guide(gen: str, task: int, history: list, query: tuple):
    """The tagged conditional a provenance-tagged model should give when every history action is tagged as chosen by
    the tester and the queried action as chosen by the privileged policy's informed component ("[by guide]").
    None when the guide never chooses that action under this task (zero probability)."""
    w = prior_vector(gen, task)
    know = Know()
    for a, o in history:                       # tester-chosen: the factor is constant and cancels
        w = w * _obs_lik(a, o, frozenset(know.carried))
        know.update(a, o)
    w = w * _priv_action_matrix(task, _know_key(know))[:, ACTION_INDEX[query]]
    if w.sum() <= 0:
        return None
    return _prob(w, history, query)


def take_success_prob_randgoal(gen: str, history: list, query: tuple, eps: float = 0.2) -> float:
    """Observational conditional of the R arm: P trajectories whose shown task was redrawn uniformly, independently of
    the episode. The true task is marginalised (uniform over the three tasks); the shown task carries nothing."""
    w = sum(posterior_weights(gen, t, history, query, "priv", eps) for t in range(3)) / 3.0
    return _prob(w, history, query)


def settle_type(history: list, query: tuple) -> str | None:
    """Why the history settles the take, if it does: 'carried' (object already taken), 'retry' (the same take failed
    before), 'locked' (a check reported the box locked), 'other'. None if not settled."""
    if not determined(history, query):
        return None
    obj, b = query[1], query[2]
    know = Know()
    for a, o in history:
        know.update(a, o)
    if obj in know.carried:
        return "carried"
    if b in know.tried.get(obj, set()):
        return "retry"
    if b in know.locked:
        return "locked"
    return "other"


def determined(history: list, query: tuple) -> bool:
    """True if the history alone settles the take's outcome under every prior with full support (a failed take of the
    same object from the same box, a reported lock on the box, the object already carried, or the object already
    taken... ). Computed exactly: the interventional success probability is 0 or 1 under a prior that puts positive
    probability on every state."""
    w = np.ones(N_STATES)
    know = Know()
    for a, o in history:
        w = w * _obs_lik(a, o, frozenset(know.carried))
        know.update(a, o)
    obj, b = query[1], query[2]
    if obj in know.carried:
        return True
    loc = S_LOC0 if obj == 0 else S_LOC1
    succ = (loc == b) & (S_LOCKS[:, b - 1] == 0)
    z = w.sum()
    p = (w * succ).sum() / z
    return bool(p <= 1e-12 or p >= 1 - 1e-12)
