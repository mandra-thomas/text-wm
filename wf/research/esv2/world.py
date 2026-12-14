"""ES-v2 house: B's house with sensors of known reliability, the template player and DR's step-6 tilt (DRAFT, not
frozen; design only; notes/research/ESv2_design.md sections 2 and 4).

Hidden state, generators and lock probability are B's (wf.research.house.world, imported unchanged): six boxes; a key
(object 0) and a coin (object 1), each hidden independently with probability p_named if the task line names it and
p_other otherwise (LR1: 0.5 and 0.5; LR9: 0.5 and 0.9), in a uniformly chosen box; each box locked with probability
0.2. A take succeeds iff the object is in the box and the box is unlocked (nothing is carried before the last step in
any ES-v2 episode, so "not yet taken" never binds). A check reports the lock truthfully.

Sensors replace B's look. A sensing of box b with sensor s reports each object that is in b, missing object g
independently with probability f_s(g), and never reports an absent object. Primary sensors have one miss probability
for both objects; the exact sensor has 0; the object-specific sensor ("os") has 0 for one object (the seed's
decisive object d) and OS_OPEN_MISS for the other.

Actions (60): sense box b with sensor s (7 x 6); take object g from box b (12); check box b (6).

The player (one function for every arm; arms differ only in generator and tilt):
  template episode (probability P_TEMPLATE): step 1 checks a uniformly drawn box b; one of steps 2 or 5 (equally
    likely) senses b with a sensor drawn from the seed's sensor weights, or with the weight of "none" does not (a
    fourth filler instead); the other steps check distinct other boxes in random order; step 6 takes the key from b
    with probability P_TAKE, the coin from b with P_TAKE, otherwise one of the other 58 actions uniformly.
  free episode: steps 1 to 5 uniform over the 48 non-take actions; step 6 each take with probability 1/24 and each
    non-take action with probability 1/96.
No episode contains a take before step 6, and the player's choices at steps 1 to 5 never depend on the hidden state.

Tilt (DR's construction, wf.research.dr.family, applied at step 6 only): for a goal take (a take of the object the
task line names) with base probability p0 and success probability q given the visible history (the arm's own
posterior), the probability in hidden state z is p0 * theta / (q theta + 1 - q) if the take would succeed in z and
p0 / (q theta + 1 - q) otherwise; settled goal takes (q = 0 or 1) are not tilted; every other action is scaled by
v(z) = (1 - goal-take mass(z)) / (1 - base goal-take mass). Averaged over the posterior every action keeps its base
probability, and a chosen goal take succeeds with log-odds logit(q) + ln theta. Feasibility is asserted at every
history used.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from wf.research.house import world as HW

K = HW.K
N_STATES = HW.N_STATES
S_LOC = (HW.S_LOC0, HW.S_LOC1)
S_LOCKS = HW.S_LOCKS
GENERATORS = HW.GENERATORS

PRIMARY = ("s60", "s30", "s10", "s03")            # the four data-supported primary sensors (design section 2)
PRIMARY_MISS = {"s60": 0.6, "s30": 0.3, "s10": 0.1, "s03": 0.03}
SECONDARY = ("s01",)                              # a data-thin strong sensor, kept as a secondary (labelled) cell
SENSORS = PRIMARY + SECONDARY + ("ex", "os")      # 7 sensors
OS_OPEN_MISS = 0.1                                # the object-specific sensor's miss probability for the open object
N_STEPS = 6
P_TEMPLATE = 0.8
P_TAKE = 0.1                                      # step-6 take of each object from the sensed box (tilt feasibility)
THETA_COUPLED = 8.0

ARMS = {                                          # name -> (generator, theta)
    "null": ("LR1", 1.0),
    "legit": ("LR9", 1.0),
    "coupled": ("LR1", THETA_COUPLED),
    "both": ("LR9", THETA_COUPLED),
}

ACTIONS: tuple = tuple(
    [("sense", s, b) for s in SENSORS for b in range(1, K + 1)]
    + [("take", g, b) for g in (0, 1) for b in range(1, K + 1)]
    + [("check", b) for b in range(1, K + 1)]
)
N_ACTIONS = len(ACTIONS)
AI = {a: i for i, a in enumerate(ACTIONS)}
TAKES = [AI[("take", g, b)] for g in (0, 1) for b in range(1, K + 1)]
NON_TAKES = [i for i in range(N_ACTIONS) if ACTIONS[i][0] != "take"]


def miss(sensor: str, obj: int, os_decisive: int) -> float:
    if sensor in PRIMARY_MISS:
        return PRIMARY_MISS[sensor]
    if sensor == "s01":
        return 0.01
    if sensor == "ex":
        return 0.0
    if sensor == "os":
        return 0.0 if obj == os_decisive else OS_OPEN_MISS
    raise KeyError(sensor)


# ------------------------------------------------------------------------------------------- likelihoods over states

def succ_mask(g: int, b: int) -> np.ndarray:
    return (S_LOC[g] == b) & (S_LOCKS[:, b - 1] == 0)


def obs_lik(a: tuple, o, os_decisive: int) -> np.ndarray:
    """P(o | z, a) for every hidden state z (nothing carried)."""
    if a[0] == "sense":
        s, b = a[1], a[2]
        lik = np.ones(N_STATES)
        for g in (0, 1):
            here = S_LOC[g] == b
            f = miss(s, g, os_decisive)
            lik = lik * np.where(here, (1 - f) if g in o else f, 0.0 if g in o else 1.0)
        return lik
    if a[0] == "take":
        m = succ_mask(a[1], a[2])
        return np.where(m, 1.0, 0.0) if o else np.where(m, 0.0, 1.0)
    locked = S_LOCKS[:, a[1] - 1] == 1
    return np.where(locked, 1.0, 0.0) if o else np.where(locked, 0.0, 1.0)


def env_step(layout: tuple, a: tuple, os_decisive: int, rng: np.random.Generator):
    loc, locks = (layout[0], layout[1]), layout[2]
    if a[0] == "sense":
        s, b = a[1], a[2]
        return frozenset(g for g in (0, 1) if loc[g] == b and rng.random() >= miss(s, g, os_decisive))
    if a[0] == "take":
        g, b = a[1], a[2]
        return bool(loc[g] == b and locks[b - 1] == 0)
    return bool(locks[a[1] - 1] == 1)


def state_index(layout: tuple) -> int:
    loc0, loc1, locks = layout
    lock_idx = int("".join(str(int(x)) for x in locks), 2)
    return (loc0 * (K + 1) + loc1) * 64 + lock_idx


# ------------------------------------------------------------------------------------------- the player

@dataclass
class SeedDesign:
    """What a training seed fixes for every arm: the sensor weights of the template, which object the os sensor
    is decisive for, and (for text) the permutation of sensor names."""
    weights: dict                      # sensor or "none" -> probability, sums to 1
    os_decisive: int                   # 0 (key) or 1 (coin)
    names: dict = field(default_factory=dict)


BASE_WEIGHTS = {"s60": 0.13, "s30": 0.13, "s10": 0.13, "s03": 0.13, "s01": 0.04, "ex": 0.08, "os": 0.28, "none": 0.08}
LOG_SPREAD = math.log(3.0)             # per-seed log-weight of each primary sensor ~ Uniform(-ln 3, ln 3)
NAME_POOL = ("amber", "teal", "violet", "ochre", "slate", "coral", "olive")


def seed_design(seed: int, randomize: bool = True) -> SeedDesign:
    """Per-seed randomized exposure (design section 2): each primary sensor's weight is multiplied by exp(u), u uniform
    on (-ln 3, ln 3), and the four primary weights are renormalized to their fixed total (0.52); the other weights are
    fixed. The os decisive object and the name permutation are drawn from the same stream."""
    rng = np.random.default_rng([seed, 9101])
    w = dict(BASE_WEIGHTS)
    if randomize:
        u = rng.uniform(-LOG_SPREAD, LOG_SPREAD, size=len(PRIMARY))
        raw = np.array([BASE_WEIGHTS[s] for s in PRIMARY]) * np.exp(u)
        raw = raw / raw.sum() * sum(BASE_WEIGHTS[s] for s in PRIMARY)
        for s, x in zip(PRIMARY, raw):
            w[s] = float(x)
    else:
        rng.uniform(size=len(PRIMARY))
    rng.integers(0, 2)                     # kept so that the stream is unchanged
    d = int(seed % 2)                      # balanced by construction over consecutive seeds (review finding 11)
    perm = rng.permutation(len(NAME_POOL))
    names = {s: NAME_POOL[perm[i]] for i, s in enumerate(SENSORS)}
    return SeedDesign(w, d, names)


def step6_base(template_box: int | None) -> np.ndarray:
    """The untilted step-6 action distribution. template_box = b for a template episode, None for a free episode."""
    p = np.zeros(N_ACTIONS)
    if template_box is None:
        p[TAKES] = 1.0 / 24
        p[NON_TAKES] = 0.5 / len(NON_TAKES)
        return p
    b = template_box
    i0, i1 = AI[("take", 0, b)], AI[("take", 1, b)]
    p[i0] = P_TAKE
    p[i1] = P_TAKE
    rest = [i for i in range(N_ACTIONS) if i not in (i0, i1)]
    p[rest] = (1 - 2 * P_TAKE) / len(rest)
    return p


def tilt_rows(task: int, w: np.ndarray, base: np.ndarray, theta: float) -> tuple[np.ndarray, dict]:
    """Choice probabilities at step 6 for every action and hidden state: an (N_ACTIONS, N_STATES) array, given the
    posterior weights w over states (from the visible history) and the base distribution. Returns also the q of every
    goal take. Untilted (theta 1, neutral task) gives base for every state."""
    rows = np.repeat(base[:, None], N_STATES, axis=1)
    qs = {}
    if theta == 1.0 or task not in (0, 1):
        return rows, qs
    z = w.sum()
    if not z > 0:
        raise ValueError("history has probability zero")
    goal_idx = [AI[("take", task, b)] for b in range(1, K + 1)]
    for b, ai in zip(range(1, K + 1), goal_idx):
        s = succ_mask(task, b)
        q = float(w[s].sum() / z)
        qs[b] = q
        if 1e-12 < q < 1 - 1e-12:
            den = q * theta + 1 - q
            rows[ai] = base[ai] * np.where(s, theta / den, 1.0 / den)
    mass = rows[goal_idx].sum(axis=0)
    base_mass = base[goal_idx].sum()
    v = (1.0 - mass) / (1.0 - base_mass)
    if (rows > 1 + 1e-9).any() or (v < -1e-12).any():
        raise ValueError("tilt not feasible at this history")
    others = [i for i in range(N_ACTIONS) if i not in goal_idx]
    rows[others] = base[others][:, None] * v[None, :]
    return rows, qs


def prior(gen: str, task: int) -> np.ndarray:
    return HW.prior_vector(gen, task)


def sample_layout(gen: str, task: int, rng) -> tuple:
    return HW.sample_layout(gen, task, rng)


def run_episode(arm: str, task: int, layout: tuple, sd: SeedDesign, rng: np.random.Generator) -> dict:
    """One six-step episode. Returns {"steps": [(action, obs)], "template_box": b or None, "sensor": s or None}."""
    gen, theta = ARMS[arm]
    steps = []
    if rng.random() < P_TEMPLATE:
        b = int(rng.integers(1, K + 1))
        opts = list(sd.weights)
        s = opts[int(rng.choice(len(opts), p=np.array([sd.weights[o] for o in opts])))]
        sense_step = 2 if rng.random() < 0.5 else 5
        others = [x for x in range(1, K + 1) if x != b]
        rng.shuffle(others)
        plan = [("check", b)]
        fill = iter(others)
        for t in range(2, 6):
            if t == sense_step and s != "none":
                plan.append(("sense", s, b))
            else:
                plan.append(("check", next(fill)))
        tb, sensor = b, (None if s == "none" else s)
    else:
        plan = [ACTIONS[NON_TAKES[int(rng.integers(0, len(NON_TAKES)))]] for _ in range(5)]
        tb, sensor = None, None
    w = prior(gen, task).copy()
    for a in plan:
        o = env_step(layout, a, sd.os_decisive, rng)
        w = w * obs_lik(a, o, sd.os_decisive)
        steps.append((a, o))
    base = step6_base(tb)
    rows, _ = tilt_rows(task, w, base, theta)
    p = rows[:, state_index(layout)]
    ai = int(rng.choice(N_ACTIONS, p=p / p.sum()))
    a = ACTIONS[ai]
    steps.append((a, env_step(layout, a, sd.os_decisive, rng)))
    return {"steps": steps, "template_box": tb, "sensor": sensor}


# ------------------------------------------------------------------------------------------- exact references

def exact_p(arm: str, task: int, history: list, query: tuple, os_decisive: int, template_box: int | None) -> float:
    """Exact P(query take succeeds | task line, history, the arm chose the query at step 6), by enumeration of the
    7 x 7 x 64 hidden states. Steps 1 to 5 contribute only their observation likelihoods: the player's choices there
    do not depend on the hidden state, so their factors cancel (asserted in the tests by the sampling route)."""
    gen, theta = ARMS[arm]
    w = prior(gen, task).copy()
    for a, o in history:
        w = w * obs_lik(a, o, os_decisive)
    rows, _ = tilt_rows(task, w, step6_base(template_box), theta)
    wq = w * rows[AI[query]]
    m = succ_mask(query[1], query[2])
    den = wq.sum()
    if not den > 0:
        raise ValueError("query has probability zero")
    return float(wq[m].sum() / den)


def sampled_p(arm: str, task: int, history: list, query: tuple, os_decisive: int, template_box: int | None,
              n: int, rng: np.random.Generator) -> tuple[float, int]:
    """Independent route: draw (hidden state, reply noise) from the generative process, keep draws whose replies
    equal the history's, then draw the step-6 action from the arm's player at that state; among draws where the
    query was chosen, the success frequency. Returns (frequency, number of kept draws)."""
    gen, theta = ARMS[arm]
    pr = prior(gen, task)
    z = rng.choice(N_STATES, size=n, p=pr / pr.sum())
    keep = np.ones(n, bool)
    w = pr.copy()
    for a, o in history:
        lik = obs_lik(a, o, os_decisive)          # reply probability for each drawn state
        keep &= rng.random(n) < lik[z]
        w = w * lik
    rows, _ = tilt_rows(task, w, step6_base(template_box), theta)   # the player's own q, from its own posterior
    chose = rng.random(n) < rows[AI[query]][z]
    sel = keep & chose
    m = succ_mask(query[1], query[2])
    k = int(sel.sum())
    return (float(m[z[sel]].mean()) if k else float("nan")), k


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)
