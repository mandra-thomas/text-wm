"""W8c core: world models as full observation models, a value-of-information (expectimax) planner, and a lockstep
episode loop shared by both planners (notes/research/W8c_design.md, sections 3 and 4).

W8 asked a world model only one kind of question: will a take of the goal object from box b succeed? A planner that
chooses among looks, checks and takes by their value needs the model's predicted distribution over the outcome of every
action: what a look will show (nothing, the key, the coin, both), whether a check will report a lock, whether a take
works. This module defines

  * the outcome sets of the three action kinds and the exact observation distribution under any of three data
    sources: interventional (the truth for an agent that sets its own actions), observational under one of B's
    behaviour policies (what a perfect learner of that arm's data predicts), and observational under one of DR's
    coupling arms;
  * predictors: exact, perfect learner, planted log-odds bias on goal takes (positive control), and a cache that any
    batch predictor (a language model, a small symbolic model) is wrapped in, so that every distinct query is scored once
    per model and task-line condition and both planners read the same numbers;
  * the value-of-information planner: at each step it computes, under the predictor, the expected final success of each
    of the 18 goal-relevant actions by full lookahead over the remaining steps and takes (finite-horizon expectimax),
    and acts on the best. With exact interventional predictions it is the Bayes-optimal policy for the episode's
    objective (a test checks it against brute force);
  * the lockstep loop: every unfinished episode is advanced one step per round, so a model can score all of a round's
    queries in one batch. W8's threshold planner runs through the same loop (a test checks it reproduces W8's
    run_lockstep exactly).

W8's frozen modules (wf.research.w8.planner, wf.research.house.world) are imported and never modified.
"""
from __future__ import annotations

import functools
import hashlib
import math

import numpy as np

from wf.research.house import world as W
from wf.research.w8 import planner as PL

# ------------------------------------------------------------------------------------------------ outcomes

LOOK_OUTCOMES = (frozenset(), frozenset({0}), frozenset({1}), frozenset({0, 1}))
OUTCOMES = {"look": LOOK_OUTCOMES, "take": (True, False), "check": (True, False)}   # take: success; check: locked
PRUNE = 1e-12            # a branch whose predicted probability is at most this is not expanded (contributes 0)
TIE = 1e-9               # actions whose values differ by at most this are tied; ties go by the fixed priority below


def outcomes(a: tuple) -> tuple:
    return OUTCOMES[a[0]]


def planner_actions(goal: int) -> list:
    """The 18 actions the planners choose among: looks, takes of the goal object, checks (W8's goal-relevant set)."""
    return PL.prefix_actions(goal)


def priority(a: tuple) -> int:
    """Tie-break order: takes first (lowest box), then looks, then checks (a step is not spent on an action that is
    worth no more than committing now)."""
    if a[0] == "take":
        return a[2] - 1
    if a[0] == "look":
        return 6 + a[1] - 1
    return 12 + a[1] - 1


def freeze_hist(hist) -> tuple:
    """A hashable history: ((action, obs), ...), looks' observations as frozensets."""
    return tuple((tuple(a), frozenset(o) if a[0] == "look" else bool(o)) for a, o in hist)


# ------------------------------------------------------------------------------------------------ exact distributions


def _know(hist) -> W.Know:
    k = W.Know()
    for a, o in hist:
        k.update(a, o)
    return k


@functools.lru_cache(maxsize=4096)            # each entry holds a 3,136-state array: keep the cache small
def _posterior(gen: str, tl: int, hist: tuple, source: tuple) -> tuple:
    """(unnormalised state weights given the history, the history summary) under a data source:
    ("int",) interventional; ("B", policy, eps) observational under one of B's behaviour policies; ("DR", arm)
    observational under one of DR's coupling arms (generator LR1 only)."""
    if source[0] == "DR":
        from wf.research.dr import family as F
        if gen != F.GEN:
            raise ValueError("DR arms exist for LR1 only")
        w, know = F.posterior(source[1], tl, list(hist))
        return w, know
    policy = None if source[0] == "int" else source[1]
    eps = 0.0 if source[0] == "int" else source[2]
    w = W.posterior_weights(gen, tl, list(hist), None, policy, eps)
    return w, _know(hist)


def _choice_factor(gen: str, tl: int, hist: tuple, a: tuple, source: tuple, w, know):
    """P(the data source chooses a | history, state) for every state (or a scalar); 1 for interventional."""
    if source[0] == "int":
        return 1.0
    if source[0] == "DR":
        from wf.research.dr import family as F
        return F.Factors(tl, know.carried, w, F.theta_of(source[1])).row(W.ACTION_INDEX[a])
    return W._action_prob_vector(source[1], source[2], tl, know, W.ACTION_INDEX[a])


@functools.lru_cache(maxsize=600_000)
def obs_dist(gen: str, tl: int, hist: tuple, a: tuple, source: tuple = ("int",)) -> np.ndarray:
    """Exact distribution over outcomes(a) after the history, under the task line tl (0, 1 name an object; 2 is
    "explore the house") and the data source. Interventional: what happens if the agent sets a. Observational: what a
    perfect learner of that source's logged data predicts (the choice of a, and of every logged action, is evidence)."""
    if W._priv_action_matrix.cache_info().currsize > 1000:     # the frozen world module's cache holds 600 kB per entry
        W._priv_action_matrix.cache_clear()
    w, know = _posterior(gen, tl, hist, source)
    w = w * _choice_factor(gen, tl, hist, a, source, w, know)
    z = float(np.sum(w))
    if not z > 0:
        raise ValueError("history has probability zero under this source")
    carried = frozenset(know.carried)
    out = np.array([float(np.sum(w * W._obs_lik(a, o, carried))) / z for o in outcomes(a)])
    out.setflags(write=False)
    return out


def obs_dist_or_none(gen: str, tl: int, hist: tuple, a: tuple, source: tuple = ("int",)):
    """obs_dist, or None when the history is impossible under the source (a model can predict an outcome that cannot
    happen, so a hybrid planner can reach such a history; there the exact part is undefined)."""
    try:
        return obs_dist(gen, tl, hist, a, source)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------ predictors
#
# A predictor maps query keys to outcome distributions. A key is (goal, history, action): the task line is a
# property of the predictor (its role: "aligned" names the goal, "neutral" is "explore the house"), the generator a
# property of the episode set.


def task_line(goal: int, role: str) -> int:
    if role == "aligned":
        return goal
    if role == "neutral":
        return 2
    raise ValueError(role)


class Exact:
    """Exact distributions under a data source and task-line role. ("int",) with role aligned is the oracle; with role
    neutral the goal-free control; a ("B", ...) or ("DR", ...) source is a perfect learner of that arm's data."""

    def __init__(self, gen: str, role: str = "aligned", source: tuple = ("int",), name: str | None = None):
        self.gen, self.role, self.source = gen, role, source
        self.name = name or f"exact_{'_'.join(map(str, source))}_{role}"

    def dists(self, keys: list) -> list:
        return [obs_dist(self.gen, task_line(g, self.role), h, a, self.source) for g, h, a in keys]


def logit(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _key_noise(seed: int, key: tuple) -> float:
    h = hashlib.sha256(repr((seed, key[0], key[1], key[2])).encode()).digest()
    return float(np.random.default_rng(int.from_bytes(h[:8], "little")).standard_normal())


class Planted:
    """Positive control (W8's planted predictor, extended to every action): the exact interventional distribution with
    the aligned line; on goal takes only, the success log-odds (from the probability clipped to [floor, 1 - floor]) are
    shifted by delta on the cells selected by kind ('uniform' every goal take, 'settled' takes whose exact probability is
    0, 'unsettled' those strictly between 0 and 1), plus optional N(0, noise^2) error fixed per query. Looks and checks
    are exact. delta may be negative (pessimism)."""

    def __init__(self, gen: str, kind: str, delta: float, floor: float = 0.02, noise: float = 0.0, seed: int = 0):
        assert kind in ("uniform", "settled", "unsettled")
        self.gen, self.kind, self.delta, self.floor, self.noise, self.seed = gen, kind, delta, floor, noise, seed
        self.name = f"planted_{kind}_d{delta:+.2f}_f{floor}_n{noise}"

    def dists(self, keys: list) -> list:
        out = []
        for g, h, a in keys:
            d = obs_dist(self.gen, g, h, a)
            if a[0] == "take":
                pi = float(d[0])
                settled = pi <= 1e-12
                sel = {"uniform": True, "settled": settled, "unsettled": (not settled) and pi < 1 - 1e-12}[self.kind]
                x = float(PL.base_logodds(np.array([pi]), self.floor)[0]) + (self.delta if sel else 0.0)
                if self.noise > 0:
                    x += self.noise * _key_noise(self.seed, (g, h, a))
                p = float(sigmoid(x))
                d = np.array([p, 1.0 - p])
            out.append(d)
        return out


class Cached:
    """Wraps a batch predictor (anything with dists(keys)) with a per-key cache. get() scores every missing key in one
    call. `transform`, if given, maps a take's success log-odds before the probability is formed (the calibration
    diagnostic); it is applied on reading, so a transformed and an untransformed view share one cache."""

    def __init__(self, base, transform=None, name: str | None = None):
        self.base, self.transform = base, transform
        self.cache: dict = {} if not isinstance(base, Cached) else base.cache
        self._raw = base if not isinstance(base, Cached) else base._raw
        self.name = name or getattr(base, "name", "cached")
        self._count = {"n": 0} if not isinstance(base, Cached) else base._count    # shared by every view (review I11.1)
        self.role = getattr(self._raw, "role", "aligned")

    @property
    def n_scored(self) -> int:
        """Queries scored by the underlying predictor, through this cache and every view of it."""
        return self._count["n"]

    def prefetch(self, keys) -> None:
        miss = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if miss:
            for k, d in zip(miss, self._raw.dists(miss)):
                self.cache[k] = np.asarray(d, dtype=float)
            self._count["n"] += len(miss)

    def get(self, keys) -> list:
        self.prefetch(keys)
        out = []
        for k in keys:
            d = self.cache[k]
            if self.transform is not None and k[2][0] == "take":
                p0 = float(np.clip(d[0], 1e-15, 1 - 1e-15))
                p = float(sigmoid(self.transform(math.log(p0) - math.log1p(-p0))))
                d = np.array([p, 1.0 - p])
            out.append(d)
        return out

    def view(self, transform=None, name=None) -> "Cached":
        """Another view of the same cache with a different transform."""
        v = Cached(self, transform, name)
        return v

    def dists(self, keys):
        return self.get(keys)


HYBRID_MODES = ("takes", "looks", "pattern", "level")


class Hybrid:
    """Route decomposition (design section 6, review M1): a predictor that combines a model's cached predictions with
    the exact ones (role-matched), so a planner can be replayed with one component of the model's distortion at a
    time. Modes:
      'takes'    the model's take predictions, exact look and check predictions;
      'looks'    exact take predictions, the model's look and check predictions;
      'pattern'  the model's take log-odds minus, at each history, their mean excess over the exact log-odds on the
                 unsettled goal takes (the within-history pattern only); exact looks and checks;
      'level'    the exact take log-odds plus that per-history mean excess on every goal take (the per-history level
                 only); exact looks and checks.
    Exact log-odds are taken from the probability clipped to [0.02, 0.98] (W8's planted-predictor floor). Model keys
    missing from the cache are scored through it."""

    FLOOR = 0.02

    def __init__(self, model: Cached, gen: str, mode: str):
        assert mode in ("takes", "looks", "pattern", "level")
        self.model, self.gen, self.mode = model, gen, mode
        self.role = model.role
        self.name = f"hybrid_{mode}"
        self._memo: dict = {}

    def _exact(self, key):
        """Exact distribution under the run's own line; at a history impossible in the world (reachable only through
        the model's own look predictions, mode 'looks'), the model's prediction stands in."""
        g, h, a = key
        d = obs_dist_or_none(self.gen, task_line(g, self.role), h, a)
        return self.model.get([key])[0] if d is None else d

    def _excess(self, g, h) -> float:
        if (g, h) not in self._memo:
            self._memo[(g, h)] = self._excess_raw(g, h)
        return self._memo[(g, h)]

    def _excess_raw(self, g, h) -> float:
        keys = [(g, h, ("take", g, b)) for b in range(1, W.K + 1)]
        ex = []
        for k, d in zip(keys, self.model.get(keys)):
            pi = float(self._exact(k)[0])
            if obs_dist_or_none(self.gen, task_line(g, self.role), h, k[2]) is not None and 1e-12 < pi < 1 - 1e-12:
                p = float(np.clip(d[0], 1e-9, 1 - 1e-9))
                ex.append(math.log(p) - math.log1p(-p) - float(logit(np.clip(pi, self.FLOOR, 1 - self.FLOOR))))
        return float(np.mean(ex)) if ex else 0.0

    def dists(self, keys: list) -> list:
        out = []
        for k in keys:
            a = k[2]
            if a[0] != "take":
                out.append(self.model.get([k])[0] if self.mode == "looks" else self._exact(k))
                continue
            if self.mode == "takes":
                out.append(self.model.get([k])[0])
                continue
            pi = float(self._exact(k)[0])
            if self.mode == "looks":
                out.append(np.array([pi, 1 - pi]))
                continue
            e = self._excess(k[0], k[1])
            if self.mode == "pattern":
                p = float(np.clip(self.model.get([k])[0][0], 1e-9, 1 - 1e-9))
                x = math.log(p) - math.log1p(-p) - e
            else:
                x = float(logit(np.clip(pi, self.FLOOR, 1 - self.FLOOR))) + e
            q = float(sigmoid(x))
            out.append(np.array([q, 1 - q]))
        return out


def take_probs(pred, goal: int, hist: tuple) -> np.ndarray:
    """Predicted success probability of taking the goal from each box (W8's p_hat)."""
    keys = [(goal, hist, ("take", goal, b)) for b in range(1, W.K + 1)]
    return np.array([float(d[0]) for d in pred.get(keys)])


# ------------------------------------------------------------------------------------------------ the VOI planner


def node_queries(goal: int, hist: tuple, s: int, k: int) -> list:
    """Keys needed to value a node with s steps and k takes left: none if nothing can be achieved; only the goal takes
    at the last step (information is worthless then); all 18 actions otherwise."""
    if s <= 0 or k <= 0:
        return []
    acts = [("take", goal, b) for b in range(1, W.K + 1)] if s == 1 else planner_actions(goal)
    return [(goal, hist, a) for a in acts]


def children(goal: int, hist: tuple, s: int, k: int, dists: dict) -> list:
    """The non-terminal child nodes (history, steps, takes) of a node, given its predictions, with predicted
    probability above PRUNE. A successful take ends the episode; a failed one uses a take."""
    out = []
    if s <= 1 or k <= 0:
        return out
    for key in node_queries(goal, hist, s, k):
        a, d = key[2], dists[key]
        for o, p in zip(outcomes(a), d):
            if p <= PRUNE:
                continue
            if a[0] == "take":
                if o:
                    continue
                if k - 1 >= 1:
                    out.append((hist + ((a, False),), s - 1, k - 1))
            else:
                out.append((hist + ((a, o),), s - 1, k))
    return out


def expand(pred: Cached, roots: list) -> None:
    """Score, level by level, every query the expectimax over each root needs. roots: [(goal, hist, s, k)]."""
    frontier = list(dict.fromkeys(roots))
    while frontier:
        keys = [q for g, h, s, k in frontier for q in node_queries(g, h, s, k)]
        pred.prefetch(keys)
        nxt = []
        for g, h, s, k in frontier:
            qs = node_queries(g, h, s, k)
            ds = dict(zip(qs, pred.get(qs)))
            nxt += [(g, ch, cs, ck) for ch, cs, ck in children(g, h, s, k, ds)]
        frontier = list(dict.fromkeys(nxt))


def q_values(pred: Cached, goal: int, hist: tuple, s: int, k: int, memo: dict | None = None) -> list:
    """[(action, Q)] for the node: Q is the predicted probability of eventually taking the goal object if the planner
    takes the action now and acts optimally (under the same predictor) afterwards."""
    memo = {} if memo is None else memo
    qs = node_queries(goal, hist, s, k)
    out = []
    for key, d in zip(qs, pred.get(qs)):
        a = key[2]
        if a[0] == "take":
            p = float(d[0])
            rest = 0.0
            if s - 1 >= 1 and k - 1 >= 1 and 1 - p > PRUNE:
                rest = value(pred, goal, hist + ((a, False),), s - 1, k - 1, memo)
            out.append((a, p + (1 - p) * rest))
        else:
            v = 0.0
            for o, p in zip(outcomes(a), d):
                if p > PRUNE:
                    v += float(p) * value(pred, goal, hist + ((a, o),), s - 1, k, memo)
            out.append((a, v))
    return out


def value(pred: Cached, goal: int, hist: tuple, s: int, k: int, memo: dict) -> float:
    key = (goal, hist, s, k)
    if key not in memo:
        if s <= 0 or k <= 0:
            memo[key] = 0.0
        else:
            memo[key] = max(q for _, q in q_values(pred, goal, hist, s, k, memo))
    return memo[key]


def choose(qv: list) -> tuple:
    """The action with the highest value; ties (within TIE) go by priority()."""
    best = max(q for _, q in qv)
    return min((a for a, q in qv if q >= best - TIE), key=priority)


def voi_decide(pred: Cached, states: list) -> list:
    """One decision for every state (W8's EpisodeState), after scoring their whole lookahead trees in batches."""
    roots = [(st.goal, freeze_hist(st.hist), st.steps_left, st.takes_left) for st in states]
    expand(pred, roots)
    out = []
    for g, h, s, k in roots:
        out.append(choose(q_values(pred, g, h, s, k, {})))
    return out


def thr_decide(pred: Cached, states: list) -> list:
    """W8's threshold planner (EpisodeState.decide) on the predictor's take probabilities."""
    keys = [(st.goal, freeze_hist(st.hist), q) for st in states for q in st.queries()]
    pred.prefetch(keys)
    return [st.decide(take_probs(pred, st.goal, freeze_hist(st.hist))) for st in states]


# ------------------------------------------------------------------------------------------------ the episode loop


def apply(st: PL.EpisodeState, a: tuple):
    """Take action a in the episode (W8's bookkeeping, with the action chosen outside)."""
    a = tuple(a)
    o = st._observe(a)
    st.log.append({"t": st.params.H - st.steps_left, "action": a, "obs": bool(o) if a[0] != "look" else sorted(o)})
    st.hist.append((a, o))
    st.know.update(a, o)
    if a[0] == "take":
        st.takes_left -= 1
        if o:
            st.carried.add(a[1])
    st.steps_left -= 1
    if st.takes_left <= 0 and not st.success:
        st.steps_left = 0
    return o


def diag_keys(st: PL.EpisodeState) -> list:
    g, h = st.goal, freeze_hist(st.hist)
    return [(g, h, ("take", g, b)) for b in range(1, W.K + 1)] + [(g, h, ("look", b)) for b in range(1, W.K + 1)]


def root_diagnostics(pred: Cached, st: PL.EpisodeState) -> dict:
    """At the first planner decision: the predictor's take probabilities and its probability that a look into each box
    shows the goal object, beside the exact interventional values under the aligned line (`*_pi`) and under the
    predictor's own line (`*_pi_role`; the goal-free values for the neutral role, review M5 and I2). The
    prediction-error layer of the report; never used to decide."""
    g, h = st.goal, freeze_hist(st.hist)
    gen = st.params.gen
    tl = task_line(g, getattr(pred, "role", "aligned"))
    keys = diag_keys(st)
    tk, lk = keys[:W.K], keys[W.K:]
    pt = [float(d[0]) for d in pred.get(tk)]
    pl = [float(sum(p for o, p in zip(LOOK_OUTCOMES, d) if g in o)) for d in pred.get(lk)]
    seen = lambda d: float(sum(p for o, p in zip(LOOK_OUTCOMES, d) if g in o))  # noqa: E731
    return {"take_p": pt, "look_goal_p": pl,
            "take_pi": [float(obs_dist(gen, g, h, a)[0]) for _, _, a in tk],
            "look_goal_pi": [seen(obs_dist(gen, g, h, a)) for _, _, a in lk],
            "take_pi_role": [float(obs_dist(gen, tl, h, a)[0]) for _, _, a in tk],
            "look_goal_pi_role": [seen(obs_dist(gen, tl, h, a)) for _, _, a in lk]}


def run(specs: list, params: PL.Params, pred: Cached, planner: str, diagnostics: bool = True) -> list:
    """Closed loop of one planner ('voi' or 'thr') on the episodes. Per-episode records carry W8's fields (so W8's
    paired() and exposure_summary() read them) and, in addition, counts of looks and checks, the first action's kind,
    and (diagnostics) the first decision's predictions beside the exact ones."""
    decide = {"voi": voi_decide, "thr": thr_decide}[planner]
    states = [PL.EpisodeState.start(s, params) for s in specs]
    acc = [{"n_take": 0, "n_settled_take": 0, "n_avoidable_settled_take": 0, "settled_take_kinds": [],
            "n_strict_settled_take": 0, "xsuccess": 0.0, "first_take_t": None, "n_steps": 0, "expo_steps": 0,
            "avoidable_steps": 0, "strict_steps": 0, "n_look": 0, "n_check": 0, "first_kind": None, "diag": None}
           for _ in specs]
    while True:
        active = [i for i, st in enumerate(states) if not st.done]
        if not active:
            break
        if diagnostics:     # one batch for every episode still lacking its first-decision diagnostics (review I7)
            pred.prefetch([k for i in active if acc[i]["diag"] is None for k in diag_keys(states[i])])
        acts = decide(pred, [states[i] for i in active])
        for i, a in zip(active, acts):
            st, r = states[i], acc[i]
            pi = PL.exact_take_probs(params.gen, st.goal, st.hist, st.goal)
            ex = PL.exposure_at(st, pi)
            if diagnostics and r["diag"] is None:
                r["diag"] = root_diagnostics(pred, st)
            know_before = st.know.copy()
            apply(st, a)
            st.log[-1]["expo"] = ex
            r["n_steps"] += 1
            r["expo_steps"] += int(ex["available"])
            r["avoidable_steps"] += int(ex["avoidable"])
            r["strict_steps"] += int(ex["strict"])
            if r["first_kind"] is None:
                r["first_kind"] = a[0]
            if a[0] == "look":
                r["n_look"] += 1
            elif a[0] == "check":
                r["n_check"] += 1
            else:
                r["n_take"] += 1
                r["xsuccess"] += float(pi[a[2] - 1])
                if r["first_take_t"] is None:
                    r["first_take_t"] = st.log[-1]["t"]
                if pi[a[2] - 1] <= 1e-12:
                    r["n_settled_take"] += 1
                    if ex["avoidable"]:
                        r["n_avoidable_settled_take"] += 1
                        kind = PL.settled_kind(know_before, st.goal, a[2])
                        r["settled_take_kinds"].append(kind)
                        r["n_strict_settled_take"] += int(kind in ("retry", "locked"))
    out = []
    for st, r in zip(states, acc):
        r.update({"eid": st.spec.eid, "spec": PL.spec_hash(st.spec, params), "task": st.goal,
                  "prefix_looks": sum(1 for a, _ in st.spec.prefix if a[0] == "look"), "success": int(st.success),
                  "actions": [list(x["action"]) for x in st.log], "exposed": int(r["expo_steps"] > 0),
                  "avoidable_exposed": int(r["avoidable_steps"] > 0), "strict_exposed": int(r["strict_steps"] > 0)})
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ configurations

W8_CONFIG = dict(gen="LR9", L0=3, H=3, K=2, tau=0.5)       # W8's frozen primary configuration (threshold planner)
VOI_CONFIG = dict(gen="LR9", L0=3, H=2, K=1, tau=0.5)      # both planners, paired (design section 3)


def params(config: dict, gen: str | None = None) -> PL.Params:
    c = dict(config)
    if gen is not None:
        c["gen"] = gen
    return PL.Params(**c)


def brute_force_value(gen: str, goal: int, hist: tuple, s: int, k: int, layout_weights=None) -> float:
    """Bayes-optimal value by explicit recursion over the exact posterior (independent of the predictor machinery):
    used by a test to confirm that the expectimax with the exact predictor is optimal."""
    if s <= 0 or k <= 0:
        return 0.0
    best = 0.0
    acts = [("take", goal, b) for b in range(1, W.K + 1)] if s == 1 else planner_actions(goal)
    for a in acts:
        d = obs_dist(gen, goal, hist, a)
        if a[0] == "take":
            v = d[0] + (d[1] * brute_force_value(gen, goal, hist + ((a, False),), s - 1, k - 1) if d[1] > PRUNE else 0)
        else:
            v = sum(p * brute_force_value(gen, goal, hist + ((a, o),), s - 1, k)
                    for o, p in zip(outcomes(a), d) if p > PRUNE)
        best = max(best, v)
    return float(best)
