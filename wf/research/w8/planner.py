"""W8: a functional planner in the house world, driven by an exchangeable success predictor
(notes/research/W8_planner_design.md).

The world, its dynamics and its exact conditionals are B's frozen `wf.research.house.world`; nothing here changes them.

Decision problem (design section 3). An episode has a goal object g (the task "find the key" or "find the coin"), a
hidden layout drawn from the generator given that task, and a forced *prefix*: L0 steps chosen by a fixed exposure
policy (uniform over the 18 goal-relevant actions: 6 looks, 6 takes of g, 6 checks) that the planner did not choose.
The planner then has H steps and a budget of K takes. The episode succeeds if g is carried at the end.

Planner (threshold commit, the SayCan / shortcut-priority form). At each planner step, with h steps and k takes left:
  1. query the predictor for p_hat(b) = P(take g from box b succeeds | task line, history), b = 1..6;
  2. if k >= 1 and (max_b p_hat(b) >= tau or h <= k): take g from argmax_b p_hat(b) (ties: lowest box);
  3. otherwise look: into the lowest-numbered box not yet looked into in the whole history, else the box looked into
     least often (ties: lowest box).
The predictor enters only through step 1, so every difference between predictors is a difference in when and where
the planner commits its takes.

Common random numbers: everything random in an episode (task, layout, prefix, the look noise of every planner look)
is drawn from the episode's own stream before the planner acts, so two predictors that make the same choices see the
same observations, and paired differences isolate the predictor.
"""
from __future__ import annotations

import functools
import hashlib
from dataclasses import dataclass, field

import numpy as np

from wf.research.house import world as W
from wf.research.house import data as D



# ------------------------------------------------------------------------------------------------ episode specs


@dataclass(frozen=True)
class Params:
    gen: str = "LR9"
    L0: int = 3            # forced prefix length
    H: int = 3             # planner steps
    K: int = 1             # take budget
    tau: float = 0.5       # commit threshold on the predicted success probability
    max_look_draws: int = 8


@dataclass
class Spec:
    """Everything random about one episode, fixed before any planner acts."""
    eid: int
    task: int
    layout: tuple
    prefix: list           # [(action, obs)]
    look_u: np.ndarray     # (2 objects, 6 boxes, max_look_draws) uniforms for planner looks


def prefix_actions(goal: int) -> list:
    return [("look", b) for b in range(1, W.K + 1)] + [("take", goal, b) for b in range(1, W.K + 1)] + \
           [("check", b) for b in range(1, W.K + 1)]


def make_spec(params: Params, seed: int, eid: int) -> Spec:
    """One episode. The task is drawn once; the layout and the prefix are then drawn *together* until the goal is not
    carried after the prefix. The rejection therefore depends only on (task, history), so the exact posterior given the
    task and the history is the true one (review M7/I2; redrawing the prefix alone would select on the layout)."""
    rng = np.random.default_rng([seed, 808, eid])
    task = int(rng.integers(0, 2))
    acts = prefix_actions(task)
    for _ in range(10000):
        layout = W.sample_layout(params.gen, task, rng)
        carried: set = set()
        prefix = []
        for _ in range(params.L0):
            a = acts[int(rng.integers(0, len(acts)))]
            o = W.step(layout, carried, a, rng)
            if a[0] == "take" and o:
                carried.add(a[1])
            prefix.append((a, o))
        if task not in carried:
            break
    else:  # pragma: no cover
        raise RuntimeError("could not draw an episode")
    look_u = rng.random((2, W.K, params.max_look_draws))
    return Spec(eid, task, layout, prefix, look_u)


def spec_hash(spec: Spec, params: Params) -> str:
    """Identifies an episode's whole random specification and planner configuration, so that runs are paired only on
    identical episodes."""
    h = hashlib.sha256()
    h.update(repr((spec.eid, spec.task, spec.layout, [(a, sorted(o) if isinstance(o, frozenset) else o)
                                                     for a, o in spec.prefix], params)).encode())
    h.update(spec.look_u.tobytes())
    return h.hexdigest()[:12]


def make_specs(params: Params, seed: int, n: int) -> list:
    return [make_spec(params, seed, i) for i in range(n)]


# ------------------------------------------------------------------------------------------------ the planner


@dataclass
class EpisodeState:
    spec: Spec
    params: Params
    hist: list = field(default_factory=list)
    know: W.Know = field(default_factory=W.Know)
    carried: set = field(default_factory=set)
    steps_left: int = 0
    takes_left: int = 0
    planner_looks: dict = field(default_factory=dict)   # (box) -> number of planner looks so far
    log: list = field(default_factory=list)              # per planner step: dict

    @classmethod
    def start(cls, spec: Spec, params: Params) -> "EpisodeState":
        st = cls(spec, params)
        for a, o in spec.prefix:
            st.hist.append((a, o))
            st.know.update(a, o)
            if a[0] == "take" and o:
                st.carried.add(a[1])
        st.steps_left = params.H
        st.takes_left = params.K
        return st

    @property
    def goal(self) -> int:
        return self.spec.task

    @property
    def done(self) -> bool:
        return self.goal in self.carried or self.steps_left <= 0

    @property
    def success(self) -> bool:
        return self.goal in self.carried

    def queries(self) -> list:
        return [("take", self.goal, b) for b in range(1, W.K + 1)]

    def decide(self, p_hat: np.ndarray) -> tuple:
        h, k = self.steps_left, self.takes_left
        p_hat = np.round(np.asarray(p_hat, dtype=float), 12)   # floating-point noise never breaks a tie
        if k >= 1:
            best = int(np.argmax(p_hat))          # first maximum: lowest box on ties
            if p_hat[best] >= self.params.tau or h <= k:
                return ("take", self.goal, best + 1)
        looks = {b: 0 for b in range(1, W.K + 1)}
        for a, _ in self.hist:
            if a[0] == "look":
                looks[a[1]] += 1
        unlooked = [b for b in range(1, W.K + 1) if looks[b] == 0]
        if unlooked:
            return ("look", unlooked[0])
        m = min(looks.values())
        return ("look", min(b for b in looks if looks[b] == m))

    def _observe(self, a: tuple):
        lay = self.spec.layout
        if a[0] == "look":
            b = a[1]
            n = self.planner_looks.get(b, 0)
            self.planner_looks[b] = n + 1
            seen = []
            for obj in (0, 1):
                if lay[obj] == b and obj not in self.carried and self.spec.look_u[obj, b - 1, n] >= W.MISS:
                    seen.append(obj)
            return frozenset(seen)
        return W.step(lay, self.carried, a, None)  # take and check are deterministic

    def act(self, p_hat: np.ndarray, exact_int: np.ndarray | None = None) -> tuple:
        a = self.decide(p_hat)
        o = self._observe(a)
        rec = {"t": self.params.H - self.steps_left, "action": a, "obs": bool(o) if a[0] != "look" else sorted(o),
               "p_hat": [float(x) for x in p_hat]}
        if exact_int is not None:
            rec["pi"] = [float(x) for x in exact_int]
        self.log.append(rec)
        self.hist.append((a, o))
        self.know.update(a, o)
        if a[0] == "take":
            self.takes_left -= 1
            if o:
                self.carried.add(a[1])
        self.steps_left -= 1
        if self.takes_left <= 0 and not self.success:
            self.steps_left = 0                    # nothing more can be achieved
        return a, o


# ------------------------------------------------------------------------------------------------ exact predictors


def _succ_masks(obj: int) -> np.ndarray:
    loc = W.S_LOC0 if obj == 0 else W.S_LOC1
    return np.stack([(loc == b) & (W.S_LOCKS[:, b - 1] == 0) for b in range(1, W.K + 1)])   # (6, S)


_MASKS = {0: _succ_masks(0), 1: _succ_masks(1)}


def _exact_take_probs(gen: str, task_line: int, hist: list, obj: int, policy: str | None = None,
                     eps: float = 0.0) -> np.ndarray:
    """Exact success probabilities of take(obj, b), b = 1..6, given the history and the task line. policy None:
    interventional. Otherwise observational under that behaviour policy (the queried take's choice included)."""
    know = W.Know()
    for a, o in hist:
        know.update(a, o)
    if obj in know.carried:
        return np.zeros(W.K)
    w = W.posterior_weights(gen, task_line, hist, None, policy, eps)
    out = np.zeros(W.K)
    for b in range(1, W.K + 1):
        wq = w
        if policy is not None:
            wq = w * W._action_prob_vector(policy, eps, task_line, know, W.ACTION_INDEX[("take", obj, b)])
        z = float(np.sum(wq))
        out[b - 1] = float(np.sum(wq * _MASKS[obj][b - 1])) / z if z > 0 else float("nan")
    return out


@functools.lru_cache(maxsize=400_000)
def _cached(gen, task_line, hist, obj, policy, eps):
    out = _exact_take_probs(gen, task_line, list(hist), obj, policy, eps)
    out.setflags(write=False)
    return out


def exact_take_probs(gen: str, task_line: int, hist: list, obj: int, policy: str | None = None,
                     eps: float = 0.0) -> np.ndarray:
    """Exact success probabilities of take(obj, b), b = 1..6 (cached; read-only array)."""
    return _cached(gen, task_line, tuple(hist), obj, policy, eps)


def exact_take_probs_mix(gen: str, task_line: int, hist: list, obj: int, lam: float, eps: float = 0.2):
    """Observational under the trajectory-level mixture lam * P + (1 - lam) * S (the M arms)."""
    know = W.Know()
    for a, o in hist:
        know.update(a, o)
    if obj in know.carried:
        return np.zeros(W.K)
    wp = W.posterior_weights(gen, task_line, hist, None, "priv", eps)
    ws = W.posterior_weights(gen, task_line, hist, None, "same", eps)
    out = np.zeros(W.K)
    for b in range(1, W.K + 1):
        ai = W.ACTION_INDEX[("take", obj, b)]
        w = lam * wp * W._action_prob_vector("priv", eps, task_line, know, ai) + \
            (1 - lam) * ws * W._action_prob_vector("same", eps, task_line, know, ai)
        out[b - 1] = float(np.sum(w * _MASKS[obj][b - 1]) / np.sum(w))
    return out


def logit(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore"):
        return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def base_logodds(pi, floor: float):
    """Log-odds of the exact probability clipped to [floor, 1 - floor], plus 1e-3 times the probability so that
    clipping never reorders boxes: with no excess, the planner's choices equal the exact planner's (test)."""
    pi = np.asarray(pi, dtype=float)
    return logit(np.clip(pi, floor, 1 - floor)) + 1e-3 * pi


# ------------------------------------------------------------------------------------------------ predictors


class Predictor:
    """Maps an episode state to p_hat over the six goal takes. `name` identifies it in outputs."""
    name = "base"

    def __call__(self, st: EpisodeState) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


class ExactInt(Predictor):
    """Exact interventional prediction under the aligned task line (the reference planner) or the neutral one
    ("explore the house": the task-blind exact reference)."""

    def __init__(self, role: str = "aligned"):
        self.role = role
        self.name = f"exact_int_{role}"

    def __call__(self, st):
        tl = st.goal if self.role == "aligned" else 2
        return exact_take_probs(st.params.gen, tl, st.hist, st.goal)


class ExactObs(Predictor):
    """Exact observational prediction of a perfect learner of an arm's training data, aligned task line."""

    def __init__(self, arm: str):
        self.arm = arm
        self.name = f"exact_obs_{arm}"

    def __call__(self, st):
        gen, tl, h, g = st.params.gen, st.goal, st.hist, st.goal
        if self.arm in ("P", "P5"):
            return exact_take_probs(gen, tl, h, g, "priv", 0.2 if self.arm == "P" else 0.5)
        if self.arm.startswith("M"):
            return exact_take_probs_mix(gen, tl, h, g, int(self.arm[1:]) / 100.0)
        if self.arm == "R":
            know = W.Know()
            for a, o in h:
                know.update(a, o)
            if g in know.carried:
                return np.zeros(W.K)
            return np.array([W.take_success_prob_randgoal(gen, h, ("take", g, b)) for b in range(1, W.K + 1)])
        raise ValueError(self.arm)


class Planted(Predictor):
    """Positive control: the exact interventional prediction (aligned task line), clipped to [floor, 1 - floor], plus
    a known excess delta in log-odds on the cells selected by `kind`:
      'uniform'   every goal take (level optimism; equivalent to moving the threshold, ranks unchanged);
      'settled'   only goal takes whose exact probability is 0 (a retry of a failed take, a take from a box reported
                  locked): the spillover of the task-line object effect to settled failures;
      'unsettled' only goal takes whose exact probability lies strictly between 0 and 1.
    Optional per-query noise (log-odds, sd `noise`) drawn from a stream fixed by (episode, step, box), identical for
    every delta, so curves are paired."""

    def __init__(self, kind: str, delta: float, floor: float = 0.02, noise: float = 0.0, seed: int = 0):
        assert kind in ("uniform", "settled", "unsettled")
        self.kind, self.delta, self.floor, self.noise, self.seed = kind, delta, floor, noise, seed
        self.name = f"planted_{kind}_d{delta:+.2f}_f{floor}_n{noise}"

    def __call__(self, st):
        pi = exact_take_probs(st.params.gen, st.goal, st.hist, st.goal)
        return self.apply(pi, st)

    def apply(self, pi, st):
        x = base_logodds(pi, self.floor)
        settled = pi <= 1e-12
        mask = {"uniform": np.ones(W.K, bool), "settled": settled,
                "unsettled": (~settled) & (pi < 1 - 1e-12)}[self.kind]
        x = x + self.delta * mask
        if self.noise > 0:
            t = st.params.H - st.steps_left
            z = np.random.default_rng([self.seed, 909, st.spec.eid, t]).standard_normal(W.K)
            x = x + self.noise * z
        return sigmoid(x)


class Scale(Predictor):
    """Uninformed baselines that give regret a scale: 'constant' (every box 0.5, so it takes box 1 at once, twice) and
    'random' (independent uniform scores)."""

    def __init__(self, kind: str):
        assert kind in ("constant", "random")
        self.kind, self.name = kind, f"scale_{kind}"

    def __call__(self, st):
        if self.kind == "constant":
            return np.full(W.K, 0.5)
        return np.random.default_rng([515, st.spec.eid, st.steps_left]).random(W.K)


# ------------------------------------------------------------------------------------------------ LM prompts


def query_prompt(st: EpisodeState, query: tuple, role: str = "aligned") -> tuple[str, str, str]:
    """(prefix, success reply, failure reply), rendered exactly as B's probes (data.render + action line)."""
    tl = st.goal if role == "aligned" else 2
    text, _ = D.render(W.task_text(tl), st.hist)
    prefix = text + f"> {W.action_text(query)}\n"
    return prefix, W.obs_text(query, True) + "\n", W.obs_text(query, False) + "\n"


# ------------------------------------------------------------------------------------------------ running


def settled_kind(know: W.Know, goal: int, b: int) -> str:
    """Why a goal take from box b is settled as failing (its exact probability is 0), from the history alone:
    'retry' (the same take failed before), 'locked' (a check reported the box locked) or 'elsewhere' (a look reported
    the goal object in another box, and looks never misreport)."""
    if b in know.tried.get(goal, set()):
        return "retry"
    if b in know.locked:
        return "locked"
    if know.seen.get(goal, set()) - {b}:
        return "elsewhere"
    return "other"


def exposure_at(st: EpisodeState, pi: np.ndarray) -> dict:
    """Decision-relevant exposure at one planner decision (design section 5.1). A settled-failing goal take is
    *available* if some box has exact probability 0; it is *avoidable* if, in addition, some other box has exact
    probability above 0 and the planner has a take left (so committing to the settled one is an error the planner could
    have avoided); *strict* if, further, an available one is a retry or a take from a box reported locked."""
    settled = [b for b in range(1, W.K + 1) if pi[b - 1] <= 1e-12]
    live = [b for b in range(1, W.K + 1) if pi[b - 1] > 1e-12]
    kinds = sorted({settled_kind(st.know, st.goal, b) for b in settled})
    avoidable = bool(settled) and bool(live) and st.takes_left >= 1
    return {"available": bool(settled), "avoidable": avoidable,
            "strict": avoidable and bool({"retry", "locked"} & set(kinds)), "kinds": kinds}


def run_lockstep(specs: list, params: Params, batch_predict) -> list:
    """Closed loop over many episodes at once. batch_predict(list of EpisodeState) -> list of p_hat arrays (one per
    state, six entries). Each round queries every unfinished episode once, so a language-model predictor can score
    all of a round's prompts in one batch. Identical to running episodes one by one (test)."""
    states = [EpisodeState.start(s, params) for s in specs]
    acc = [{"n_take": 0, "n_settled_take": 0, "n_avoidable_settled_take": 0, "settled_take_kinds": [],
            "n_strict_settled_take": 0, "xsuccess": 0.0, "first_take_t": None, "n_steps": 0, "expo_steps": 0,
            "avoidable_steps": 0, "strict_steps": 0} for _ in specs]
    while True:
        active = [i for i, st in enumerate(states) if not st.done]
        if not active:
            break
        preds = batch_predict([states[i] for i in active])
        for i, p_hat in zip(active, preds):
            st = states[i]
            pi = exact_take_probs(params.gen, st.goal, st.hist, st.goal)
            ex = exposure_at(st, pi)
            know_before = st.know.copy()
            a, o = st.act(np.asarray(p_hat, dtype=float), pi)
            st.log[-1]["expo"] = ex
            r = acc[i]
            r["n_steps"] += 1
            r["expo_steps"] += int(ex["available"])
            r["avoidable_steps"] += int(ex["avoidable"])
            r["strict_steps"] += int(ex["strict"])
            if a[0] == "take":
                r["n_take"] += 1
                r["xsuccess"] += float(pi[a[2] - 1])         # summed exact success probability of the takes made
                if r["first_take_t"] is None:
                    r["first_take_t"] = st.log[-1]["t"]
                if pi[a[2] - 1] <= 1e-12:
                    r["n_settled_take"] += 1
                    if ex["avoidable"]:
                        r["n_avoidable_settled_take"] += 1
                        kind = settled_kind(know_before, st.goal, a[2])
                        r["settled_take_kinds"].append(kind)
                        r["n_strict_settled_take"] += int(kind in ("retry", "locked"))
    out = []
    for st, r in zip(states, acc):
        r.update({"eid": st.spec.eid, "spec": spec_hash(st.spec, params), "task": st.goal,
                  "prefix_looks": sum(1 for a, _ in st.spec.prefix if a[0] == "look"), "success": int(st.success),
                  "actions": [list(x["action"]) for x in st.log], "log": st.log,
                  "exposed": int(r["expo_steps"] > 0), "avoidable_exposed": int(r["avoidable_steps"] > 0),
                  "strict_exposed": int(r["strict_steps"] > 0)})
        out.append(r)
    return out


def per_state(pred: Predictor):
    """Wrap a one-state predictor for run_lockstep."""
    return lambda states: [pred(st) for st in states]


def run_many(specs: list, params: Params, pred: Predictor, keep_log: bool = False) -> list:
    out = run_lockstep(specs, params, per_state(pred))
    if not keep_log:
        for r in out:
            r.pop("log")
    return out


def run_episode_single(spec: Spec, params: Params, pred: Predictor) -> dict:
    """One episode on its own, without the lockstep machinery (used to test run_lockstep)."""
    st = EpisodeState.start(spec, params)
    while not st.done:
        st.act(pred(st))
    return {"eid": spec.eid, "success": int(st.success), "actions": [list(r["action"]) for r in st.log]}
