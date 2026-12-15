"""CL core: the closed-loop consequence environment, its two planners, exact policy evaluation and the pre-specified
decomposition of a line cost into distortion, decision flips and their regret (notes/research/CL_design.md, sections
2 to 5).

World. B's frozen house (`wf.research.house.world`, never modified): six boxes, a key and a coin, each box locked with
probability 0.2, looks that miss an object with probability 0.3. CL adds a generator, CL9, under which each object is in
the house with probability 0.9 whatever the task, so the task line carries no information (registered by name; the
world file is unchanged).

Handover episodes. A goal object is drawn; the layout and a prefix of L0 actions by a fixed previous visitor (the
exposure policy, a function of its own history and randomness only) are drawn together until the goal is not carried,
so the rejection depends only on (task, history) and the exact posterior given the history is the truth (W8's
construction). The planner then has H = 2 steps and K = 1 take under an explicit objective:
    +1 for taking the goal object; -c_fail for a take that fails (the episode then ends: K = 1);
    -c_info for each look or check; 0 for quitting, which is allowed at either step.

Questions the world model answers (each a probability):
    ("take", g, b)  the take of the goal from box b succeeds;
    ("see", g, b)   a look into box b reports the goal object;
    ("lock", b)     a check of box b reports it locked.

The plan. At the root the value-of-information (VOI) planner computes a full conditional plan by expectimax under the
world model: commit now (take a box), quit, or gather one piece of information (a look or a check) and then commit or
quit according to the outcome. Two planning conventions, fixed here and stated as rules of the planner, keep the query
set small and identical for every episode:
  * a look's outcome is represented by whether it reports the goal object (by the rules the other object is irrelevant
    to the goal's takes); the hypothetical reply rendered for the world model is "In box b you see a <goal>." or
    "Box b looks empty.";
  * a check of box b informs only about box b: after it the planner asks again only about the take from b and keeps
    its root predictions for the other boxes. This is a planner simplification, not a rule of the house (after a
    failed take from b, "unlocked" also says the goal is not in b); with exact predictions it loses nothing on the
    evaluation episodes (CL_power.json, oracle_bayes_gap_max; test on 200 of them).
Queries per episode and role: 18 at the root, 6 goal takes after each of the 12 look branches, 1 take after each of the
12 check branches: N_QUERIES = 102, in a fixed layout. At step 2 the planner executes the branch of its plan that
matches the goal-relevant part of what it observed. A world model's scores for an episode are one array of 102 numbers;
both planners, every cost setting, the exact policy evaluation and the decomposition read that array and nothing else.
Costs belong to the objective, not to the world model, so one set of scores serves every cost setting (the margin
spectrum, design section 2).

The threshold planner (secondary) commits at the root when its best take probability reaches TAU_ROOT, otherwise looks
into W8's next box; at step 2 it acts like the VOI plan's branch.

Exact policy evaluation. The true expected return of a plan from the episode's root, summing over every true
observation (all four look outcomes, both check outcomes) with exact interventional probabilities; the step-2 decision
of a branch is valued with the exact take probabilities at the true child. No outcome noise enters the primary outcome.
Line cost C = V(goal-neutral arm) - V(goal-conditioned arm). By the performance-difference identity

    C = A(root) + sum over true children n reached by the goal-conditioned arm of  r(n) * A(n),
    A(n) = Q_N(n, a_N(n)) - Q_N(n, a_G(n)),

with Q_N the true value of an action followed by the neutral arm's own step-2 decisions and r(n) the true probability
of reaching n. A is zero wherever the arms decide alike, so the cost is carried exactly by the decision flips, each
weighted by its true reach probability and its regret (`decompose`; a test checks the identity).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wf.research.house import world as W
from wf.research.w8 import planner as PL
from wf.research.w8c import core as WC

NB = W.K                     # 6 boxes
LOOK_OUTCOMES = WC.LOOK_OUTCOMES   # (), {0}, {1}, {0,1}
N_ROOT_ACTIONS = 1 + 3 * NB  # quit, take b, look b, check b
TIE = 1e-9
TAU_ROOT = 0.8               # threshold planner: commit at the root when the best take probability reaches this

# ------------------------------------------------------------------------------------------------ parameters


# Generators added for CL (the frozen world module reads GENERATORS by name; its file is not changed). In both, the task
# line carries no information about which objects exist (p_other = p_named).
CL_GENERATORS = {"LR1": (0.5, 0.5), "CL9": (0.9, 0.9)}
for _g, _v in CL_GENERATORS.items():
    if W.GENERATORS.setdefault(_g, _v) != _v:
        raise RuntimeError(f"generator {_g} already defined differently")

EXPOSURE_POLICIES = ("uniform", "searcher")


@dataclass(frozen=True)
class Env:
    """No defaults: the study's environment is config.ENV; other cost settings are dataclasses.replace(config.ENV, ...)."""
    gen: str
    L0: int
    exposure: str
    c_fail: float
    c_info: float

    def params(self) -> PL.Params:
        """W8's episode-state parameters (H = 2, K = 1; tau unused here)."""
        return PL.Params(gen=self.gen, L0=self.L0, H=2, K=1, tau=0.5)

    def episode_key(self) -> tuple:
        """What determines the episodes (and so the world model's scores): not the costs."""
        return (self.gen, self.L0, self.exposure)


def _exposure_action(policy: str, goal: int, know: W.Know, rng: np.random.Generator) -> tuple:
    """The previous visitor's next action: a function of its own history and randomness only (never of the hidden
    layout), so the exact interventional posterior given the history stays the truth.
      uniform   W8's exposure policy: uniform over the 18 goal-relevant actions;
      searcher  with probability 1/2 look into a box (uniform among boxes not yet looked into, else among all), with
                probability 1/4 check a uniformly random box, with probability 1/4 try the goal take from a uniformly
                random box."""
    if policy == "uniform":
        acts = PL.prefix_actions(goal)
        return acts[int(rng.integers(0, len(acts)))]
    u = rng.random()
    b = int(rng.integers(1, NB + 1))
    if u < 0.5:
        unl = [x for x in range(1, NB + 1) if x not in know.looked]
        return ("look", unl[int(rng.integers(0, len(unl)))] if unl else b)
    if u < 0.75:
        return ("check", b)
    return ("take", goal, b)


def make_spec(env: Env, seed: int, eid: int) -> PL.Spec:
    """One handover episode (W8's construction with CL's generator and exposure policy): the task is drawn once; the
    layout and the prefix are drawn together until the goal is not carried after the prefix, so the rejection depends
    only on (task, history) and the exact posterior given the task and history is the truth."""
    rng = np.random.default_rng([seed, 1717, eid])
    task = int(rng.integers(0, 2))
    for _ in range(10000):
        layout = W.sample_layout(env.gen, task, rng)
        carried: set = set()
        know = W.Know()
        prefix = []
        for _ in range(env.L0):
            a = _exposure_action(env.exposure, task, know, rng)
            o = W.step(layout, carried, a, rng)
            if a[0] == "take" and o:
                carried.add(a[1])
            know.update(a, o)
            prefix.append((a, o))
        if task not in carried:
            break
    else:  # pragma: no cover
        raise RuntimeError("could not draw an episode")
    look_u = rng.random((2, W.K, 8))
    return PL.Spec(eid, task, layout, prefix, look_u)


def make_specs(env: Env, seed: int, n: int) -> list:
    return [make_spec(env, seed, i) for i in range(n)]


def spec_hash(spec, env: Env) -> str:
    return PL.spec_hash(spec, env.params()) + "_" + "_".join(map(str, env.episode_key()))


# ------------------------------------------------------------------------------------------------ the query layout

N_ROOT_ACTIONS = 1 + 3 * NB   # quit, take b, look b, check b
SL_T0 = slice(0, 6)           # root goal takes, boxes 1..6
SL_S0 = slice(6, 12)          # root "see goal" for a look into box 1..6
SL_L0 = slice(12, 18)         # root "locked" for a check of box 1..6
SL_TL = slice(18, 90)         # look branch (b, seen), (b, not seen): 12 branches x 6 goal takes; index 18 + 12(b-1) + 6o + (b'-1)
SL_TC = slice(90, 102)        # check branch (b, locked), (b, unlocked): take from b only; index 90 + 2(b-1) + l
N_QUERIES = 102
BRANCH_SEEN = (True, False)
BRANCH_LOCK = (True, False)


def look_branch_hist(hist: tuple, goal: int, b: int, seen: bool) -> tuple:
    return hist + ((("look", b), frozenset({goal}) if seen else frozenset()),)


def check_branch_hist(hist: tuple, b: int, locked: bool) -> tuple:
    return hist + ((("check", b), bool(locked)),)


def layout_queries(goal: int, hist: tuple) -> list:
    """[(history, question)] in layout order."""
    q = [(hist, ("take", goal, b)) for b in range(1, NB + 1)]
    q += [(hist, ("see", goal, b)) for b in range(1, NB + 1)]
    q += [(hist, ("lock", b)) for b in range(1, NB + 1)]
    for b in range(1, NB + 1):
        for seen in BRANCH_SEEN:
            h = look_branch_hist(hist, goal, b, seen)
            q += [(h, ("take", goal, bb)) for bb in range(1, NB + 1)]
    for b in range(1, NB + 1):
        for lk in BRANCH_LOCK:
            q.append((check_branch_hist(hist, b, lk), ("take", goal, b)))
    assert len(q) == N_QUERIES
    return q


def history_settled(hist: tuple, obj: int, b: int) -> bool:
    """A take of obj from box b fails for sure by the history alone: obj carried, the same take failed, the box was
    reported locked, or a look reported obj in another box (looks never misreport)."""
    k = W.Know()
    for a, o in hist:
        k.update(a, o)
    return (obj in k.carried or b in k.tried.get(obj, set()) or b in k.locked
            or bool(k.seen.get(obj, set()) - {b}))


CLASS_NAMES = ("take_live", "take_settled", "see", "lock")


def query_classes(goal: int, hist: tuple) -> np.ndarray:
    """Class of each query (route attribution): 0 live goal take, 1 settled goal take (by the history alone), 2 see,
    3 lock."""
    out = np.zeros(N_QUERIES, dtype=np.int8)
    for i, (h, q) in enumerate(layout_queries(goal, hist)):
        if q[0] == "take":
            out[i] = 1 if history_settled(h, q[1], q[2]) else 0
        else:
            out[i] = 2 if q[0] == "see" else 3
    return out


# ------------------------------------------------------------------------------------------------ exact quantities


def _exact(gen: str, tl: int, h: tuple, q: tuple):
    """Exact probability of a question after history h under task line tl, or None if h is impossible."""
    if q[0] == "take":
        d = WC.obs_dist_or_none(gen, tl, h, q)
        return None if d is None else float(d[0])
    if q[0] == "see":
        d = WC.obs_dist_or_none(gen, tl, h, ("look", q[2]))
        return None if d is None else float(sum(p for o, p in zip(LOOK_OUTCOMES, d) if q[1] in o))
    d = WC.obs_dist_or_none(gen, tl, h, ("check", q[1]))
    return None if d is None else float(d[0])


@dataclass
class Truth:
    """Exact quantities of one episode (true task line = the episode's goal).
    pred (102,)     exact probabilities in the query layout (the oracle arm's predictions; nan if impossible);
    T0 (6,)         true root take probabilities;
    LJ (6,4)        true joint look outcomes at the root (LOOK_OUTCOMES order);
    TLf (6,4,6)     true goal-take probabilities after each true look outcome (nan where the outcome is impossible);
    LK (6,)         true probability that a check reports locked;
    TCf (6,2,6)     true goal-take probabilities after each check outcome (locked, unlocked);
    cls (102,)      query classes."""
    pred: np.ndarray
    T0: np.ndarray
    LJ: np.ndarray
    TLf: np.ndarray
    LK: np.ndarray
    TCf: np.ndarray
    cls: np.ndarray


def _nan(v):
    return np.nan if v is None else v


def truth(spec, gen: str) -> Truth:
    goal = spec.task
    h = WC.freeze_hist(spec.prefix)
    pred = np.array([_nan(_exact(gen, goal, hh, q)) for hh, q in layout_queries(goal, h)])
    T0 = pred[SL_T0].copy()
    LJ = np.array([WC.obs_dist(gen, goal, h, ("look", b)) for b in range(1, NB + 1)])
    TLf = np.full((NB, 4, NB), np.nan)
    for b in range(1, NB + 1):
        for j, o in enumerate(LOOK_OUTCOMES):
            if LJ[b - 1, j] > 0:
                hh = h + ((("look", b), o),)
                TLf[b - 1, j] = [_nan(_exact(gen, goal, hh, ("take", goal, bb))) for bb in range(1, NB + 1)]
    LK = pred[SL_L0].copy()
    TCf = np.full((NB, 2, NB), np.nan)
    for b in range(1, NB + 1):
        for j, lk in enumerate(BRANCH_LOCK):
            pr = LK[b - 1] if lk else 1 - LK[b - 1]
            if pr > 0:
                hh = check_branch_hist(h, b, lk)
                TCf[b - 1, j] = [_nan(_exact(gen, goal, hh, ("take", goal, bb))) for bb in range(1, NB + 1)]
    return Truth(pred, T0, LJ, TLf, LK, TCf, query_classes(goal, h))


def blind_pred(spec, gen: str) -> np.ndarray:
    """The transcript-blind baseline's predictions: exact probabilities with the prefix removed (the planner's own
    hypothetical step kept). Used only by the competence gate's decision criterion."""
    goal = spec.task
    return np.array([_nan(_exact(gen, goal, hh, q)) for hh, q in layout_queries(goal, ())])


def stack_truth(trs: list) -> dict:
    return {k: np.stack([getattr(t, k) for t in trs]) for k in ("pred", "T0", "LJ", "TLf", "LK", "TCf", "cls")}


# ------------------------------------------------------------------------------------------------ planners


def _parts(P: np.ndarray):
    """(E,102) -> root takes (E,6), see (E,6), lock (E,6), look-branch takes (E,6,2,6), check-branch take of b (E,6,2)."""
    P = np.asarray(P, dtype=float)
    return (P[:, SL_T0], P[:, SL_S0], P[:, SL_L0], P[:, SL_TL].reshape(-1, NB, 2, NB),
            P[:, SL_TC].reshape(-1, NB, 2))


def _argmax_first(Q: np.ndarray) -> np.ndarray:
    """Index of the maximum along the last axis; ties within TIE go to the lowest index (the layout's priority: quit,
    then takes by box, then looks, then checks)."""
    m = Q.max(axis=-1, keepdims=True)
    return np.argmax(Q >= m - TIE, axis=-1)


def branch_take_preds(P: np.ndarray) -> np.ndarray:
    """(E,6,6,...) predicted goal-take probabilities per branch: look branches (E,6,2,6) and check branches (E,6,2,6),
    the latter with the root predictions for every box but the checked one."""
    T, _, _, TL, TC = _parts(P)
    E = P.shape[0]
    TCb = np.repeat(np.repeat(T[:, None, None, :], NB, axis=1), 2, axis=2).copy()   # (E,6,2,6)
    for b in range(NB):
        TCb[:, b, :, b] = TC[:, b, :]
    return TL, TCb


def step2_decisions(TB: np.ndarray, c_fail: float) -> np.ndarray:
    """(...,6) predicted take probabilities -> decision 0 quit or b in 1..6 (take when p(1 + c) - c > 0; ties with
    quitting go to quitting)."""
    q = np.concatenate([np.zeros(TB.shape[:-1] + (1,)), TB * (1 + c_fail) - c_fail], axis=-1)
    return _argmax_first(q)


def _step2_value_pred(TB: np.ndarray, c_fail: float) -> np.ndarray:
    return np.maximum(0.0, (TB * (1 + c_fail) - c_fail).max(axis=-1))


@dataclass
class Plan:
    root: np.ndarray      # (E,) 0 quit, 1..6 take b, 7..12 look b, 13..18 check b
    look: np.ndarray      # (E,6,2) step-2 decision in each look branch (seen, not seen)
    check: np.ndarray     # (E,6,2) step-2 decision in each check branch (locked, unlocked)


def voi_root_q(P: np.ndarray, env: Env) -> np.ndarray:
    """(E,19) the predicted value of each root action under the plan's best continuation."""
    T, S, Lk, _, _ = _parts(P)
    TL, TCb = branch_take_preds(P)
    c, ci = env.c_fail, env.c_info
    VL = _step2_value_pred(TL, c)       # (E,6,2)
    VC = _step2_value_pred(TCb, c)      # (E,6,2)
    q_take = T * (1 + c) - c
    q_look = -ci + S * VL[:, :, 0] + (1 - S) * VL[:, :, 1]
    q_check = -ci + Lk * VC[:, :, 0] + (1 - Lk) * VC[:, :, 1]
    return np.concatenate([np.zeros((P.shape[0], 1)), q_take, q_look, q_check], axis=1)


def voi_plan(P: np.ndarray, env: Env) -> Plan:
    TL, TCb = branch_take_preds(P)
    return Plan(_argmax_first(voi_root_q(P, env)), step2_decisions(TL, env.c_fail), step2_decisions(TCb, env.c_fail))


def thr_plan(P: np.ndarray, env: Env, hists: list) -> Plan:
    """Threshold planner: at the root take the best box if its predicted probability reaches TAU_ROOT (lowest box on
    ties), else look into the lowest box not yet looked into (else the least-looked, lowest); step 2 as the VOI plan."""
    T = _parts(P)[0]
    E = T.shape[0]
    root = np.zeros(E, dtype=int)
    best = _argmax_first(np.round(T, 12))
    for e in range(E):
        if T[e, best[e]] >= TAU_ROOT:
            root[e] = 1 + best[e]
        else:
            looks = {b: 0 for b in range(1, NB + 1)}
            for a, _ in hists[e]:
                if a[0] == "look":
                    looks[a[1]] += 1
            m = min(looks.values())
            root[e] = 6 + min(b for b in looks if looks[b] == m)
    TL, TCb = branch_take_preds(P)
    return Plan(root, step2_decisions(TL, env.c_fail), step2_decisions(TCb, env.c_fail))


def action_of(idx: int) -> tuple:
    if idx == 0:
        return ("quit",)
    if idx <= 6:
        return ("take", idx)
    if idx <= 12:
        return ("look", idx - 6)
    return ("check", idx - 12)


def _kind(idx: int) -> str:
    return "quit" if idx == 0 else "take" if idx <= 6 else "gather"


# ------------------------------------------------------------------------------------------------ exact evaluation
#
# True children (36 per episode): look b with each of the 4 true outcomes (index 4(b-1) + j), then check b locked /
# unlocked (index 24 + 2(b-1) + l). A plan's step-2 decision at a true child is its branch decision for the goal-relevant
# part of the outcome.

N_TRUE_CHILD = 36
_GOAL_SEEN = {0: np.array([o.__contains__(0) for o in LOOK_OUTCOMES]),
              1: np.array([o.__contains__(1) for o in LOOK_OUTCOMES])}


def child_decisions(plan: Plan, goals: np.ndarray) -> np.ndarray:
    """(E,36) the plan's step-2 decision at each true child."""
    E = len(goals)
    out = np.zeros((E, N_TRUE_CHILD), dtype=int)
    for e in range(E):
        seen = _GOAL_SEEN[int(goals[e])]
        for b in range(NB):
            for j in range(4):
                out[e, 4 * b + j] = plan.look[e, b, 0 if seen[j] else 1]
            out[e, 24 + 2 * b] = plan.check[e, b, 0]
            out[e, 24 + 2 * b + 1] = plan.check[e, b, 1]
    return out


def true_child_takes(tr: dict) -> np.ndarray:
    """(E,36,6) true goal-take probabilities at each true child (nan where unreachable)."""
    E = tr["TLf"].shape[0]
    return np.concatenate([tr["TLf"].reshape(E, 24, NB), tr["TCf"].reshape(E, 12, NB)], axis=1)


def child_reach(tr: dict) -> np.ndarray:
    """(E,19,36) true probability of reaching each true child given each root action (zero rows: quit, takes)."""
    E = tr["T0"].shape[0]
    R = np.zeros((E, N_ROOT_ACTIONS, N_TRUE_CHILD))
    for b in range(NB):
        R[:, 7 + b, 4 * b:4 * b + 4] = tr["LJ"][:, b, :]
        R[:, 13 + b, 24 + 2 * b] = tr["LK"][:, b]
        R[:, 13 + b, 24 + 2 * b + 1] = 1 - tr["LK"][:, b]
    return R


def _true_value_of(dec: np.ndarray, pt: np.ndarray, c_fail: float) -> np.ndarray:
    """True value of step-2 decisions dec (E,36) given true child take probabilities pt (E,36,6)."""
    p = np.take_along_axis(np.nan_to_num(pt), np.clip(dec - 1, 0, NB - 1)[..., None], axis=-1)[..., 0]
    return np.where(dec == 0, 0.0, p * (1 + c_fail) - c_fail)


def q_true(tr: dict, child_dec: np.ndarray, env: Env) -> np.ndarray:
    """(E,19) true value of each root action followed by the given step-2 decisions."""
    c, ci = env.c_fail, env.c_info
    v = _true_value_of(child_dec, true_child_takes(tr), c)
    R = child_reach(tr)
    out = np.zeros((tr["T0"].shape[0], N_ROOT_ACTIONS))
    out[:, 1:7] = tr["T0"] * (1 + c) - c
    out[:, 7:] = -ci + np.einsum("eak,ek->ea", R[:, 7:, :], v)
    return out


def evaluate(tr: dict, plan: Plan, goals: np.ndarray, env: Env) -> np.ndarray:
    """True expected return of a plan per episode."""
    Q = q_true(tr, child_decisions(plan, goals), env)
    return Q[np.arange(len(goals)), plan.root]


def oracle_plan(tr: dict, env: Env) -> Plan:
    return voi_plan(np.nan_to_num(tr["pred"]), env)


# ------------------------------------------------------------------------------------------------ flips and decomposition

FLIP_CLASSES = ("settled_take", "commit_vs_gather", "commit_vs_quit", "wrong_box", "settled_take_rev",
                "gather_vs_commit", "quit_vs_commit", "gather_vs_quit", "quit_vs_gather", "other_gather")
OPTIMISTIC = ("settled_take", "commit_vs_gather", "commit_vs_quit")      # G commits (or commits to a settled box)
PESSIMISTIC = ("settled_take_rev", "gather_vs_commit", "quit_vs_commit")   # ... where N does, the mirror images


def flip_class(a_g: int, a_n: int, g_settled: bool, n_settled: bool) -> str | None:
    """Class of a decision flip between the goal-conditioned action a_g and the neutral action a_n (None if they agree).
    *_settled: the arm's action is a take whose true success probability is 0. The classes are mirror-symmetric: each
    OPTIMISTIC class has a PESSIMISTIC mirror obtained by swapping the arms."""
    if a_g == a_n:
        return None
    kg, kn = _kind(a_g), _kind(a_n)
    if kg == "take" and kn == "take":
        if g_settled and not n_settled:
            return "settled_take"
        if n_settled and not g_settled:
            return "settled_take_rev"
        return "wrong_box"
    if kg == "take":
        return "settled_take" if g_settled else {"gather": "commit_vs_gather", "quit": "commit_vs_quit"}[kn]
    if kn == "take":
        return "settled_take_rev" if n_settled else {"gather": "gather_vs_commit", "quit": "quit_vs_commit"}[kg]
    if kg == "gather" and kn == "gather":
        return "other_gather"
    return "gather_vs_quit" if kg == "gather" else "quit_vs_gather"


def _settled(dec: int, p_true_row: np.ndarray) -> bool:
    return bool(0 < dec <= NB and np.nan_to_num(p_true_row[dec - 1]) <= 1e-12)


def decompose(tr: dict, goals: np.ndarray, PG: np.ndarray, PN: np.ndarray, env: Env, child_classes: bool = True) -> dict:
    """Per-episode decomposition of the VOI planner's line cost (design section 5).

    V_G, V_N, C = V_N - V_G; A_root and child_term (C = A_root + child_term exactly); the root flip and its class; the
    flips at true children reached by the goal-conditioned arm, with reach and regret; the planner-internal root margin
    m = Q_N(a_N) - Q_N(a') and the decision-unit distortion D = [Q_G(a') - Q_N(a')] - [Q_G(a_N) - Q_N(a_N)], a' the
    goal-conditioned arm's best action other than a_N, so that the root decision flips exactly when D > m (up to ties)."""
    E = len(goals)
    ix = np.arange(E)
    pg, pn = voi_plan(PG, env), voi_plan(PN, env)
    dG, dN = child_decisions(pg, goals), child_decisions(pn, goals)
    QN = q_true(tr, dN, env)
    VN = QN[ix, pn.root]
    VG = evaluate(tr, pg, goals, env)
    A_root = VN - QN[ix, pg.root]
    pt = true_child_takes(tr)
    A_child = _true_value_of(dN, pt, env.c_fail) - _true_value_of(dG, pt, env.c_fail)
    R = child_reach(tr)[ix, pg.root]                    # (E,36)
    child_term = (R * A_child).sum(axis=1)
    T0 = tr["T0"]
    root_cls = [flip_class(int(pg.root[e]), int(pn.root[e]), _settled(int(pg.root[e]), T0[e]),
                           _settled(int(pn.root[e]), T0[e])) for e in range(E)]
    child_cls = []
    for e in (range(E) if child_classes else ()):
        row = []
        for k in range(N_TRUE_CHILD):
            if R[e, k] <= 0 or dG[e, k] == dN[e, k]:
                row.append(None)
                continue
            row.append(flip_class(int(dG[e, k]), int(dN[e, k]), _settled(int(dG[e, k]), pt[e, k]),
                                  _settled(int(dN[e, k]), pt[e, k])))
        child_cls.append(row)
    QGp, QNp = voi_root_q(PG, env), voi_root_q(PN, env)
    alt = QGp.copy()
    alt[ix, pn.root] = -np.inf
    a_alt = _argmax_first(alt)
    m = QNp[ix, pn.root] - QNp[ix, a_alt]
    D = (QGp[ix, a_alt] - QNp[ix, a_alt]) - (QGp[ix, pn.root] - QNp[ix, pn.root])
    return {"V_G": VG, "V_N": VN, "C": VN - VG, "A_root": A_root, "child_term": child_term,
            "root_G": pg.root, "root_N": pn.root, "root_flip": pg.root != pn.root, "root_cls": root_cls,
            "dec_G": dG, "dec_N": dN, "reach_G": R, "A_child": A_child, "child_cls": child_cls,
            "margin_root": m, "D_root": D, "alt_root": a_alt}


def hybrid(PG: np.ndarray, PN: np.ndarray, cls: np.ndarray, classes: tuple) -> np.ndarray:
    """The goal-conditioned arm's predictions on queries of the named classes, the neutral arm's elsewhere (route
    attribution, design section 5.4). cls (E,102)."""
    return np.where(np.isin(cls, classes), PG, PN)


# ------------------------------------------------------------------------------------------------ realised episodes


def realise(spec, P: np.ndarray, env: Env, planner: str = "voi") -> dict:
    """One realised episode (common random numbers: W8's look noise) under predictions P (102,). Secondary outcome."""
    h = WC.freeze_hist(spec.prefix)
    plan = voi_plan(P[None, :], env) if planner == "voi" else thr_plan(P[None, :], env, [h])
    r = int(plan.root[0])
    st = PL.EpisodeState.start(spec, env.params())
    a = action_of(r)
    if a[0] == "quit":
        return {"ret": 0.0, "success": 0, "actions": [a]}
    if a[0] == "take":
        o = WC.apply(st, ("take", spec.task, a[1]))
        return {"ret": 1.0 if o else -env.c_fail, "success": int(bool(o)), "actions": [a]}
    act = ("look", a[1]) if a[0] == "look" else ("check", a[1])
    o = WC.apply(st, act)
    if act[0] == "look":
        d = int(plan.look[0, a[1] - 1, 0 if spec.task in o else 1])
    else:
        d = int(plan.check[0, a[1] - 1, 0 if o else 1])
    if d == 0:
        return {"ret": -env.c_info, "success": 0, "actions": [a, ("quit",)]}
    o2 = WC.apply(st, ("take", spec.task, d))
    return {"ret": -env.c_info + (1.0 if o2 else -env.c_fail), "success": int(bool(o2)), "actions": [a, ("take", d)]}


# ------------------------------------------------------------------------------------------------ symmetrised parts

MIRROR = {"settled_take": "settled_take_rev", "settled_take_rev": "settled_take",
          "commit_vs_gather": "gather_vs_commit", "gather_vs_commit": "commit_vs_gather",
          "commit_vs_quit": "quit_vs_commit", "quit_vs_commit": "commit_vs_quit",
          "gather_vs_quit": "quit_vs_gather", "quit_vs_gather": "gather_vs_quit",
          "wrong_box": "wrong_box", "other_gather": "other_gather"}


def class_contributions(dec: dict) -> dict:
    """Per episode, for each flip class: (root contribution A_root * 1[class], child contribution sum r A 1[class],
    root indicator, reach-weighted child count)."""
    E = len(dec["C"])
    out = {k: np.zeros((4, E)) for k in FLIP_CLASSES}
    for e in range(E):
        c = dec["root_cls"][e]
        if c is not None:
            out[c][0, e] += dec["A_root"][e]
            out[c][2, e] += 1.0
        for j, ck in enumerate(dec["child_cls"][e]):
            if ck is not None:
                out[ck][1, e] += dec["reach_G"][e, j] * dec["A_child"][e, j]
                out[ck][3, e] += dec["reach_G"][e, j]
    return out


def decompose_sym(tr: dict, goals: np.ndarray, PG: np.ndarray, PN: np.ndarray, env: Env) -> dict:
    """The decomposition symmetrised over the two arms (review finding 1). A component computed with the goal arm as
    the visiting arm is biased under no distortion, because each arm reaches a branch partly because its own noisy
    predictions favoured it (winner's curse). With dec the decomposition and rev the one with the arms swapped
    (C_rev = -C), the symmetrised parts

        root = (A_root - A_root_rev) / 2,   child = (child_term - child_term_rev) / 2,
        class k: (contribution_k(dec) - contribution_mirror(k)(rev)) / 2,

    still sum exactly to C. Swapping the arms changes the sign of root, child and D_sym = (D - D_rev) / 2, and maps
    class k onto minus its mirror class; so under exchangeable arms (no distortion) root, child, D_sym and every PAIR
    (a class plus its mirror: commit-versus-gather disagreements in either direction, and so on) have mean zero
    (test). Route readings are therefore made per pair, with the direction given by the rates."""
    dec = decompose(tr, goals, PG, PN, env)
    rev = decompose(tr, goals, PN, PG, env)
    cd, cr = class_contributions(dec), class_contributions(rev)
    cls = {}
    for k in FLIP_CLASSES:
        mk = MIRROR[k]
        cls[k] = {"root": 0.5 * (cd[k][0] - cr[mk][0]), "child": 0.5 * (cd[k][1] - cr[mk][1]),
                  "root_rate": 0.5 * (cd[k][2] + cr[mk][2]), "child_rate": 0.5 * (cd[k][3] + cr[mk][3])}
    pairs = {}
    for name, ks in PAIRS.items():
        pairs[name] = {"root": sum(cls[k]["root"] for k in ks), "child": sum(cls[k]["child"] for k in ks)}
    return {"dec": dec, "rev": rev, "C": dec["C"], "root": 0.5 * (dec["A_root"] - rev["A_root"]),
            "child": 0.5 * (dec["child_term"] - rev["child_term"]), "classes": cls, "pairs": pairs,
            "D_sym": 0.5 * (dec["D_root"] - rev["D_root"])}


PAIRS = {"settled_take": ("settled_take", "settled_take_rev"), "commit_gather": ("commit_vs_gather", "gather_vs_commit"),
         "commit_quit": ("commit_vs_quit", "quit_vs_commit"), "gather_quit": ("gather_vs_quit", "quit_vs_gather"),
         "wrong_box": ("wrong_box",), "other_gather": ("other_gather",)}
