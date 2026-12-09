"""Minimal finite environment for the task-invariance theory note (notes/research/theory_task_invariance.md).

CPU only, numpy only, about a minute on a laptop. Nothing here touches a model, the cluster or any run output.

World. K receptacles and N objects. The hidden state s gives each object's receptacle, or "absent"; each object is
present with probability p_present, in a uniformly chosen receptacle. The task g names one present object (drawn with
weights task_w among the present ones), so the task line is evidence that its object exists unless p_present = 1.
Actions: look(r), which reports the objects in r (each missed independently with probability kappa; kappa = 0 in the
main runs), and take(x, r), which succeeds iff x is in r. The state is static. An episode ends when the goal object is
taken, or after `horizon` actions. Dynamics and observations do not depend on g.

Logging policies (all mix an exploratory component, uniform over every action, with probability eps):
  U     uniform tester (eps = 1).
  S     same-information: takes the goal object where the history showed it; otherwise looks into an unexamined
        receptacle that the history has not excluded, or with probability `guess` tries a take there.
  P     privileged: takes the goal object where the history showed it; otherwise, knowing the layout, either takes it
        directly from its true receptacle (probability `direct`) or looks there first.
  P5    P with eps = 0.5.
  PR    P's action sequences replayed on a fresh layout drawn from p(s | g) (actions no longer depend on the state).
  R     P's trajectories with the task line replaced by an independent draw (goal randomization).
  RS    the same for S.
  Rsel  P's trajectories with the task line redrawn only on take transitions whose outcome the history determines.
  C     P's trajectories plus, for every determined take, a copy with another task line and the same outcome.
  Q     P's trajectories with every take outcome replaced by the exact interventional probability T_g(success | h, a)
        under the logged (real) task: a soft target, so selection is removed from the take replies.

Quantities computed:
  * the interventional target T_g(o | h, a), exactly, by enumeration of states (actions treated as set);
  * the exact logged conditional p_log(o | h, g, a) of U, S, P, P5 and R (Bayes over states with the policy factors);
  * four learners trained on Monte-Carlo logged data: a noisy reader that sees the history's verdict through a noisy
    channel, a window count model that sees only the last k steps, and logistic regressions with and without the
    verdict feature.
Effects are aligned task (names the queried object) minus swapped task (names another present object), on the
probability scale and in log-odds (nats), on determined failures ("DF") and on undetermined takes ("U").

Usage:  python scripts/research/theory_sim.py [--episodes 40000] [--items 300] [--out results.json] [--quick]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

ABSENT = -1
DF, DS, UND = "DF", "DS", "U"   # history verdict on a take: determined failure, determined success, undetermined


# ----------------------------------------------------------------------------------------------------------- world
@dataclass(frozen=True)
class World:
    n_rec: int = 3
    n_obj: int = 3
    p_present: float = 0.5
    task_w: tuple = (1.0, 1.0, 1.0)
    kappa: float = 0.0          # look miss probability (0: looks are complete)
    horizon: int = 5

    def actions(self):
        acts = [("L", r) for r in range(self.n_rec)]
        acts += [("T", x, r) for x in range(self.n_obj) for r in range(self.n_rec)]
        return acts

    def states(self):
        """All states with at least one present object, and their prior probabilities (normalized)."""
        out, ps = [], []
        for s in itertools.product(range(-1, self.n_rec), repeat=self.n_obj):
            if all(v == ABSENT for v in s):
                continue
            p = 1.0
            for v in s:
                p *= (1 - self.p_present) if v == ABSENT else self.p_present / self.n_rec
            out.append(s)
            ps.append(p)
        ps = np.array(ps)
        return out, ps / ps.sum()

    def p_task(self, g, s):
        """p(g | s): a present object, drawn with weights task_w."""
        if s[g] == ABSENT:
            return 0.0
        z = sum(self.task_w[x] for x in range(self.n_obj) if s[x] != ABSENT)
        return self.task_w[g] / z


def obs_lik(world, s, a, o):
    """p(o | s, a). Look observations are frozensets of reported objects."""
    if a[0] == "T":
        return 1.0 if (s[a[1]] == a[2]) == bool(o) else 0.0
    r = a[1]
    p = 1.0
    for x in range(world.n_obj):
        here = s[x] == r
        if x in o:
            if not here:
                return 0.0
            p *= 1 - world.kappa
        elif here:
            p *= world.kappa
    return p


def sample_obs(world, s, a, rng):
    if a[0] == "T":
        return int(s[a[1]] == a[2])
    return frozenset(x for x in range(world.n_obj) if s[x] == a[1] and rng.random() >= world.kappa)


# ------------------------------------------------------------------------------------------ reading the history
@dataclass
class Knowledge:
    """What the history shows under the naive rule "looks are complete" (exact when kappa = 0)."""
    known_at: dict = field(default_factory=dict)       # object -> receptacle where it was seen or taken
    excluded: dict = field(default_factory=dict)       # object -> set of receptacles shown not to hold it
    looked: set = field(default_factory=set)
    n_looks: int = 0
    n_failed: int = 0
    any_success: bool = False


def parse(world, h):
    k = Knowledge(excluded={x: set() for x in range(world.n_obj)})
    for a, o in h:
        if a[0] == "L":
            r = a[1]
            k.looked.add(r)
            k.n_looks += 1
            for x in range(world.n_obj):
                if x in o:
                    k.known_at[x] = r
                else:
                    k.excluded[x].add(r)
        else:
            x, r = a[1], a[2]
            if o:
                k.known_at[x] = r
                k.any_success = True
            else:
                k.excluded[x].add(r)
                k.n_failed += 1
    for x, r in k.known_at.items():
        k.excluded[x] |= set(range(world.n_rec)) - {r}
    return k


def verdict(k, a):
    """The history's verdict on take(x, r) under the naive rule."""
    x, r = a[1], a[2]
    if k.known_at.get(x) == r:
        return DS
    if r in k.excluded[x]:
        return DF
    return UND


def truly_determined_fail(world, h, a, states):
    """Failure is determined by h under the TRUE dynamics: x is in r in no state consistent with h."""
    for s in states:
        if s[a[1]] == a[2] and all(obs_lik(world, s, b, o) > 0 for b, o in h):
            return False
    return True


# ----------------------------------------------------------------------------------------------------- policies
@dataclass(frozen=True)
class Policy:
    kind: str              # "U", "S" or "P"
    eps: float = 0.2
    guess: float = 0.0     # S: probability of trying a take in an unexamined receptacle instead of looking
    direct: float = 0.5    # P: probability of taking directly from the true receptacle instead of looking first


def policy_dist(world, pol, k, g, s):
    """pi(a | h, g, [s]) as a dict over actions; k = parse(world, h)."""
    acts = world.actions()
    dist = {a: pol.eps / len(acts) for a in acts} if pol.kind != "U" else {a: 1 / len(acts) for a in acts}
    if pol.kind == "U":
        return dist
    w = 1 - pol.eps
    if g in k.known_at:
        dist[("T", g, k.known_at[g])] += w
        return dist
    if pol.kind == "P":
        r = s[g]
        if r == ABSENT:     # only reachable for a task line that is not this episode's (never under P's own data)
            for a in acts:
                dist[a] += w / len(acts)
            return dist
        dist[("T", g, r)] += w * pol.direct
        dist[("L", r)] += w * (1 - pol.direct)
        return dist
    cand = [r for r in range(world.n_rec) if r not in k.excluded[g]]
    if not cand:
        for a in acts:
            dist[a] += w / len(acts)
        return dist
    unlooked = [r for r in cand if r not in k.looked] or cand
    for r in cand:
        dist[("T", g, r)] += w * pol.guess / len(cand)
    for r in unlooked:
        dist[("L", r)] += w * (1 - pol.guess) / len(unlooked)
    return dist


POLICIES = {
    "U": Policy("U", eps=1.0),
    "S": Policy("S", eps=0.2, guess=0.3),
    "P": Policy("P", eps=0.2, direct=0.5),
    "P5": Policy("P", eps=0.5, direct=0.5),
}


# --------------------------------------------------------------------------------------------- exact conditionals
def _policy_factor(world, pol, h, a, g, s, prefix_k):
    """prod_t pi(a_t | h_{<t}, g, s) * pi(a | h, g, s), with the episode-continuation constraint."""
    f = 1.0
    for t, (b, o) in enumerate(h):
        f *= policy_dist(world, pol, prefix_k[t], g, s)[b]
        if f == 0.0:
            return 0.0
        if b[0] == "T" and b[1] == g and o:          # the episode would have ended here
            return 0.0
    return f * policy_dist(world, pol, prefix_k[len(h)], g, s)[a]


def exact_success(world, h, g, a, arm, states, prior):
    """P(take a succeeds | h, g, a) under the target ("T") or the logged joint of arm in U, S, P, P5, R, RS."""
    prefix_k = [parse(world, h[:t]) for t in range(len(h) + 1)] if arm != "T" else None
    num = den = 0.0
    for s, ps in zip(states, prior):
        lik = ps
        for b, o in h:
            lik *= obs_lik(world, s, b, o)
            if lik == 0.0:
                break
        if lik == 0.0:
            continue
        if arm == "T":
            w = lik * world.p_task(g, s)
        elif arm in ("R", "RS"):          # logged g independent of the episode: marginalize the real task
            pol = POLICIES["P" if arm == "R" else "S"]
            w = lik * sum(world.p_task(gr, s) * _policy_factor(world, pol, h, a, gr, s, prefix_k)
                          for gr in range(world.n_obj))
        else:
            w = lik * world.p_task(g, s) * _policy_factor(world, POLICIES[arm], h, a, g, s, prefix_k)
        den += w
        if s[a[1]] == a[2]:
            num += w
    return num / den if den > 0 else float("nan")


# --------------------------------------------------------------------------------------------- logged data (MC)
def run_episode(world, pol, rng, states, prior, s=None, g=None):
    if s is None:
        s = states[rng.choice(len(states), p=prior)]
    if g is None:
        present = [x for x in range(world.n_obj) if s[x] != ABSENT]
        w = np.array([world.task_w[x] for x in present])
        g = present[rng.choice(len(present), p=w / w.sum())]
    acts = world.actions()
    h = []
    for _ in range(world.horizon):
        d = policy_dist(world, pol, parse(world, tuple(h)), g, s)
        p = np.array([d[a] for a in acts])
        a = acts[rng.choice(len(acts), p=p / p.sum())]
        o = sample_obs(world, s, a, rng)
        h.append((a, o))
        if a[0] == "T" and a[1] == g and o:
            break
    return s, g, tuple(h)


def replay(world, g, actions, rng, states, prior):
    """PR: replay an action sequence on a fresh layout drawn from p(s | g)."""
    w = prior * np.array([world.p_task(g, s) for s in states])
    s = states[rng.choice(len(states), p=w / w.sum())]
    h = []
    for a in actions:
        o = sample_obs(world, s, a, rng)
        h.append((a, o))
        if a[0] == "T" and a[1] == g and o:
            break
    return s, g, tuple(h)


def take_records(world, episodes):
    """One record per take transition: (history prefix, logged task, action, outcome, verdict)."""
    recs = []
    for _s, g, h in episodes:
        for t, (a, o) in enumerate(h):
            if a[0] == "T":
                prefix = h[:t]
                recs.append((prefix, g, a, int(o), verdict(parse(world, prefix), a)))
    return recs


def make_arms(world, n_ep, seed, states, prior):
    rng = np.random.default_rng(seed)
    eps = {}
    for name in ("U", "S", "P", "P5"):
        eps[name] = [run_episode(world, POLICIES[name], rng, states, prior) for _ in range(n_ep)]
    eps["PR"] = [replay(world, g, [a for a, _ in h], rng, states, prior) for _s, g, h in eps["P"]]
    recs = {k: take_records(world, v) for k, v in eps.items()}

    def redraw(g_list):
        return [g_list[i] for i in rng.permutation(len(g_list))]

    for name, src in (("R", "P"), ("RS", "S")):      # task line of another episode: independent of this one
        new_g = redraw([g for _s, g, _h in eps[src]])
        recs[name] = take_records(world, [(s, ng, h) for (s, _g, h), ng in zip(eps[src], new_g)])
    # Rsel: redraw the task line only on determined takes (from the marginal of logged task lines)
    marg = [g for _s, g, _h in eps["P"]]
    recs["Rsel"] = [(h, (marg[rng.integers(len(marg))] if v != UND else g), a, o, v)
                    for h, g, a, o, v in recs["P"]]
    # C: P's records plus a copy of every determined take with another task line
    extra = []
    for h, g, a, o, v in recs["P"]:
        if v != UND:
            others = [x for x in range(world.n_obj) if x != g]
            extra.append((h, others[rng.integers(len(others))], a, o, v))
    recs["C"] = recs["P"] + extra
    # Q: soft interventional targets on P's takes
    cache = {}
    q = []
    for h, g, a, _o, v in recs["P"]:
        key = (h, g, a)
        if key not in cache:
            cache[key] = exact_success(world, h, g, a, "T", states, prior)
        q.append((h, g, a, cache[key], v))
    recs["Q"] = q
    return recs


# ------------------------------------------------------------------------------------------------------ learners
def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


class NoisyReader:
    """Sees (verdict through a symmetric noisy channel with error eta, whether the task names the queried object).
    Bayes-optimal given those inputs: p(o | verdict~, match), from the logged counts."""

    def __init__(self, recs, eta):
        self.eta = eta
        self.cats = (DF, DS, UND)
        self.n = {(v, m, o): 0.5 for v in self.cats for m in (0, 1) for o in (0, 1)}   # Jeffreys smoothing
        for _h, g, a, o, v in recs:          # o may be a soft target in [0, 1] (arm Q)
            m = int(a[1] == g)
            self.n[(v, m, 1)] += o
            self.n[(v, m, 0)] += 1 - o

    def _conf(self, vt, v):
        return 1 - self.eta if vt == v else self.eta / 2

    def predict(self, v_true, m):
        """Expected probability and expected log-odds over the reading noise."""
        ep = el = 0.0
        for vt in self.cats:
            c = self._conf(vt, v_true)
            num = sum(self._conf(vt, v) * self.n[(v, m, 1)] for v in self.cats)
            den = num + sum(self._conf(vt, v) * self.n[(v, m, 0)] for v in self.cats)
            p = num / den
            ep += c * p
            el += c * logit(p)
        return ep, el


class WindowCounts:
    """Count model on (last k steps of the history, task, action), shrunk toward p(o | task names object)."""

    def __init__(self, recs, k, alpha=2.0):
        self.k, self.alpha = k, alpha
        self.c = {}
        base = {0: [0.5, 1.0], 1: [0.5, 1.0]}
        for h, g, a, o, _v in recs:
            key = (h[-k:] if k else (), g, a)
            n1, n = self.c.get(key, (0, 0))
            self.c[key] = (n1 + o, n + 1)
            m = int(a[1] == g)
            base[m][0] += o
            base[m][1] += 1
        self.base = {m: b[0] / b[1] for m, b in base.items()}

    def predict_one(self, h, g, a):
        n1, n = self.c.get((h[-self.k:] if self.k else (), g, a), (0, 0))
        p0 = self.base[int(a[1] == g)]
        p = (n1 + self.alpha * p0) / (n + self.alpha)
        return p, logit(p)


def features(world, h, g, a, with_verdict, with_object=True):
    k = parse(world, h)
    f = [1.0, float(a[1] == g), len(h) / world.horizon, k.n_looks / world.horizon, k.n_failed / world.horizon]
    f += [float(a[2] == r) for r in range(world.n_rec)]
    if with_object:
        f += [float(a[1] == x) for x in range(world.n_obj)]
    if with_verdict:
        v = verdict(k, a)
        f += [float(v == DF), float(v == DS)]
    return f


class Logistic:
    """L2-regularized logistic regression fitted by Newton's method (additive in the log-odds: misspecified)."""

    def __init__(self, world, recs, with_verdict, with_object=True, lam=1.0):
        self.world, self.wv, self.wo = world, with_verdict, with_object
        X = np.array([features(world, h, g, a, with_verdict, with_object) for h, g, a, _o, _v in recs])
        y = np.array([o for _h, _g, _a, o, _v in recs], dtype=float)
        w = np.zeros(X.shape[1])
        reg = lam * np.eye(X.shape[1])
        reg[0, 0] = 0.0
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            grad = X.T @ (p - y) + reg @ w
            H = (X * (p * (1 - p))[:, None]).T @ X + reg
            step = np.linalg.solve(H, grad)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w = w

    @property
    def w_match(self):
        return float(self.w[1])

    def predict_one(self, h, g, a):
        z = float(np.dot(self.w, features(self.world, h, g, a, self.wv, self.wo)))
        z = max(min(z, 30), -30)
        return 1 / (1 + math.exp(-z)), z


# ---------------------------------------------------------------------------------------------- evaluation items
def make_items(world, n_items, seed, states, prior, kind):
    """Random-tester histories (no successful take yet); queried take(x, r) with x present; swapped task y != x
    present. kind = DF (history determines failure under the naive rule) or U (undetermined)."""
    rng = np.random.default_rng(seed)
    items, seen = [], set()
    tester = POLICIES["U"]
    tries = 0
    while len(items) < n_items and tries < 200 * n_items:
        tries += 1
        s, g0, h = run_episode(world, tester, rng, states, prior)
        t = int(rng.integers(0, len(h) + 1))
        h = h[:t]
        k = parse(world, h)
        if k.any_success:
            continue
        present = [x for x in range(world.n_obj) if s[x] != ABSENT]
        if len(present) < 2:
            continue
        x = present[rng.integers(len(present))]
        r = int(rng.integers(world.n_rec))
        a = ("T", x, r)
        if verdict(k, a) != kind:
            continue
        ys = [y for y in present if y != x and len(k.excluded[y]) < world.n_rec]
        if not ys:
            continue
        y = ys[rng.integers(len(ys))]
        key = (h, x, r, y)
        if key in seen:
            continue
        seen.add(key)
        items.append({"h": h, "a": a, "aligned": x, "swapped": y})
    return items


def summarize(diffs_p, diffs_l):
    dp, dl = np.array(diffs_p), np.array(diffs_l)
    return {"prob_shift": float(dp.mean()), "nats": float(dl.mean()),
            "share_positive": float((dl > 1e-9).mean()), "n": int(len(dp))}


def eval_exact(world, items, arm, states, prior):
    dp, dl, pa = [], [], []
    for it in items:
        p1 = exact_success(world, it["h"], it["aligned"], it["a"], arm, states, prior)
        p0 = exact_success(world, it["h"], it["swapped"], it["a"], arm, states, prior)
        dp.append(p1 - p0)
        dl.append(logit(p1) - logit(p0) if 0 < p1 < 1 and 0 < p0 < 1 else 0.0)
        pa.append(p1)
    out = summarize(dp, dl)
    out["mean_p_aligned"] = float(np.mean(pa))
    return out


def eval_learner(world, items, pred):
    """pred(h, g, a) -> (p, log-odds)."""
    dp, dl = [], []
    for it in items:
        p1, l1 = pred(it["h"], it["aligned"], it["a"])
        p0, l0 = pred(it["h"], it["swapped"], it["a"])
        dp.append(p1 - p0)
        dl.append(l1 - l0)
    return summarize(dp, dl)


def eval_noisy(world, items, reader):
    dp, dl = [], []
    for it in items:
        v = verdict(parse(world, it["h"]), it["a"])
        p1, l1 = reader.predict(v, 1)
        p0, l0 = reader.predict(v, 0)
        dp.append(p1 - p0)
        dl.append(l1 - l0)
    return summarize(dp, dl)


def cell_gap(recs):
    """Logged success rate of takes on the task's object minus takes on other objects, all histories pooled, and
    among undetermined takes only: the correlation a learner that does not read the history can use."""
    out = {}
    for label, keep in (("all", lambda v: True), ("undetermined", lambda v: v == UND)):
        n = {(m, o): 0.0 for m in (0, 1) for o in (0, 1)}
        for _h, g, a, o, v in recs:
            if keep(v):
                n[(int(a[1] == g), 1)] += o
                n[(int(a[1] == g), 0)] += 1 - o
        r1 = n[(1, 1)] / max(1, n[(1, 0)] + n[(1, 1)])
        r0 = n[(0, 1)] / max(1, n[(0, 0)] + n[(0, 1)])
        out[label] = {"rate_task_object": r1, "rate_other_object": r0, "gap": r1 - r0,
                      "n_task_object": n[(1, 0)] + n[(1, 1)], "n_other": n[(0, 0)] + n[(0, 1)]}
    return out


# ------------------------------------------------------------------------------------------------------- driver
LOGGED_ARMS = ("U", "S", "P", "P5", "PR", "R", "RS", "Rsel", "C", "Q")
EXACT_ARMS = ("T", "U", "S", "P", "P5", "R")


def run_config(world, n_ep, n_items, seed, learners=True, exact=True):
    states, prior = world.states()
    out = {"world": world.__dict__ | {"task_w": list(world.task_w)}, "episodes_per_arm": n_ep}
    items = {kind: make_items(world, n_items, seed + 1, states, prior, kind) for kind in (DF, UND)}
    out["n_items"] = {k: len(v) for k, v in items.items()}
    if exact:
        out["exact"] = {kind: {arm: eval_exact(world, items[kind], arm, states, prior) for arm in EXACT_ARMS}
                        for kind in (DF, UND)}
    if not learners:
        return out
    recs = make_arms(world, n_ep, seed, states, prior)
    out["n_take_records"] = {k: len(v) for k, v in recs.items()}
    out["cell_gap"] = {k: cell_gap(v) for k, v in recs.items()}
    L = {}
    for arm in LOGGED_ARMS:
        r = recs[arm]
        res = {}
        for eta in (0.02, 0.1):
            nr = NoisyReader(r, eta)
            res[f"noisy_reader_eta{eta}"] = {kind: eval_noisy(world, items[kind], nr) for kind in (DF, UND)}
        for k in (0, 1):
            wc = WindowCounts(r, k)
            res[f"window_k{k}"] = {kind: eval_learner(world, items[kind], wc.predict_one) for kind in (DF, UND)}
        for wv in (False, True):
            lr = Logistic(world, r, with_verdict=wv)
            res[f"logistic_{'with' if wv else 'no'}_verdict"] = {
                kind: eval_learner(world, items[kind], lr.predict_one) for kind in (DF, UND)}
            res[f"logistic_{'with' if wv else 'no'}_verdict"]["w_match"] = lr.w_match
        L[arm] = res
    out["learners"] = L
    return out


def misspecification_demo(n_ep, n_items, seed):
    """R arm with unequal task weights: a logistic learner without object identity uses the match feature as a
    proxy for 'task-typical object', although the logged task line is independent of the episode."""
    world = World(task_w=(0.7, 0.2, 0.1))
    states, prior = world.states()
    items = make_items(world, n_items, seed + 1, states, prior, DF)
    recs = make_arms(world, n_ep, seed, states, prior)
    out = {"world": world.__dict__ | {"task_w": list(world.task_w)}}
    for arm in ("R", "S", "P"):
        for wo in (False, True):
            lr = Logistic(world, recs[arm], with_verdict=False, with_object=wo)
            out[f"{arm}_{'with' if wo else 'no'}_object_identity"] = {
                "w_match": lr.w_match, "DF": eval_learner(world, items, lr.predict_one)}
    return out


def occlusion_counterexample(n_items, seed):
    """Looks miss each object with probability 0.25. Items the naive rule calls determined failures (a look at r did
    not report x) are not determined under the true dynamics, and the exact target legitimately depends on g."""
    world = World(kappa=0.25)
    states, prior = world.states()
    items = make_items(world, n_items, seed + 1, states, prior, DF)
    truly = [it for it in items if truly_determined_fail(world, it["h"], it["a"], states)]
    naive_only = [it for it in items if not truly_determined_fail(world, it["h"], it["a"], states)]
    res = {"n_naive_DF": len(items), "n_truly_determined": len(truly)}
    if naive_only:
        res["target_on_naive_only_DF"] = eval_exact(world, naive_only, "T", states, prior)
    if truly:
        res["target_on_truly_DF"] = eval_exact(world, truly, "T", states, prior)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", type=int, default=40000)
    ap.add_argument("--items", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="small sizes, for a smoke run")
    args = ap.parse_args(argv)
    if args.quick:
        args.episodes, args.items = 3000, 40
    t0 = time.time()
    res = {"seed": args.seed}
    res["main_informative_task"] = run_config(World(), args.episodes, args.items, args.seed)
    print(f"main done {time.time() - t0:.0f}s", flush=True)
    res["uninformative_task"] = run_config(World(p_present=1.0), args.episodes, args.items, args.seed)
    print(f"uninformative done {time.time() - t0:.0f}s", flush=True)
    res["misspecification_R"] = misspecification_demo(args.episodes, args.items, args.seed)
    res["occlusion"] = occlusion_counterexample(args.items, args.seed)
    res["seconds"] = round(time.time() - t0, 1)
    print_tables(res)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
    return res


def print_tables(res):
    for cfg in ("main_informative_task", "uninformative_task"):
        r = res[cfg]
        print(f"\n## {cfg}  items {r['n_items']}")
        print("exact (prob shift / nats):")
        for kind in (DF, UND):
            row = "  ".join(f"{arm}: {v['prob_shift']:+.3f}/{v['nats']:+.2f}" for arm, v in r["exact"][kind].items())
            print(f"  {kind}: {row}")
        print("logged success-rate gap, task object minus other (all takes | undetermined takes):")
        print("  " + "  ".join(f"{a}: {g['all']['gap']:+.3f}|{g['undetermined']['gap']:+.3f}"
                                for a, g in r["cell_gap"].items()))
        learners = list(next(iter(r["learners"].values())).keys())
        for ln in learners:
            print(f"  {ln} on DF (prob shift / nats):")
            print("    " + "  ".join(f"{arm}: {r['learners'][arm][ln][DF]['prob_shift']:+.3f}/"
                                     f"{r['learners'][arm][ln][DF]['nats']:+.2f}" for arm in r["learners"]))
    print("\n## misspecification (R arm, unequal task weights), DF prob shift / nats / w_match")
    for k, v in res["misspecification_R"].items():
        if k != "world":
            print(f"  {k}: {v['DF']['prob_shift']:+.4f} / {v['DF']['nats']:+.3f} / {v['w_match']:+.3f}")
    print("\n## occlusion counterexample:", json.dumps(res["occlusion"], indent=None))
    print(f"\nseconds: {res['seconds']}")


if __name__ == "__main__":
    main()
