"""IL3: the house world in array form (notes/research/IL3_design.md, section 3).

Same world, policies and exact conditionals as `wf.research.house.world`, `wf.research.iterated.planners` and
`wf.research.w6.tester`, computed for many histories at once. Tests compare every function with those modules.

Actions are world.ACTIONS indices: 0-5 look in box 1..6, 6-11 take object 0, 12-17 take object 1, 18-23 check.
Observations are W6's symbolic outcome indices: 0 look: nothing, 1 look: object 0, 2 look: object 1, 3 look: both,
4 take worked, 5 take failed, 6 check: locked, 7 check: unlocked.
An episode batch is (task (N,), act (N, 6), obs (N, 6)); a history is a prefix of it, padded with -1.
"""
from __future__ import annotations

import numpy as np

from wf.research.house import world as W

K, NA, S, STEPS = W.K, W.N_ACTIONS, W.N_STATES, 6
OK, FAIL = 4, 5
GEN = "LR1"
LOCS = np.stack([W.S_LOC0, W.S_LOC1])                                    # (2, S)
LOCKS = W.S_LOCKS.astype(bool)                                          # (S, 6)
SUCC = np.stack([[(LOCS[o] == b + 1) & ~LOCKS[:, b] for b in range(K)] for o in (0, 1)])       # (2, 6, S)
N_FAIL = K - SUCC.sum(1)                                                # (2, S)
# where the goal object can be taken from in each state: box 1..6, or 0 (nowhere)
SIG = np.stack([np.where(SUCC[o].any(0), SUCC[o].argmax(0) + 1, 0) for o in (0, 1)])            # (2, S)


def obs_index(a: tuple, o) -> int:
    if a[0] == "look":
        return (1 if 0 in o else 0) + (2 if 1 in o else 0)
    if a[0] == "take":
        return OK if o else FAIL
    return 6 if o else 7


def obs_value(a: int, o: int):
    """world.py's observation object for action index a and outcome index o."""
    if a < 6:
        return frozenset(x for x in (0, 1) if o & (1 << x))
    return bool(o == OK) if a < 18 else bool(o == 6)


def _lik_table() -> np.ndarray:
    """(action, outcome, carried code, state) -> P(outcome | state, action, carried). Impossible pairs are 0."""
    t = np.zeros((NA, 8, 4, S))
    for a in range(NA):
        outs = range(4) if a < 6 else ((4, 5) if a < 18 else (6, 7))
        for c in range(4):
            car = frozenset(x for x in (0, 1) if c & (1 << x))
            for o in outs:
                t[a, o, c] = W._obs_lik(W.ACTIONS[a], obs_value(a, o), car)
    return t


_LIK = None


def lik() -> np.ndarray:
    global _LIK
    if _LIK is None:
        _LIK = _lik_table()
    return _LIK


PRIOR = {t: W.prior_vector(GEN, t) for t in range(3)}


class Know:
    """What each history shows (world.Know), as boolean arrays."""

    def __init__(self, n: int):
        self.looked = np.zeros((n, K), bool)
        self.seen = np.zeros((n, 2, K), bool)
        self.tried = np.zeros((n, 2, K), bool)
        self.locked = np.zeros((n, K), bool)
        self.unlocked = np.zeros((n, K), bool)
        self.carried = np.zeros((n, 2), bool)

    FIELDS = ("looked", "seen", "tried", "locked", "unlocked", "carried")

    def take(self, idx) -> "Know":
        k = Know(0)
        for f in self.FIELDS:
            setattr(k, f, getattr(self, f)[idx].copy())
        return k

    def put(self, idx, other: "Know") -> None:
        for f in self.FIELDS:
            getattr(self, f)[idx] = getattr(other, f)

    def update(self, a: np.ndarray, o: np.ndarray) -> None:
        typ, b = a // K, a % K
        i = np.flatnonzero((a >= 0) & (typ == 0))
        self.looked[i, b[i]] = True
        for x in (0, 1):
            j = i[(o[i] & (1 << x)) > 0]
            self.seen[j, x, b[j]] = True
            t = np.flatnonzero((a >= 0) & (typ == 1 + x))
            self.carried[t[o[t] == OK], x] = True
            f = t[o[t] == FAIL]
            self.tried[f, x, b[f]] = True
        c = np.flatnonzero((a >= 0) & (typ == 3))
        j = c[o[c] == 6]; self.locked[j, b[j]] = True
        j = c[o[c] == 7]; self.unlocked[j, b[j]] = True

    def carried_code(self) -> np.ndarray:
        return self.carried[:, 0] + 2 * self.carried[:, 1]


def active(task: np.ndarray, know: Know) -> np.ndarray:
    """The task names an object that is not carried yet: the only situations in which a planner reads a predictor."""
    g = np.clip(task, 0, 1)
    return (task < 2) & ~know.carried[np.arange(len(task)), g]


def _idle_rows(know: Know) -> np.ndarray:
    """Task names nothing, or the goal is carried: look into an unlooked box, else check a box (uniform)."""
    n = len(know.looked)
    p = np.zeros((n, NA))
    un = ~know.looked
    cnt = un.sum(1)
    p[:, :K] = un / np.maximum(cnt, 1)[:, None]
    p[cnt == 0, 18:] = 1.0 / K
    return p


def same_rows(task, know: Know, phat: np.ndarray, temperature: float = 0.05, look_value: float = 0.2) -> np.ndarray:
    """planners.PlannerPolicy('soft').informed_same: softmax over the six goal takes (p / T) and looking (v / T in
    total) while the goal is open; otherwise the idle rule. phat (n, 6): predicted success of the goal takes."""
    p = _idle_rows(know)
    act = np.flatnonzero(active(task, know))
    if len(act):
        x = np.full((len(act), NA), -np.inf)
        g = task[act]
        for b in range(K):
            x[np.arange(len(act)), K + K * g + b] = phat[act, b] / temperature
        un = ~know.looked[act]
        cnt = un.sum(1)
        with np.errstate(divide="ignore"):
            x[:, :K] = np.where(un, look_value / temperature - np.log(np.maximum(cnt, 1))[:, None], -np.inf)
        x = np.exp(x - x.max(1, keepdims=True))
        p[act] = x / x.sum(1, keepdims=True)
    return p


def search_rows(task, know: Know) -> np.ndarray:
    """B's privileged player when the goal cannot be taken anywhere: look into an unlooked box; if none is left, take
    the goal from an untried box; else the idle rule."""
    p = _idle_rows(know)
    act = np.flatnonzero(active(task, know) & know.looked.all(1))
    for i in act:
        g = int(task[i])
        un = ~know.tried[i, g]
        if un.any():
            p[i] = 0.0
            p[i, K + K * g: 2 * K + K * g] = un / un.sum()
    return p


def tester_rows(know: Know) -> np.ndarray:
    """w6.tester's action probabilities given the history (it ignores the task)."""
    n = len(know.looked)
    cats = np.zeros((5, n, NA))
    for x in (0, 1):
        s = slice(K + K * x, 2 * K + K * x)
        cats[0][:, s] = know.seen[:, x]
        cats[1][:, s] = know.tried[:, x]
        cats[2][:, s] = know.locked
        cats[3][:, s] = know.unlocked
        cats[4][:, s] = know.carried[:, x][:, None]
    size = cats.sum(2)                                                   # (5, n)
    has = size > 0
    nc = has.sum(0)
    fu = (cats / np.maximum(size, 1)[..., None] * has[..., None]).sum(0) / np.maximum(nc, 1)[:, None]
    uni = np.full((n, NA), 1.0 / NA)
    return np.where((nc > 0)[:, None], 0.5 * uni + 0.5 * fu, uni)


class Policy:
    """A data source. kind 'planner': exploration `eps` (uniform action); otherwise with probability `lam` a
    privileged component ('informed' or 'anti') and otherwise the soft planner on `predictor`. kind 'tester': W6's
    goal-free history-focused tester. kind 'uniform': every action uniform."""

    def __init__(self, kind: str = "planner", predictor=None, eps: float = 0.2, lam: float = 0.0,
                 priv: str = "informed", temperature: float = 0.05, look_value: float = 0.2):
        if kind not in ("planner", "tester", "uniform") or priv not in ("informed", "anti"):
            raise ValueError((kind, priv))
        self.kind, self.predictor, self.eps, self.lam, self.priv = kind, predictor, float(eps), float(lam), priv
        self.temperature, self.look_value = temperature, look_value

    def needs_predictor(self) -> bool:
        return self.kind == "planner" and self.lam < 1.0

    def visible_rows(self, task, know, phat):
        """(rows that do not depend on the hidden state, rows of the search rule or None)."""
        n = len(task)
        if self.kind == "uniform":
            return np.full((n, NA), 1.0 / NA), None
        if self.kind == "tester":
            return tester_rows(know), None
        same = same_rows(task, know, phat if phat is not None else np.zeros((n, K)), self.temperature,
                         self.look_value)
        return same, (search_rows(task, know) if self.lam > 0 and self.priv == "informed" else None)

    def prob_given_state(self, task, know, rows, search, a):
        """P(choose a | history[, state]): (n,) when it does not depend on the state, else (n, S)."""
        i = np.arange(len(task))
        same = rows[i, a]
        if self.kind != "planner":
            return same
        if self.lam == 0:
            return (1 - self.eps) * same + self.eps / NA
        act = active(task, know)
        g = np.clip(task, 0, 1)
        isgoal = act & (a // K == 1 + g)
        b = a % K
        col = np.empty((len(task), S))
        idle = ~act
        col[idle] = same[idle, None]                       # idle: the privileged component acts as the planner does
        j = np.flatnonzero(act)
        if self.priv == "informed":
            sig = SIG[g[j]]                                                      # (m, S)
            hit = isgoal[j][:, None] & (sig == (b[j] + 1)[:, None])
            col[j] = np.where(sig > 0, hit, search[j, a[j]][:, None])
        else:
            col[j] = np.where(isgoal[j][:, None], ~SUCC[g[j], b[j]] / N_FAIL[g[j]], 0.0)
        return (1 - self.eps) * (self.lam * col + (1 - self.lam) * same[:, None]) + self.eps / NA


# -------------------------------------------------------------------------------------------------- sampling


def sample_worlds(n: int, rng):
    task = rng.integers(0, 3, n)
    loc = np.where(rng.random((n, 2)) < 0.5, rng.integers(1, K + 1, (n, 2)), 0)           # generator LR1
    return task, loc, rng.random((n, K)) < W.LOCK_P


def _draw_rows(p, u):
    c = np.cumsum(p, 1)
    return np.minimum((c <= (u * c[:, -1])[:, None]).sum(1), NA - 1)


def collect(policy: Policy, n: int, seed) -> dict:
    """n real episodes of six steps. World and action randomness come from separate streams of `seed`, so two
    policies run with the same seed meet the same tasks and layouts and use the same random numbers."""
    wr, ar = np.random.default_rng([*seed, 1]), np.random.default_rng([*seed, 2])
    task, loc, locks = sample_worlds(n, wr)
    act, obs = np.full((n, STEPS), -1), np.full((n, STEPS), -1)
    chooser = np.zeros((n, STEPS), np.int8)                       # 0 explore, 1 planner, 2 privileged
    know, i = Know(n), np.arange(n)
    succ_at = np.where((loc > 0) & ~locks[i[:, None], np.maximum(loc - 1, 0)], loc, 0)          # (n, 2)
    g = np.clip(task, 0, 1)
    for t in range(STEPS):
        u = ar.random((n, 6))
        phat = policy.predictor.goal_p(task, act[:, :t], obs[:, :t], know) if policy.needs_predictor() else None
        rows, search = policy.visible_rows(task, know, phat)
        a = _draw_rows(rows, u[:, 0])
        ch = np.ones(n, np.int8)
        if policy.kind == "planner":
            if policy.lam > 0:
                av = active(task, know)
                if policy.priv == "informed":
                    pr = search.copy()
                    k = av & (succ_at[i, g] > 0)
                    pr[k] = 0.0
                    pr[k, K + K * g[k] + succ_at[i, g][k] - 1] = 1.0
                else:
                    pr = rows.copy()
                    fails = np.arange(1, K + 1)[None] != succ_at[i, g][:, None]
                    pr[av] = 0.0
                    for b in range(K):
                        pr[av, K + K * g[av] + b] = fails[av, b] / fails[av].sum(1)
                ap = _draw_rows(pr, u[:, 0])
                m = u[:, 1] < policy.lam
                a, ch = np.where(m, ap, a), np.where(m, 2, ch)
            m = u[:, 2] < policy.eps
            a = np.where(m, np.minimum((u[:, 3] * NA).astype(int), NA - 1), a)
            ch = np.where(m, 0, ch)
        typ, b = a // K, a % K
        here = (loc == (b + 1)[:, None]) & ~know.carried
        rep = here & (u[:, 4:6] >= W.MISS)
        o = np.where(typ == 0, rep[:, 0] + 2 * rep[:, 1], 0)
        for x in (0, 1):
            o = np.where(typ == 1 + x, np.where(here[:, x] & ~locks[i, b], OK, FAIL), o)
        o = np.where(typ == 3, np.where(locks[i, b], 6, 7), o)
        act[:, t], obs[:, t], chooser[:, t] = a, o, ch
        know.update(a, o)
    return {"task": task, "act": act, "obs": obs, "chooser": chooser}


def concat(parts: list) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in ("task", "act", "obs")}


# -------------------------------------------------------------------------------------------------- exact references


class Trie:
    """All prefixes of a set of histories, each once, level by level (parents before children)."""

    def __init__(self, task, act, obs, length):
        n = len(task)
        self.act = np.full((0, STEPS), -1); self.obs = np.full((0, STEPS), -1)
        tasks, acts, obss, depth, parent = [], [], [], [], []
        node = np.full(n, -1)
        off, at = 0, np.full(n, -1)                        # at: node of each history's prefix at the current level
        for d in range(int(max(length, default=0)) + 1):
            live = np.flatnonzero(length >= d)
            key = np.concatenate([task[live, None], act[live, :d], obs[live, :d]], 1)
            u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            inv = inv.reshape(-1)
            m = len(u)
            A, O = np.full((m, STEPS), -1), np.full((m, STEPS), -1)
            A[:, :d], O[:, :d] = u[:, 1:1 + d], u[:, 1 + d:1 + 2 * d]
            tasks.append(u[:, 0]); acts.append(A); obss.append(O); depth.append(np.full(m, d))
            parent.append(at[live[first]] if d else np.full(m, -1))
            at[live] = inv + off
            node[length == d] = at[length == d]
            off += m
        self.task, self.act, self.obs = np.concatenate(tasks), np.concatenate(acts), np.concatenate(obss)
        self.depth, self.parent, self.node_of = np.concatenate(depth), np.concatenate(parent), node
        self.n = off
        self.know = Know(off)
        self.levels = [np.flatnonzero(self.depth == d) for d in range(self.depth.max() + 1)]
        for d, ix in enumerate(self.levels[1:], 1):
            k = self.know.take(self.parent[ix])
            k.update(self.act[ix, d - 1], self.obs[ix, d - 1])
            self.know.put(ix, k)
        self.active = active(self.task, self.know)
        self._int = None

    def goal_p(self, predictor) -> np.ndarray:
        """(n, 6) predicted success of the goal takes at every node; 0 where no planner asks."""
        out = np.zeros((self.n, K))
        for d, ix in enumerate(self.levels):
            out[ix] = predictor.goal_p(self.task[ix], self.act[ix, :d], self.obs[ix, :d], self.know.take(ix))
        return out

    def weights(self, policy: Policy | None, phat=None) -> tuple:
        """Unnormalised P(state, history[, the policy's choices]) at every node (None: every action set), and the
        policy's rows for the next choice."""
        L = lik()
        w = np.empty((self.n, S))
        rows = search = None
        if policy is not None:
            rows, search = policy.visible_rows(self.task, self.know, phat)
        root = self.levels[0]
        w[root] = np.stack([PRIOR[int(t)] for t in self.task[root]])
        for d, ix in enumerate(self.levels[1:], 1):
            pa, a, o = self.parent[ix], self.act[ix, d - 1], self.obs[ix, d - 1]
            kn = self.know.take(pa)
            x = w[pa] * L[a, o, kn.carried_code()]
            if policy is not None:
                f = policy.prob_given_state(self.task[pa], kn, rows[pa], None if search is None else search[pa], a)
                x *= f if f.ndim == 2 else f[:, None]
            w[ix] = x
        return w, rows, search


def _succ(know: Know, node, q):
    o, b = q // K - 1, q % K
    return SUCC[o, b] & ~know.carried[node, o][:, None]


def exact(trie: Trie, node: np.ndarray, q: np.ndarray, comps: list, chunk: int = 2000) -> dict:
    """Exact conditionals of the takes `q` (action indices) at the trie nodes `node`.

    comps: the data sources of a training set, [(number of episodes, Policy, phat or None), ...]; phat is the
    (n_nodes, 6) goal-take prediction the planner used. Returns p_int (every action set), p_obs (the logged
    conditional of the pooled data: what an unlimited learner of that data predicts) and count (the expected number
    of times the pooled data contain this task line, history and take)."""
    num, den = np.zeros(len(q)), np.zeros(len(q))
    for n_ep, pol, phat in comps:
        w, rows, search = trie.weights(pol, phat)
        for i in range(0, len(q), chunk):
            s = slice(i, i + chunk)
            nd, qq = node[s], q[s]
            f = pol.prob_given_state(trie.task[nd], trie.know.take(nd), rows[nd],
                                     None if search is None else search[nd], qq)
            x = w[nd] * (f if f.ndim == 2 else f[:, None])
            num[s] += n_ep / 3.0 * (x * _succ(trie.know, nd, qq)).sum(1)
            den[s] += n_ep / 3.0 * x.sum(1)
    if trie._int is None:
        w, _, _ = trie.weights(None)
        z = w.sum(1)
        table = np.zeros((trie.n, 2 * K))
        for o in (0, 1):
            table[:, o * K:(o + 1) * K] = (w @ SUCC[o].T.astype(float)) / z[:, None] * ~trie.know.carried[:, o][:, None]
        trie._int = table
    with np.errstate(invalid="ignore", divide="ignore"):
        p_obs = np.where(den > 0, num / den, np.nan)
    return {"p_int": trie._int[node, q - K], "p_obs": p_obs, "count": den}


def settle_kind(trie: Trie, node, q, p_int) -> np.ndarray:
    """0 open; 1 retry, 2 carried, 3 locked, 4 other: the history settles that the take fails; 5 it settles success."""
    o, b = q // K - 1, q % K
    kn = trie.know
    out = np.where(p_int <= 1e-12, 4, np.where(p_int >= 1 - 1e-12, 5, 0))
    z = p_int <= 1e-12
    out[z & kn.locked[node, b]] = 3
    out[z & kn.tried[node, o, b]] = 1
    out[z & kn.carried[node, o]] = 2
    return out


# -------------------------------------------------------------------------------------------------- exact predictors


class ExactPredictor:
    """The exact interventional success probability; log-odds of goal takes shifted by `shift` nats where open."""

    def __init__(self, shift: float = 0.0):
        self.shift = shift

    def takes(self, trie: Trie, node, q):
        p = exact(trie, node, q, [])["p_int"]
        if self.shift:
            m = (p > 0) & (p < 1) & (trie.task[node] == q // K - 1)
            p = np.where(m, 1 / (1 + np.exp(-(np.log(np.clip(p, 1e-300, 1) / np.clip(1 - p, 1e-300, 1)) + self.shift))), p)
        return p

    def goal_p(self, task, act, obs, know):
        return _goal_from_takes(self, task, act, obs)


def _goal_from_takes(pred, task, act, obs, chunk: int = 1500):
    n, d = act.shape
    out = np.zeros((n, K))
    live = np.flatnonzero(task < 2)
    if not len(live):
        return out
    key = np.concatenate([task[live, None], act[live], obs[live]], 1)
    u, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    res = np.zeros((len(u), K))
    for i in range(0, len(u), chunk):
        c = u[i:i + chunk]
        A, O = np.full((len(c), STEPS), -1), np.full((len(c), STEPS), -1)
        A[:, :d], O[:, :d] = c[:, 1:1 + d], c[:, 1 + d:]
        tr = Trie(c[:, 0], A, O, np.full(len(c), d))
        nd = np.repeat(tr.node_of, K)
        q = (K + K * c[:, 0])[:, None] + np.arange(K)[None]
        res[i:i + chunk] = pred.takes(tr, nd, q.reshape(-1)).reshape(-1, K)
    out[live] = res[inv]
    return out


class ExactLearner:
    """What an unlimited learner of a training set predicts: the exact logged conditional of the pooled sources.
    `comps` is [(episodes, Policy), ...]; a policy's own predictor may be another ExactLearner (an earlier round), so
    the whole iterated loop with unlimited data is computed by recursion over rounds on each set of histories."""

    def __init__(self, comps: list):
        self.comps = comps

    def takes(self, trie: Trie, node, q):
        cs = []
        for n_ep, pol in self.comps:
            ph = self._phat(trie, pol.predictor) if pol.needs_predictor() else None
            cs.append((n_ep, pol, ph))
        r = exact(trie, node, q, cs)
        return np.where(np.isfinite(r["p_obs"]), r["p_obs"], r["p_int"])

    @staticmethod
    def _phat(trie: Trie, pred):
        """The planner's predictions at every node of this trie, memoized on the trie per predictor."""
        memo = trie.__dict__.setdefault("_memo", {})
        if id(pred) not in memo:
            out = np.zeros((trie.n, K))
            nd = np.flatnonzero(trie.task < 2)
            q = (K + K * trie.task[nd])[:, None] + np.arange(K)[None]
            if isinstance(pred, (ExactLearner, ExactPredictor)):
                out[nd] = pred.takes(trie, np.repeat(nd, K), q.reshape(-1)).reshape(-1, K)
            else:
                out = trie.goal_p(pred)
            memo[id(pred)] = out
        return memo[id(pred)]

    def goal_p(self, task, act, obs, know):
        return _goal_from_takes(self, task, act, obs)
