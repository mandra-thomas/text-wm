"""Training episodes, exact propensities, weights and soft targets (notes/research/PB_COR_design.md, sections 3 and 4).

Episodes are regenerated from seeds (nothing is stored); every arm of a seed and generator uses the same privileged
episodes in the same order, so arms differ only in weights, targets, the shown line or the replaced episodes.

Arrays per data set (n episodes, 6 steps): task (n,), ids (n, 14) the W6 symbolic rendering (begin, task, then action and
observation in turn), act (n, 6), obs (n, 6) observation ids 0..7, joint (n,) the hidden state's signature, state (n,)
its index.
"""
from __future__ import annotations

import hashlib

import numpy as np

from wf.research.house import data as BD
from wf.research.house import world as W
from wf.research.pbcor import exact as X
from wf.research.w6 import data as D6

T = 6
SEQ = 2 + 2 * T
POLICY = {"P": "priv", "S": "same", "tester": "tester"}


def state_index(layout: tuple) -> int:
    k = 0
    for x in layout[2]:
        k = 2 * k + int(x)
    return (layout[0] * (W.K + 1) + layout[1]) * 64 + k


def pack(rows: list) -> dict:
    """rows: [(task, layout or None, [(action, obs), ...])]"""
    n = len(rows)
    d = {"task": np.empty(n, np.int64), "act": np.empty((n, T), np.int64), "obs": np.empty((n, T), np.int64),
         "state": np.empty(n, np.int64)}
    for i, (g, lay, steps) in enumerate(rows):
        d["task"][i] = g
        d["state"][i] = -1 if lay is None else state_index(lay)
        for t, (a, o) in enumerate(steps):
            d["act"][i, t] = W.ACTION_INDEX[a]
            d["obs"][i, t] = X.obs_id(a, o)
    return finish(d)


def finish(d: dict) -> dict:
    n = len(d["task"])
    ids = np.empty((n, SEQ), np.int64)
    ids[:, 0] = D6.BOS
    ids[:, 1] = D6.SYM_TASK0 + d["task"]
    ids[:, 2::2] = D6.SYM_ACT0 + d["act"]
    ids[:, 3::2] = D6.SYM_OBS0 + d["obs"]
    d["ids"] = ids
    d["joint"] = X.JOINT[d["state"]]
    return d


def episodes(gen: str, kind: str, eps: float, n: int, seed: int) -> dict:
    """kind: P privileged, S same-information, tester (uniform), PR the privileged actions replayed in fresh houses.
    Tasks and houses come from a stream that depends on (seed, generator) only, so P and S share them."""
    gid = BD._gen_id(gen)
    if kind == "PR":
        base = episodes(gen, "P", eps, n, seed)
        rng = np.random.default_rng([seed, 806, gid])
        rows = []
        for i in range(n):
            g = int(base["task"][i])
            lay = W.sample_layout(gen, g, rng)
            carried: set = set()
            steps = []
            for ai in base["act"][i]:
                a = W.ACTIONS[ai]
                o = W.step(lay, carried, a, rng)
                if a[0] == "take" and o:
                    carried.add(a[1])
                steps.append((a, o))
            rows.append((g, lay, steps))
        return pack(rows)
    world = np.random.default_rng([seed, 801 if kind != "tester" else 803, gid])
    act = np.random.default_rng([seed, 802, gid, W.POLICIES.index(POLICY[kind]), int(round(eps * 100))])
    rows = []
    for _ in range(n):
        g = int(world.integers(0, 3))
        lay = W.sample_layout(gen, g, world)
        ep = W.run_episode(gen, POLICY[kind], 1.0 if kind == "tester" else eps, T, act, task=g, layout=lay)
        rows.append((g, lay, [(s.action, s.obs) for s in ep.steps]))
    return pack(rows)


def start_episodes(n: int, seed: int) -> dict:
    """W6's goal-free tester (generator LR1): the common starting model's training data."""
    from wf.research.w6.tester import tester_trajectories
    rows = [(g, None, steps) for g, steps in tester_trajectories("LR1", n, seed)]
    d = pack(rows)
    return d


def data_hash(d: dict) -> str:
    return hashlib.sha256(d["ids"].astype(np.int16).tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ vectorised posterior


class Batch:
    """The exact filter of Context, for many episodes at once."""

    def __init__(self, gen: str, task: np.ndarray, eps: float):
        n = len(task)
        self.task, self.eps, self.n = task, eps, n
        self.w = np.stack([X.prior(gen, g) for g in range(3)])[task]               # (n, S)
        self.M = np.ones((n, X.NJ)); self.logN = np.zeros(n)
        self.looked = np.zeros((n, W.K), bool); self.tried = np.zeros((n, W.K), bool)   # tried: goal takes only
        self.carried = np.zeros(n, int)                                            # bit set

    def rows(self) -> np.ndarray:
        """(n, 49, 24) choice probabilities of the privileged logger (choice_rows, vectorised)."""
        n, e = self.n, self.eps
        uni = e / W.N_ACTIONS
        goal = self.task
        named = goal < 2
        carried_goal = named & (((self.carried >> np.minimum(goal, 1)) & 1) == 1)
        active = named & ~carried_goal
        row = np.zeros((n, W.N_ACTIONS))
        un = ~self.looked
        any_un = un.any(1)
        looks = un / np.maximum(un.sum(1, keepdims=True), 1)
        row[:, :6] = np.where(any_un[:, None], looks, 0.0)
        ut = ~self.tried
        any_ut = ut.any(1)
        use_take = active & ~any_un & any_ut
        tk = ut / np.maximum(ut.sum(1, keepdims=True), 1)
        for g in (0, 1):
            m = use_take & (goal == g)
            row[m, 6 + 6 * g:12 + 6 * g] = tk[m]
        use_check = ~any_un & ~use_take
        row[use_check, 18:24] = 1.0 / W.K
        row = (1 - e) * row + uni
        out = np.repeat(row[:, None, :], X.NJ, axis=1)
        for g in (0, 1):
            m = np.flatnonzero(active & (goal == g))
            for b in range(1, W.K + 1):
                js = np.flatnonzero(X.JS[g] == b)
                r = np.full(W.N_ACTIONS, uni); r[6 + 6 * g + b - 1] += 1 - e
                out[np.ix_(m, js)] = r
        return out

    def step(self, ai: np.ndarray, oi: np.ndarray, want_targets: bool = False) -> dict:
        """Advance by the logged action and observation. Returns the step's quantities: mu (n, 49) choice probability of
        the logged action, m (n,) its marginal, and with want_targets the exact interventional and observational
        distributions over the 8 observation ids."""
        rows = self.rows()
        e = np.arange(self.n)
        mass = _bysig(self.w)
        b = mass * self.M
        bz = b / b.sum(1, keepdims=True)
        mu = rows[e, :, ai]
        m = (bz * mu).sum(1)
        out = {"mu": mu, "m": m}
        lik = X.lik_table()
        if want_targets:
            ti, to = np.zeros((self.n, 8)), np.zeros((self.n, 8))
            Mq = self.M * mu
            for k in range(4):
                ok = k < X.NOUT[ai]
                if not ok.any():
                    continue
                j = _bysig(self.w[ok] * lik[self.carried[ok], ai[ok], k])
                cols = X.FIRST[ai[ok]] + k
                ti[np.flatnonzero(ok), cols] = j.sum(1)
                to[np.flatnonzero(ok), cols] = (j * Mq[ok]).sum(1)
            out["t_int"] = ti / ti.sum(1, keepdims=True)
            out["t_obs"] = to / to.sum(1, keepdims=True)
        k = oi - X.FIRST[ai]
        self.w = self.w * lik[self.carried, ai, k]
        s = self.w.sum(1, keepdims=True)
        self.w = self.w / s
        self.M = self.M * mu
        self.logN += np.log(m)
        out["W"] = np.exp(self.logN)[:, None] / self.M
        # history summary
        look = ai < 6
        self.looked[e[look], ai[look]] = True
        take = (ai >= 6) & (ai < 18)
        obj, box = (ai - 6) // 6, (ai - 6) % 6
        fail = take & (oi == 5) & (obj == self.task)
        self.tried[e[fail], box[fail]] = True
        good = take & (oi == 4)
        self.carried[good] |= 1 << obj[good]
        return out


_ORDER = np.argsort(X.JOINT, kind="stable")
_CUTS = np.searchsorted(X.JOINT[_ORDER], np.arange(X.NJ))


def _bysig(w):
    return np.add.reduceat(w[:, _ORDER], _CUTS, axis=1)


def exact_quantities(gen: str, eps: float, d: dict, targets: bool = True, chunk: int = 1000) -> dict:
    """Per step of every privileged episode: log mu (the logged action's exact propensity given the hidden state),
    log m (its exact propensity given the transcript), and the exact soft targets over the 8 observations."""
    n = len(d["task"])
    out = {"logmu": np.empty((n, T), np.float32), "logm": np.empty((n, T), np.float32)}
    if targets:
        out["t_int"] = np.empty((n, T, 8), np.float32); out["t_obs"] = np.empty((n, T, 8), np.float32)
    for i in range(0, n, chunk):
        s = slice(i, min(n, i + chunk))
        B = Batch(gen, d["task"][s], eps)
        e = np.arange(B.n)
        for t in range(T):
            r = B.step(d["act"][s, t], d["obs"][s, t], targets)
            out["logmu"][s, t] = np.log(r["mu"][e, d["joint"][s]])
            out["logm"][s, t] = np.log(r["m"])
            if targets:
                out["t_int"][s, t], out["t_obs"][s, t] = r["t_int"], r["t_obs"]
    return out


def cumulative(lognum: np.ndarray, logden: np.ndarray, clip: float | None) -> np.ndarray:
    """W_t = prod_{s <= t} num / den, clipped at `clip` (None: not clipped)."""
    w = np.exp(np.cumsum(lognum - logden, axis=1).astype(np.float64))
    return w if clip is None else np.minimum(w, clip)


def weight_report(w: np.ndarray) -> dict:
    """Kish effective sample size as a share of the episodes, and the weights' tails, by step."""
    ess = w.sum(0) ** 2 / (w ** 2).sum(0) / len(w)
    top = np.sort(w, axis=0)[::-1]
    k = max(1, len(w) // 1000)
    return {"ess_share": ess.tolist(), "mean": w.mean(0).tolist(), "max": w.max(0).tolist(),
            "q99": np.quantile(w, 0.99, axis=0).tolist(), "q999": np.quantile(w, 0.999, axis=0).tolist(),
            "top_0.1pct_mass": (top[:k].sum(0) / w.sum(0)).tolist()}
