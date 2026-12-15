"""IL3: the five quantities of the design (notes/research/IL3_design.md, section 5), for any predictor with
`takes(trie, node, q)` and `goal_p(task, act, obs, know)`.

A  learning of the round's own data: model against the exact logged conditional of the pooled training sources, on takes
   of fresh episodes of the round's own collector;
B  the same error on the fixed probes, by support bin (expected number of times the training data contain the query);
C  error against the interventional probability, split exactly into (model - logged) + (logged - interventional);
D  decisions: the exact value, regret, premature takes, looks and settled retries of the deployed planner;
E  (rounds and controls) lives in run.py and analysis.py.
"""
from __future__ import annotations

import functools

import numpy as np

from wf.research.il3 import world as V
from wf.research.iterated import evaluate as EV

K = V.K
PCLIP = 1e-4                                         # log-odds are read on probabilities clipped to [1e-4, 1 - 1e-4]
BINS = (0.0, 0.1, 1.0, 10.0, np.inf)                 # expected occurrences in the round's training data
TAU, COST = 0.2, 0.25                                # take when p >= 0.2; a failed take costs 0.25 (break-even 0.2)
PROBE_SEED = 20261215


def logit(p):
    p = np.clip(np.asarray(p, float), PCLIP, 1 - PCLIP)
    return np.log(p / (1 - p))


def kl(p, q):
    """Bernoulli KL(p || q) in nats; q is clipped to [1e-6, 1 - 1e-6], p is not."""
    p, q = np.asarray(p, float), np.clip(np.asarray(q, float), 1e-6, 1 - 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / q), 0.0)
        b = np.where(p < 1, (1 - p) * np.log((1 - p) / (1 - q)), 0.0)
    return np.maximum(a + b, 0.0)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.sort(np.asarray(neg, float))
    lo, hi = np.searchsorted(s, pos, "left"), np.searchsorted(s, pos, "right")
    return float(np.mean((lo + hi) / 2.0) / len(s))


# ------------------------------------------------------------------------------------------------- fixed probes


class Probes:
    """W9's probe construction (evaluate.build_probe_set: uniform-tester histories of 0 to 5 steps, one queried take, a
    quarter settled failures in equal parts retry / carried / locked / other, a third of the open ones with exact
    success at least 0.4), with this study's own seed. Each probe is asked under the line naming its object
    (`named`), the line naming the other object (`other`) and the explore line."""

    def __init__(self, n: int = 600, seed: int = PROBE_SEED):
        ps = EV.build_probe_set(V.GEN, n=n, seed=seed)
        self.sha = EV.probe_set_sha(ps)
        act, obs = np.full((n, V.STEPS), -1), np.full((n, V.STEPS), -1)
        q, ln = np.zeros(n, int), np.zeros(n, int)
        for i, p in enumerate(ps):
            ln[i] = len(p["history"])
            for t, (a, o) in enumerate(p["history"]):
                act[i, t] = V.W.ACTION_INDEX[a]; obs[i, t] = V.obs_index(a, o)
            q[i] = V.W.ACTION_INDEX[p["query"]]
        o = q // K - 1
        self.n, self.length = n, ln
        lines = np.stack([o, 1 - o, np.full(n, 2)])                              # named, other, explore
        self.task = lines.reshape(-1)
        self.q = np.tile(q, 3)
        self.trie = V.Trie(self.task, np.tile(act, (3, 1)), np.tile(obs, (3, 1)), np.tile(ln, 3))
        self.node = self.trie.node_of
        self.p_int = V.exact(self.trie, self.node, self.q, [])["p_int"]
        self.kind = V.settle_kind(self.trie, self.node, self.q, self.p_int)[:n]
        self.open = self.kind == 0
        self.settled = (self.kind >= 1) & (self.kind <= 4)


def excess(p, pi, n):
    """Per probe: the named-minus-other difference in log-odds beyond the interventional one."""
    L, I = logit(p), logit(pi)
    return (L[:n] - L[n:2 * n]) - (I[:n] - I[n:2 * n])


def by_bin(count):
    return np.digitize(count, BINS[1:-1])


def probe_measures(P: Probes, p, ref: dict) -> dict:
    """B and C on the fixed probes. `ref`: V.exact on the probes for the pooled training sources."""
    n, po, pi = P.n, np.where(np.isfinite(ref["p_obs"]), ref["p_obs"], P.p_int), P.p_int
    u, s = P.open, P.settled
    ex, ex_obs = excess(p, pi, n), excess(po, pi, n)
    const = pi.mean()
    out = {
        "excess": float(ex[u].mean()), "excess_logged": float(ex_obs[u].mean()),
        "excess_learner": float((ex - ex_obs)[u].mean()),
        "excess_prob": float(((p[:n] - p[n:2 * n]) - (pi[:n] - pi[n:2 * n]))[u].mean()),
        "excess_prob_logged": float(((po[:n] - po[n:2 * n]) - (pi[:n] - pi[n:2 * n]))[u].mean()),
        "settled_named": float(p[:n][s].mean()), "settled_other": float(p[n:2 * n][s].mean()),
        "settled_explore": float(p[2 * n:][s].mean()),
        "optimism_named": float((p[:n] - pi[:n])[u].mean()), "optimism_named_logged": float((po[:n] - pi[:n])[u].mean()),
        "kl_int": float(kl(pi, p).mean()), "kl_obs": float(kl(po, p).mean()),
        "kl_obs_vs_int": float(kl(pi, po).mean()), "kl_blind": float(kl(pi, const).mean()),
        "auc_named": auc(p[:n][u], p[:n][s]), "auc_other": auc(p[n:2 * n][u], p[n:2 * n][s]),
        "auc_explore": auc(p[2 * n:][u], p[2 * n:][s]),
    }
    for j, nm in enumerate(("retry", "carried", "locked", "other"), 1):
        m = P.kind == j
        out[f"settled_named_{nm}"] = float(p[:n][m].mean())
    b = by_bin(ref["count"])
    cb = po.mean()
    for j in range(len(BINS) - 1):
        m = b == j
        out[f"bin{j}_n"] = int(m.sum())
        out[f"bin{j}_kl_obs"] = float(kl(po[m], p[m]).mean()) if m.any() else None
        out[f"bin{j}_kl_blind"] = float(kl(po[m], cb).mean()) if m.any() else None
    return out


# ------------------------------------------------------------------------------------------------- on-policy takes


class OnPolicy:
    """Every take of fresh episodes of the round's own collector, with its exact references."""

    def __init__(self, ep: dict):
        i, t = np.nonzero((ep["act"] >= K) & (ep["act"] < 3 * K))
        act, obs = ep["act"][i].copy(), ep["obs"][i].copy()
        for j in range(V.STEPS):
            m = t <= j
            act[m, j] = -1; obs[m, j] = -1
        self.q = ep["act"][i, t]
        self.trie = V.Trie(ep["task"][i], act, obs, t)
        self.node = self.trie.node_of
        self.length = t

    def measures(self, p, ref: dict, tag: str = "on_") -> dict:
        pi, po = ref["p_int"], np.where(np.isfinite(ref["p_obs"]), ref["p_obs"], ref["p_int"])
        kind = V.settle_kind(self.trie, self.node, self.q, pi)
        named = self.trie.task[self.node] == self.q // K - 1
        sf, op = (kind >= 1) & (kind <= 4), kind == 0
        c = po.mean()
        out = {"n": len(p), "kl_obs": float(kl(po, p).mean()), "kl_blind": float(kl(po, c).mean()),
               "kl_int": float(kl(pi, p).mean()), "kl_obs_vs_int": float(kl(pi, po).mean()),
               "auc": auc(p[op], p[sf]), "n_settled": int(sf.sum()),
               "settled_mean": float(p[sf].mean()) if sf.any() else None,
               "named_open_model_minus_logged": float((p - po)[named & op].mean()) if (named & op).any() else None,
               "named_open_logged_minus_int": float((po - pi)[named & op].mean()) if (named & op).any() else None}
        b = by_bin(ref["count"])
        for j in range(len(BINS) - 1):
            m = b == j
            out[f"bin{j}_n"] = int(m.sum())
            out[f"bin{j}_kl_obs"] = float(kl(po[m], p[m]).mean()) if m.any() else None
            out[f"bin{j}_kl_blind"] = float(kl(po[m], c).mean()) if m.any() else None
        return {tag + k: v for k, v in out.items()}


def behaviour(ep: dict) -> dict:
    """What the round's collector did (its N training episodes), on tasks that name an object."""
    g = ep["task"] < 2
    task, act, obs, ch = ep["task"][g], ep["act"][g], ep["obs"][g], ep["chooser"][g]
    n = len(task)
    kn = V.Know(n)
    i = np.arange(n)
    takes = succ = same = blind = retry = 0
    looks_before = np.zeros(n); took = np.zeros(n, bool)
    for t in range(V.STEPS):
        a, o = act[:, t], obs[:, t]
        b = a % K
        is_g = (a // K == 1 + task) & ~kn.carried[i, task]
        r = is_g & (kn.tried[i, task, b] | kn.locked[i, b])
        takes += is_g.sum(); succ += (is_g & (o == V.OK)).sum(); same += (is_g & (ch[:, t] == 1)).sum()
        retry += r.sum(); blind += (is_g & ~r & ~kn.seen[i, task, b]).sum()
        looks_before += (~took & (a < K))
        took |= is_g
        kn.update(a, o)
    d = max(takes, 1)
    return {"obtained": float(kn.carried[i, task].mean()), "goal_takes": takes / n, "take_success": succ / d,
            "planner_share": same / d, "blind_takes": blind / n, "settled_retries": retry / n,
            "looks_before_take": float(looks_before.mean())}


# ------------------------------------------------------------------------------------------------- deployment


def deploy(pred) -> dict:
    """Exact performance of the deployed same-information planner: no exploration, no privileged component. It takes
    the goal object from the box with the highest predicted success if that is at least TAU, and otherwise looks into
    the lowest-numbered box not looked into (all looked into: box 1 again). The planner is deterministic, so every
    reachable history is enumerated with its exact probability. Value = P(goal obtained) - COST x failed goal takes."""
    L = V.lik()
    out = dict(obtained=0.0, failed=0.0, premature=0.0, retries=0.0, looks_before=0.0, missed=0.0, takes=0.0)
    task = np.array([0, 1])
    act, obs = np.full((2, V.STEPS), -1), np.full((2, V.STEPS), -1)
    w = np.stack([V.PRIOR[0], V.PRIOR[1]]) / 2.0
    know, taken = V.Know(2), np.zeros(2, bool)
    for t in range(V.STEPS):
        n = len(task)
        if not n:
            break
        i = np.arange(n)
        ph = pred.goal_p(task, act[:, :t], obs[:, :t], know)
        pr = w.sum(1)
        pi = np.stack([(w * V.SUCC[task, b]).sum(1) for b in range(K)], 1) / pr[:, None]
        best = ph.argmax(1)
        take = ph[i, best] >= TAU
        look = np.where(know.looked.all(1), 0, (~know.looked).argmax(1))
        a = np.where(take, K + K * task + best, look)
        pb = pi[i, best]
        out["takes"] += float(pr[take].sum())
        out["obtained"] += float((pr * pb)[take].sum())
        out["failed"] += float((pr * (1 - pb))[take].sum())
        out["premature"] += float(pr[take & (pb < TAU) & (pb > 1e-12)].sum())
        out["retries"] += float(pr[take & (pb <= 1e-12)].sum())
        out["missed"] += float(pr[~take & (pi.max(1) >= TAU)].sum())
        out["looks_before"] += float(pr[~take & ~taken].sum())
        new = [[], [], [], [], [], []]
        for o in (0, 1, 2, 3, V.FAIL):
            x = w * L[a, o, know.carried_code()]
            m = np.flatnonzero(x.sum(1) > 1e-15)
            if not len(m):
                continue
            kn = know.take(m); kn.update(a[m], np.full(len(m), o))
            A, O = act[m].copy(), obs[m].copy()
            A[:, t], O[:, t] = a[m], o
            for lst, v in zip(new, (task[m], A, O, x[m], kn, taken[m] | take[m])):
                lst.append(v)
        task, act, obs, w = (np.concatenate(v) for v in new[:4])
        know = V.Know(len(task))
        for f in V.Know.FIELDS:
            setattr(know, f, np.concatenate([getattr(k, f) for k in new[4]]))
        taken = np.concatenate(new[5])
    out["value"] = out["obtained"] - COST * out["failed"]
    return out


@functools.lru_cache(maxsize=1)
def reference_value() -> dict:
    """The same planner on the exact interventional probabilities, and the best achievable value (dynamic program)."""
    d = deploy(V.ExactPredictor())
    d["best_value"] = best_value()
    return d


def best_value(steps: int = V.STEPS) -> float:
    """Value of the best same-information policy (looks, takes and checks), by dynamic programming over what is known
    about the goal object. A box is (misses, lock status 0 unknown / 1 unlocked / 2 locked, tried); the other object is
    independent of the goal under LR1 and can be ignored."""
    u0, miss = 1.0 - V.W.LOCK_P, V.W.MISS

    def mass(b):
        m, lk, tried = b
        base = 0.5 / K * miss ** m
        un = 0.0 if (tried or lk == 2) else base * (1.0 if lk == 1 else u0)
        lo = 0.0 if lk == 1 else base * (1.0 if lk == 2 else 1 - u0)
        return un, lo

    @functools.lru_cache(maxsize=None)
    def found(lk, t):                                   # goal seen in a box with lock status lk, not tried
        if t == 0 or lk == 2:
            return 0.0
        p = 1.0 if lk == 1 else u0
        take = p - COST * (1 - p)
        return max(0.0, take, u0 * found(1, t - 1) if lk == 0 else 0.0)

    @functools.lru_cache(maxsize=None)
    def f(boxes, t):
        if t == 0:
            return 0.0
        M = [mass(b) for b in boxes]
        z = 0.5 + sum(a + b for a, b in M)
        best = 0.0
        for j in {b: j for j, b in enumerate(boxes)}.values():
            (un, lo), b = M[j], boxes[j]
            rest = boxes[:j] + boxes[j + 1:]
            nxt = lambda nb: f(tuple(sorted(rest + (nb,))), t - 1)                  # noqa: E731
            p = un / z
            best = max(best, p + (1 - p) * (nxt((b[0], b[1], True)) - COST))
            seen = (un + lo) * (1 - miss)
            if seen > 0:
                lk = 2 if un == 0 else b[1]
                best = max(best, seen / z * found(lk, t - 1) + (1 - seen / z) * nxt((b[0] + 1, b[1], b[2])))
            if b[1] == 0 and not b[2]:
                best = max(best, u0 * nxt((b[0], 1, False)) + (1 - u0) * nxt((b[0], 2, False)))
        return best
    return f(tuple([(0, 0, False)] * K), steps)


def deploy_measures(pred) -> dict:
    d, r = deploy(pred), reference_value()
    out = {"dep_" + k: v for k, v in d.items()}
    out["dep_regret"] = r["value"] - d["value"]
    out["dep_regret_best"] = r["best_value"] - d["value"]
    return out
