"""Exact fixed-menu policy enumeration and parent-compatible residual integration."""
from functools import lru_cache
from itertools import permutations
import re

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

import forecast as parent
from wf.conditional_forecast import require
from wf.research.ced_craft.common import TASK, weights
from wf.research.ced_craft.forecast import structural

K = 5
BITS = 1 << np.arange(K)
ORDERS = np.array(list(permutations(range(K))))
NATIVE = ORDERS[:1]
STATES = np.arange(64)
FALLS = STATES >= 32
ARMS = parent.ARMS
PAIRS = parent.PAIRS
METRICS = ("a1_ref", "a1_target", "a3_ref", "a3_target", "penalty_a1", "penalty_a3",
           "gamma", "f_target", "new_harm", "rescue", "worsen", "gross_worse",
           "gross_better", "policy_tie", "policy_same", "f_reference", "new_fallback")
RULES = ("native", "uniform", "prerequisite")


def state_codes(scores, cutoff):
    scores = np.asarray(scores)
    passes = (scores > cutoff) @ BITS
    winners = (scores == scores.max(axis=-1, keepdims=True)) @ BITS
    return np.where(passes != 0, passes, 32 + winners)


def first(mask, order):
    selected = (mask & BITS[order]) != 0
    return order[np.arange(len(order)), selected.argmax(1)]


def choices(state, orders):
    if state >= 32:
        return orders[:, 0], first(state-32, orders)
    j = first(state, orders)
    return j, j


@lru_cache(maxsize=128)
def selection_table(key):
    orders = np.asarray(key).reshape(-1, K)
    return np.asarray([choices(s, orders) for s in STATES], dtype=int)


def select_states(orders):
    return selection_table(tuple(orders.ravel()))


def visible_order(row, arm):
    target = row["tasks"][arm][len(TASK):-1]
    graph = {}
    for line in row["history"].splitlines():
        match = re.fullmatch(r"- craft ([a-z ]+): requires 1 ([a-z ]+) and 1 ([a-z ]+)", line)
        if match:
            obj, left, right = match.groups()
            graph[obj] = (left, right)
    require(target in graph, "absent displayed target")
    depths = {}
    def visit(item, depth, path):
        require(item not in path, "cyclic visible recipe")
        depths[item] = max(depth, depths.get(item, -1))
        for child in graph.get(item, []):
            visit(child, depth+1, path | {item})
    visit(target, 0, set())
    positions = sorted(range(K), key=lambda j: -depths.get(row["actions"][j].split(" ", 1)[1], -1))
    return np.array([positions])


def lookup(reference, orders, cost, harm, verify=False):
    """Payoff table for every target state, paired on the same permutation."""
    paths = select_states(orders)
    a1r, a3r = paths[reference]
    a1, a3 = paths.transpose(1, 0, 2)
    c1r, c3r = cost[a1r], cost[a3r]
    c1, c3 = cost[a1], cost[a3]
    delta1, delta3 = c1-c1r, c3-c3r
    gamma = delta1-delta3
    failed = np.broadcast_to(FALLS[:, None], gamma.shape)
    gross_worse = harm[a1, a1r]
    gross_better = harm[a1r, a1]
    rescue = failed*harm[a1, a3]
    worsen = failed*harm[a3, a1]
    different = a1 != a3
    array = np.stack((np.broadcast_to(c1r, c1.shape), c1,
                      np.broadcast_to(c3r, c3.shape), c3, delta1, delta3, gamma,
                      failed, failed*(reference < 32)*gross_worse, rescue, worsen,
                      gross_worse, gross_better, different*(1-rescue-worsen),
                      ~different*failed, np.full_like(failed, reference >= 32),
                      failed*(reference < 32)), axis=-1).mean(1)
    if verify and len(orders) == 120:
        for state in range(1, 64):
            if state == 32:
                continue
            eligible = (state % 32 & BITS) != 0
            expected = cost.mean() if state >= 32 else cost[eligible].mean()
            require(abs(array[state, 1]-expected) < 1e-12, "uniform A1 formula")
            require(abs(array[state, 3]-cost[eligible].mean()) < 1e-12, "uniform A3 formula")
    return array


def payoffs(reference, visible, cost, harm, verify=False):
    out = np.stack([lookup(reference, order, cost, harm, verify) for order in (NATIVE, ORDERS, visible)])
    gamma = METRICS.index("gamma")
    psi = out[0, :, gamma]-out[1, :, gamma]
    # Exact difference separates the order of fallback defaults from argmax ties.
    target_tie_cost = (out[0, :, 3]-out[1, :, 3])*FALLS
    ref_tie_cost = (out[0, :, 2]-out[1, :, 2])*(reference >= 32)
    identity = (FALLS.astype(float)-float(reference >= 32))*(cost[0]-cost.mean()) - target_tie_cost + ref_tie_cost
    require(np.allclose(psi, identity, rtol=0, atol=1e-12), "order contrast tie identity")
    require(np.array_equal(out[:, :, 7], np.broadcast_to(FALLS, (3, 64))), "failure order invariance")
    for lam in (.25, .5, .75):
        mixed_absolute = lam*out[0, :, :4]+(1-lam)*out[1, :, :4]
        mixed_penalty = mixed_absolute[:, [1, 3]]-mixed_absolute[:, [0, 2]]
        require(np.allclose(mixed_penalty, lam*out[0, :, 4:6]+(1-lam)*out[1, :, 4:6],
                            rtol=0, atol=1e-12), "mixture identity")
    return out


def integrate(mean, reference, cut, draws, w):
    return np.array([np.bincount(state_codes(m+r+draws, cut), weights=w, minlength=64)
                     for m, r in zip(mean, reference, strict=True)])


def distributions(x, g, shift, test, reference, cut):
    fold = parent.folds(g)
    oof = np.empty_like(shift)
    for f in range(parent.FOLDS):
        keep = fold != f
        oof[~keep] = parent.means(x[keep], shift[keep], g[keep], x[~keep])
    residual = shift-oof
    w = weights(g)
    bias, sd, covariances = parent.gaussian_covariances(residual, w)
    mu = parent.means(x, shift, g, test) + bias
    order = residual.argsort(axis=0, kind="stable")
    cdf = np.cumsum(w[order], axis=0)
    cdf[-1] = 1
    reps = []
    for seed in parent.SEEDS:
        u = qmc.Sobol(K, scramble=True, seed=seed).random_base2(12)
        z = ndtri(u)
        wq = np.full(len(u), 1/len(u))
        forecasts = {name: integrate(mu, reference, cut, z @ parent.square_root(cov), wq)
                     for name, cov in zip(ARMS[:3], covariances, strict=True)}
        sample = np.column_stack([residual[order[np.searchsorted(cdf[:, j], u[:, j]), j], j]
                                  for j in range(K)])
        forecasts["empirical_independent"] = integrate(mu-bias, reference, cut, sample, wq)
        reps.append(forecasts)
    combined = {k: (v+reps[1][k])/2 for k, v in reps[0].items()}
    combined["empirical"] = integrate(mu-bias, reference, cut, residual, w)
    combined["donor"] = integrate(np.zeros_like(mu), reference, cut, shift, w)
    exact = parent.independent_probability(cut-reference-mu, sd)
    require(all(np.allclose(v.sum(1), 1, rtol=0, atol=1e-12) and
                np.all(v[:, [0, 32]] == 0) for v in combined.values()), "state mass")
    return combined, reps, exact


def features(data, a, b, cut):
    raw = structural(data, a, b, cut)
    return np.column_stack((raw["structure"], (data.s[b]-cut[b]).max(1)))
