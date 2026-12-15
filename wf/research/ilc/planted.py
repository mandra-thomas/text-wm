"""Planted cases in which the cause of growth is known by construction (PB-ILC, step 2).

A toy world of independent decision situations: situation i is met Poisson(N w_i reach_i) times per round, its take
succeeds with probability p_i, the learner pools situations with the same key, and the planner takes with probability
eps + (1 - eps) sigmoid((estimate + cue_i - 0.5) / temp). A situation behind a GATE is met only when the gate's take
is chosen. The learner, the arms (loop, shadow, frozen, recode, population) and the readings are those of the house.

  noise       planner ignores the estimate; few takes per cell; no pooling.        Truth: noise only.
  selection   sharp planner on its own estimate, 10 meetings per round, no pooling. Truth: selection (negative); the
              noise contrast is also non-zero, because selection acts on sampling noise.
  visitation  the evaluated cells sit behind a gate whose start value is 3 nats pessimistic, and their own take does
              not depend on the estimate. Truth: visitation, acting through noise; no selection, no pooling.
  pooling     pairs of situations with p 0.9 and 0.3 share a key; many meetings. Truth: pooling, acting through a
              changed mix (visitation); no selection, no noise.
"""
from __future__ import annotations

import numpy as np

from wf.research.ilc.growth import lo, recode

CASES = {
    "noise": dict(p=[.8] * 40, w=list(np.geomspace(2e-5, 2e-3, 40)), key=None, cue=0.0, eps=1.0, N=1000, rho=1.0,
                  temp=0.05, gate=False, start_gate=0.0),
    "selection": dict(p=[.55] * 40, w=[.01] * 40, key=None, cue=0.0, eps=0.0, N=1000, rho=1.0, temp=0.02, gate=False,
                      start_gate=0.0),
    "visitation": dict(p=[.8] * 41, w=[.02] + list(np.geomspace(2e-5, 2e-3, 40)), key=None, cue=0.0, eps=0.1, N=1000,
                       rho=1.0, temp=0.05, gate=True, start_gate=-3.0),
    "pooling": dict(p=[.9, .3] * 20, w=[.025] * 40, key=[i // 2 for i in range(40)], cue=[.15, -.15] * 20, eps=0.05,
                    N=200000, rho=1.0, temp=0.05, gate=False, start_gate=0.0),
}
EXPECT = {   # readings the controls must give (None: not constrained)
    "noise": dict(selection="negligible", visitation="negligible", pooling="negligible", noise="positive"),
    "selection": dict(selection="negative", pooling="negligible", noise="negative"),
    "visitation": dict(selection="negligible", visitation="positive", pooling="negligible", noise="positive"),
    "pooling": dict(selection="negligible", visitation="nonzero", pooling="nonzero", noise="negligible"),
}


def simulate(case: dict, arm: str, seed: int, rounds: int = 10) -> np.ndarray:
    """Mean log-odds error over the evaluated situations per round (two rows for 'loop': loop, shadow)."""
    p, w = np.array(case["p"]), np.array(case["w"])
    m = len(p)
    key = np.arange(m) if case["key"] is None else np.array(case["key"])
    cue = np.broadcast_to(np.array(case["cue"], float), (m,))
    K = key.max() + 1
    q0 = 1 / (1 + np.exp(-(lo(p) + np.where((np.arange(m) == 0) & case["gate"], case["start_gate"], 0.0))))
    ev = np.arange(m) >= (1 if case["gate"] else 0)

    def take_prob(q):
        a = case["eps"] + (1 - case["eps"]) / (1 + np.exp(-np.clip((q + cue - .5) / case["temp"], -500, 500)))
        reach = np.ones(m)
        if case["gate"]:
            reach[1:] = a[0]
            a = a.copy()
            a[1:] = 1.0
        return a * reach

    def estimate(C, S):                     # C, S per situation
        Ck, Sk = np.bincount(key, C, K), np.bincount(key, S, K)
        return np.where(Ck[key] > 0, Sk[key] / np.maximum(Ck[key], 1e-300), q0)

    def est_recoded(C, S, rng):
        out = q0.copy()
        for i in range(m):
            mem = np.flatnonzero(key == key[i])
            n = C[mem].sum()
            if n > 0:
                out[i] = sum(recode(p[j], p[i], int(C[j]), int(S[j]), rng) for j in mem) / n
        return out

    rng, rs = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    rc = np.random.default_rng([seed, 3])
    C = np.zeros(m); S = np.zeros(m); Cs = np.zeros(m); Ss = np.zeros(m)
    q = q0
    out, sh = [], []
    for _ in range(rounds):
        lam = case["N"] * w * take_prob(q0 if arm == "frozen" else q)
        if arm == "population":
            C, S = C + lam, S + lam * p
            q = estimate(C, S)
        else:
            n = rng.poisson(lam)
            C, S = C + n, S + rng.binomial(n, p)
            q = est_recoded(C, S, rc) if arm == "recode" else estimate(C, S)
            if arm == "loop":
                n = rs.poisson(lam)
                Cs, Ss = Cs + n, Ss + rs.binomial(n, p)
                sh.append(np.mean((lo(estimate(Cs, Ss)) - lo(p))[ev]))
        out.append(np.mean((lo(q) - lo(p))[ev]))
    return np.array([out, sh]) if arm == "loop" else np.array(out)
