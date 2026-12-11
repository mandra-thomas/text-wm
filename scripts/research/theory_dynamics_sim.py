"""Numerical check of the candidate learning-dynamics results in notes/research/theory_hypotheses_program.md. CPU, seconds.

Four kinds of training case: outcome y (success or failure, always readable from the history, so the verdict feature v
equals y) crossed with whether the task line names the action's object, m. Case weights n[y, m] come from the logged
data. A model with logit f = w . x(v, m) is trained by gradient flow on the weighted logistic loss. `interaction` scales
the v*m feature: 0 gives a learner with one shared task coefficient, large values approach one free logit per case.

    python scripts/research/theory_dynamics_sim.py
"""
from __future__ import annotations

import math

import numpy as np

CASES = [(1, 1), (1, -1), (-1, 1), (-1, -1)]           # (y, m)


def feats(v, m, avail, interaction):
    return np.array([1.0, v, avail * m, interaction * v * m])


def flow(n, avail=1.0, interaction=0.0, w0=None, eta=0.0, log_horizon=30.0, steps=60000):
    """Gradient flow, integrated in a rescaled time (each step divided by the total gradient scale) so that the loss can
    become astronomically small. Returns a list of (log-scale margin, G_fail, G_succ). eta: verdict misread rate."""
    X, y, wt = [], [], []
    for (lab, m), c in zip(CASES, n):
        for read, pr in ((lab, 1 - eta), (-lab, eta)):
            if pr > 0:
                X.append(feats(read, m, avail, interaction))
                y.append(lab)
                wt.append(c * pr)
    X, y, wt = np.array(X), np.array(y, float), np.array(wt) / sum(n)
    w = np.zeros(4) if w0 is None else np.array(w0, float)
    out = []
    h = log_horizon / steps
    for i in range(steps + 1):
        z = y * (X @ w)
        g = X.T @ (wt * y / (1 + np.exp(z)))
        scale = (wt / (1 + np.exp(z))).sum()
        if i % (steps // 200) == 0:
            f = lambda v, m: feats(v, m, avail, interaction) @ w
            out.append(((f(1, 1) + f(1, -1) - f(-1, 1) - f(-1, -1)) / 4, f(-1, 1) - f(-1, -1), f(1, 1) - f(1, -1)))
        w = w + h * g / (scale if eta == 0 else 1.0)
    return out


def log_odds_ratio(n):
    return math.log(n[0] * n[3] / (n[1] * n[2]))


def main():
    n = (8240, 4, 299, 1219)
    lam = log_odds_ratio(n)
    print(f"counts (S+,S-,F+,F-) {n}: log odds ratio {lam:.2f}; tabular split fail {math.log(n[3]/n[2]):.2f}, success {math.log(n[0]/n[1]):.2f}")
    for k in (0.0, 0.3, 1.0, 3.0):
        M, gf, gs = flow(n, interaction=k, log_horizon=60)[-1]
        print(f"  interaction {k}: margin {M:.1f}  G_fail {gf:.2f}  G_succ {gs:.2f}  sum {gf+gs:.2f}")
    print("misreading rate 0.02 (additive learner, long training):", [round(x, 2) for x in flow(n, eta=0.02, log_horizon=6000)[-1]])
    print("independent task line, prior coefficient 0.55 per unit m (effect 1.1 nats): margin, effect")
    for a in (1.0, 0.3, 0.1):
        tr = flow((1, 1, 1, 1), avail=a, w0=[0, 2.0, 0.55 / a, 0], log_horizon=12)
        print(f"  availability {a}:", [(round(M, 1), round(g, 3)) for M, g, _s in tr[::40]])


if __name__ == "__main__":
    main()
