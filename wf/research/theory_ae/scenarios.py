"""Exploratory iterated-learning scenarios (notes/research/iterated_learning_dynamics.md, section 3).

Run: python -m wf.research.theory_ae.scenarios  (prints JSON; about a second on one CPU).
"""
from __future__ import annotations

import json

import numpy as np

from .iterated import Loop, World, class_target, jacobian, regret, run


def _summ(world, loop, res):
    tt, tv = class_target(world, res["p"], loop.eps)
    converged = len(res["traj"]) >= 2 and float(np.max(np.abs(res["traj"][-1] - res["traj"][-2]))) < 1e-10
    scores = world.signal + np.log(res["p"][world.cls]) - np.log1p(-res["p"][world.cls])
    near = bool(np.min(np.abs(scores - (np.log(world.c) - np.log1p(-world.c)))) < 1e-5)
    if converged and not near:
        J = jacobian(world, loop, res["p"])
        rad = round(float(np.max(np.abs(np.linalg.eigvals(J)))), 6)
    else:
        rad = None                       # not converged (cycle) or on a decision threshold: no local derivative
    return {"converged": converged,"p_final": res["p"].round(6).tolist(), "generations": len(res["traj"]) - 1,
            "target_take": tt.round(6).tolist(), "target_visit": tv.round(6).tolist(),
            "take_rates": res["take_rates"].round(6).tolist(), "regret_points": round(100 * regret(world, res["p"]), 4),
            "jacobian_spectral_radius": rad,
            "traj_head": res["traj"][:6].round(4).tolist()}


def scenarios() -> dict:
    out = {}
    one = World(q=[0.6], w=[1.0], cls=[0], c=0.5)
    # S1: same-information agent, fine learner. Optimistic and pessimistic starting errors, with and without replay.
    for name, p0 in (("optimistic", 0.9), ("pessimistic", 0.3)):
        for R in (0.0, 900.0):
            for eps in (0.0, 0.05):
                loop = Loop(eps=eps, beta=0.0, N=1000.0, R=R)
                out[f"S1_{name}_R{int(R)}_eps{eps}"] = _summ(one, loop, run(one, loop, [p0], T=2000))
    # S2: privileged logging agent with coupling beta = ln 8 deploys; same fine learner.
    for beta in (np.log(8.0), -np.log(8.0)):
        for q in (0.3, 0.6):
            w = World(q=[q], w=[1.0], cls=[0], c=0.5)
            loop = Loop(eps=0.05, beta=float(beta), N=1000.0, R=900.0)
            out[f"S2_beta{beta:+.3f}_q{q}"] = _summ(w, loop, run(w, loop, [q], T=5000))
    # S3: coarse learner pools two cells that the agent tells apart (same information, no coupling).
    for s in (0.0, 1.0, 3.0):
        w = World(q=[0.9, 0.2], w=[0.5, 0.5], cls=[0, 0], signal=[+s, -s], c=0.5)
        for p0 in (0.3, 0.7):
            loop = Loop(eps=0.05, beta=0.0, N=1000.0, R=0.0)
            out[f"S3_signal{s}_start{p0}"] = _summ(w, loop, run(w, loop, [p0], T=2000))
    # S4: pretrained prior pseudo-count pulls toward p0 = 0.5; pessimistic start, rare exploration.
    # A = 10 sits exactly on the lock-in boundary (review finding 13), so 12 is used instead.
    for A in (0.0, 12.0, 100.0):
        loop = Loop(eps=0.01, beta=0.0, N=1000.0, R=900.0, A=A, p0=0.5)
        w = World(q=[0.6], w=[1.0], cls=[0], c=0.55)
        out[f"S4_prior{A}"] = _summ(w, loop, run(w, loop, [0.3], T=20000))
    # S5: the same prior, started optimistic: a second (correct-decision) fixed point exists, so the prior makes the
    # loop bistable and the starting error picks the basin.
    for A in (12.0, 100.0):
        loop = Loop(eps=0.01, beta=0.0, N=1000.0, R=900.0, A=A, p0=0.5)
        w = World(q=[0.6], w=[1.0], cls=[0], c=0.55)
        out[f"S5_prior{A}_start0.9"] = _summ(w, loop, run(w, loop, [0.9], T=20000))
    # S3 with retention: the cycle persists as chattering around the switching point sigmoid(logit c + signal)
    for R in (500.0, 2000.0):
        w = World(q=[0.9, 0.2], w=[0.5, 0.5], cls=[0, 0], signal=[1.0, -1.0], c=0.5)
        loop = Loop(eps=0.05, beta=0.0, N=1000.0, R=R)
        res = run(w, loop, [0.3], T=5000)
        d = _summ(w, loop, res)
        d["traj_tail"] = res["traj"][-6:].round(4).tolist()
        out[f"S3r_signal1.0_R{int(R)}"] = d
    return out


if __name__ == "__main__":
    print(json.dumps(scenarios(), indent=1))
