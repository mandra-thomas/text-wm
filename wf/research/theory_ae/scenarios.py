"""Exploratory iterated-learning scenarios (notes/research/iterated_learning_dynamics.md, section 3).

Run: python -m wf.research.theory_ae.scenarios  (prints JSON; about a second on one CPU).
"""
from __future__ import annotations

import json

import numpy as np

from .iterated import (Loop, Mixed, World, class_target, coupling, jacobian, logit, mixed_fixed_points, mixed_run,
                       mixed_sample_run, regret, run, soft_take)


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
    out.update(mixed_scenarios())
    return out


def _mixed_summary(m: Mixed, **kw) -> dict:
    r = mixed_run(m, **kw)
    bias = logit(r["p"]) - logit(m.q)
    return {"params": vars(m) | kw, "rounds": len(r["p"]), "p_head": r["p"][:8].round(4).tolist(),
            "bias_nats_head": bias[:8].round(4).tolist(), "bias_round1": round(float(bias[0]), 4),
            "bias_final": round(float(bias[-1]), 4), "p_final": round(float(r["p"][-1]), 4),
            "take_prob_same_info_final": round(float(soft_take(r["p"][-1], m)), 4),
            "fixed_points": [{k: (round(float(v), 4) if not isinstance(v, bool) else v) for k, v in f.items()}
                             for f in mixed_fixed_points(m, N=kw.get("N", 1000.0), R=kw.get("R", 0.0))],
            "bias_bound_undiluted_nats": round(float(coupling(m.eps, m)), 4)}


def mixed_scenarios() -> dict:
    """Section 5 of the iterated note: a collector mixing, step by step, a privileged component (lam) with a
    same-information component driven by the predictor (soft rule, temperature tau)."""
    out = {}
    out["S6_anti_amplification"] = _mixed_summary(Mixed(q=0.6, lam=0.5, pi1=0.05, pi0=0.5), T=200)
    out["S7_informed_damped"] = _mixed_summary(Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05), T=200)
    out["S7s_informed_sharp_cycle"] = _mixed_summary(Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05, tau=0.01), T=60)
    out["S7r_informed_sharp_retention"] = _mixed_summary(Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05, tau=0.01),
                                                         T=2000, R=2000.0)
    m8 = Mixed(q=0.65, lam=0.5, pi1=0.05, pi0=0.5)
    out["S8_anti_bistable"] = _mixed_summary(m8, T=200)
    # S9 (revised after review finding 3): finite samples in the bistable setting S8. 200 independent runs of 300
    # rounds each. Reported per N: the share of runs below the unstable fixed point (separatrix) at rounds 40 and 300,
    # the share of rounds 101-300 spent below it (occupancy), and the mean numbers of downward and upward crossings per
    # run. The lower basin is NOT absorbing at small N; at large N crossings stop.
    fp = [f["p"] for f in mixed_fixed_points(m8)]
    sep = fp[1]
    s9 = {}
    for N in (50, 200, 1000, 5000):
        rng = np.random.default_rng([9, N])
        runs = np.array([mixed_sample_run(m8, rng, T=300, N=N) for _ in range(200)])
        below = runs < sep
        down = np.sum(~below[:, :-1] & below[:, 1:], axis=1)
        up = np.sum(below[:, :-1] & ~below[:, 1:], axis=1)
        s9[str(N)] = {"share_below_at_round_40": round(float(below[:, 39].mean()), 4),
                      "share_below_at_round_300": round(float(below[:, -1].mean()), 4),
                      "occupancy_below_rounds_101_300": round(float(below[:, 100:].mean()), 4),
                      "mean_down_crossings_per_run": round(float(down.mean()), 2),
                      "mean_up_crossings_per_run": round(float(up.mean()), 2)}
    out["S9_anti_bistable_finite_samples"] = {"separatrix_p": round(float(sep), 4), "runs": 200, "rounds": 300,
                                              "by_N": s9}
    m7 = Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05)
    s9b = {}
    for N in (50, 200, 1000, 5000):
        rng = np.random.default_rng([10, N])
        tail = np.concatenate([mixed_sample_run(m7, rng, T=60, N=N)[20:] for _ in range(100)])
        s9b[str(N)] = {"median_p": round(float(np.median(tail)), 4),
                       "p_quartiles": [round(float(x), 4) for x in np.quantile(tail, [0.25, 0.75])],
                       "share_rounds_p_0_or_1": round(float(np.mean((tail <= 0) | (tail >= 1))), 4)}
    out["S9_informed_finite_samples"] = {"exact_fixed_point_p": out["S7_informed_damped"]["p_final"],
                                         "note": "quantiles of p, not of a clipped logit (review finding 18)",
                                         "by_N": s9b}
    return out


if __name__ == "__main__":
    print(json.dumps(scenarios(), indent=1))
