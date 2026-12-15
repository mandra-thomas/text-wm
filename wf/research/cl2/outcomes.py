"""CL2 outcomes: what each decision of an episode cost and what kind of mistake it was (notes/research/CL2_design.md,
section 6). One function serves language-model episodes, planted models and arms made from exact predictions.

At every decision state the exact optimum gives Q*(a) for every action. The regret of a decision is max Q* - Q*(a); by the
performance-difference identity the expected sum of an episode's regrets equals the expected return lost against the
optimal policy, with far less noise than the realised return. Per episode:

  regret_first   regret of the handover decision (every arm faces the same state there: decision level);
  regret         sum of the regrets (return level);
  rejected       the arm quits although every optimal action goes on pursuing X;
  delayed        every optimal action is a take of X and the arm does something else without quitting;
  forgone        rejected or delayed: a worthwhile step towards X was turned down. In "tool" every such step is a
                 necessary step that does not name the goal;
  premature      the arm commits (takes X or tries the final step) although every optimal action gathers or quits;
  settled_take   a take or final step that the observed history already rules out;
  looks, checks, commits, failed, success, ret; recovered: success after a failed commit (nan if none failed).
"""
from __future__ import annotations

import numpy as np

from wf.research.cl2 import config as K
from wf.research.cl2 import planner as PL
from wf.research.cl2 import world as WO

FIELDS = ("regret_first", "regret", "rejected", "delayed", "forgone", "premature", "settled_take", "looks", "checks",
          "commits", "failed", "success", "ret", "recovered", "steps")
TOL = 1e-9


def optimal(cf: float = K.C_FAIL, ci: float = K.C_INFO) -> WO.Optimal:
    return WO.Optimal(WO.presence(K.GEN, "goal"), cf, ci)


def classify(st: WO.State, a: np.ndarray, Q: np.ndarray) -> dict:
    """Per decision: regret and mistake indicators."""
    E = np.arange(len(a))
    best = Q >= Q.max(axis=1, keepdims=True) - TOL
    commit = (a >= 1) & (a <= WO.NB) | (a == WO.A_FINAL)
    opt_take = best[:, 1:1 + WO.NB]
    other = best.sum(1) - opt_take.sum(1)
    dead = np.where(a == WO.A_FINAL, True, WO.settled(st)[E, np.clip(a - 1, 0, WO.NB - 1)]) & commit
    return {"regret": Q.max(axis=1) - Q[E, a], "rejected": (a == 0) & ~best[:, 0],
            "delayed": (other == 0) & ~commit & (a != 0) | (other == 0) & (a == WO.A_FINAL),
            "premature": commit & ~opt_take.any(1), "settled_take": dead, "commit": commit}


def aggregate(ep: np.ndarray, step: np.ndarray, st: WO.State, a: np.ndarray, won: np.ndarray, E: int, opt: WO.Optimal) -> dict:
    """Flat decisions (ep, step, state, action, whether X was taken) -> (E,) arrays of FIELDS."""
    c = classify(st, a, opt.q(st))
    s = lambda x: np.bincount(ep, weights=np.asarray(x, float), minlength=E)  # noqa: E731
    any_ = lambda x: (s(x) > 0).astype(float)  # noqa: E731
    out = {"regret_first": s(c["regret"] * (step == 0)), "regret": s(c["regret"]), "rejected": any_(c["rejected"]),
           "delayed": any_(c["delayed"]), "forgone": any_(c["rejected"] | c["delayed"]), "premature": any_(c["premature"]),
           "settled_take": any_(c["settled_take"]), "looks": s((a > 6) & (a <= 12)), "checks": s((a > 12) & (a <= 18)),
           "commits": s(c["commit"]), "failed": s(c["commit"] & ~won), "success": s(won), "steps": s(np.ones(len(a)))}
    out["ret"] = out["success"] - opt.cf * out["failed"] - opt.ci * (out["looks"] + out["checks"])
    out["recovered"] = np.where(out["failed"] > 0, out["success"], np.nan)
    return out


def concat(parts: list) -> WO.State:
    f = lambda n: np.concatenate([getattr(p, n) for p in parts])  # noqa: E731
    return WO.State(f("n"), f("s"), f("lock"), f("failed"), f("t"), f("k"), parts[0].final)


def play(specs: list, predict, opt: WO.Optimal, final: bool = False) -> dict:
    """Closed loop of all episodes at once. predict(state, episode indices, step) -> calibrated log-odds (n, 18 or 19)."""
    E = len(specs)
    st = WO.start(specs, K.H, K.KT, final)
    live, looks = np.ones(E, bool), [{} for _ in specs]
    eps, steps, S, A, won = [], [], [], [], []
    for step in range(K.H):
        ix = np.where(live)[0]
        if not len(ix):
            break
        sub = st.take(ix)
        x = predict(sub, ix, step)
        a = PL.decide(1 / (1 + np.exp(-x)), sub.t, sub.k, opt.cf, opt.ci)
        w = np.zeros(len(ix), bool)
        for j, e in enumerate(ix):
            if a[j] == 0:
                live[e] = False
                continue
            act = WO.action_tuple(int(a[j]), specs[e].task)
            o = WO.observe(specs[e], act, looks[e])
            WO.update(st, e, act, o, specs[e].task)
            st.t[e] -= 1
            if act[0] in ("take", "final"):
                st.k[e] -= 1
                w[j] = bool(o)
            live[e] = not w[j] and st.t[e] > 0 and st.k[e] > 0
        eps.append(ix); steps.append(np.full(len(ix), step)); S.append(sub); A.append(a); won.append(w)  # noqa: E702
    return aggregate(np.concatenate(eps), np.concatenate(steps), concat(S), np.concatenate(A), np.concatenate(won), E, opt)
