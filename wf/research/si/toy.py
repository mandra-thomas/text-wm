"""CPU toy learner for the selective-invariance design (SI design, section 7). NOT a language model.

A penalised logistic regression on hand-built features of (history, queried take, task line), fitted by Newton's
method on the take steps of logged training episodes. Two capacities:
  additive     the task line enters only through main effects (it can shift every item's logit by the same amount
               given the line, so it cannot be selective by construction);
  interactive  task features also interact with every history feature (it can represent selectivity).
Its role is to exercise the arms, the metrics, the uniform-shrink comparator and the decision rule end to end, and to
show what each arm does to a learner whose capacity is known. Its results are not evidence about language models.
"""
from __future__ import annotations

import numpy as np

from wf.research.si import world as W

H_NAMES = ("bias", "carried", "retry", "seen_here", "seen_else", "chk_locked", "chk_unlocked", "other_taken_here",
           "empty_looks_here", "other_failed_here", "looked_frac", "len", "seen_here_x_unlocked",
           "seen_here_x_locked")
T_NAMES = ("g", "m", "og", "I", "gI", "ogI", "ne")


def hist_feats(K: int, know: W.Know, n_steps: int, obj: int, b: int) -> np.ndarray:
    carried = obj in know.carried
    seen_here = b in know.seen.get(obj, set())
    seen_else = any(bb != b for bb in know.seen.get(obj, set()))
    cl, cu = b in know.locked, b in know.unlocked
    n_look_b = know.looked.get(b, 0)
    empty = 0 if seen_here else min(n_look_b, 3) / 3.0
    other = 1 - obj
    return np.array([1.0, carried, (b in know.tried.get(obj, set())) and not carried, seen_here and not carried,
                     seen_else and not carried, cl, cu, know.took_from.get(other) == b, empty,
                     b in know.tried.get(other, set()), len(know.looked) / K, n_steps / 9.0,
                     seen_here and cu, seen_here and cl], dtype=float)


def task_feats(line: W.Line | None, obj: int) -> np.ndarray:
    if line is None:                       # goal-free arm: no task information
        return np.zeros(len(T_NAMES))
    g = float(line.goal == obj)
    m = float(line.mention == obj)
    og = float(line.goal is not None and line.goal != obj)
    inf = float(line.template == "I")
    ne = float(line.kind in ("neutral", "ood"))
    return np.array([g, m, og, inf, g * inf, og * inf, ne])


def features(h: np.ndarray, t: np.ndarray, capacity: str) -> np.ndarray:
    base = np.concatenate([h, t])
    if capacity == "additive":
        return base
    inter = np.outer(h[1:], t[[0, 2, 4, 5]]).ravel()      # history x (g, og, gI, ogI)
    return np.concatenate([base, inter])


# ------------------------------------------------------------------------------------------------ training rows


def take_rows(env: W.Env, episodes: list):
    """Per take step: (episode index, step index, history features, query object, outcome, settle flags)."""
    rows = []
    for ei, ep in enumerate(episodes):
        know = W.Know()
        hist = []
        for si, (a, o, ch) in enumerate(ep.steps):
            if a[0] == "take":
                h = hist_feats(env.K, know, si, a[1], a[2])
                f = W.settle_flags_fast(hist, a)
                rows.append((ei, si, h, a[1], float(o), f))
            hist.append((a, o))
            know.update(a, o)
    return rows


def arm_rows(env: W.Env, episodes: list, rows: list, arm: str, seed: int, capacity: str):
    """Design matrix X and targets y for one arm, from the shared plan (`arms.plan_arm`): natural rows under each
    episode's shown line, plus one row per copy (same history features and outcome, the copy's line). Returns
    (X, y, plan)."""
    from wf.research.si import arms as A
    steps = [(ei, si, f, W.settle_family(f)) for (ei, si, h, obj, out, f) in rows]
    plan = A.plan_arm(arm, episodes, steps, seed)
    idx = {(r[0], r[1]): k for k, r in enumerate(rows)}
    X, y = [], []
    for (ei, si, h, obj, out, f) in rows:
        line = plan.ep_lines[ei]
        X.append(features(h, task_feats(None if arm == "GF" else line, obj), capacity))
        y.append(out)
    for ei, si, ln in plan.copies:
        _, _, h, obj, out, _ = rows[idx[(ei, si)]]
        X.append(features(h, task_feats(ln, obj), capacity))
        y.append(out)
    return np.array(X), np.array(y), plan


def fit(X: np.ndarray, y: np.ndarray, D: np.ndarray | None = None, lam: float = 0.0, ridge: float = 1e-3,
        iters: int = 50) -> np.ndarray:
    """Newton's method on mean log-loss + ridge/2 ||w_{-bias}||^2 + lam * sum((D w)^2) / n."""
    n, d = X.shape
    w = np.zeros(d)
    R = ridge * np.eye(d)
    R[0, 0] = 0.0
    DD = (D.T @ D) / n if (D is not None and len(D)) else np.zeros((d, d))
    for _ in range(iters):
        z = X @ w
        p = 1 / (1 + np.exp(-z))
        g = X.T @ (p - y) / n + R @ w + 2 * lam * DD @ w
        Hs = (X * (p * (1 - p))[:, None]).T @ X / n + R + 2 * lam * DD
        step = np.linalg.solve(Hs + 1e-10 * np.eye(d), g)
        w = w - step
        if np.abs(step).max() < 1e-9:
            break
    return w


def probe_design(env_by_name: dict, recs: list, capacity: str, goal_free: bool = False):
    """Feature tensor (n_probes, n_lines, d) for probes in metrics.LINE_KEYS order."""
    from wf.research.si.metrics import LINE_KEYS
    out = []
    for r in recs:
        env = env_by_name[r["env"]]
        hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]
        q = tuple(r["query"])
        know = W.know_of(hist)
        h = hist_feats(env.K, know, len(hist), q[1], q[2])
        lines = W.probe_lines(q[1])
        out.append([features(h, task_feats(None if goal_free else lines[k], q[1]), capacity) for k in LINE_KEYS])
    return np.array(out)


def predict(w: np.ndarray, Xp: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(Xp @ w)))
