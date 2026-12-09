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


AUG_ALL = ("reploc", "mixed", "lock")   # SEL, DUP, PEN: every history-determined take step
AUG_X = ("reploc", "mixed")            # SELX, PENX: the lock family held out (transfer test)
N_COPIES = 2                           # counterfactual copies per touched step
NSEL_DOSE = {"NSEL": 1.0, "NSEL50": 0.5, "NSEL25": 0.25, "NPEN": 1.0}   # touched steps relative to SEL's, per episode


def arm_rows(env: W.Env, episodes: list, rows: list, arm: str, seed: int, capacity: str):
    """Design matrix X, targets y, penalty pair differences D, and the number of touched steps for one arm.
      N     natural task lines
      RND   per-episode task line redrawn from the training distribution (A's randomized-goal arm)
      GF    goal-free: no task features
      SEL   natural rows + N_COPIES copies of every determined take step (AUG_ALL), each under a redrawn line, same
            outcome (selective counterfactual augmentation; B's C arm generalised)
      SELX  as SEL on the reploc family only (lock family held out)
      SELR  in place: the determined step's line is redrawn, no copies (diagnostic)
      DUP   as SEL but the copies keep the original line (upweighting control: same rows, no task variation);
            DUPX the same for SELX
      NSEL  as SEL with the same number of touched steps per episode drawn uniformly among the episode's takes
            (non-selective counterfactual augmentation at a matched budget); NSEL50 and NSEL25 at half and a quarter
            of that budget trace the non-selective frontier
      PEN   natural rows + invariance penalty on SEL's steps; PENX on SELX's; NPEN on NSEL's"""
    rng = np.random.default_rng([seed, 31, sum(map(ord, arm))])
    ep_line = {}
    if arm == "RND":
        ep_line = {ei: W.sample_line(rng) for ei in range(len(episodes))}
    by_ep = {}
    for k, r in enumerate(rows):
        by_ep.setdefault(r[0], []).append(k)
    fams = AUG_X if arm in ("SELX", "PENX", "DUPX") else AUG_ALL
    sel = set(k for k, r in enumerate(rows) if W.settle_family(r[5]) in fams)
    if arm in NSEL_DOSE:
        dose = NSEL_DOSE[arm]
        target = set()
        for ei, ks in by_ep.items():
            n_sel = sum(1 for k in ks if k in sel)
            n_pick = int(np.floor(n_sel * dose + rng.random()))       # stochastic rounding: expected count = dose
            if n_pick:
                target.update(rng.choice(ks, size=min(n_pick, len(ks)), replace=False).tolist())
    elif arm in ("SEL", "SELX", "SELR", "DUP", "DUPX", "PEN", "PENX"):
        target = sel
    else:
        target = set()
    X, y, D = [], [], []
    for k, (ei, si, h, obj, out, f) in enumerate(rows):
        line = episodes[ei].line
        if arm == "RND":
            line = ep_line[ei]
        if arm == "GF":
            line = None
        if arm == "SELR" and k in target:
            line = W.sample_line(rng)
        X.append(features(h, task_feats(line, obj), capacity))
        y.append(out)
        if k in target and (arm in ("SEL", "SELX", "DUP", "DUPX") or arm.startswith("NSEL")):
            for _ in range(N_COPIES):
                l2 = line if arm in ("DUP", "DUPX") else W.sample_line(rng)
                X.append(features(h, task_feats(l2, obj), capacity))
                y.append(out)
        if k in target and arm in ("PEN", "PENX", "NPEN"):
            l2 = W.sample_line(rng)
            D.append(features(h, task_feats(line, obj), capacity) - features(h, task_feats(l2, obj), capacity))
    X, y = np.array(X), np.array(y)
    D = np.array(D) if D else np.zeros((0, X.shape[1]))
    return X, y, D, len(target)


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
