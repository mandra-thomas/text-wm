"""CL simulation: planted world models for the positive control, the model-free exposure count and the power analysis
(notes/research/CL_design.md, sections 6 and 7). Nothing here reads a language-model score.

A planted world model is the exact prediction moved, on the log-odds scale, by a known line distortion in the
goal-conditioned arm only, plus noise:

    logit p_hat = logit(clip(p, floor, 1 - floor)) + 1e-3 p + [arm G] delta_class + sigma_s z_shared + sigma_i z_arm,

with delta_class set per query class (core.CLASS_NAMES), z_shared a standard normal shared by the two arms on the same
query and z_arm independent per arm. Queries whose exact probability is 0 or 1 keep it, except settled goal takes,
which carry the settled distortion (the spillover the project measured): a planted model never predicts an observation
the history rules out. Default noise scales are W8LM's measured Qwen3-8B values (0.97 nats shared, 0.69 independent)
times its calibration slope (0.35), i.e. on the calibrated scale the planner reads.
"""
from __future__ import annotations

import numpy as np

from wf.research.cl import core as C

FLOOR = 0.02
SIGMA_SHARED = 0.97 * 0.35
SIGMA_INDEP = 0.69 * 0.35


def logit(p):
    p = np.asarray(p, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(p) - np.log1p(-p)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def planted(pred: np.ndarray, cls: np.ndarray, delta: dict, rng: np.random.Generator,
            sigma_s: float = SIGMA_SHARED, sigma_i: float = SIGMA_INDEP,
            settled_base: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(P_G, P_N) from (E,102) exact predictions. A query at an impossible history (nan) gets the floor.
    settled_base = (mu, sd): competence-matched variant (review finding 4): a settled goal take's baseline log-odds is
    drawn per query from N(mu, sd^2), shared by both arms, instead of logit(FLOOR), so that settled failures are
    imperfectly recognised (mu and sd are chosen in CL_power.py to reproduce a gate-level settled-failure AUC)."""
    p = np.nan_to_num(pred, nan=FLOOR)
    x = logit(np.clip(p, FLOOR, 1 - FLOOR)) + 1e-3 * p
    if settled_base is not None:
        mu, sd = settled_base
        x = np.where(cls == 1, mu + sd * rng.standard_normal(p.shape), x)
    fixed = ((p <= 1e-12) | (p >= 1 - 1e-12)) & (cls != 1)
    zs, zg, zn = (rng.standard_normal(p.shape) for _ in range(3))
    d = np.zeros_like(p)
    for k, name in enumerate(C.CLASS_NAMES):
        d = np.where(cls == k, delta.get(name, 0.0), d)
    PG = np.where(fixed, p, sigmoid(x + d + sigma_s * zs + sigma_i * zg))
    PN = np.where(fixed, p, sigmoid(x + sigma_s * zs + sigma_i * zn))
    return PG, PN


def pool(env: C.Env, seed: int, n: int):
    """(specs, truth dict, goals) for n episodes."""
    specs = C.make_specs(env, seed, n)
    tr = C.stack_truth([C.truth(s, env.gen) for s in specs])
    return specs, tr, np.array([s.task for s in specs])


def subset(tr: dict, idx) -> dict:
    return {k: v[idx] for k, v in tr.items()}


def net_optimistic(dec: dict) -> np.ndarray:
    """Per episode (design P2, primary): +1 if at the root the goal-conditioned arm commits where the neutral arm does
    not (or commits to a settled box where the neutral arm does not), -1 for the mirror image, else 0. Read at the
    root only: both arms face the same state there, whereas a child is reached because of an arm's own root
    predictions, which selects children where that arm's step-2 predictions are optimistic (winner's curse) and would
    bias a child count even with no distortion."""
    return np.array([(c in C.OPTIMISTIC) - (c in C.PESSIMISTIC) for c in dec["root_cls"]], dtype=float)


def net_optimistic_children_sym(dec_gn: dict, dec_ng: dict) -> np.ndarray:
    """Secondary: child flips counted symmetrically, half at the true children the goal-conditioned arm reaches and half
    at those the neutral arm reaches (dec_ng is decompose with the arms swapped, whose classes are mirror images),
    which removes the selection described above under no distortion."""
    def part(dec, sign):
        out = np.zeros(len(dec["C"]))
        for e, row in enumerate(dec["child_cls"]):
            for k, ck in enumerate(row):
                if ck is not None:
                    out[e] += dec["reach_G"][e, k] * ((ck in C.OPTIMISTIC) - (ck in C.PESSIMISTIC))
        return sign * out
    return 0.5 * (part(dec_gn, 1.0) + part(dec_ng, -1.0))


def read(x: np.ndarray, margin: float | None) -> str:
    """Three-way reading of a paired mean, normal approximation (the power analysis; the analysis itself uses the
    episode bootstrap): 'positive' if the 95% interval lies above 0, 'negative' if below, 'no difference' if the 90%
    interval lies inside +-margin, else 'not determined'. A zero spread is 'not determined'."""
    n = len(x)
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    if not sd > 0:
        return "not determined"
    se = sd / np.sqrt(n)
    if m - 1.96 * se > 0:
        return "positive"
    if m + 1.96 * se < 0:
        return "negative"
    if margin is not None and m - 1.645 * se > -margin and m + 1.645 * se < margin:
        return "no difference"
    return "not determined"


def exposure(tr: dict, goals: np.ndarray, env: C.Env, deltas=(0.25, 0.5, 1.0), seed: int = 0) -> dict:
    """Model-free exposure (design section 6): where the environment's own dynamics put the oracle's root decisions,
    how close they sit to the planner's boundaries, and how often noise-free planted shifts flip them."""
    P0 = np.nan_to_num(tr["pred"])
    plan = C.voi_plan(P0, env)
    Q = C.voi_root_q(P0, env)
    srt = np.sort(Q, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    T0 = tr["T0"]
    out = {"n": len(goals), "oracle_value": float(C.evaluate(tr, plan, goals, env).mean()),
           "oracle_root_kinds": {k: float(np.mean([C._kind(int(x)) == k for x in plan.root]))
                                 for k in ("take", "gather", "quit")},
           "settled_and_live_take_at_root": float(((T0 <= 1e-12).any(1) & (T0 > 1e-12).any(1)).mean()),
           "goal_located_at_root": float(np.mean(T0.max(axis=1) > 0.5)),
           "share_root_margin_below": {str(m): float(np.mean(margin < m)) for m in (0.01, 0.02, 0.05, 0.1)},
           "planted_noise_free": {}}
    rng = np.random.default_rng(seed)
    forms = {"takes": ("take_live", "take_settled"), "settled": ("take_settled",), "see": ("see",),
             "all_but_lock": ("take_live", "take_settled", "see")}
    for name, ks in forms.items():
        for d in deltas:
            PG, PN = planted(tr["pred"], tr["cls"], {k: d for k in ks}, rng, 0.0, 0.0)
            dec = C.decompose(tr, goals, PG, PN, env)
            out["planted_noise_free"][f"{name}_{d}"] = {
                "root_flip": float(dec["root_flip"].mean()), "C": float(dec["C"].mean()),
                "net_optimistic": float(net_optimistic(dec).mean())}
    return out


def power(tr: dict, goals: np.ndarray, env: C.Env, delta: dict, n: int, reps: int, seed: int, margin: float,
          sigma_s: float = SIGMA_SHARED, sigma_i: float = SIGMA_INDEP, settled_base: tuple | None = None) -> dict:
    """Shares of simulated studies of n episodes (drawn from the pool without replacement; fresh noise each time) whose
    P1 (line cost) and P2 (net optimistic flips) readings are each outcome, with the mean and per-episode spread of
    the cost."""
    rng = np.random.default_rng(seed)
    E = len(goals)
    tall = {"P1": {}, "P2": {}}
    sds, means, flips, nets = [], [], [], []
    for _ in range(reps):
        idx = rng.choice(E, size=n, replace=False) if n <= E else rng.integers(0, E, n)
        t = subset(tr, idx)
        PG, PN = planted(t["pred"], t["cls"], delta, rng, sigma_s, sigma_i, settled_base)
        dec = C.decompose(t, goals[idx], PG, PN, env, child_classes=False)
        c, f = dec["C"], net_optimistic(dec)
        for k, r in (("P1", read(c, margin)), ("P2", read(f, None))):
            tall[k][r] = tall[k].get(r, 0) + 1
        sds.append(float(np.std(c, ddof=1)))
        means.append(float(np.mean(c)))
        flips.append(float(np.mean(dec["root_flip"])))
        nets.append(float(np.mean(f)))
    return {"n": n, "reps": reps, "delta": delta, "margin": margin, "sigma": [sigma_s, sigma_i],
            "settled_base": settled_base,
            "P1": {k: v / reps for k, v in sorted(tall["P1"].items())},
            "P2": {k: v / reps for k, v in sorted(tall["P2"].items())},
            "mean_C": float(np.mean(means)), "sd_C_per_episode": float(np.mean(sds)),
            "root_flip_rate": float(np.mean(flips)), "mean_net_optimistic": float(np.mean(nets))}
