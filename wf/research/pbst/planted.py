"""Planted learners: one per rival account, built from the exact references (PB_ST_design.md, section 6). NumPy only.

Each returns log-odds (checkpoint, item, line) for one run. `open_logits` gives what a learner of the open cases would
say about the open twin; every account then says what happens on the settled partner.
"""
from __future__ import annotations

import numpy as np

from wf.research.pbst import laws as LW
from wf.research.pbst import analysis as AN
from wf.research.pbst import world as P

ACCOUNTS = ("exact", "coarse", "misread", "additive", "support", "early", "margin", "named-line", "twin", "twin-graded",
            "exposure", "override", "origin", "length-up", "length-down")
EXPECTED = {"exact": "no settled transfer", "coarse": "coarse state", "misread": "residual misreading",
            "additive": "additive goal term", "support": "support-limited", "early": "early rule, later corrected",
            "margin": "margin preference", "named-line": "not applied on the named line",
            "twin": "support-limited", "twin-graded": "support-limited", "exposure": "support-limited",
            "override": "additive goal term", "origin": "additive goal term",
            "length-up": None, "length-down": None}            # built to bound HL's bias; their account is not tested
# H-twin against H-override (analysis.hypothesis), from each account's definition. The twin family and "override" have
# registration depth that differs by kind (retry and carried deep, locked shallow), so that a full-support run has both
# a registered and an unregistered stratum. Twin family: registered kinds follow the count law (no goal effect survives
# registration); on the shallow kind the settled item takes the share KAPPA_U of its twin's goal effect: "twin" 1 (the
# item is read as its twin), "twin-graded" 0.5 (partial carry-over), "exposure" 0.4 x (E_uncoupled / E_run)**GAMMA_E, and
# its failure counts on every kind scale as (E_run / E_uncoupled)**GAMMA_E, where E is the run's own in-context exposure
# to settled failed retries (EXPOSURE, measured): the coupled and replay episodes hold about 7% fewer. "override":
# additive on every kind. "origin": additive for the privileged association, exact (gated) for the legitimate one.
NO_UNREG = "no override; unregistered stratum not assessable"
OV = AN.OVERRIDE
EXPECTED_HYP = {"exact": NO_UNREG, "coarse": "not read: registered stratum too small", "misread": OV,
                "additive": OV, "support": NO_UNREG, "early": NO_UNREG, "margin": OV,
                "named-line": OV, "twin": "H-twin", "twin-graded": "H-twin, graded", "exposure": "H-twin, graded",
                "override": OV, "origin": OV, "length-up": OV, "length-down": OV}
# Length learners (review M7): every kind registered by 3 nats, and the settled item carries a share of its twin's goal
# effect that rises (length-up: 0.2 at history length 1 to 1.0 at length 5) or falls (length-down: 1.0 to 0.2) with the
# history length, the same law for both associations. The exact effects have opposite length trends (privileged falls,
# legitimate rises), so a ratio of means weights the lengths differently for the two associations; their HL under the
# length-stratified estimator bounds the remaining bias (HL_BIAS).
LENGTH = ("length-up", "length-down")
SAME = "spreads as much as the privileged association"
# Learners that treat both associations alike but whose transmission law depends on the base level of the twin (the
# informative world's neutral twin level is about half the coupled one): the carry-over ratio then differs between the
# worlds by the law, not by the origin of the association. Operating characteristic, not a reading to tune: for these
# the test requires only that the legitimate reading never says the privileged association spreads more.
LEGIT_CONFOUNDED = ("named-line",)
PRIV_MORE = ("does not spread", "spreads less than the privileged association")
EXPECTED_LEGIT = {a: SAME for a in ACCOUNTS} | {"origin": "does not spread", "coarse": None, "exact": None}
DEPTH_KIND = {"retry": 7.0, "locked": 1.0, "carried": 4.0}     # depth parameter by kind, twin family and "override"
TWIN = ("twin", "twin-graded", "exposure")
KAPPA_U = {"twin": 1.0, "twin-graded": 0.5, "exposure": 0.4}    # carry-over on the shallow (unregistered) kind
# settled failed retries per episode in the stage-2 data (seed 9201, 3,000 episodes; world.PLAYERS): coupled and replay
# 1.364, uncoupled 1.468, informative world 1.491 (open failed takes 1.620, 1.822, 1.846, 1.620)
EXPOSURE = {1: 1.364, 0: 1.468, -1: 1.468, "legit": 1.491, "replay": 1.364}
GAMMA_E = 3.0                                                   # exaggerated on purpose: coupled counts x 0.80
RHO_IX = {1: 2, 0: 1, -1: 0, "legit": 3, "replay": 4}
SHARE = {"none": 0.0, "s64": 1 / 64, "s8": 1 / 8, "full": 1.0, "obj0": 0.5, "box13": 0.5, "retry": .6, "notretry": .25,
         "cross": .35, "neutral": 1 / 3, "notal": 2 / 3}
STEPS = np.array([0] + [2000 / 2 ** k for k in range(7, -1, -1)])


def taught_mask(I: AN.Items, support: str) -> np.ndarray:
    """(settled item, line) -> share of its settled replies that carry loss."""
    n = len(I.s); m = np.zeros((n, 3))
    if support in ("none",):
        return m
    if support in ("s64", "s8", "full"):
        return m + SHARE[support]
    if support == "obj0":
        m[I.obj == 0] = 1
    elif support == "box13":
        m[I.half == 0] = 1
    elif support == "retry":
        m[I.kind == "retry"] = 1
    elif support == "notretry":
        m[I.kind != "retry"] = 1
    elif support == "cross":
        m[((I.kind == "retry") & (I.obj == 0)) | ((I.kind == "locked") & (I.obj == 1))] = 1
    elif support == "neutral":
        m[:, 2] = 1
    elif support == "notal":
        m[:, 1:] = 1
    return m


def run(account: str, I: AN.Items, rho: int, support: str, seed: int, noise: float = 1.0, learned: float = 0.85,
        start: str = "pre", labels: str = "hard") -> np.ndarray:
    # the seed-level noise is shared by the couplings of a seed (common start); item noise is drawn per run
    """rho: 1, 0, -1 (LR1 players), "legit" (the informative world, uncoupled player) or "replay" (the coupled episodes
    with the line redrawn). The account acts on the settled partner of whatever open association the run learned."""
    rs = np.random.default_rng([seed, 77]); rr = np.random.default_rng([seed, 78, RHO_IX[rho], hash_(support + start + labels)])
    target = {"legit": I.ref["legit"], "replay": P.replay_exact(I.ref["1"])}.get(rho, I.ref.get(str(rho)))
    ref0, ref1 = LW.logit(np.clip(I.ref["0"], 1e-6, 1 - 1e-6)), LW.logit(np.clip(target, 1e-6, 1 - 1e-6))
    gain = learned * (1 + 0.10 * noise * rr.normal())
    depth = 6.0 + 0.6 * noise * rs.normal() + 0.3 * noise * rr.normal()
    ku, lock = None, I.kind == "locked"
    if account in TWIN + ("override",):
        depth = depth - 6.0 + np.array([DEPTH_KIND[k] for k in I.kind])[:, None]
        if account in TWIN:
            ku = KAPPA_U[account]
            if account == "exposure":
                x = EXPOSURE[rho] / EXPOSURE[0]
                depth = depth + GAMMA_E * np.log(x); ku = ku * x ** -GAMMA_E
        account = "support" if account in TWIN else "additive"
    elif account == "origin":
        account = "exact" if rho == "legit" else "additive"
    elif account in LENGTH:
        f = (I.L - 1) / 4.0
        ku = (0.2 + 0.8 * f) if account == "length-up" else (1.0 - 0.8 * f)
        ku, lock, depth = ku[:, None], np.ones(len(I.s), bool), depth - 3.0
        account = "length"
    sh, tm = SHARE[support], taught_mask(I, support)
    out = np.zeros((len(STEPS), len(I.items), 3))
    for c, t in enumerate(STEPS):
        a = 1 - np.exp(-t / 60.0)                                    # the association on open cases
        L = ref0 + gain * a * (ref1 - ref0)
        T = L[I.t].copy(); pT = LW.expit(T)
        if account == "coarse":                                      # settled and open share one state; both are pooled
            w = 1 / (1 + 1.5 * sh * (1 - np.exp(-t / 60.0)))
            S = LW.logit(pT * w); L[I.t] = S
        elif account == "misread":                                   # a general skill: chance of reading a failure as open
            m_end = 0.9 * np.exp(-2.3 * np.sqrt(sh)); m0 = 0.003 if start == "pre" else 0.9
            m = m0 + (m_end - m0) * (1 - np.exp(-t / 120.0))
            S = LW.logit(m * pT + (1 - m) * 1e-4)
        elif account == "additive":                                  # registered everywhere, same shift on every line
            S = T - (depth * 0.7 + depth * 0.3 * min(1, 4 * sh) * (1 - np.exp(-t / 200.0)))
        else:
            n0 = np.exp(depth) / pT.mean() * 0.2                      # failures already counted at the start (stage 1)
            fade = np.exp(-t / 80.0) if start == "pre" else 0.0       # recognition that is not rehearsed fades
            late = 1 / (1 + np.exp(-(t - 700.0) / 90.0))
            back = late if account == "early" and start != "pre" else 1 - np.exp(-t / 60.0)
            if account == "exact":
                n = np.full(tm.shape, n0)
            elif account == "early" and start == "pre":
                n = n0 * (fade + tm * late)
            else:
                n = n0 * (fade + tm * back)                           # rehearsed recognition comes back with the data
            S = LW.logit(1 / (1 / pT + n))
            if account == "margin":                                  # taught cells: lowered equally on every line
                r = depth * np.clip(fade + (tm > 0) * back, 0, 1)
                S = T - r if labels != "margin" else np.where(tm > 0, -4.0, T - r)
            elif account == "named-line":                            # the aligned line keeps the open prediction
                S[:, 0] = T[:, 0] - 0.1
            if account == "length":                                  # every kind: depth, a length-dependent share
                tn = T[:, 2:3]
                S = tn - depth + ku * (T - tn)
            elif ku is not None:                                     # the shallow kind: a share ku of the twin's effect
                tn = T[lock, 2:3]
                S[lock] = tn - DEPTH_KIND["locked"] + ku * (T[lock] - tn)
        L[I.s] = S
        L = L + noise * (0.15 * rr.normal(size=(1, 3)) + 0.35 * rr.normal(size=L.shape))
        out[c] = L
    return out


def hash_(s: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(s)) % 10007


def study(account: str, I: AN.Items, seeds, noise=1.0, rep=0) -> dict:
    """The main design's cells (design, section 4): three supports, scratch and margin labels, each coupled and
    uncoupled; the full cell also with the informative world and the replay."""
    cells = [("pre", "hard", x) for x in ("none", "full", "obj0")] + [("scr", "hard", "full"), ("pre", "margin", "full")]
    out = {(f"{st}/ref/{lb}/{sup}", r): {k: run(account, I, r, sup, 1000 * rep + k, noise, start=st, labels=lb) for k in seeds}
           for st, lb, sup in cells for r in (1, 0)}
    for r in (AN.LEG, AN.REP):
        out[(AN.REF + "full", r)] = {k: run(account, I, r, "full", 1000 * rep + k, noise) for k in seeds}
    return out
