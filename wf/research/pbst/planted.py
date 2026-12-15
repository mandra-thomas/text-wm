"""Planted learners: one per rival account, built from the exact references (PB_ST_design.md, section 6). NumPy only.

Each returns log-odds (checkpoint, item, line) for one run. `open_logits` gives what a learner of the open cases would
say about the open twin; every account then says what happens on the settled partner.
"""
from __future__ import annotations

import numpy as np

from wf.research.pbst import laws as LW
from wf.research.pbst import analysis as AN

ACCOUNTS = ("exact", "coarse", "misread", "additive", "support", "early", "margin", "named-line")
EXPECTED = {"exact": "no settled transfer", "coarse": "coarse state", "misread": "residual misreading",
            "additive": "additive goal term", "support": "support-limited", "early": "early rule, later corrected",
            "margin": "margin preference", "named-line": "not applied on the named line"}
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
    rs = np.random.default_rng([seed, 77]); rr = np.random.default_rng([seed, 78, rho + 1, hash_(support + start + labels)])
    ref0, ref1 = LW.logit(np.clip(I.ref["0"], 1e-6, 1 - 1e-6)), LW.logit(np.clip(I.ref[str(rho)], 1e-6, 1 - 1e-6))
    gain = learned * (1 + 0.10 * noise * rr.normal())
    depth = 6.0 + 0.6 * noise * rs.normal() + 0.3 * noise * rr.normal()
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
        L[I.s] = S
        L = L + noise * (0.15 * rr.normal(size=(1, 3)) + 0.35 * rr.normal(size=L.shape))
        out[c] = L
    return out


def hash_(s: str) -> int:
    return sum((i + 1) * ord(ch) for i, ch in enumerate(s)) % 10007


def study(account: str, I: AN.Items, seeds, noise=1.0, rep=0) -> dict:
    cells = [("pre", "hard", x) for x in ("none", "full", "obj0")] + [("scr", "hard", "full"), ("pre", "margin", "full")]
    return {(f"{st}/ref/{lb}/{sup}", r): {k: run(account, I, r, sup, 1000 * rep + k, noise, start=st, labels=lb) for k in seeds}
            for st, lb, sup in cells for r in (1, 0)}
