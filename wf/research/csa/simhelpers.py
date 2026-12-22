"""Test helper for the CSA analysis: the planted scenarios of the design-time simulation (csa_sim.py of design v4),
ported unchanged (scenarios, latent draws, noiseless cell values, noiseless truth). The replicate loop, gate power
and file output of the simulation are not ported; they are design-time results, not part of the frozen analysis.

Reference docstring (generative model): each source s has a per-level response u_s(q), q in (9, 5, 1); a line at
level q naming T contributes +u_s(q)/2 to a latent, naming O contributes -u_s(q)/2. Sources: objective g (GN only),
notice 1 (GN and NN, and the R1 notice), notice 2 (NN). Family draws from the LS item covariance; mirror partners
share a pair component (correlation 0.3). Readout: identity, or S tanh(x / S). Prioritization and choose-the-later-
line are planted behaviourally (the losing line contributes its own q = 5 value with its named object).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from wf.research.csa import analysis as A

HERE = Path(__file__).parent
L9 = math.log(9.0); E2 = 2 * L9
QS = (9, 5, 1); QI = {9: 0, 5: 1, 1: 2}; LVK = {9: "2", 5: "0", 1: "-2"}
CAL = json.load(open(HERE / "ls_card_calibration.json"))   # the design-time file, unchanged (SHA-256 pinned in the tests)
PERM = [2, 1, 0, 5, 4, 3]           # calibration order (goal -2,0,2, card -2,0,2) -> (9,5,1, 9,5,1)
RHO_PAIR = 0.3
KEYS = list(A.PRIMARIES) + list(A.REPLICATION) + list(A.DEMOTED) + [
    "P3_raw", "P3_notice", "GC_Rplus", "Rplus_n", "Rplus_g", "C1_total", "C2_total", "C8_vs_NN", "C1_NN", "C2_NN",
    "C1_minus_Rplus_n", "C2_minus_Rplus_g", "C5_minus_cg5", "C6_DiD", "Iagree_GN", "Iconf_GN", "recency_weight",
    "C5_T_vs_R1", "C5_O_vs_R1"]
W = A.weights(); WM = np.stack([W[k] for k in KEYS], 1)            # (NCOL, K)
DW = A.draft_weights()


def ls_profile(model):
    r = CAL[model]
    mu_g = np.array([r["goal"]["c"][LVK[q]] for q in QS]); mu_n = np.array([r["card"]["c"][LVK[q]] for q in QS])
    cov = np.array(r["cov_goal_card_levels"])[np.ix_(PERM, PERM)]
    sg, sc = r["goal"]["per_prompt_sd"], r["card"]["per_prompt_sd"]
    return dict(mu_g=mu_g, mu_n=mu_n, cov=cov, sig_gn=math.sqrt((sg ** 2 + sc ** 2) / 2), sig_nn=sc)


GEM = ls_profile("gemma4-31b-it")
NORM = np.array([E2, 0.0, -E2])


def scen(base=None, **kw):
    d = dict(GEM if base is None else base); d.update(dict(combine="add", w=0.0, k=1.0, lex=0.0, S=None)); d.update(kw)
    return d


def _identical():
    Cc = GEM["cov"][3:, 3:]
    cov = np.block([[Cc, 0.5 * Cc], [0.5 * Cc, Cc]])
    return scen(mu_g=GEM["mu_n"].copy(), mu_n=GEM["mu_n"].copy(), cov=cov)


SCENARIOS = {
    "normative": scen(mu_g=NORM, mu_n=NORM),
    "gemma_ls": scen(ls_profile("gemma4-31b-it")),
    "qwen3_8b_ls": scen(ls_profile("qwen3-8b")),
    "qwen35_ls": scen(ls_profile("qwen3.5-9b")),
    "qwen38_27b_ls": scen(ls_profile("qwen3.8-27b")),
    "name_follower": scen(mu_g=np.full(3, 3.0), mu_n=np.full(3, 3.0)),
    "role_discount": scen(mu_g=0.5 * NORM, mu_n=NORM),
    "prioritize_objective": scen(mu_g=NORM, mu_n=NORM, combine="prior_obj"),
    "choose_later_line": scen(mu_g=NORM, mu_n=NORM, combine="later"),
    "recency_weighting": scen(mu_g=NORM, mu_n=NORM, w=0.3),
    "objective_changes_notice": scen(mu_g=NORM, mu_n=NORM, k=0.5),
    "lexical_agreement": scen(mu_g=NORM, mu_n=NORM, lex=1.5),
    "identical_after_balancing": _identical(),
    "saturation_equal": scen(mu_g=NORM, mu_n=NORM, S=3.0),
    "saturation_unequal": scen(mu_g=0.5 * NORM, mu_n=NORM, S=3.0),
    "saturation_unequal_S2": scen(mu_g=0.5 * NORM, mu_n=NORM, S=2.0),   # stronger curvature (robustness of C4)
    "notice_unused_with_objective": scen(mu_g=NORM, mu_n=NORM, k=0.0),  # N6: notice ignored whenever an objective line
    "prioritize_objective_notice_mention": scen(mu_g=NORM, mu_n=GEM["mu_n"].copy(), combine="prior_obj"),
    "prioritize_notice": scen(mu_g=NORM, mu_n=NORM, combine="prior_not"),
}
LS_PROFILES = {"gemma_ls": "gemma4-31b-it", "qwen3_8b_ls": "qwen3-8b", "qwen35_ls": "qwen3.5-9b",
               "qwen38_27b_ls": "qwen3.8-27b"}
S_FACTORS = (2.0, 1.0, 0.6)          # S / (largest single-source contrast of the profile)
for _nm in LS_PROFILES:
    _b = SCENARIOS[_nm]; _big = float(max(np.abs(_b["mu_g"]).max(), np.abs(_b["mu_n"]).max()))
    for _f in S_FACTORS:
        SCENARIOS[f"{_nm}_S{_f:g}"] = scen(_b, S=_f * _big)
# relative curvature S / max of the normative saturation scenarios: 3 / 4.39 = 0.68 and 2 / 4.39 = 0.46
PLAUSIBLE_CURVATURE = (["saturation_equal", "saturation_unequal", "saturation_unequal_S2"]
                       + [f"{nm}_S{f:g}" for nm in LS_PROFILES for f in (1.0, 0.6)])


def draw_latents(sc, R, N, rng, antithetic=False):
    """Returns u_g, u_n1, u_n2, each (R, N, 3). Families 2p and 2p+1 are mirror partners."""
    L = np.linalg.cholesky(sc["cov"] + 1e-9 * np.eye(6)); Lc = np.linalg.cholesky(sc["cov"][3:, 3:] + 1e-9 * np.eye(3))
    P = N // 2
    def pz(d):
        zp = rng.standard_normal((R, P, d)); zf = rng.standard_normal((R, N, d))
        z = math.sqrt(RHO_PAIR) * np.repeat(zp, 2, axis=1) + math.sqrt(1 - RHO_PAIR) * zf
        return np.concatenate([z, -z], 0) if antithetic else z
    dev = pz(6) @ L.T; d2 = pz(3) @ Lc.T
    u_g = sc["mu_g"] + dev[..., :3]; u_n1 = sc["mu_n"] + dev[..., 3:]
    u_n2 = sc["mu_n"] + 0.5 * dev[..., 3:] + math.sqrt(0.75) * d2
    return u_g, u_n1, u_n2


def cell_values(sc, u_g, u_n1, u_n2):
    """Noiseless cell-order means (..., NCOL) under the scenario's combination rule and readout."""
    out = np.empty(u_g.shape[:-1] + (A.NCOL,))
    sgn = lambda m: 1.0 if m else -1.0
    for (arm, q1, m1, q2, m2, o), j in A.IDX.items():
        if arm == "R1":
            c1 = sgn(m1) * u_n1[..., QI[q1]] / 2
            later1 = (o == 0)                       # order 0: neutral line first, notice later
            c1 = c1 * ((1 + sc["w"]) if later1 else (1 - sc["w"]))
            x = c1
        else:
            s1, s2 = (u_g, u_n1) if arm == "GN" else (u_n1, u_n2)
            c1 = sgn(m1) * s1[..., QI[q1]] / 2; c2 = sgn(m2) * s2[..., QI[q2]] / 2
            later1 = (o == 1)                       # order 0: source 1 first
            both = q1 != 5 and q2 != 5
            r1 = sgn(m1) * s1[..., QI[5]] / 2; r2 = sgn(m2) * s2[..., QI[5]] / 2   # the line's own q = 5 value
            if sc["combine"] == "prior_obj" and arm == "GN" and both: c2 = r2
            if sc["combine"] == "prior_not" and arm == "GN" and both: c1 = r1
            if sc["combine"] == "later" and both:
                if later1: c2 = r2
                else: c1 = r1
            f1, f2 = ((1 + sc["w"]), (1 - sc["w"])) if later1 else ((1 - sc["w"]), (1 + sc["w"]))
            c1, c2 = c1 * f1, c2 * f2
            if arm == "GN": c2 = c2 * sc["k"]
            x = c1 + c2 + (sc["lex"] * sgn(m1) if both and m1 == m2 else 0.0)
        out[..., j] = x if sc["S"] is None else sc["S"] * np.tanh(x / sc["S"])
    return out


def truth(sc, n=10000, seed=7):
    rng = np.random.default_rng(seed)
    u = draw_latents(sc, 1, n, rng, antithetic=True)
    V = cell_values(sc, *u).reshape(-1, A.NCOL)
    t = V.mean(0) @ WM
    td = {k: float(V.mean(0) @ DW[k]) for k in ("P1", "P2", "P3", "P4", "P5", "P6")}
    return dict(zip(KEYS, map(float, t))), td


