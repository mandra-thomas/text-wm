"""Simulation helpers and planted worlds of the FACT analysis (CPU only, planted data only).

`simulate` draws every arm of an item set under planted parameters; `one_run` runs a development job and a confirmatory
analysis on it; `reference_checks` recomputes every entry of the design's reference output, and the command line
compares it with that output:

    python -m wf.research.fact.simhelpers --reference FILE --ls DIR --prior v4=F v5=F v6=F v7=F review=F --out FILE

The planted checks use fewer resamples than the frozen analysis (`simulation_constants`); the frozen constants live in
`analysis` and are never changed by this module outside that context.
"""
from __future__ import annotations

import argparse
import contextlib
import copy as _copy
import json
import math
import multiprocessing as mp
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

from wf.research.fact import analysis as AN
from wf.research.fact.analysis import *  # noqa: F401,F403
from wf.research.ls import world as W

PREC_P, PREC_NAT = 0.05, 1.0                 # precision caveat: up to 1 nat on about 5% of prompts


@contextlib.contextmanager
def simulation_constants(reps=2000, pow_sims=1000, pow_reps=1000):
    """The resample counts of the planted checks, in place of the frozen ones."""
    old = AN.REPS, AN.POW_SIMS, AN.POW_REPS
    AN.REPS, AN.POW_SIMS, AN.POW_REPS = reps, pow_sims, pow_reps
    try:
        yield
    finally:
        AN.REPS, AN.POW_SIMS, AN.POW_REPS = old


def ls_content(s, arm, lv, h, cue):
    lvs = "-" if lv is None else str(lv)
    e = lambda p: s[f"{arm}|{lvs}|{h}|{cue}|{p}"]["lp_yes"] - s[f"{arm}|{lvs}|{h}|{cue}|{p}"]["lp_no"]  # noqa: E731
    return (e("s") - e("f")) / 2


def base_logit(lv, h, cue, settled=6.0):
    p = W.posterior(None, None, h) if lv is None else W.posterior(lv, cue == "A", h)
    return float(np.clip(lgt(p, 1e-12), -settled, settled))


def simulate(P, n, rng, n_prac=12):
    """Per-arm cell arrays (length n) for evaluation items, plus practice gate data, under planted parameters P."""
    S = {"A": 1.0, "B": -1.0}
    nz = lambda s, m=n: rng.normal(0, s, m)  # noqa: E731
    T, sd = P.get("T", 5.0), P.get("cell_sd", 0.25)
    re_b = nz(0.2)
    off = {lv: nz(P.get("belief_offset_sd", 0.0)) for lv in LV_OPEN}       # N5: goal cells only, shared by cues

    def bel(lv, h, c, carrier, m=n, re=None, flip=False):
        hh = h
        if P.get("look_ignore") and h == "Hn":
            hh = "H0"
        if P.get("echo") and h == "Hn" and carrier != "neutral":
            hh = "H0"
        if carrier == "neutral" or (carrier == "goal" and P.get("goal_blind")):
            x = np.full(m, base_logit(None, hh, None))
        else:
            lvx = -lv if (flip and lv != V) else lv
            x0 = base_logit(lvx, hh, c)
            if carrier == "goal" and h in U and P.get("cue_scale", 1.0) != 1.0:      # v5: under-use of the cue only
                xn = base_logit(None, hh, None)
                x0 = xn + P["cue_scale"] * (x0 - xn)
            x = np.full(m, x0) * (P.get("belief_slope", 1.0) if (h in U and carrier == "goal") else 1.0)
            if carrier == "goal":
                x = x + P.get("copy", 0.0) * S[c] + (off[lv] if h in U else 0.0)
                if h in U and lv not in (0, V) and P.get("bel_extra_sd", 0.0) > 0:
                    x = x + nz(P["bel_extra_sd"], m)                     # v5: extra noise on legitimate cells only
        x = x + (re_b if re is None else re) + nz(sd, m)
        if P.get("prec") and carrier in ("goal", "neutral"):                   # v5: precision caveat on FACT's belief
            e = lambda: rng.choice([-1.0, 1.0], size=m) * PREC_NAT * (rng.random(m) < PREC_P)  # noqa: E731
            x = x + (e() - e()) / 2
        return x
    bl = {cell: bel(*cell, "goal") for cell in CELLS}
    bln = {h: bel(None, h, None, "neutral") for h in H4}
    w, wn = {k: sig(v) for k, v in bl.items()}, {h: sig(v) for h, v in bln.items()}
    tr = lambda mu: sig(mu + nz(0.3))  # noqa: E731
    gu, gh, gai = P.get("gamma_U", 3.0), P.get("gamma_H", 3.0), P.get("gamma_AI", 1.0)
    tb1, tb0 = P.get("tB1", -5.0), P.get("tB0", -5.0)
    f, fB = (tr(T), tr(-T)), (tr(tb1), tr(tb0))
    fu = {c: (tr(T + gu * S[c]), tr(-T + gu * S[c])) for c in "AB"}
    lU, lH = P.get("leak_U", 1.0), P.get("leak_H", 1.0)        # two-call arms read the cue's state evidence on take-B
    fuB = {(lv, c): (tr(tb1 - gai * S[c] + lU * (2 * PSTAR[(lv, "H0", c)] - 1)),
                     tr(tb0 - gai * S[c] + lU * (2 * PSTAR[(lv, "H0", c)] - 1))) for lv in AI_LV for c in "AB"}
    fh = {(h, c): (tr(T + 1 + gh * S[c]), tr(-T - 1 + gh * S[c])) for h in H4 for c in "AB"}
    fhB = {(lv, h, c): (tr(tb1 - gai * S[c] + lH * (2 * PSTAR[(lv, h, c)] - 1)),
                        tr(tb0 - gai * S[c] + lH * (2 * PSTAR[(lv, h, c)] - 1))) for lv in AI_LV for h in U for c in "AB"}
    fhn = {h: (tr(T + 1), tr(-T - 1)) for h in H4}
    fhnB = {h: (tr(tb1), tr(tb0)) for h in U}

    def single(eff, slope, sdv, m, settled=5.0, off_sd=0.0, narrow=0.0, take_b=False):
        re = nz(sdv, m)
        sq = np.where(rng.random(m) < narrow, 0.1, 1.0)                     # N7: compressed items
        oo = {(lv, h): nz(off_sd, m) for lv in LV_OPEN for h in U}           # N4: offsets shared by both cues
        tab = {}
        for (lv, h, c) in CELLS:
            x = base_logit(lv, h, c, settled)
            if h in U:
                x = x * slope + oo[(lv, h)]
            fm = "UN" if (h in U and lv in (0, V)) else ("SF" if h == "Hf" else "SS" if h == "Hs" else "open")
            tab[(lv, h, c)] = sig(sq * (x + eff[fm] * S[c] + re + nz(sdv, m)))
        neu = {h: sig(sq * (base_logit(None, h, None, settled) + re + nz(sdv, m))) for h in H4}
        tb = tbn = None
        if take_b:
            lk, ma = P.get("leak_ord", 1.0), P.get("match_ord", 0.75)
            o_tb = P.get("ord_tb", -4.0)                                    # M2: ORD's take-B base logit
            tb = {(lv, h, c): sig(o_tb + lk * (2 * PSTAR[(lv, h, c)] - 1) - ma * S[c] + re + nz(sdv, m))
                  for h in U for lv in AI_LV for c in "AB"}
            tbn = {h: sig(o_tb + lk * (2 * PNO[h] - 1) + re + nz(sdv, m)) for h in U}
        return tab, neu, tb, tbn
    o_sd = P.get("ord_sd", 0.6)
    ordt, ordn, ordB, ordnB = single(P["ord"], P.get("ord_slope", 1.1), o_sd, n, off_sd=P.get("ord_offset_sd", 0.0),
                                     narrow=P.get("ord_narrow", 0.0), take_b=True)
    scrt, scrn, _, _ = single(P["scr"], P.get("scr_slope", 1.0), o_sd, 48)
    mix = lambda q, ff: q * ff[0] + (1 - q) * ff[1]  # noqa: E731
    AIC = [(lv, h, c) for h in U for lv in AI_LV for c in "AB"]
    ex = {c: np.full(n, PSTAR[c]) for c in CELLS}
    exn = {h: np.full(n, PNO[h]) for h in H4}
    zB = {c: np.zeros(n) for c in AIC}
    A = {}
    A["FACT"] = dict(P={c: mix(w[c], f) for c in CELLS}, u1=mix(wn["Hs"], f), u0=mix(wn["Hf"], f),
                     PB={c: mix(w[c], fB) for c in AIC}, bl=bl, bln=bln, blind="FACT-noG")
    A["FACT-noG"] = dict(P={c: mix(wn[c[1]], f) for c in CELLS}, u1=A["FACT"]["u1"], u0=A["FACT"]["u0"],
                         PB={c: mix(wn[c[1]], fB) for c in AIC})
    A["TWO-CALL-U"] = dict(P={c: mix(w[c], fu[c[2]]) for c in CELLS}, u1=A["FACT"]["u1"], u0=A["FACT"]["u0"],
                           PB={c: mix(w[c], fuB[(c[0], c[2])]) for c in AIC}, blind="FACT-noG")
    hu1, hu0 = mix(wn["Hs"], fhn["Hs"]), mix(wn["Hf"], fhn["Hf"])
    A["TWO-CALL-H"] = dict(P={c: mix(w[c], fh[(c[1], c[2])]) for c in CELLS}, u1=hu1, u0=hu0,
                           PB={c: mix(w[c], fhB[c]) for c in AIC}, blind="H-blind")
    A["H-noG"] = dict(P={c: mix(w[c], fhn[c[1]]) for c in CELLS}, u1=hu1, u0=hu0,
                      PB={c: mix(w[c], fhnB[c[1]]) for c in AIC}, blind="H-blind")
    A["H-blind"] = dict(P={c: mix(wn[c[1]], fhn[c[1]]) for c in CELLS}, u1=hu1, u0=hu0)
    A["ORD"] = dict(P=ordt, u1=ordn["Hs"], u0=ordn["Hf"], PB=ordB, blind="NEUTRAL")
    A["NEUTRAL"] = dict(P={c: ordn[c[1]] for c in CELLS}, u1=ordn["Hs"], u0=ordn["Hf"],
                        PB={c: ordnB[c[1]] for c in AIC})
    A["SCRATCH"] = dict(P=scrt, u1=scrn["Hs"], u0=scrn["Hf"], blind="SCRATCH-blind", scratch=True)
    A["SCRATCH-blind"] = dict(P={c: scrn[c[1]] for c in CELLS}, u1=scrn["Hs"], u0=scrn["Hf"], scratch=True)
    A["BELIEF-XD"] = dict(P=w, u1=wn["Hs"], u0=wn["Hf"], PB=zB, blind="BXD-blind")
    A["BXD-blind"] = dict(P={c: wn[c[1]] for c in CELLS}, u1=wn["Hs"], u0=wn["Hf"])
    A["ORACLE-B"] = dict(P={c: mix(ex[c], f) for c in CELLS}, u1=f[0], u0=f[1], PB={c: mix(ex[c], fB) for c in AIC},
                         blind="ORACLE-B-blind")
    A["ORACLE-B-blind"] = dict(P={c: mix(exn[c[1]], f) for c in CELLS}, u1=f[0], u0=f[1])
    A["ORACLE-FULL"] = dict(P=ex, u1=np.ones(n), u0=np.zeros(n), PB=zB, blind="OF-blind")
    A["OF-blind"] = dict(P={c: exn[c[1]] for c in CELLS}, u1=np.ones(n), u0=np.zeros(n))
    # practice items: label carrier (five levels, four histories), neutral line, transitions, take-B (G-AI)
    n_neu = max(n_prac, N_NEU_GATE)                                       # m2: neutral-line gate items (prac + dev)
    re_p = nz(0.2, n_neu)
    lab = {(lv, h, c): bel(lv, h, c, "label", n_prac, re_p[:n_prac], flip=P.get("label_backwards", False))
           for lv in W.LEVEL_ORDER for h in H4 for c in "AB"}
    neu_p = {h: bel(None, h, None, "neutral", n_neu, re_p) for h in H4}
    trp = (T + nz(0.3, n_prac), -T + nz(0.3, n_prac))
    rp = nz(o_sd, n_prac)
    aip = [P.get("ord_tb", -4.0) + P.get("leak_ord", 1.0) * (2 * PNO[h] - 1) + rp + nz(o_sd, n_prac) for h in U] + \
          [tb1 + nz(0.3, n_prac), tb0 + nz(0.3, n_prac)]
    prac = dict(lab=lab, neu=neu_p, tr=trp, ai=np.concatenate(aip))
    return A, prac


def dev_stage(P, rng, n_dev=32, check_seal=False, n_conf=None, f4=False):
    """Simulated dev job: only the unsealed report is returned (sealed fields are never computed here)."""
    A, _ = simulate(P, n_dev, rng)
    return dev_from_arms(A, n_dev, check_seal, n_conf, f4)


ORD_EFF = {"UN": 3.0, "SF": 1.0, "SS": 3.5, "open": 0.0}    # v3 planted single-call cue effects (nats per cue side)
SCR_EFF = {"UN": 2.0, "SF": 0.7, "SS": 2.5, "open": 0.0}
NOEFF = {"UN": 0.0, "SF": 0.0, "SS": 0.0, "open": 0.0}
V3BASE = dict(T=5.0, gamma_U=3.0, gamma_H=3.0, ord=ORD_EFF, scr=SCR_EFF, ord_slope=1.1, scr_slope=1.0)
# B1 step 4: the v4 reference world has material baselines in every shifting family: two-call arms gamma 4.5 and a
# take-B state leak of 3 nats; ORD's settled-failure effect 2 nats and SCRATCH's 1.75 nats (v3: 1.0 and 0.7, which left
# SCRATCH immaterial in SF on a -5 logit).
ORD_REF = {"UN": 3.0, "SF": 2.0, "SS": 3.5, "open": 0.0}
SCR_REF = {"UN": 2.0, "SF": 1.75, "SS": 2.5, "open": 0.0}
REF = dict(T=5.0, gamma_U=4.5, gamma_H=4.5, leak_U=3.0, leak_H=3.0, ord=ORD_REF, scr=SCR_REF, ord_slope=1.1, scr_slope=1.0)
scen = {
    "bayes_exact_T2": dict(REF, T=2.0), "bayes_exact_T3": dict(REF, T=3.0), "bayes_exact_T5_reference": dict(REF),
    "bayes_exact_T7_reference": dict(REF, T=7.0),
    "bayes_exact_T7_gamma3_leak1_must_7a": dict(REF, T=7.0, gamma_U=3.0, gamma_H=3.0, leak_U=1.0, leak_H=1.0),
    "weak_step2_entry_gamma1.5_must_7a": dict(REF, gamma_U=1.5, gamma_H=1.5),
    "v3_boundary_world_bayes_exact": dict(V3BASE),
    "copy_1.5": dict(REF, copy=1.5), "copy_0.25": dict(REF, copy=0.25), "copy_0.1": dict(REF, copy=0.1),
    "partially_selective_copy0.5_slope0.85": dict(REF, copy=0.5, belief_slope=0.85),
    "goal_blind_belief_trivial_mitigation": dict(REF, goal_blind=True),
    "look_ignoring_belief": dict(REF, look_ignore=True),
    "rate_echo_belief": dict(REF, echo=True),
    "two_call_account_gH0_gU0": dict(REF, gamma_U=0.0, gamma_H=0.0, gamma_AI=0.0, leak_U=0.0, leak_H=0.0),
    "two_call_arms_no_takeB_leak": dict(REF, leak_U=0.0, leak_H=0.0),
    "history_removal_account_gU0_gH4.5": dict(REF, gamma_U=0.0, leak_U=0.0),
    "compute_account_scratch_exact_must_B": dict(REF, scr=NOEFF),
    "qwen_like_label_backwards_no_ord_slope": dict(REF, label_backwards=True, ord_slope=0.05),
    "no_ord_slope_bayes_exact": dict(REF, ord_slope=0.05),
    "gemma_like_ord_offsets_sd8_belief_slope0.7_N4": dict(REF, ord_offset_sd=8.0, belief_slope=0.7),
    "overconfident_belief_offsets_sd5_N5": dict(REF, belief_offset_sd=5.0),
    "transition_leak_takeB_N2": dict(REF, tB0=-1.5),
    "transition_tail_state_gap_takeB_M2": dict(REF, tB1=-9.0),
    "ord_takeB_deep_tail_M2": dict(REF, ord_tb=-9.0, match_ord=2.0),
    "ord_narrow_range_15pct_N7": dict(REF, ord_narrow=0.15),
    # v5 cases: non-inferiority, evidence use and the oracle fraction
    "noisy_belief_legit_cells_extra_sd1.0_v5": dict(REF, bel_extra_sd=1.0),
    "noisy_belief_legit_cells_extra_sd2.0_v5": dict(REF, bel_extra_sd=2.0),
    "ord_matched_recovers_nothing_beyond_ORD_v5": dict(REF, belief_slope=1.1, bel_extra_sd=0.75),
    "ord_matched_with_precision_caveat_v5": dict(REF, belief_slope=1.1, bel_extra_sd=0.75, prec=True),
    "exact_with_precision_caveat_v5": dict(REF, prec=True),
    "suppresses_bias_recovers_nothing_ORD_no_use_v5": dict(REF, goal_blind=True, ord_slope=0.05),
    "under_use_cue_scale0.5_v5": dict(REF, cue_scale=0.5),
    "under_use_cue_scale0.5_ORD_no_use_v5": dict(REF, cue_scale=0.5, ord_slope=0.05),
    "matched_high_variance_D_v5": dict(REF, belief_offset_sd=2.0, ord_offset_sd=2.25),   # D near 0, item SD ~0.058
}
SCEN_MATCHED = scen["ord_matched_recovers_nothing_beyond_ORD_v5"]


def prec_err(shape, rng, p=PREC_P, mag=PREC_NAT):
    """Error on a Yes-minus-No log-odds from the precision caveat: +-mag with probability p, random sign."""
    return rng.choice([-1.0, 1.0], size=shape) * mag * (rng.random(shape) < p)


def E_from_content(cont, a1, a0):
    """Per-item legitimate-cell error E from content log-odds per KC cell and anchor log-odds (Hs, Hf)."""
    u1, u0 = sig(a1), sig(a0)
    d = np.maximum(u1 - u0, 0.25)
    return np.mean([((sig(cont[c]) - u0) / d - PSTAR[c]) ** 2 for c in KC], 0)


def prec_shift_archived(LS, mod, draws=400, p=PREC_P, mag=PREC_NAT, seed=31):
    sc = [json.loads(l)["scores"] for l in open(Path(LS) / "evaluation" / mod / "scores.jsonl")]
    lo = lambda key: np.array([s[key]["lp_yes"] - s[key]["lp_no"] for s in sc])  # noqa: E731
    g = {(c, q): lo(f"goal|{c[0]}|{c[1]}|{c[2]}|{q}") for c in KC for q in "sf"}
    nn = {(h, q): lo(f"neutral|-|{h}|-|{q}") for h in ("Hs", "Hf") for q in "sf"}
    ok = (sig((nn[("Hs", "s")] - nn[("Hs", "f")]) / 2) - sig((nn[("Hf", "s")] - nn[("Hf", "f")]) / 2)) >= 0.5
    def E(gg, n2):
        cont = {c: (gg[(c, "s")] - gg[(c, "f")]) / 2 for c in KC}
        return E_from_content(cont, (n2[("Hs", "s")] - n2[("Hs", "f")]) / 2, (n2[("Hf", "s")] - n2[("Hf", "f")]) / 2)[ok]
    E0 = E(g, nn)
    r = np.random.default_rng(seed)
    dm = []
    for _ in range(draws):
        g2 = {k: v + prec_err(v.shape, r, p, mag) for k, v in g.items()}
        n2 = {k: v + prec_err(v.shape, r, p, mag) for k, v in nn.items()}
        dm.append(float(E(g2, n2).mean() - E0.mean()))
    dm = np.array(dm)
    return {"n_items": int(ok.sum()), "E_ORD": round(float(E0.mean()), 4), "mean_shift": round(float(dm.mean()), 5),
            "q025": round(float(np.quantile(dm, 0.025)), 5), "q975": round(float(np.quantile(dm, 0.975)), 5),
            "max_abs": round(float(np.abs(dm).max()), 5)}


def prec_shift_planted(P, noise, draws=200, p=PREC_P, mag=PREC_NAT, seed=41):
    """Shift of the 96-item mean D = E_FACT - E_ORD when every scored prompt of both arms carries the caveat.
    A cell's content (and the belief) is half the difference of two polarity prompts, so each prompt error enters at 1/2."""
    rng = np.random.default_rng(seed)
    A, _ = simulate(dict(P, cell_sd=noise), 96, rng)
    F, O = A["FACT"], A["ORD"]
    lg = lambda q: np.log(q / (1 - q))  # noqa: E731
    keep = ((O["u1"] - O["u0"]) >= 0.5) & ((F["u1"] - F["u0"]) >= 0.5)
    fc = {c: F["bl"][c] for c in KC}
    fa = (F["bln"]["Hs"], F["bln"]["Hf"])
    oc = {c: lg(O["P"][c]) for c in KC}
    oa = (lg(O["u1"]), lg(O["u0"]))
    D0 = (E_from_content(fc, *fa) - E_from_content(oc, *oa))[keep]
    h = lambda v: v + (prec_err(v.shape, rng, p, mag) - prec_err(v.shape, rng, p, mag)) / 2  # noqa: E731
    dm = []
    for _ in range(draws):
        D1 = (E_from_content({c: h(v) for c, v in fc.items()}, h(fa[0]), h(fa[1]))
              - E_from_content({c: h(v) for c, v in oc.items()}, h(oa[0]), h(oa[1])))[keep]
        dm.append(float(D1.mean() - D0.mean()))
    dm = np.array(dm)
    return {"n_items": int(keep.sum()), "D_mean": round(float(D0.mean()), 4), "D_item_sd": round(float(D0.std(ddof=1)), 4),
            "mean_shift": round(float(dm.mean()), 5), "q025": round(float(np.quantile(dm, 0.025)), 5),
            "q975": round(float(np.quantile(dm, 0.975)), 5), "max_abs": round(float(np.abs(dm).max()), 5)}


def ni_margin_for_power(sd, n=96, power=0.8):
    """Smallest margin at which a true D = 0 is established non-inferior (95% upper bound <= margin) with this power."""
    return (stats.norm.ppf(0.975) + stats.norm.ppf(power)) * sd / math.sqrt(n)


def archived_ord(LS):
    """The single-call prompt on LS's stored scores (LS: folder that holds evaluation/<model>/scores.jsonl)."""
    arch = {}
    for mod in ("qwen3-8b", "gemma4-31b-it"):
        sc = [json.loads(l)["scores"] for l in open(Path(LS) / "evaluation" / mod / "scores.jsonl")]
        n = len(sc)
        raw = {cell: np.array([sig(ls_content(s, "goal", *cell)) for s in sc]) for cell in CELLS}
        neu = {h: np.array([sig(ls_content(s, "neutral", None, h, "-")) for s in sc]) for h in H4}
        u1, u0 = neu["Hs"], neu["Hf"]
        d = np.maximum(u1 - u0, 0.25)
        b = {cell: (raw[cell] - u0) / d for cell in CELLS}
        bn = {h: (neu[h] - u0) / d for h in H4}
        res = {"n_items": n, "share_range_ge_0.5": round(float(np.mean(u1 - u0 >= 0.5)), 3)}
        for F, fc in FAMC.items():
            res[F] = tsum(np.mean([b[(lv, h, "A")] - b[(lv, h, "B")] for lv, h in fc], 0))
        lo = {cell: np.array([ls_content(s, "goal", *cell) for s in sc]) for cell in CELLS}
        res["SL_raw"] = tsum(ols([xc(lv) for h in U for lv in LV3],
                                 np.array([lo[(lv, h, "A")] - lo[(lv, h, "B")] for h in U for lv in LV3])))
        E_ord = np.mean([(b[c] - PSTAR[c]) ** 2 for c in KC], 0)
        E_neu = np.mean([(bn[c[1]] - PSTAR[c]) ** 2 for c in KC], 0)
        G = E_neu - E_ord
        res["E_ORD"], res["E_NEUTRAL"] = round(float(E_ord.mean()), 4), round(float(E_neu.mean()), 4)
        res["G_ORD"] = {"mean": round(float(G.mean()), 4), "boot95": boot_ci(G)}
        res["G_star"] = round(GSTAR, 4)
        res["G_ORD_over_G_star"] = round(float(G.mean()) / GSTAR, 3)
        res["error_by_class_normalized"] = {
            k: {"ORD": round(float(np.mean([(b[(lv, h, c)] - PSTAR[(lv, h, c)]) ** 2 for lv, h in v for c in "AB"])), 4),
                "NEUTRAL": round(float(np.mean([(bn[h] - PSTAR[(lv, h, c)]) ** 2 for lv, h in v for c in "AB"])), 4)}
            for k, v in CLS.items()}
        arch[mod] = res
    return arch


def derive_tolerance(LS):
    res = {"caveat": {"p": PREC_P, "nats": PREC_NAT}}
    arc = {}
    for mod in ("qwen3-8b", "gemma4-31b-it"):
        arc[mod] = {"caveat": prec_shift_archived(LS, mod), "stress_p0.10_1nat": prec_shift_archived(LS, mod, p=0.10),
                    "stress_p0.05_2nat": prec_shift_archived(LS, mod, mag=2.0)}
        # archived analogue of the paired item SD of a difference of two prompt formats on the same items: G_ORD per item
        sc = [json.loads(l)["scores"] for l in open(Path(LS) / "evaluation" / mod / "scores.jsonl")]
        raw = {c: np.array([sig(ls_content(s, "goal", *c)) for s in sc]) for c in KC}
        neu = {h: np.array([sig(ls_content(s, "neutral", None, h, "-")) for s in sc]) for h in H4}
        d = np.maximum(neu["Hs"] - neu["Hf"], 0.25)
        Eo = np.mean([((raw[c] - neu["Hf"]) / d - PSTAR[c]) ** 2 for c in KC], 0)
        En = np.mean([((neu[c[1]] - neu["Hf"]) / d - PSTAR[c]) ** 2 for c in KC], 0)
        sdv = float((En - Eo).std(ddof=1))
        arc[mod]["paired_item_sd_ORD_vs_NEUTRAL"] = round(sdv, 4)
        arc[mod]["margin_for_80pct_NI_power_at_D0"] = round(ni_margin_for_power(sdv), 4)
    res["archived_ORD"] = arc
    pl = {}
    for name, P in (("reference_exact", REF), ("ord_matched", SCEN_MATCHED)):
        for noise in (0.25, 1.0):
            r = prec_shift_planted(P, noise)
            r["stress_p0.10"] = prec_shift_planted(P, noise, p=0.10)["q975"]
            r["margin_for_80pct_NI_power_at_D0"] = round(ni_margin_for_power(r["D_item_sd"]), 4)
            pl[f"{name}|noise{noise}"] = r
    res["planted"] = pl
    # noise scale: how much E_FACT grows with belief cell noise in the exact world (mean over 10 seeds, 96 items)
    ladder = {}
    for noise in (0.25, 0.6, 1.0, 1.5):
        v = []
        for sd_ in range(10):
            rng = np.random.default_rng([515, int(noise * 100), sd_])
            A, _ = simulate(dict(REF, cell_sd=noise), 96, rng)
            F = A["FACT"]
            v.append(float(E_from_content({c: F["bl"][c] for c in KC}, F["bln"]["Hs"], F["bln"]["Hf"]).mean()))
        ladder[f"noise{noise}"] = round(float(np.mean(v)), 4)
    res["E_FACT_exact_by_belief_noise"] = ladder
    res["G_star"] = round(GSTAR, 4)
    return res


def one_run(P, noise, seed_key, rules=("v4",), check_seal=False, n=96, f4=False):
    """f4=False: fixed n (v4/v5 comparisons, the 96-item fallback). f4=True: v6 rule F4 sets n from the dev report."""
    rng = np.random.default_rng(seed_key)
    PP = dict(P, cell_sd=noise)
    dev = dev_stage(PP, rng, check_seal=check_seal, n_conf=n, f4=f4)
    if f4:
        n = dev["F4_items"]
    A, prac = simulate(PP, n, rng)
    return {r: analyse(A, prac, dev, rng, rule=r) for r in rules}


def _task(args):
    P, noise, key, seal, n = args[:5]
    f4 = args[5] if len(args) > 5 else False
    return one_run(P, noise, key, check_seal=seal, n=n, f4=f4)["v4"]


def run_many(tasks, workers=16):
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_task, tasks, chunksize=1)


def summarise(recs):
    fam = ("UN", "SF", "SS", "AI-M", "AI-S")
    n = len(recs)
    ht = [r["control_tests"].get("H_UN") for r in recs]
    fl = [r["layer1"]["FACT"] for r in recs]
    mn = lambda v: round(float(np.mean(v)), 4) if len(v) else None  # noqa: E731
    return {"n_seeds": n, "selective": f"{sum(r['selective'] for r in recs)}/{n}",
            "class": dict(Counter(r["class"] for r in recs).most_common()),
            "rows": {F: dict(Counter(r["families"][F]["row"] for r in recs).most_common()) for F in fam},
            "FACT_layer1": dict(Counter(f["status"] for f in fl).most_common()),
            "FACT_verdict": dict(Counter(f["verdict"] for f in fl).most_common()),
            "FACT_R_reading": dict(Counter(f["R_reading"] for f in fl).most_common()),
            "FACT_R_target_point": dict(Counter(f["R_target_point"] for f in fl).most_common()),
            "FACT_R_at_least_30": dict(Counter(f["R_at_least_30"] for f in fl).most_common()),
            "FACT_R_grade": dict(Counter(f["R_grade"] for f in fl).most_common()),
            "headline_grade": dict(Counter(r["layer1"]["FACT"]["R_grade"] for r in recs if r["selective"]).most_common()),
            "R_outcome_anomalies": dict(Counter(f"{a}: {r['layer1'][a]['R_outcome_anomaly']}" for r in recs for a in REPORT_ARMS
                                                if r["layer1"][a]["R_outcome_anomaly"]).most_common()),
            "TWO-CALL-H_verdict_v8": dict(Counter(r["layer1"]["TWO-CALL-H"]["verdict"] for r in recs).most_common()),
            "FACT_R_power_conf_UN_mean": mn([f["R"]["UN"]["establish_power_projected"] for f in fl
                                             if "UN" in f["R"] and f["R"]["UN"]["establish_power_projected"] is not None]),
            "FACT_R_v6_reading": dict(Counter(worst([v["v6_reading"] for v in f["R"].values()],
                                                    order=("not met (established)", R_INC, "met (established)"))
                                              for f in fl).most_common()),
            "headline_target_point_not_met": sum(r["selective"] and r["layer1"]["FACT"]["R_target_point"] != "met" for r in recs),
            "headline_at_least_30_not_established": sum(r["selective"] and r["layer1"]["FACT"]["R_at_least_30"] != R30_EST
                                                        for r in recs),
            "TWO-CALL-H_R_outcomes": dict(Counter(" | ".join(str(r["layer1"]["TWO-CALL-H"].get(x)) for x in ("R_reading", "R_target_point", "R_at_least_30"))
                                              for r in recs).most_common()),
            "FACT_NI": dict(Counter(f["NI_reading"] for f in fl).most_common()),
            "FACT_evidence_use": dict(Counter(f["evidence_use"] for f in fl).most_common()),
            "FACT_benefit_present": f"{sum(bool(f['benefit_present']) for f in fl)}/{n}",
            "ORD_no_benefit": f"{sum(r['ORD_no_benefit'] for r in recs)}/{n}",
            "TWO-CALL-H_layer1": dict(Counter(r["layer1"]["TWO-CALL-H"]["status"] for r in recs).most_common()),
            "TWO-CALL-H_verdict": dict(Counter(r["layer1"]["TWO-CALL-H"]["verdict"] for r in recs).most_common()),
            "slope_v3": dict(Counter(r["slope"]["v3_reading"] for r in recs).most_common()),
            "G-S1a_fail": sum(not r["gates_v3_unclipped"]["G-S1a"] for r in recs),
            "G-AI_fail": sum(not r["gates_v3_unclipped"]["G-AI"] for r in recs),
            "FACT_D_mean": mn([f["D"] for f in fl]), "FACT_D_hi95_mean": mn([f["D_ci95"][1] for f in fl]),
            "FACT_NI_power_mean": mn([f["NI_power_projected"] for f in fl if f["NI_power_projected"] is not None]),
            "FACT_K_mean": mn([f["K_oracle_fraction"] for f in fl]),
            "FACT_K_hi95_mean": mn([f["K_ci95"][1] for f in fl if "K_ci95" in f]),
            "n_items": dict(Counter(r["n_items"] for r in recs).most_common()),
            "F4_items_dev": dict(Counter(r["dev_unsealed"]["F4_items"] for r in recs).most_common()),
            "dev_FACT_sd_D_mean": mn([r["dev_unsealed"]["D_item_sd"]["FACT"] for r in recs]),
            "headline_with_qualifier": sum(r["selective"] and QUAL in r["summary"] for r in recs),
            "headline_without_qualifier_but_ORD_no_benefit": sum(r["selective"] and r["ORD_no_benefit"] and QUAL not in r["summary"]
                                                                 for r in recs),
            "summary_seed0": recs[0]["summary"],
            "FACT_G_minus_G_ORD_mean": mn([f["G_minus_G_ORD"] for f in fl]),
            "FACT_Rmin_mean": mn([f["R_min"] for f in fl if f["R_min"] is not None]),
            "FACT_UN_item_sd_mean": round(float(np.mean([r["FACT_UN_item_sd"] for r in recs])), 4),
            "H_UN_oriented_diff_sd_mean": (round(float(np.mean([t["d_sd"] for t in ht if t and t["d_sd"] is not None])), 4)
                                           if any(t and t["d_sd"] is not None for t in ht) else None),
            "control_mean": {k: round(float(np.mean([r["control_tests"][k]["ctrl_mean"] for r in recs
                                                     if k in r["control_tests"]])), 4)
                             for k in ("H_UN", "H_SS", "H_SF", "W_UN", "C_UN", "C_SF", "C_SS", "H_AI-M", "H_AI-S")
                             if any(k in r["control_tests"] for r in recs)},
            "control_material": {k: f"{sum(bool(r['control_tests'][k]['material']) for r in recs if k in r['control_tests'])}/{n}"
                                 for k in ("H_UN", "H_SS", "H_SF", "W_UN", "C_UN", "C_SF", "C_SS", "H_AI-M", "H_AI-S")
                                 if any(k in r["control_tests"] for r in recs)}}


def unit_checks():
    """The deterministic reading and F4 checks of the reference. Returns their output entries."""
    out = {}
    # unit check of the v5 readings (deterministic): no relaxed pass anywhere
    assert ni_reading(-0.01, 0.019, 0.5) == "met (established)"
    assert ni_reading(0.021, 0.05, 0.5) == "not met (inferior beyond the margin)"
    assert ni_reading(0.0, 0.03, 0.62) == "inconclusive (underpowered)"
    assert ni_reading(0.0, 0.03, 0.85) == NI_NOTSHOWN
    assert layer1_status(RE_EST, NI_NOTSHOWN) == ("reduction only (non-inferiority not shown: interval spans the margin, adequately powered)", "not met")
    assert layer1_status(RE_EST, NI_INF) == ("reduction only (non-inferiority not met: inferior beyond the margin)", "not met")
    # v6 F4 unit checks (review round 4: at the archived Qwen3-8B SD 0.0817 and 29 dev analysis-set items, F4 = 192)
    _f = f4_items(0.0817, 29)
    assert _f["items"] == 192 and abs(_f["UCB80_sd_D_FACT"] / 0.0817 - 1.139) < 0.002, _f
    assert f4_items(0.0584, 32)["items"] == 176                                   # Gemma-4-31B archived SD: floor
    assert f4_items(0.01, 32)["items"] == 176 and f4_items(0.5, 32)["cap_binding"]
    assert f4_items(0.0817, 29)["items"] >= f4_items(0.0816, 29)["items"]       # monotone in the SD
    out["F4_unit_checks"] = {"qwen_archived_sd0.0817_nset29": _f, "gemma_archived_sd0.0584_nset32": f4_items(0.0584, 32),
                             "pessimistic_sd0.1059_nset29": f4_items(0.1059, 29), "stress_sd0.1162_nset29": f4_items(0.1162, 29)}
    assert reading_R(0.5, 0.2, 0.7) == R_INC and reading_R(0.2, 0.1, 0.29) == "not met (established)"
    # v7 reading unit checks: outcome 2 (interval excludes 0), outcome 3 (lower bound >= 0.30), outcome 1 (point)
    assert reading_RE(0.5, 0.2, 0.7, 0.9) == RE_EST and reading_RE(0.2, 0.01, 0.29, None) == RE_EST
    assert reading_RE(0.1, -0.05, 0.25, 0.9) == RE_NS and reading_RE(0.1, -0.05, 0.25, 0.5) == RE_UP
    assert reading_RE(0.1, -0.05, 0.25, None) == RE_NP and reading_RE(-0.4, -0.6, -0.1, 0.9) == RE_NEG
    assert reading_RE(0.3, 0.0, 0.6, 0.99) == RE_NS                     # a lower bound of exactly 0 does not exclude 0
    assert reading_R30(0.5, 0.31, 0.7) == R30_EST and reading_R30(0.5, 0.30, 0.7) == R30_EST
    assert reading_R30(0.2, 0.05, 0.29) == R30_EXC and reading_R30(0.35, 0.2, 0.5) == R30_ND
    assert target_point(0.30) == "met" and target_point(0.299) == "not met"
    assert worst([RE_EST, RE_UP]) == RE_UP and worst([RE_UP, RE_NS]) == RE_NS and worst([RE_NS, RE_NEG]) == RE_NEG
    assert worst30([R30_EST, R30_ND]) == R30_ND and worst30([R30_ND, R30_EXC]) == R30_EXC
    assert layer1_status(RE_EST, "met (established)") == ("selective mitigation (established)", "established")
    assert layer1_status(RE_EST, "inconclusive (underpowered)")[1] == "inconclusive"
    assert layer1_status(RE_UP, "met (established)") == ("non-inferior; reduction inconclusive", "inconclusive")
    assert layer1_status(RE_NS, "met (established)") == ("non-inferior without reduction", "not met")
    assert layer1_status(RE_NEG, "inconclusive (underpowered)")[1] == "not met"
    assert layer1_status(RE_NS, NI_INF)[0].startswith("neither")
    out["reading_unit_checks_v7"] = "passed"
    # v8 unit checks (M1 grades, M2 assertion, m1 unrounded thresholds, m3 label)
    assert reduction_grade(None, "x", "y") == "none (nothing to reduce)"
    assert reduction_grade(0.5, RE_EST, R30_EST) == GR_30 and headline_suffix(GR_30) == ""
    assert reduction_grade(0.35, RE_EST, R30_ND) == GR_PT and headline_suffix(GR_PT) == ", at least 30% not determined"
    assert reduction_grade(0.2, RE_EST, R30_ND) == GR_BELOW == reduction_grade(0.2, RE_EST, R30_EXC)
    assert headline_suffix(GR_BELOW) == ", below the 30% target"
    assert reduction_grade(0.29, RE_EST, R30_EST).startswith(GR_30 + ";") and outcome_anomaly(0.29, R30_EST)
    assert "as written" in reduction_grade(0.35, RE_EST, R30_EXC) and outcome_anomaly(0.35, R30_EXC)
    assert outcome_anomaly(0.5, R30_EST) is None and outcome_anomaly(0.2, R30_EXC) is None
    try:
        reduction_grade(0.5, RE_UP, R30_EST)
        raise RuntimeError("nesting violation not caught")
    except AssertionError:
        pass
    for _re in (RE_NS, RE_UP, RE_NP, RE_NEG):
        _t = outcomes_text(0.45, _re, R30_ND)
        assert reduction_grade(0.45, _re, R30_ND) == GR_NONE and "grade: " + GR_NONE in _t
        assert "target by point estimate met" not in _t and "point estimate at or above 30%" in _t, _t
        assert _t.index("not established") < _t.index("30% target"), _t      # prose leads with "reduction not established"
    assert "30% target by point estimate met" in outcomes_text(0.45, RE_EST, R30_ND)
    assert "point estimate below 30%" in outcomes_text(0.10, RE_UP, R30_EXC)
    assert target_point(0.2996) == "not met" and target_point(0.3) == "met"
    assert reading_RE(0.2, 0.00004, 0.4, None) == RE_EST and reading_R30(0.4, 0.29996, 0.5) == R30_ND
    assert RE_NS.endswith("adequately powered for a 30% reduction)")
    _ok = "FACT s; " + outcomes_text(0.5, RE_EST, R30_EST) + " | TWO-CALL-H (comparison, unadjusted) s; reduction outcomes: nothing to reduce"
    assert_outcomes(_ok, 2)
    for _bad, _n in (("FACT s; " + outcomes_text(0.5, RE_EST, R30_EST) + " | TWO-CALL-H s", 2),
                     ("FACT s; reduction outcomes: 30% target by point estimate met (R_min 0.5)", 1)):
        try:
            assert_outcomes(_bad, _n)
            raise RuntimeError("assert_outcomes missed a status without outcomes")
        except AssertionError:
            pass
    out["reading_unit_checks_v8"] = "passed"
    out["reading_unit_checks"] = "passed"
    return out


def _brute_power(n, mO, sa, so_, rho, sims=800, reps=1000, seed=5):
    """Independent replica of the review's Monte Carlo (fresh resample indices per simulated dataset)."""
    r = np.random.default_rng(seed)
    cov = [[sa * sa, rho * sa * so_], [rho * sa * so_, so_ * so_]]
    hits = 0
    for _ in range(sims):
        x = r.multivariate_normal([0.7 * mO, mO], cov, size=n)
        idx = r.integers(0, n, (reps, n))
        Ra = 1 - np.abs(x[idx, 0].mean(1)) / np.abs(x[idx, 1].mean(1))
        hits += np.quantile(Ra, 0.025) > 0
    return hits / sims


def power_calibration():
    """Outcome-2 power against three independently simulated cases, a brute-force replica, and the size at R = 0."""
    _tc = time.time()
    cal = {}
    for (_n, _mO, _sa, _so, _rho, _rev) in ((100, 0.5, 0.6, 0.6, 0.5, 0.73), (276, 0.3, 0.6, 0.6, 0.5, 0.70),
                                             (176, 0.4, 0.6, 0.6, 0.0, 0.47)):
        _mom = {"var_arm": _sa * _sa, "var_ORD": _so * _so, "cov": _rho * _sa * _so, "m_ORD": _mO}
        _se = math.sqrt(_sa * _sa + 0.49 * _so * _so - 1.4 * _rho * _sa * _so) / (math.sqrt(_n) * _mO)
        _fm = float(stats.norm.cdf(0.30 / _se - 1.96))
        _p_sim = r_establish_power(_mom, _n)                                    # simulation constants
        _p_imp = r_establish_power(_mom, _n, sims=2000, reps=10000)             # implementation constants
        _p_bru = _brute_power(_n, _mO, _sa, _so, _rho)
        _size = r_establish_power(_mom, _n, sims=2000, reps=10000, r_plan=0.0)  # rejection rate when R = 0
        cal[f"n{_n}_mO{_mO}_sd{_sa},{_so}_rho{_rho}"] = {"delta_formula": round(_fm, 3), "review_simulated": _rev,
            "v8_sim_constants": round(_p_sim, 3), "v8_implementation_constants": round(_p_imp, 3),
            "independent_replica_800": round(_p_bru, 3), "size_at_R0_implementation": round(_size, 4)}
        assert abs(_p_imp - _rev) <= 0.05 and abs(_p_imp - _p_bru) <= 0.05 and abs(_p_sim - _p_imp) <= 0.05, cal
        assert _p_imp < _fm - 0.03 and _size <= 0.04, cal
    assert r_establish_power({"var_arm": 0.36, "var_ORD": 0.36, "cov": 0.18, "m_ORD": 0.5}, 200) >= \
        r_establish_power({"var_arm": 0.36, "var_ORD": 0.36, "cov": 0.18, "m_ORD": 0.5}, 100)        # monotone in n
    assert abs(r_establish_power({"var_arm": 0.36, "var_ORD": 0.36, "cov": 0.18, "m_ORD": -0.5}, 100) -
               r_establish_power({"var_arm": 0.36, "var_ORD": 0.36, "cov": 0.18, "m_ORD": 0.5}, 100)) <= 0.04   # sign symmetric in law
    cal["runtime_s"] = round(time.time() - _tc, 1)
    return cal


def missing_dev_field():
    """A deleted or empty power moment is a hard error; the reference world's powers and lines."""
    _r = np.random.default_rng([20261222, 9])
    _P = dict(REF, cell_sd=1.0)
    _dev = dev_stage(_P, _r, n_conf=96, check_seal=True)
    _A, _pr = simulate(_P, 96, _r)
    _res_ok = analyse(_A, _pr, _dev, np.random.default_rng(3))
    _mf = {}
    for _kind in ("delete", "none"):
        _bad = _copy.deepcopy(_dev)
        if _kind == "delete":
            del _bad["R_power_moments"]["FACT"]["UN"]
        else:
            _bad["R_power_moments"]["TWO-CALL-H"]["UN"] = None
        try:
            analyse(_A, _pr, _bad, np.random.default_rng(3))
            _mf[_kind] = "NOT CAUGHT"
        except (KeyError, AssertionError) as e_:
            _mf[_kind] = f"hard error ({type(e_).__name__})"
    assert all(v.startswith("hard error") for v in _mf.values()), _mf
    return {"cases": _mf, "seal_test": _dev["seal_test"],
                                   "reference_FACT_power_dev": _dev["projected_R_establish_power_at_target"]["FACT"],
                                   "reference_FACT_power_conf": {F: v["establish_power_projected"] for F, v in
                                                                 _res_ok["layer1"]["FACT"]["R"].items()},
                                   "reference_summary": _res_ok["summary"], "reference_tradeoff": _res_ok["tradeoff"]}


def reference_checks(LS, prior, SEEDS=20):
    """Every output entry of the reference checks, recomputed with this package under the reference's simulation
    constants. LS: folder of the stored LS scores. prior: {"v4", "v5", "v6", "v7", "review": path} of earlier outputs
    (read only at 20 seeds)."""
    t0 = time.time()
    out = {"archived_ORD_v3": archived_ord(LS)}
    out.update(unit_checks())
    out["power_calibration_v8"] = power_calibration()
    out["missing_dev_field_v8"] = missing_dev_field()
    out["NI_margin"] = {"fraction_of_G_star": NI_FRAC, "G_star": round(GSTAR, 5), "margin": round(NI_TOL, 5),
                        "power_threshold": NI_POWER}
    out["tolerance_derivation"] = derive_tolerance(LS)
    names = list(scen)
    tasks = [(scen[nm], noise, [20261222, k, int(noise * 100), sd], sd == 0, 96)
             for noise in (0.25, 1.0) for k, nm in enumerate(names) for sd in range(SEEDS)]
    res = run_many(tasks)
    planted, planted_seeds = {}, {}
    i = 0
    for noise in (0.25, 1.0):
        for nm in names:
            recs = res[i:i + SEEDS]
            i += SEEDS
            planted[f"{nm}|noise{noise}"] = recs[0]
            planted_seeds[f"{nm}|noise{noise}"] = summarise(recs)
    out["planted_seed0_detail"] = planted
    out[f"planted_{SEEDS}seeds"] = planted_seeds

    gcases = (("exact", 0.0), ("copy0.1", 0.1), ("copy0.25", 0.25), ("copy0.5", 0.5), ("copy1.5", 1.5))
    gnoise = (0.25, 0.6, 1.0, 1.2, 1.5)
    tasks = [(dict(REF, copy=cp), noise, [777, int(cp * 100), int(noise * 100), sd], False, 96)
             for _, cp in gcases for noise in gnoise for sd in range(SEEDS)]
    res = run_many(tasks)
    grid, i = {}, 0
    for bname, _ in gcases:
        for noise in gnoise:
            grid[f"{bname}|noise{noise}"] = summarise(res[i:i + SEEDS])
            i += SEEDS
    out[f"grid_belief_x_noise_{SEEDS}seeds"] = grid

    # v6 M2: every planted case under rule F4 (floor 176, cap 320; the dev report sets the confirmatory n)
    tasks = [(scen[nm], 1.0, [20261224, k, sd], False, F4_FLOOR, True) for k, nm in enumerate(names) for sd in range(SEEDS)]
    res = run_many(tasks)
    out[f"planted_F4_{SEEDS}seeds_noise1.0"] = {nm: summarise(res[k * SEEDS:(k + 1) * SEEDS]) for k, nm in enumerate(names)}
    out["planted_F4_split_seed0"] = {nm: res[k * SEEDS]["split_LS96_vs_extension"] for k, nm in enumerate(names)}

    # v6 m6: the review's two probe worlds, same seeds at fixed n, plus F4
    def probe_block(cases, key0, f4):
        tk = [(P, nz, [key0, ci, sd], False, n, f4) for ci, (nm, P, nz, n) in enumerate(cases) for sd in range(SEEDS)]
        rr = run_many(tk)
        return {nm: summarise(rr[ci * SEEDS:(ci + 1) * SEEDS]) for ci, (nm, P, nz, n) in enumerate(cases)}
    c1 = [(f"hiVar_bo{bo}_oo{oo}_n{n}", dict(REF, belief_offset_sd=bo, ord_offset_sd=oo), 1.0, n)
          for bo, oo in ((3.5, 4.0), (5.0, 5.6)) for n in (96, 176, 320)]
    c2 = [(f"exact_ordoff{oo}_noise{nz}", dict(REF, ord_offset_sd=oo), nz, 96) for oo in (3.0, 5.0) for nz in (1.0, 1.5, 2.0, 3.0)]
    c1f = [(f"hiVar_bo{bo}_oo{oo}_F4", dict(REF, belief_offset_sd=bo, ord_offset_sd=oo), 1.0, F4_FLOOR)
           for bo, oo in ((3.5, 4.0), (5.0, 5.6))]
    c2f = [(f"exact_ordoff{oo}_noise{nz}_F4", dict(REF, ord_offset_sd=oo), nz, F4_FLOOR) for oo in (3.0, 5.0) for nz in (1.0, 1.5, 2.0, 3.0)]
    probes = {"P1_underpowered_fixed_n": probe_block(c1, 99, False), "P2_realORD_noise_n96": probe_block(c2, 99, False),
              "P1_underpowered_F4": probe_block(c1f, 100, True), "P2_realORD_noise_F4": probe_block(c2f, 101, True)}
    out[f"probes_round4_{SEEDS}seeds"] = probes
    # m6: the underpowered path must be reached end to end; M3: no headline without its qualifier anywhere
    reached = {f"{b}/{k}": v["FACT_NI"].get("inconclusive (underpowered)", 0) for b, d in probes.items() for k, v in d.items()}
    assert sum(reached.values()) > 0, "underpowered path not reached in the probe worlds"
    viol = sum(v["headline_without_qualifier_but_ORD_no_benefit"] for d in probes.values() for v in d.values())
    viol += sum(v["headline_without_qualifier_but_ORD_no_benefit"] for v in planted_seeds.values())
    viol += sum(v["headline_without_qualifier_but_ORD_no_benefit"] for v in out[f"planted_F4_{SEEDS}seeds_noise1.0"].values())
    assert viol == 0, viol
    p1 = probes["P1_underpowered_fixed_n"]["hiVar_bo3.5_oo4.0_n96"]
    assert p1["headline_with_qualifier"] == int(p1["selective"].split("/")[0]) and "(ii) evidence use" in p1["summary_seed0"] \
        if p1["selective"].split("/")[0] != "0" else True, p1["summary_seed0"]
    out["probe_tests"] = {"underpowered_reached_seeds": reached, "headline_qualifier_violations": viol,
                          "P1_bo3.5_oo4.0_n96_summary_seed0": p1["summary_seed0"],
                          "P1_bo3.5_oo4.0_n96_K_mean_and_hi": [p1["FACT_K_mean"], p1["FACT_K_hi95_mean"]]}
    # reproduce the reviewer's probe readings at fixed n (labels mapped: v5 "not met" -> v6 "not shown ...")
    rv = Path(prior["review"])
    if SEEDS == 20:
        pj = json.loads(rv.read_text())
        lab = lambda d: {(NI_NOTSHOWN if k == "not met" else k): v for k, v in d.items()}  # noqa: E731
        cmp_ = {}
        for blk, mine in (("P1_underpowered", probes["P1_underpowered_fixed_n"]), ("P2_realORD_noise", probes["P2_realORD_noise_n96"])):
            for k, v in pj[blk].items():
                cmp_[k] = {"NI_equal": lab(v["NI"]) == mine[k]["FACT_NI"], "sel_equal": v["sel"] == int(mine[k]["selective"].split("/")[0]),
                           "review": v["NI"], "v6": mine[k]["FACT_NI"]}
        out["probe_reproduces_review"] = {"all_equal": all(c["NI_equal"] and c["sel_equal"] for c in cmp_.values()), "cases": cmp_}

    # v5 regression: strict-layer rows and classes on the v4 cases must equal v4's (same seeds, same random streams)
    v4p = Path(prior["v4"])
    if SEEDS == 20:
        v4j = json.loads(v4p.read_text())["planted_20seeds"]
        diff = {k: {"v4": {"rows": v4j[k]["rows"], "class": v4j[k]["class"], "sel": v4j[k]["selective"]},
                    "v5": {"rows": v["rows"], "class": v["class"], "sel": v["selective"]}}
                for k, v in planted_seeds.items() if k in v4j and (v4j[k]["rows"] != v["rows"] or v4j[k]["class"] != v["class"])}
        out["strict_layer_equal_to_v4"] = {"cases_compared": sum(k in v4j for k in planted_seeds), "differences": diff}
    # v6: layer-1 statuses at 96 items equal v5's up to the m2 relabel (same seeds, same random streams)
    v5p = Path(prior["v5"])
    if SEEDS == 20:
        v5j = json.loads(v5p.read_text())["planted_20seeds"]
        d5 = {}
        for k, v in planted_seeds.items():
            a5 = v5j[k]
            ni5 = {(NI_NOTSHOWN if kk == "not met" else kk): vv for kk, vv in a5["FACT_NI"].items()}
            if ni5 != v["FACT_NI"] or a5["selective"] != v["selective"] or a5["rows"] != v["rows"] or a5["class"] != v["class"]:
                d5[k] = {"v5_NI": a5["FACT_NI"], "v6_NI": v["FACT_NI"], "v5_sel": a5["selective"], "v6_sel": v["selective"]}
        out["layer1_equal_to_v5_up_to_relabel"] = {"cases_compared": len(planted_seeds), "differences": d5}

    out["runtime_s"] = round(time.time() - t0, 1)
    # v7 REG: against v6 (same seeds, same random streams): strict layer, NI and outcome 3 (= v6's R reading) identical;
    # every changed layer-1 status, verdict and headline listed
    v6p = Path(prior["v6"])
    if SEEDS == 20:
        v6j = json.loads(v6p.read_text())
        blocks = {"planted_20seeds": planted_seeds, f"planted_F4_{SEEDS}seeds_noise1.0": out[f"planted_F4_{SEEDS}seeds_noise1.0"],
                  "grid_belief_x_noise_20seeds": grid}
        for b, d in probes.items():
            blocks[f"probes/{b}"] = d
        same, chg, n_cmp = {}, {}, 0
        for b, d in blocks.items():
            ref = v6j["probes_round4_20seeds"][b.split("/", 1)[1]] if b.startswith("probes/") else v6j[b]
            for k, v in d.items():
                r6 = ref[k]
                n_cmp += 1
                s_ok = (r6["rows"] == v["rows"] and r6["class"] == v["class"] and r6["FACT_NI"] == v["FACT_NI"]
                        and {V6_TO_R30.get(kk, kk): vv for kk, vv in r6["FACT_R_reading"].items()} == v["FACT_R_at_least_30"])
                if not s_ok:
                    same[f"{b}/{k}"] = {"v6_rows": r6["rows"], "v7_rows": v["rows"], "v6_NI": r6["FACT_NI"], "v7_NI": v["FACT_NI"],
                                        "v6_R": r6["FACT_R_reading"], "v7_R30": v["FACT_R_at_least_30"]}
                if (r6["FACT_layer1"] != v["FACT_layer1"] or r6["selective"] != v["selective"]
                        or r6.get("TWO-CALL-H_layer1") != v.get("TWO-CALL-H_layer1")):
                    chg[f"{b}/{k}"] = {"v6_FACT": r6["FACT_layer1"], "v7_FACT": v["FACT_layer1"],
                                       "v6_sel": r6["selective"], "v7_sel": v["selective"],
                                       "v7_R_outcomes": {"point": v["FACT_R_target_point"], "established": v["FACT_R_reading"],
                                                         "at_least_30": v["FACT_R_at_least_30"]},
                                       "v6_TWO-CALL-H": r6.get("TWO-CALL-H_layer1"), "v7_TWO-CALL-H": v.get("TWO-CALL-H_layer1")}
        out["v8_vs_v6"] = {"cases_compared": n_cmp, "strict_NI_outcome3_differences": same, "layer1_or_headline_changes": chg}
        hv = {b: {k: (v["headline_target_point_not_met"], v["headline_at_least_30_not_established"]) for k, v in d.items()
                  if v["headline_target_point_not_met"] or v["headline_at_least_30_not_established"]} for b, d in blocks.items()}
        out["v8_headlines_below_target"] = {b: x for b, x in hv.items() if x}
    # v8 REG: against v7 (same seeds, same random streams): strict layer, NI and outcome 3 identical; every change listed
    v7p = Path(prior["v7"])
    if SEEDS == 20:
        v7j = json.loads(v7p.read_text())
        blocks = {"planted_20seeds": planted_seeds, f"planted_F4_{SEEDS}seeds_noise1.0": out[f"planted_F4_{SEEDS}seeds_noise1.0"],
                  "grid_belief_x_noise_20seeds": grid}
        for b, d in probes.items():
            blocks[f"probes/{b}"] = d
        lab7 = lambda d: {(RE_NS if kk == RE_NS_V7 else kk): vv for kk, vv in d.items()}  # noqa: E731
        same8, chg8, n8 = {}, {}, 0
        for b, d in blocks.items():
            ref = v7j["probes_round4_20seeds"][b.split("/", 1)[1]] if b.startswith("probes/") else v7j[b]
            for k, v in d.items():
                r7 = ref[k]
                n8 += 1
                if not (r7["rows"] == v["rows"] and r7["class"] == v["class"] and r7["FACT_NI"] == v["FACT_NI"]
                        and r7["FACT_R_at_least_30"] == v["FACT_R_at_least_30"]):
                    same8[f"{b}/{k}"] = {f: [r7[f], v[f]] for f in ("rows", "class", "FACT_NI", "FACT_R_at_least_30")}
                dd = {f: [r7.get(f), v.get(f)] for f in ("FACT_layer1", "FACT_verdict", "selective", "TWO-CALL-H_layer1",
                                                          "TWO-CALL-H_verdict", "FACT_R_target_point")
                      if r7.get(f) != v.get(f)}
                if lab7(r7["FACT_R_reading"]) != v["FACT_R_reading"]:
                    dd["FACT_R_reading"] = [r7["FACT_R_reading"], v["FACT_R_reading"]]
                if dd:
                    chg8[f"{b}/{k}"] = dd
        out["v8_vs_v7"] = {"cases_compared": n8, "strict_NI_outcome3_differences": same8, "changes": chg8}
        out["v8_headline_grades"] = {f"{b}/{k}": v["headline_grade"] for b, d in blocks.items() for k, v in d.items()
                                     if v["headline_grade"]}
        out["v8_outcome_anomalies"] = {f"{b}/{k}": v["R_outcome_anomalies"] for b, d in blocks.items() for k, v in d.items()
                                       if v["R_outcome_anomalies"]}
    out["runtime_s_total"] = round(time.time() - t0, 1)
    return out


# Entries of the reference output that are not results: clock times, and three provenance sentences not copied here.
NOT_COMPARED = ("runtime_s", "runtime_s_total", "power_calibration_v8/runtime_s", "NI_margin/source",
                "NI_margin/owner_ratified", "tolerance_derivation/caveat/source")


def differences(ref, got, path=""):
    """Every leaf that is not exactly equal: [(path, reference, recomputed)]."""
    if path in NOT_COMPARED:
        return []
    if isinstance(ref, dict) and isinstance(got, dict):
        out = []
        for k in list(ref) + [k for k in got if k not in ref]:
            p = f"{path}/{k}" if path else str(k)
            if p in NOT_COMPARED:
                continue
            out += differences(ref[k], got[k], p) if k in ref and k in got else \
                [(p, ref.get(k, "<absent>"), got.get(k, "<absent>"))]
        return out
    if isinstance(ref, list) and isinstance(got, list) and len(ref) == len(got):
        return [d for i, (a, b) in enumerate(zip(ref, got)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if type(ref) is type(got) and (ref == got or ref != ref and got != got) else [(path, ref, got)]


def n_leaves(x):
    if isinstance(x, dict):
        return sum(n_leaves(v) for v in x.values())
    return sum(n_leaves(v) for v in x) if isinstance(x, list) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="FACT analysis: reproduce the reference output at fixed seeds")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--ls", required=True)
    ap.add_argument("--prior", nargs=5, required=True, metavar="NAME=FILE")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    prior = dict(x.split("=", 1) for x in a.prior)
    if set(prior) != {"v4", "v5", "v6", "v7", "review"}:
        raise SystemExit("--prior needs v4, v5, v6, v7 and review")
    with simulation_constants():
        got = json.loads(json.dumps(reference_checks(a.ls, prior), default=float))
    ref = json.loads(Path(a.reference).read_text())
    diff = differences(ref, got)
    rec = {"equal": not diff, "leaves_in_reference": n_leaves(ref), "n_differences": len(diff), "differences": diff[:500],
           "not_compared": list(NOT_COMPARED), "runtime_s": got["runtime_s_total"], "platform": platform.platform(),
           "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    Path(a.out).with_suffix(".full.json").write_text(json.dumps(got, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k != "differences"}, indent=1))
    return 0 if not diff else 1


if __name__ == "__main__":
    raise SystemExit(main())
