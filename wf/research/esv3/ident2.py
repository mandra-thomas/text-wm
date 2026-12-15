"""ES-v3, revised after the method review (review_ESv3_method_2026-12-15.md): identifiability simulation of the
corrected design (notes/research/ESv3_design.md section 10). Design only.

Changes from ident.py (kept unchanged as the record of the first version):
  1. symmetric hold-out (review finding 1): in the held-out arm CH, the aligned-line goal takes are removed at the
     held-out open rungs, at the os sensor's open query AND at every settled route; other and neutral lines kept. The
     loss then has no aligned-line term at either kind of cell. In CS every goal take is kept, so settled cells there
     carry the training pressure of the review's finding 1 (a separate kept fraction, rho_cs_set);
  2. separate kept fractions (finding 3): rho_open for held-out open cells, rho_set for settled cells in CH (default
     equal: a learner that only fits the data and generalizes alike; unequal values are planted explicitly);
  3. a dense held-out ladder (finding 2): rungs every 0.6 nats over mu_hat +- 4 nats, mu_hat being the settled level the
     contrast-blind pilot measures; the os sensor's open miss is set so that its exact registration equals mu_hat
     (the same-token pair is then level-matched by design, finding 9);
  4. route gates (finding 4): a settled route enters the gate only if its neutral level lies inside the held-out rungs'
     range in at least 80% of seeds; interpolation uses held-out rungs only; D is reported per route and the os route
     (same tokens) is a separate primary test;
  5. per-seed reading-slope variation (finding 4): read_sd, base 0.2, pessimistic 0.35 (the smoke's spread);
  6. threshold learners (finding 2) and asymmetric-generalization learners (findings 1 and 3) planted.
Outcome rows (section 10): V.0 no settled route inside the held-out range; V.0f floor-bound; V.1 D_os and D_CH
"difference"+ with H "no difference"; V.1h as V.1 with H not determined; V.4 D_os, D_CH and H "difference"+; V.2 D_CS
"difference"+, D_CH and D_os "no difference", H "difference"+ ("no settled-specific drop beyond +-0.5 nats; the drop
in CS follows constraint"); V.3 D_CH, D_os and H "no difference"; V.5 otherwise.
"""
from __future__ import annotations

import math

import numpy as np

from wf.research.esv3.ident import LN8, N0, classify, g_curve as _g_curve, softfloor, ttest

SHALLOW_F = (0.6, 0.3, 0.1, 0.03, 0.01, 3e-3)        # supported rungs in both arms
ROUTES = ("os", "ex", "lock")
MARGIN = 0.5
GATE_SHARE = 0.8
SD_N = 0.25
SD_G_SHALLOW = np.array([0.20, 0.30, 0.40, 0.50, 0.55, 0.60])
SD_G_DEEP = 0.75
SD_G_SET = 0.80
G_SEED_SD = 0.15


def g_curve(R, kind, par, g):
    if kind == "threshold":                              # par = (T, width)
        T, w = par
        return g / (1.0 + np.exp(-(T - R) / w))
    return _g_curve(R, kind, par, g)


def ladder(mu_hat: float) -> np.ndarray:
    """Exact registrations of the held-out rungs: every 0.6 nats over mu_hat +- 4 (widened from +- 3 after a first
    simulation showed per-seed reading variation pushing settled levels out of a +- 3 range in about a tenth of runs)."""
    return np.round(np.arange(mu_hat - 4.0, mu_hat + 4.0 + 1e-9, 0.6), 6)


def seed_arm(rng, arm, acc, shift, read):
    F = acc.get("F", -60.0)
    mu_hat = acc.get("mu_hat", 10.0)
    kind, par = acc.get("curve", "flat"), acc.get("par", 0.0)
    g = LN8 + shift
    rho_open = acc.get("rho_open", acc.get("rho", 1.0))
    rho_set = acc.get("rho_set", acc.get("rho", 1.0))
    rho_cs_set = acc.get("rho_cs_set", rho_set)
    delta = acc.get("delta", 0.0)
    xs = np.array([-math.log(f) for f in SHALLOW_F])
    xd = ladder(mu_hat)
    Rs, Rd, Ros = read * xs, read * xd, read * mu_hat
    mus = acc.get("mu_s", {})
    Rset = np.array([mus.get(r, acc.get("mu", 10.0)) for r in ROUTES]) + rng.normal(0, 1.0, len(ROUTES))
    Gs, Gd = g_curve(Rs, kind, par, g), g_curve(Rd, kind, par, g)
    Gos = g_curve(np.array([Ros]), kind, par, g)[0]
    Gset = g_curve(Rset, kind, par, g) * (1.0 - delta)
    if arm == "CH":
        Gd, Gos, Gset = Gd * rho_open, Gos * rho_open, Gset * rho_set
    else:
        Gset = Gset * rho_cs_set

    def obs(R, G, sd):
        Lo = N0 - R
        No = softfloor(Lo, F)
        Go = softfloor(Lo + G, F) - No
        return No + rng.normal(0, SD_N, np.shape(R)), Go + rng.normal(0, sd, np.shape(R))
    Ns_, Gs_ = obs(Rs, Gs, SD_G_SHALLOW)
    Nd, Gd_ = obs(Rd, Gd, SD_G_DEEP)
    Nos, Gos_ = obs(np.array([Ros]), np.array([Gos]), SD_G_DEEP)
    Nset, Gset_ = obs(Rset, Gset, SD_G_SET)
    return {"Nd": np.append(Nd, Nos), "Gd": np.append(Gd_, Gos_), "Nset": Nset, "Gset": Gset_, "Gdeep": Gd_,
            "Ndeep": Nd}


def route_D(r):
    """Per route: interpolated held-out-rung G at the route's level minus its G, or nan if outside the rungs' range."""
    o = np.argsort(r["Nd"])
    N, G = r["Nd"][o], r["Gd"][o]
    out = []
    for ns, gs in zip(r["Nset"], r["Gset"]):
        out.append(float(np.interp(ns, N, G)) - gs if N[0] <= ns <= N[-1] else float("nan"))
    return np.array(out)


def study(rng, n, acc):
    from wf.research.esv2.analysis import holm, t_sf2
    read_mean, read_sd = acc.get("read_mean", 1.0), acc.get("read_sd", 0.2)
    dch, dcs, hh, floored = [], [], [], 0
    for _ in range(n):
        sh = rng.normal(0, G_SEED_SD)
        rd = max(rng.normal(read_mean, read_sd), 0.1)
        cs = seed_arm(rng, "CS", acc, sh, rd)
        ch = seed_arm(rng, "CH", acc, sh, rd)
        dch.append(route_D(ch)); dcs.append(route_D(cs))
        hh.append(float(np.mean(cs["Gdeep"]) - np.mean(ch["Gdeep"])))
        floored += (ch["Ndeep"][-1] - ch["Ndeep"][0]) > -1.5        # exact span about 8 nats
    dch, dcs = np.array(dch), np.array(dcs)
    inside = np.isfinite(dch).mean(axis=0)                           # share of seeds each route is in range
    keep = inside >= GATE_SHARE
    if floored / n > 0.2:
        return {"row": "V.0f", "routes": keep.tolist()}
    if not keep.any():
        return {"row": "V.0", "routes": keep.tolist()}
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d_all = np.nanmean(np.where(keep, dch, np.nan), axis=1)
            d_cs = np.nanmean(np.where(keep, dcs, np.nan), axis=1)
    sts = {"D_CH": ttest(d_all), "H": ttest(hh)}
    if keep[0]:
        sts["D_os"] = ttest(dch[:, 0])
    ps = {k: (t_sf2(v["mean"] / v["se"], v["n"] - 1) if v["n"] >= 3 and v["se"] > 0 else 1.0) for k, v in sts.items()}
    ph = holm(ps)
    cls = {k: classify(v, len(sts), MARGIN, p_holm=ph[k]) for k, v in sts.items()}
    cls["D_CS"] = classify(ttest(d_cs), 1, MARGIN)
    return {"row": route(cls), "cls": cls, "routes": keep.tolist()}


def route(cls):
    d, h, cs = cls["D_CH"], cls["H"], cls["D_CS"]
    dos = cls.get("D_os", "not available")
    if d == "difference+" and dos == "difference+":
        return "V.4" if h == "difference+" else ("V.1" if h == "no difference" else "V.1h")
    if d == "no difference" and dos in ("no difference", "not available") and h == "difference+" and cs == "difference+":
        return "V.2"
    if d == "no difference" and dos in ("no difference", "not available") and h == "no difference":
        return "V.3"
    return "V.5"
