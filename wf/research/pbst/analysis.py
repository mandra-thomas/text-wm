"""PB-ST estimands, primary tests and the account reading (PB_ST_design.md, sections 5 and 6). NumPy only.

The analysis sees one mapping: scores[(cell, rho)][seed] = array (checkpoint, item, line), log-odds, lines al, ot, ne;
checkpoint 0 is the start, 8 the end. `cell` is "start/size/labels/support". The planted learners (planted.py) produce
the same mapping, so every reading below is exercised on learners whose account is known.
"""
from __future__ import annotations

import numpy as np

from wf.research.pbst import laws as LW

KINDS = ("retry", "locked", "carried")
REF, SCR, MAR = "pre/ref/hard/", "scr/ref/hard/", "pre/ref/margin/"
MARGIN_NAT = 0.25                     # nats, the program's margin for goal effects
MIN_REG = 40                          # items a seed needs on the registered stratum
EARLY = (3, 4, 5)                     # checkpoints total/32, total/16, total/8: after warm-up, first eighth of training
MARGIN_P = 0.05                       # probability scale, W6's margin
K_LO, K_HI, K_OVER = 0.25, 0.75, 1.25  # reading classes of the carry-over ratio and of the transfer fraction
REG_MIN = 2.0                         # nats: the failure lowers the neutral odds at least about sevenfold
LEG, REP = "legit", "replay"          # score keys (cell, LEG) and (cell, REP) of the informative world and of the replay
MARGIN_K = K_LO                       # carry-over ratio units: the width of the lowest reading class
OPEN_OK = (0.5, 2.0)                  # learned open effect, legitimate over privileged, for HL to be read
# the Holm family (design, section 5, revision of 2026-12-22, review M6): the two quantities that decide H-twin against
# H-override (H2 on the registered stratum, HU on the unregistered one) and the origin test HL. H1, H3 (support), H2u,
# HUu (uncoupled comparator) and H4 (scratch) are pre-specified secondary tests, unadjusted.
PRIMARY = ("H2", "HU", "HL")
PLANTED_H2_SD = {1: (0.28, 0.29), 2: (0.57, 0.58)}   # nats: H2's between-seed SD, planted no-override learners,
                                                     # 32 seeds (design 8.3); reported with H2, enters no reading (N3)
LEARNED_MIN = 1.0                     # nats: a stratum's learned twin effect (coupled minus replay) must have its 90%
                                      # interval above this (four times MARGIN_NAT) before the stratum is read (review M3)
HL_BIAS = 0.15                        # ratio units: bound on HL's remaining composition and base-level bias under the
                                      # length-stratified estimator. Set by the rule of design 8.0 from the planted rerun
                                      # of 2026-12-22 (job 7874027): largest |mean HL| of the 7 listed learners at noise 1
                                      # and 2 is 0.101 (named-line, noise 2, 32 seeds), rounded up to 0.15; b <= 0.15, so
                                      # HL stays in the Holm family (design, 8.5)
OVERRIDE = ("H-override (registered items carry the effect: additive in log-odds; an override and a fixed-chance "
            "misreading are not separated by this test)")
REVERSED = "registered items: effect reversed"


class Items:
    def __init__(self, items):
        st = [i for i, it in enumerate(items) if it["set"] == "settled"]
        self.s = np.array(st); self.t = self.s + 1
        assert all(items[i + 1]["set"] == "twin" and items[i + 1]["pair"] == items[i]["pair"] for i in st)
        self.kind = np.array([items[i]["kind"] for i in st]); self.obj = np.array([items[i]["obj"] for i in st])
        self.half = np.array([items[i]["half"] for i in st]); self.L = np.array([items[i]["L"] for i in st])
        self.open = np.array([i for i, it in enumerate(items) if it["set"] == "open"])
        self.ref = {r: np.array([it["ref"][r] for it in items], float) for r in ("int", "1", "0", "-1", "legit")}
        self.items = items

    def mask(self, **kw):
        m = np.ones(len(self.s), bool)
        for k, v in kw.items():
            m &= np.isin(getattr(self, k), v)
        return m


_CACHE: dict = {}


def run_stats(A, I: Items, mask=None) -> dict:
    """Per-checkpoint summaries of one run on the chosen settled cells, each kind with equal weight. Cached per array
    (the array is kept in the cache, so its id cannot be reused)."""
    mask = np.ones(len(I.s), bool) if mask is None else mask
    key = (id(A), mask.tobytes())
    if key not in _CACHE:
        B = np.asarray(A, float)
        per = [LW.summarise(B[:, I.s[m]], B[:, I.t[m]]) for m in ((mask & (I.kind == k)) for k in KINDS) if m.any()]
        _CACHE[key] = (A, {k: np.mean([p[k] for p in per], axis=0) for k in per[0]})
    return _CACHE[key][1]


def contrast(scores, cell, I, key, mask=None, rho=1, at=-1):
    """Per-seed coupled minus uncoupled value of a summary at one checkpoint (or the mean of several)."""
    a, b = scores.get((cell, rho), {}), scores.get((cell, 0), {})
    at = [at] if np.isscalar(at) else list(at)
    return {s: float(np.mean(run_stats(a[s], I, mask)[key][at]) - np.mean(run_stats(b[s], I, mask)[key][at]))
            for s in sorted(set(a) & set(b))}


def level(scores, cell, I, key, mask=None, at=-1, rhos=(1, 0)):
    ss = [scores.get((cell, r), {}) for r in rhos]
    return {s: float(np.mean([run_stats(x[s], I, mask)[key][at] for x in ss])) for s in set.intersection(*map(set, ss))}


def minus(a, b):
    return {s: a[s] - b[s] for s in sorted(set(a) & set(b))}


def stat(d: dict) -> dict:
    x = np.array(list(d.values()), float); n = len(x)
    m, lo, hi, _ = LW.ci(x); _, l9, h9, _ = LW.ci(x, 0.90)
    sd = x.std(ddof=1) if n > 1 else np.nan
    p = LW.t_sf2(m / (sd / np.sqrt(n)), n - 1) if n > 1 and sd > 0 else 1.0
    return {"mean": m, "ci95": [lo, hi], "ci90": [l9, h9], "n": n, "sd": float(sd), "p": p,
            "n_pos": int((x > 0).sum()), "per_seed": [round(float(v), 4) for v in x]}


def ratio(num: dict, den: dict) -> dict:
    """Ratio of means with a delete-one jackknife t interval over seeds."""
    ks = sorted(set(num) & set(den)); a = np.array([num[k] for k in ks]); b = np.array([den[k] for k in ks]); n = len(ks)
    r = a.mean() / b.mean()
    j = np.array([np.delete(a, i).mean() / np.delete(b, i).mean() for i in range(n)])
    se = np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum())
    return {"mean": float(r), "ci95": [float(r - LW.t_crit(n - 1) * se), float(r + LW.t_crit(n - 1) * se)],
            "ci90": [float(r - LW.t_crit(n - 1, .9) * se), float(r + LW.t_crit(n - 1, .9) * se)], "n": n}


def klass(r: dict, names=("removed", "partial", "full", "above")) -> str:
    """Class of a ratio by its 90% interval; 'between' classes are joined when the interval straddles a cut."""
    lo, hi = r["ci90"]
    f = lambda v: 0 if v < K_LO else 1 if v < K_HI else 2 if v <= K_OVER else 3                       # noqa: E731
    return "/".join(names[f(lo):f(hi) + 1])


def reading(t: dict, margin: float) -> str:
    """Secondary tests (H1, H3, H4): significance first, then the 90% interval against the margin."""
    if t["p_holm"] <= 0.05:
        s = "positive" if t["mean"] > 0 else "negative"
        return f"difference ({s})" + ("" if abs(t["mean"]) >= margin else ", smaller than the margin")
    return "no difference" if -margin < t["ci90"][0] and t["ci90"][1] < margin else "not determined"


def reading_equiv(t: dict, margin: float, bias: float | None = None) -> str:
    """Equivalence reading with disjoint regions (H2, H2u, HL; review M2). "no difference": the 90% interval lies inside
    (-margin, margin), whatever the p value (two one-sided tests at 5% each; the Holm family is ignored on purpose, so
    the equivalence claim does not depend on unrelated tests). "difference (sign)": Holm-adjusted p <= 0.05 and, with
    bias None, the estimate at least the margin in size (H2); with a bias bound b, the whole 90% interval beyond
    margin + b (HL). Otherwise "not determined" (HL: "not determined (confounded)" when significant beyond the margin but
    not beyond margin + b)."""
    lo, hi = t["ci90"]
    if -margin < lo and hi < margin:
        return "no difference"
    if t["p_holm"] <= 0.05:
        s = "positive" if t["mean"] > 0 else "negative"
        if bias is None:
            if abs(t["mean"]) >= margin:
                return f"difference ({s})"
        else:
            if lo > margin + bias or hi < -(margin + bias):
                return f"difference ({s})"
            if lo > margin or hi < -margin:
                return "not determined (confounded)"
    return "not determined"


def registered(scores, cell, I: Items, coupled=1, rcell=None, at=-1, thr=REG_MIN, ref=0, stratum="registered") -> dict:
    """The registered stratum: settled items that BOTH models of the seed (the coupled one and the reference `ref`) lower
    by at least `thr` nats against the open twin on the neutral line (no goal line enters the choice). With
    stratum="unregistered": the items that NEITHER model lowers by `thr` nats. Per seed: coupled minus reference goal
    effects on the settled items and on their twins, in nats and in probability, and the number of items. Exposure:
    with ref=0 (uncoupled) the runs supervise the same number of settled failures per reason, line role and object; with
    ref=REP (the replay) they are trained on the same episodes, so every failed retry seen in context is the same too."""
    A, B = scores.get((cell, coupled), {}), scores.get((rcell or cell, ref), {})
    out = {}
    for s in sorted(set(A) & set(B)):
        a, b = (np.asarray(x[s][at], float) for x in (A, B))
        ga, gb = ((x[I.t, 2] - x[I.s, 2]) >= thr for x in (a, b))
        m = ga & gb if stratum == "registered" else ~ga & ~gb
        if m.sum() < MIN_REG:
            continue
        g = [x[I.s[m], 0] - x[I.s[m], 1] for x in (a, b)]; gt = [x[I.t[m], 0] - x[I.t[m], 1] for x in (a, b)]
        dp = [LW.expit(x[ix[m], 0]) - LW.expit(x[ix[m], 1]) for ix in (I.s, I.t) for x in (a, b)]
        out[s] = {"n": int(m.sum()), "G_set": g[0].mean() - g[1].mean(), "G_twin": gt[0].mean() - gt[1].mean(),
                  "dp_set": dp[0].mean() - dp[1].mean(), "dp_twin": dp[2].mean() - dp[3].mean()}
    return out


def col(d, k):
    return {s: float(v[k]) for s, v in d.items()}


def enough(r: dict, n_seeds: int) -> bool:
    """One stratum rule for both strata (design, section 7; review M4): at least max(3, 0.8 n) of the n complete seeds
    have MIN_REG items on the stratum."""
    return len(r) >= max(3, 0.8 * n_seeds)


def registered_summary(scores, cell, I, n_seeds: int, **kw) -> dict | None:
    """Per-seed summaries of a stratum (registered() keywords) with the carry-over ratio; None unless enough()."""
    r = registered(scores, cell, I, **kw)
    if not enough(r, n_seeds):
        return None
    o = {k: stat(col(r, k)) for k in ("n", "G_set", "G_twin", "dp_set", "dp_twin")}
    o["kappa"] = ratio(col(r, "G_set"), col(r, "G_twin")); o["kappa"]["class"] = klass(o["kappa"])
    return o


def stratum_test(r: dict, n_seeds: int, what: str) -> tuple[dict | None, dict | None, str]:
    """H2-type and HU-type tests of one stratum (per-seed values from registered()), with the learned-effect gate of
    review M3: the stratum is read only if the 90% interval of its learned twin effect (coupled minus comparator) lies
    above LEARNED_MIN. Returns (test of G_set in nats, carry-over ratio, reason if not read)."""
    if not enough(r, n_seeds):
        return None, None, f"not read: too few {what} items"
    tw = stat(col(r, "G_twin"))
    if not tw["ci90"][0] > LEARNED_MIN:
        return None, None, (f"not read: task effect not learned on the {what} stratum's twins (90% lower bound "
                            f"{tw['ci90'][0]:.2f} nats, needs > {LEARNED_MIN:g})")
    t = stat(col(r, "G_set")); t["G_twin"] = tw
    k = ratio(col(r, "G_set"), col(r, "G_twin")); k["class"] = klass(k)
    return t, k, ""


def kappa_test(k: dict) -> dict:
    """HU: the unregistered stratum's carry-over ratio against the lowest class cut K_LO; two-sided t on n - 1 degrees
    of freedom with the jackknife standard error (ratio()). Read positive if Holm p <= 0.05 and the ratio above K_LO."""
    n = k["n"]; se = (k["ci90"][1] - k["mean"]) / LW.t_crit(n - 1, .9)
    p = LW.t_sf2((k["mean"] - K_LO) / se, n - 1) if se > 0 else 1.0
    return dict(k, se=float(se), p=p, mean_minus_cut=k["mean"] - K_LO)


def cells_LK(I: Items) -> list:
    """Kind x history-length cells of the settled items (15 cells), for the length-stratified HL (review M7)."""
    return [I.mask(kind=[k], L=[L]) for k in KINDS for L in sorted(set(I.L.tolist()))]


MARGINS = {"H1": MARGIN_P, "H2": MARGIN_NAT, "H3": MARGIN_P, "HL": MARGIN_K, "H2u": MARGIN_NAT, "H4": MARGIN_P,
           "HU": K_LO, "HUu": K_LO}
UNCOUPLED = {"H2": "H2u", "HU": "HUu", "HL": "HL"}       # the uncoupled comparator's tests in the places of H2 and HU


def read_tests(T: dict, family: tuple | None = None, bias: float | None = None) -> dict:
    """Holm adjustment over `family` (default PRIMARY) and the reading of every test that was computed (has "p"); tests
    not in the family are unadjusted. The uncoupled comparator's H2u and HUu are Holm-matched: adjusted in the same
    family with H2u, HUu in the places of H2, HU. bias: HL's bias bound (default HL_BIAS). In place; returns T."""
    family = PRIMARY if family is None else tuple(family); bias = HL_BIAS if bias is None else bias
    ph = LW.holm({k: T[k].get("p", 1.0) for k in family})
    for k in T:
        if "p" in T[k]:
            T[k].update(p_holm=ph[k] if k in family else T[k]["p"], margin=MARGINS[k],
                        family="primary" if k in family else "secondary (unadjusted)")
            T[k].pop("p_holm_matched", None)
    phu = LW.holm({k: T[UNCOUPLED[k]].get("p", 1.0) for k in family if k in UNCOUPLED})
    for k, kk in (("H2u", "H2"), ("HUu", "HU")):
        if "p" in T[k] and kk in phu:
            T[k]["p_holm_matched"] = phu[kk]
    for k in T:
        if "p" not in T[k]:
            continue
        pk = T[k].get("p_holm_matched", T[k]["p_holm"])
        if k in ("H2", "H2u"):
            T[k]["reading"] = reading_equiv(dict(T[k], p_holm=pk), MARGIN_NAT)
        elif k in ("HU", "HUu"):
            T[k]["reading"] = "carry-over above 0.25" if pk <= 0.05 and T[k]["mean"] > K_LO else "not above 0.25"
        elif k == "HL":
            T[k]["reading"] = reading_equiv(T[k], MARGIN_K, bias=bias)
        else:
            T[k]["reading"] = reading(T[k], MARGINS[k])
    return T


def reread(o: dict, family: tuple | None = None, bias: float | None = None) -> dict:
    """Re-apply the readings of primary() under another Holm family or HL bias bound: tests, H-twin against H-override
    (both comparators) and the legitimate reading. The account does not depend on either. In place; returns o."""
    read_tests(o["tests"], family, bias)
    o["hypothesis"] = hypothesis(o)
    o["hypothesis_uncoupled"] = hypothesis(o, "H2u", "HUu", "uncoupled")
    o["legit_reading"] = legit_reading(o)
    return o


def primary(scores, I: Items, gates: dict | None = None) -> dict:
    """gates: {test: reason} for tests that a competence gate (scripts/research/PBST_main.py, design section 7) does not
    let be read; such a test is reported as "not read: <reason>" and, if primary, enters the Holm family with p = 1."""
    N, F_, O = REF + "none", REF + "full", REF + "obj0"
    held = I.mask(obj=[1])
    S = lambda c, **k: contrast(scores, c, I, "dp_set", **k)                                          # noqa: E731
    sn, sf, so = S(N, mask=held), S(F_, mask=held), S(O, mask=held)
    n_seeds = len(S(F_))
    have_r = (F_, REP) in scores
    reg_u = registered(scores, F_, I)                                    # against the uncoupled player (secondary)
    reg_r = registered(scores, F_, I, ref=REP) if have_r else {}         # against the replay (primary H2)
    unr_u = registered(scores, F_, I, stratum="unregistered")
    unr_r = registered(scores, F_, I, ref=REP, stratum="unregistered") if have_r else {}
    G = lambda c, k, r=1, **kw: contrast(scores, c, I, k, rho=r, **kw)                               # noqa: E731
    have_l = (F_, LEG) in scores
    why = {"HL": "not read: no informative-world runs"}
    T = {"H1": stat(minus(S(N), S(F_))), "H3": stat(minus(sn, so)),
         "H4": stat(minus(S(SCR + "full", at=EARLY), S(SCR + "full")))}
    strata = {}
    for name, hu, r, ru, what in (("H2", "HU", reg_r, unr_r, "replay"), ("H2u", "HUu", reg_u, unr_u, "uncoupled")):
        t, k, w = stratum_test(r, n_seeds, "registered")
        T[name], why[name] = t, w
        tu, ku, wu = stratum_test(ru, n_seeds, "unregistered")
        T[hu], why[hu] = (kappa_test(ku) if ku else None), wu
        strata[what] = {"registered_kappa": k, "unregistered_kappa": ku}
    # HL: carry-over ratio of the privileged association minus that of the legitimate one, length-stratified (review M7):
    # within each kind x history-length cell the ratio of means over seeds, then the equal-weight mean over cells, for
    # both associations alike. The unstratified ratio of means is kept as a descriptive value.
    cl = cells_LK(I)
    if have_l:
        Gc = lambda r, k: [G(F_, k, r, mask=m) for m in cl]                                         # noqa: E731
        T["HL"] = ratio_diff_strat((Gc(1, "G_set"), Gc(1, "G_twin")), (Gc(LEG, "G_set"), Gc(LEG, "G_twin")))
        kd_rom = ratio_diff((G(F_, "G_set"), G(F_, "G_twin")), (G(F_, "G_set", LEG), G(F_, "G_twin", LEG)))
    else:
        T["HL"], kd_rom = None, None
    open_match = ratio(G(F_, "G_twin", LEG), G(F_, "G_twin")) if have_l else None
    if open_match:
        open_match["class"] = klass(open_match)
    for k, why_k in (gates or {}).items():
        T[k], why[k] = None, f"not read: {why_k}"
    if T["HL"] is not None and not OPEN_OK[0] <= open_match["mean"] <= OPEN_OK[1]:
        T["HL"], why["HL"] = None, f"not read: learned open effects not comparable (ratio {open_match['mean']:.2f})"
    for k in T:
        if T[k] is None:
            T[k] = {"reading": why[k], "mean": float("nan"),
                    "n": len(reg_r) if k == "H2" else len(reg_u) if k == "H2u" else len(unr_r) if k == "HU"
                    else len(unr_u) if k == "HUu" else n_seeds}
    read_tests(T)
    tau = ratio(minus(sn, so), minus(sn, sf)); tau["class"] = klass(tau, ("local", "partial", "general", "above"))
    R = {"none": stat(level(scores, N, I, "r_ne")), "full": stat(level(scores, F_, I, "r_ne")),
         "obj0 held out": stat(level(scores, O, I, "r_ne", mask=held)),
         "obj0 taught": stat(level(scores, O, I, "r_ne", mask=I.mask(obj=[0])))}
    rs = registered_summary(scores, F_, I, n_seeds)
    k_all = ratio(contrast(scores, F_, I, "G_set"), contrast(scores, F_, I, "G_twin")); k_all["class"] = klass(k_all)
    out = {"tests": T, "registered_full": rs, "kappa_full": k_all, "transfer_obj": tau, "registration": R,
           "S_none": stat(S(N)), "S_full": stat(S(F_)), "S_twin_full": stat(contrast(scores, F_, I, "dp_twin")),
           "strata": strata}
    out["registered_replay"] = registered_summary(scores, F_, I, n_seeds, ref=REP) if have_r else None
    out["unregistered_replay"] = (registered_summary(scores, F_, I, n_seeds, ref=REP, stratum="unregistered")
                                  if have_r else None)
    out["unregistered_uncoupled"] = registered_summary(scores, F_, I, n_seeds, stratum="unregistered")
    if have_l:
        kl_ = ratio(G(F_, "G_set", LEG), G(F_, "G_twin", LEG)); kl_["class"] = klass(kl_)
        # open probes that are not twins: learned goal effect, informative world over privileged (reported with HL)
        op = lambda r: {s: float(np.mean(scores[(F_, r)][s][-1, I.open, 0] - scores[(F_, r)][s][-1, I.open, 1])   # noqa: E731
                                 - np.mean(scores[(F_, 0)][s][-1, I.open, 0] - scores[(F_, 0)][s][-1, I.open, 1]))
                        for s in sorted(set(scores[(F_, r)]) & set(scores[(F_, 0)]))}
        out["legit"] = {"open_match": open_match, "open_probe_match": ratio(op(LEG), op(1)), "kappa_legit": kl_,
                        "kappa_priv": k_all, "kappa_diff_stratified": T["HL"], "kappa_diff_ratio_of_means": kd_rom,
                        "G_set_diff_nats": stat(minus(G(F_, "G_set"), G(F_, "G_set", LEG)))}
    # registration on the aligned line as a share of registration on the neutral line, both players: near 0 means the
    # failure is read with no object named and not applied when the task names the object
    out["named_line_share"] = ratio(level(scores, F_, I, "r_al"), level(scores, F_, I, "r_ne"))
    if (MAR + "full", 1) in scores:
        out["kappa_margin"] = ratio(contrast(scores, MAR + "full", I, "G_set"), contrast(scores, MAR + "full", I, "G_twin"))
        out["kappa_margin"]["class"] = klass(out["kappa_margin"])
    out["account"] = account(out)
    out["hypothesis"] = hypothesis(out)
    # descriptive only: the same reading with the uncoupled player as the comparator (H2u, HUu), Holm-matched
    out["hypothesis_uncoupled"] = hypothesis(out, "H2u", "HUu", "uncoupled")
    out["legit_reading"] = legit_reading(out)
    # report only (review N3): H2's realised between-seed SD, read against the planted noise levels (design 6.1, 8.3);
    # it enters no reading
    out["H2_spread"] = {"H2_sd": T["H2"].get("sd", float("nan")), "H2u_sd": T["H2u"].get("sd", float("nan")),
                        "H2_n": T["H2"]["n"], "H2u_n": T["H2u"]["n"],
                        "planted_sd_noise1": PLANTED_H2_SD[1], "planted_sd_noise2": PLANTED_H2_SD[2]}
    return out


def ratio_diff_strat(a: tuple, b: tuple) -> dict:
    """Length-stratified HL: a = (settled list, twin list) of per-cell per-seed dicts for one association, b the same
    for the other. Per cell the ratio of seed means; the equal-weight mean over cells; difference a - b. Delete-one
    seed jackknife t interval and p value."""
    C = len(a[0])
    ks = sorted(set.intersection(*(set(d) for x in (*a, *b) for d in x)))
    X = np.array([[[d[k] for k in ks] for d in x] for x in (*a, *b)])         # (4, C, n)
    n = len(ks)
    f = lambda Z: float(np.mean(Z[0].mean(-1) / Z[1].mean(-1)) - np.mean(Z[2].mean(-1) / Z[3].mean(-1)))  # noqa: E731
    r = f(X); j = np.array([f(np.delete(X, i, axis=2)) for i in range(n)])
    se = np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum())
    return {"mean": r, "ci95": [float(r - LW.t_crit(n - 1) * se), float(r + LW.t_crit(n - 1) * se)],
            "ci90": [float(r - LW.t_crit(n - 1, .9) * se), float(r + LW.t_crit(n - 1, .9) * se)], "n": n,
            "se": float(se), "p": LW.t_sf2(r / se, n - 1) if se > 0 else 1.0, "cells": C,
            "kappa_a": float(np.mean(X[0].mean(-1) / X[1].mean(-1))), "kappa_b": float(np.mean(X[2].mean(-1) / X[3].mean(-1)))}


def ratio_diff(a: tuple, b: tuple) -> dict:
    """mean(a0)/mean(a1) - mean(b0)/mean(b1) over the seeds common to all four, delete-one jackknife t interval."""
    ks = sorted(set.intersection(*(set(x) for x in (*a, *b))))
    X = np.array([[d[k] for k in ks] for d in (*a, *b)]); n = len(ks)
    f = lambda Z: Z[0].mean() / Z[1].mean() - Z[2].mean() / Z[3].mean()                               # noqa: E731
    r = f(X); j = np.array([f(np.delete(X, i, axis=1)) for i in range(n)])
    se = np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum())
    return {"mean": float(r), "ci95": [float(r - LW.t_crit(n - 1) * se), float(r + LW.t_crit(n - 1) * se)],
            "ci90": [float(r - LW.t_crit(n - 1, .9) * se), float(r + LW.t_crit(n - 1, .9) * se)], "n": n,
            "se": float(se), "p": LW.t_sf2(r / se, n - 1) if se > 0 else 1.0}


FULL = ("full", "full/above")
FULL_OR_GRADED = ("partial/full", "partial/full/above")


def hypothesis(o: dict, h2key: str = "H2", hukey: str = "HU", comp: str = "replay") -> str:
    """H-twin against H-override (design, section 6.1). H2: coupled minus comparator goal effect on settled items both
    models register on the neutral line, equivalence reading (reading_equiv). HU: the unregistered stratum's carry-over
    ratio above 0.25 (Holm). The regions are disjoint on the registered stratum: H-override needs H2 "difference
    (positive)" (Holm and estimate >= margin), every H-twin form needs H2 "no difference" (90% interval inside the
    margin). On the unregistered stratum, with HU positive: "H-twin" if the 90% interval of the ratio lies in the full
    class (or full/above), "H-twin, graded" if inside the partial class [0.25, 0.75), "H-twin (full or graded, not
    separated)" if it spans both."""
    t = o["tests"][h2key]; h2 = t["reading"]
    if h2.startswith("not read"):
        return "not read: task effect not learned" if "task effect" in h2 else "not read: registered stratum too small"
    if h2 == "difference (positive)":
        return OVERRIDE
    if h2 == "difference (negative)":
        return REVERSED
    if h2 == "no difference":
        u = o["tests"][hukey]
        if u["reading"].startswith("not read"):
            return "no override; unregistered stratum not assessable"
        c = u["class"]
        if u["reading"] == "carry-over above 0.25":
            if c in FULL:
                return "H-twin"
            if c == "partial":
                return "H-twin, graded"
            if c in FULL_OR_GRADED:
                return "H-twin (full or graded, not separated)"
            if c == "above":
                return "no override; unregistered carry-over above the twin's"
        if u["ci90"][1] < K_LO:
            return "no override; no spread on unregistered items either"
        return "no override; unregistered carry-over not determined"
    return "not determined"


def legit_reading(o: dict) -> str:
    """Does the matched legitimate association spread to settled items too? (design, section 6.2). HL is the
    length-stratified difference of carry-over ratios, privileged minus legitimate, read with reading_equiv and the
    bias bound HL_BIAS."""
    t = o["tests"]["HL"]["reading"]
    if t.startswith("not read"):
        return t
    if t == "no difference":
        return "spreads as much as the privileged association"
    if t == "difference (positive)":
        c = o["legit"]["kappa_legit"]["class"]
        return "does not spread" if c in ("removed",) else "spreads less than the privileged association"
    if t == "difference (negative)":
        return "spreads more than the privileged association"
    return t


def account(o: dict) -> str:
    """The pre-specified reading of the tests as an account (design, section 6). First row that applies."""
    R, T, tau = o["registration"], o["tests"], o["transfer_obj"]
    k = o["registered_full"]["kappa"]["class"] if o["registered_full"] else o["kappa_full"]["class"]
    pos = lambda t: T[t]["reading"] == "difference (positive)"                                        # noqa: E731
    if R["full"]["ci95"][0] < REG_MIN:
        if o["kappa_full"]["class"] == "full" and R["full"]["ci95"][1] < np.log(2):
            return "coarse state"
        return "residual misreading" if o["kappa_full"]["class"].startswith(("full", "partial")) else "not determined"
    if o["named_line_share"]["ci90"][1] < K_LO:
        return "not applied on the named line"
    if k in ("full", "full/above", "partial/full"):
        if R["none"]["ci95"][0] >= REG_MIN and not pos("H1"):
            return "additive goal term"
        if tau["class"] in ("general", "partial/general", "general/above"):
            return "residual misreading"
        km = o.get("kappa_margin", {}).get("class", "")
        if km in ("removed", "removed/partial") and k != "partial/full":
            return "margin preference"
        return "additive or misread, not separated"
    if not pos("H1"):
        return "no settled transfer" if T["H1"]["reading"].startswith("no difference") else "not determined"
    if pos("H4"):
        return "early rule, later corrected"
    return "support-limited"
