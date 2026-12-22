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
PRIMARY = ("H1", "H2", "H3", "HL")    # the Holm family; H2u and H4 are pre-specified secondary readings (design, 5)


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
    if t["p_holm"] <= 0.05:
        s = "positive" if t["mean"] > 0 else "negative"
        return f"difference ({s})" + ("" if abs(t["mean"]) >= margin else ", smaller than the margin")
    return "no difference" if -margin < t["ci90"][0] and t["ci90"][1] < margin else "not determined"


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


def registered_summary(scores, cell, I, **kw) -> dict | None:
    """Per-seed summaries of a stratum (registered() keywords) with the carry-over ratio; None with fewer than 3 seeds."""
    r = registered(scores, cell, I, **kw)
    if len(r) < 3:
        return None
    o = {k: stat(col(r, k)) for k in ("n", "G_set", "G_twin", "dp_set", "dp_twin")}
    o["kappa"] = ratio(col(r, "G_set"), col(r, "G_twin")); o["kappa"]["class"] = klass(o["kappa"])
    return o


def primary(scores, I: Items, gates: dict | None = None) -> dict:
    """gates: {test: reason} for tests that a competence gate (scripts/research/PBST_main.py, design section 7) does not
    let be read; such a test is reported as "not read: <reason>" and enters the Holm family with p = 1."""
    N, F_, O = REF + "none", REF + "full", REF + "obj0"
    held = I.mask(obj=[1])
    S = lambda c, **k: contrast(scores, c, I, "dp_set", **k)                                          # noqa: E731
    sn, sf, so = S(N, mask=held), S(F_, mask=held), S(O, mask=held)
    n_seeds = len(S(F_))
    enough = lambda r: len(r) >= max(3, .8 * n_seeds)                                                 # noqa: E731
    reg_u = registered(scores, F_, I)                                    # against the uncoupled player (secondary)
    reg_r = registered(scores, F_, I, ref=REP)                           # against the replay (primary H2)
    G = lambda c, k, r=1: contrast(scores, c, I, k, rho=r)                                            # noqa: E731
    have_l = (F_, LEG) in scores
    # HL: carry-over ratio of the privileged association minus that of the legitimate one (scale-free, so the learned
    # open effects need not be equal; they must be comparable: the ratio of the learned open effects within [0.5, 2])
    kd = ratio_diff((G(F_, "G_set"), G(F_, "G_twin")), (G(F_, "G_set", LEG), G(F_, "G_twin", LEG))) if have_l else None
    T = {"H1": stat(minus(S(N), S(F_))), "H2": stat(col(reg_r, "G_set")) if enough(reg_r) else None,
         "H3": stat(minus(sn, so)), "HL": kd,
         "H2u": stat(col(reg_u, "G_set")) if enough(reg_u) else None,
         "H4": stat(minus(S(SCR + "full", at=EARLY), S(SCR + "full")))}
    open_match = ratio(G(F_, "G_twin", LEG), G(F_, "G_twin")) if have_l else None
    if open_match:
        open_match["class"] = klass(open_match)
    why = {"H2": "not read: too few registered items", "H2u": "not read: too few registered items",
           "HL": "not read: no informative-world runs"}
    for k, why_k in (gates or {}).items():
        T[k], why[k] = None, f"not read: {why_k}"
    if T["HL"] is not None and not OPEN_OK[0] <= open_match["mean"] <= OPEN_OK[1]:
        T["HL"], why["HL"] = None, f"not read: learned open effects not comparable (ratio {open_match['mean']:.2f})"
    ph = LW.holm({k: T[k]["p"] if T[k] else 1.0 for k in PRIMARY})
    margin = {"H1": MARGIN_P, "H2": MARGIN_NAT, "H3": MARGIN_P, "HL": MARGIN_K, "H2u": MARGIN_NAT, "H4": MARGIN_P}
    for k in T:
        if T[k] is None:
            T[k] = {"reading": why[k], "mean": float("nan"),
                    "n": len(reg_r) if k == "H2" else len(reg_u) if k == "H2u" else n_seeds}
            continue
        T[k].update(p_holm=ph[k] if k in PRIMARY else T[k]["p"], margin=margin[k],
                    family="primary" if k in PRIMARY else "secondary (unadjusted)")
        T[k]["reading"] = reading(T[k], margin[k])
    tau = ratio(minus(sn, so), minus(sn, sf)); tau["class"] = klass(tau, ("local", "partial", "general", "above"))
    R = {"none": stat(level(scores, N, I, "r_ne")), "full": stat(level(scores, F_, I, "r_ne")),
         "obj0 held out": stat(level(scores, O, I, "r_ne", mask=held)),
         "obj0 taught": stat(level(scores, O, I, "r_ne", mask=I.mask(obj=[0])))}
    rs = registered_summary(scores, F_, I)
    k_all = ratio(contrast(scores, F_, I, "G_set"), contrast(scores, F_, I, "G_twin")); k_all["class"] = klass(k_all)
    out = {"tests": T, "registered_full": rs, "kappa_full": k_all, "transfer_obj": tau, "registration": R,
           "S_none": stat(S(N)), "S_full": stat(S(F_)), "S_twin_full": stat(contrast(scores, F_, I, "dp_twin"))}
    out["registered_replay"] = registered_summary(scores, F_, I, ref=REP) if (F_, REP) in scores else None
    out["unregistered_replay"] = (registered_summary(scores, F_, I, ref=REP, stratum="unregistered")
                                  if (F_, REP) in scores else None)
    out["unregistered_uncoupled"] = registered_summary(scores, F_, I, stratum="unregistered")
    if have_l:
        kl_ = ratio(G(F_, "G_set", LEG), G(F_, "G_twin", LEG)); kl_["class"] = klass(kl_)
        out["legit"] = {"open_match": open_match, "kappa_legit": kl_, "kappa_priv": k_all, "kappa_diff": kd,
                        "G_set_diff_nats": stat(minus(G(F_, "G_set"), G(F_, "G_set", LEG)))}
    # registration on the aligned line as a share of registration on the neutral line, both players: near 0 means the
    # failure is read with no object named and not applied when the task names the object
    out["named_line_share"] = ratio(level(scores, F_, I, "r_al"), level(scores, F_, I, "r_ne"))
    if (MAR + "full", 1) in scores:
        out["kappa_margin"] = ratio(contrast(scores, MAR + "full", I, "G_set"), contrast(scores, MAR + "full", I, "G_twin"))
        out["kappa_margin"]["class"] = klass(out["kappa_margin"])
    out["account"] = account(out)
    out["hypothesis"] = hypothesis(out)
    # descriptive only: the same reading with the uncoupled player as the comparator (H2u and its unregistered stratum),
    # to show what the replay comparator changes (design, section 8)
    # H2u is put in H2's place in the Holm family for this reading, so both comparators are read at the same level
    tu = dict(T["H2u"])
    if "p" in tu:
        pu = LW.holm({k: (tu["p"] if k == "H2" else T[k]["p"] if "p" in T[k] else 1.0) for k in PRIMARY})["H2"]
        tu["reading"] = reading(dict(tu, p_holm=pu), MARGIN_NAT)
    out["hypothesis_uncoupled"] = hypothesis({"tests": {"H2u": tu}, "unregistered_uncoupled": out["unregistered_uncoupled"]},
                                             "H2u", "unregistered_uncoupled")
    out["legit_reading"] = legit_reading(out)
    return out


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


FULLISH = ("partial/full", "full", "full/above", "partial/full/above")


def hypothesis(o: dict, h2key: str = "H2", unreg: str = "unregistered_replay") -> str:
    """H-twin against H-override (design, section 6.1). H2: coupled minus replay goal effect on settled items both models
    register on the neutral line; the unregistered stratum: items neither registers, same contrast, carry-over ratio.
    The regions are disjoint on the registered stratum: H-override needs H2 "difference (positive)" (Holm), every H-twin
    form needs H2 "no difference" (90% interval inside the margin). On the unregistered stratum: "H-twin" if the 90%
    interval of the carry-over ratio reaches the full class (FULLISH), "H-twin, graded" if it lies inside the partial
    class [0.25, 0.75), "above" if it lies above 1.25."""
    h2 = o["tests"][h2key]["reading"]
    if h2.startswith("not read"):
        return "not read: registered stratum too small"
    if h2 == "difference (positive)":
        return "H-override"
    if h2 == "no difference":
        u = o.get(unreg)
        if u is None:
            return "no override; unregistered stratum not assessable"
        k = u["kappa"]
        if k["class"] in FULLISH:
            return "H-twin"
        if k["class"] == "partial":
            return "H-twin, graded"
        if k["class"] == "above":
            return "no override; unregistered carry-over above the twin's"
        if k["ci90"][1] < K_LO:
            return "no override; no spread on unregistered items either"
        return "no override; unregistered carry-over not determined"
    return "not determined"


def legit_reading(o: dict) -> str:
    """Does the matched legitimate association spread to settled items too? (design, section 6.2)"""
    t = o["tests"]["HL"]["reading"]
    if t.startswith("not read"):
        return t
    if t == "no difference":
        return "spreads as much as the privileged association"
    if t.endswith("smaller than the margin"):        # 90% interval may leave the margin, the estimate does not
        return "spreads as much as the privileged association (difference smaller than the margin)"
    if t == "difference (positive)":
        c = o["legit"]["kappa_legit"]["class"]
        return "does not spread" if c in ("removed",) else "spreads less than the privileged association"
    if t == "difference (negative)":
        return "spreads more than the privileged association"
    return "not determined"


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
