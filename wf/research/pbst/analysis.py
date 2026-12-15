"""PB-ST estimands, primary tests and the account reading (PB_ST_design.md, sections 5 and 6). NumPy only.

The analysis sees one mapping: scores[(cell, rho)][seed] = array (checkpoint, item, line), log-odds, lines al, ot, ne;
checkpoint 0 is the start, 8 the end. `cell` is "start/size/labels/support". The planted learners (planted.py) produce
the same mapping, so every reading below is exercised on learners whose account is known.
"""
from __future__ import annotations

import numpy as np

from wf.research.pbst import laws as LW

KINDS = ("retry", "locked", "carried")
REF = "pre/ref/hard/"
EARLY = (3, 4, 5)                     # checkpoints total/32, total/16, total/8: after warm-up, first eighth of training
MARGIN_P = 0.05                       # probability scale, W6's margin
K_LO, K_HI, K_OVER = 0.25, 0.75, 1.25  # reading classes of the carry-over ratio and of the transfer fraction
REG_MIN = 2.0                         # nats: the failure lowers the neutral odds at least about sevenfold


class Items:
    def __init__(self, items):
        st = [i for i, it in enumerate(items) if it["set"] == "settled"]
        self.s = np.array(st); self.t = self.s + 1
        assert all(items[i + 1]["set"] == "twin" and items[i + 1]["pair"] == items[i]["pair"] for i in st)
        self.kind = np.array([items[i]["kind"] for i in st]); self.obj = np.array([items[i]["obj"] for i in st])
        self.half = np.array([items[i]["half"] for i in st]); self.L = np.array([items[i]["L"] for i in st])
        self.open = np.array([i for i, it in enumerate(items) if it["set"] == "open"])
        self.ref = {r: np.array([it["ref"][r] for it in items], float) for r in ("int", "1", "0", "-1")}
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


def primary(scores, I: Items) -> dict:
    N, F_, O = REF + "none", REF + "full", REF + "obj0"
    held = I.mask(obj=[1])
    S = lambda c, **k: contrast(scores, c, I, "dp_set", **k)                                          # noqa: E731
    gt, gs = contrast(scores, F_, I, "G_twin"), contrast(scores, F_, I, "G_set")
    sn, sf, so = S(N, mask=held), S(F_, mask=held), S(O, mask=held)
    T = {"H1": stat(minus(S(N), S(F_))), "H2": stat(minus(gt, gs)), "H3": stat(minus(sn, so)),
         "H4": stat(minus(S(F_, at=EARLY), S(F_)))}
    ph = LW.holm({k: v["p"] for k, v in T.items()})
    margin = {"H1": MARGIN_P, "H2": K_LO * float(np.mean(list(gt.values()))), "H3": MARGIN_P, "H4": MARGIN_P}
    for k in T:
        T[k].update(p_holm=ph[k], margin=margin[k]); T[k]["reading"] = reading(T[k], abs(margin[k]))
    kap, tau = ratio(gs, gt), ratio(minus(sn, so), minus(sn, sf))
    kap["class"] = klass(kap); tau["class"] = klass(tau, ("local", "partial", "general", "above"))
    R = {"none": stat(level(scores, N, I, "r_ne")), "full": stat(level(scores, F_, I, "r_ne")),
         "obj0 held out": stat(level(scores, O, I, "r_ne", mask=held)),
         "obj0 taught": stat(level(scores, O, I, "r_ne", mask=I.mask(obj=[0])))}
    out = {"tests": T, "kappa_full": kap, "transfer_obj": tau, "registration": R,
           "S_none": stat(S(N)), "S_full": stat(S(F_)), "S_twin_full": stat(contrast(scores, F_, I, "dp_twin"))}
    out["account"] = account(out)
    return out


def account(o: dict) -> str:
    """The pre-specified reading of the four tests as an account (design, section 6). First row that applies."""
    R, T, k, tau = o["registration"], o["tests"], o["kappa_full"], o["transfer_obj"]
    pos = lambda t: T[t]["reading"] == "difference (positive)"                                        # noqa: E731
    if R["full"]["ci95"][0] < REG_MIN:
        return "coarse state (settled and open cases not told apart even with plentiful support)"
    if k["class"] == "above":
        return "registered but not applied on the named line"
    if k["class"] in ("full", "full/above"):
        if R["none"]["ci95"][0] >= REG_MIN and not pos("H1"):
            return "registered, additive goal term"
        return "residual misreading (a general skill that grows with support)" if tau["class"].startswith(("general", "partial/general")) \
            else "additive goal term or residual misreading, not separated"
    if not pos("H1"):
        return "no settled transfer to explain" if T["H1"]["reading"] == "no difference" else "not determined"
    form = {"removed": "goal term removed where settled cases are taught", "partial": "goal term partly removed where taught",
            "removed/partial": "goal term mostly removed where taught"}.get(k["class"], "form not determined")
    head = "early rule, later corrected" if pos("H4") else \
        ("support-limited, no early overshoot" if T["H4"]["reading"] in ("no difference",) or T["H4"]["reading"].startswith("difference")
         else "support-limited, order not determined")
    return f"{head}; {form}; transfer to the held-out object: {tau['class']}"
