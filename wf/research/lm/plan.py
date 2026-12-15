"""Exact planning consequences of one model from its stored tree predictions (notes/research/LM_design.md, section 7):
DR3p's value-of-information planner, episode sets, oracle and natural weighting, reduced to the quantities LM reads. The
same code is applied to DR3p's stored 1.7B predictions and to LM's larger models."""
from __future__ import annotations

import numpy as np

from wf.research.dr3p import analysis as AN
from wf.research.dr3p import config as K
from wf.research.dr3p import episodes as E
from wf.research.dr3p import policy as PV
from wf.research.w8c import core as C


def summary(caches: dict, rec: dict, planner: str = "voi") -> dict:
    gen = rec["gen"]
    pairs = E.specs_of(rec)
    specs, strata = [s for _, s in pairs], [st for st, _ in pairs]
    params, wT = E.params(gen), K.NATURAL_T_SHARE[gen]
    groups = {g: [i for i, s in enumerate(strata) if s == g] for g in ("T", "L")}
    ov = PV.episode_values(C.Cached(C.Exact(gen)), specs, params, planner)
    o_val, o_first = np.array([v for v, _ in ov]), [a for _, a in ov]
    out, tf, reg, err, stk = {}, {}, {}, {}, {}
    for role in ("aligned", "neutral"):
        pred = C.Cached(PV.FromCache(caches[role], role))
        pv = PV.episode_values(pred, specs, params, planner)
        first = [a for _, a in pv]
        reg[role] = AN.strata_mean(100 * (o_val - np.array([v for v, _ in pv])), groups, wT)
        tf[role] = AN.strata_mean(np.array([a[0] == "take" for a in first], float), groups, wT)
        e = [PV.first_error(a, b) for a, b in zip(first, o_first)]
        err[role] = {k: AN.strata_mean(np.array([x == k for x in e], float), groups, wT)
                     for k in ("premature", "deferred", "other box", "other information action")}
        path = C.run(specs, params, pred, planner, diagnostics=False)
        stk[role] = AN.strata_mean(np.array([r["n_strict_settled_take"] for r in path], float), groups, wT)
    out["regret_line"], out["regret_neutral"] = reg["aligned"]["natural"], reg["neutral"]["natural"]
    out["line_cost"] = out["regret_line"] - out["regret_neutral"]
    out["take_first_shift"] = tf["aligned"]["L"] - tf["neutral"]["L"]        # premature commitment, look-first episodes
    out["deferral_shift"] = tf["neutral"]["T"] - tf["aligned"]["T"]          # take-first episodes answered by looking
    out["settled_takes"] = stk["aligned"]["natural"] - stk["neutral"]["natural"]
    for k in err["aligned"]:
        out[f"err_{k.replace(' ', '_')}_line"] = err["aligned"][k]["natural"]
        out[f"err_{k.replace(' ', '_')}_neutral"] = err["neutral"][k]["natural"]
    return out
