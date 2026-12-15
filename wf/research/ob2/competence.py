"""The competence gate (practice items, neutral line only), shared by the CPU screen, the calibration and the main run.
The four readings are OB's; the thresholds are passed in (OB's for the diagnosis, OB2's for OB2)."""
from __future__ import annotations

import numpy as np

OB_T = {"auc": 0.80, "fail": 0.20, "succ": 0.50, "gap": 1.0}     # OB's frozen thresholds (wf.research.ob.analysis)
OB2_T = {"auc": 0.95, "fail": 0.10, "succ": 0.80, "gap": 1.5, "u_ratio": (0.6, 1.6)}   # stricter; fixed before any GPU run


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    r = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="stable"), kind="stable") + 1.0
    v = np.concatenate([pos, neg])
    for x in np.unique(v):                       # mid-ranks for ties
        i = v == x
        r[i] = r[i].mean()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def competence(sets, L, ref_u=None, t=OB2_T) -> dict:
    """sets: class per item (u, n0, i0, i1); L: success-minus-failure log-odds per item, neutral line."""
    sets, L = np.asarray(sets), np.asarray(L, float)
    sig = 1 / (1 + np.exp(-np.clip(L, -60, 60)))
    f = (sets == "i0") | (sets == "n0")
    r = {"auc_i1_vs_fail": auc(L[sets == "i1"], L[f]), "median_prob_fail": float(np.median(sig[f])),
         "median_prob_succ": float(np.median(sig[sets == "i1"])),
         "gap_nats": float(L[sets == "u"].mean() - L[sets == "n0"].mean()), "u_mean_prob": float(sig[sets == "u"].mean())}
    ok = [r["auc_i1_vs_fail"] >= t["auc"], r["median_prob_fail"] <= t["fail"], r["median_prob_succ"] >= t["succ"],
          r["gap_nats"] >= t["gap"]]
    if ref_u is not None:
        r["u_mean_reference"] = float(np.mean(ref_u)); r["u_ratio"] = r["u_mean_prob"] / r["u_mean_reference"]
        if "u_ratio" in t:
            ok.append(t["u_ratio"][0] <= r["u_ratio"] <= t["u_ratio"][1])
    r["pass_each"] = ok
    r["competent"] = bool(all(ok))
    return r
