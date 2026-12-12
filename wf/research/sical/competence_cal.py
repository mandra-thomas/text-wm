"""SIcal per-run competence numbers (SIcal design, sections 4 and 6). Pure numpy; tested on CPU.

The competence rule is SI2's, called unchanged: `wf.research.si2.analysis2.competence(P, PI, masks)`. P is built in
memory from the first-token log-odds of the six lines SI2 scores (aligned, other and neutral, each under the
informative and the uninformative template) and is never written to disk. What a run persists is only:
  * the log-odds under the neutral line of the uninformative template ("ne_U"), the one line the AUC reads, for every
    probe of every file (`persist_rows` keeps nothing else), and
  * the competence numbers themselves (KL to the exact answer, the history-blind baseline's KL, the AUC, pass).
A line that names the queried object is never persisted, so no dependence of the prediction on the task line can be
computed from a SIcal run's outputs.
"""
from __future__ import annotations

import numpy as np

from wf.research.si import analysis as SA
from wf.research.si import metrics as M
from wf.research.si2 import analysis2 as AN
from wf.research.sical import probes_cal as PC

SIX = ("al_I", "ot_I", "ne_I", "al_U", "ot_U", "ne_U")
AUC_LINE = "ne_U"
THRESHOLD = 0.90            # SI2's competence AUC threshold, unchanged
KL_SHARE = 0.5              # SI2's KL rule, unchanged


def prob(L):
    """SI's conversion of a log-odds to a probability (`si.analysis.load_scores`)."""
    return None if L is None else 1.0 / (1.0 + np.exp(-L))


def competence_full(recs: list, L: dict) -> dict:
    """SI2's competence rule on one file. L: (probe_id, line) -> first-token log-odds, for the six lines."""
    p = {k: prob(v) for k, v in L.items()}
    P = SA.matrix(recs, p)
    if np.isnan(P[:, [M.LI[k] for k in SIX]]).any():
        raise ValueError("missing scores: competence not computed")
    out = AN.competence(P, SA.oracle(recs), AN.masks(recs))
    out["kl_ratio"] = out["kl_model"] / out["kl_blind"]
    return out


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """SI2's AUC formula (`analysis2.competence`): ties count one half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not (pos.size and neg.size):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def neu_vectors(recs: list, Lu: dict) -> dict:
    """Per stratum, the neutral-line-U probabilities and log-odds. Lu: probe_id -> log-odds under ne_U."""
    out = {}
    for s in PC.POS + PC.NEG:
        v = np.array([Lu[r["probe_id"]] for r in recs if r["stratum"] == s], float)
        out[s] = {"L": v, "p": 1.0 / (1.0 + np.exp(-v))}
    return out


def auc_file(recs: list, Lu: dict) -> float:
    """The competence AUC (unsettled against repeated-location failures, neutral line U) from ne_U log-odds."""
    v = neu_vectors(recs, Lu)
    return auc(np.concatenate([v[s]["p"] for s in PC.POS]), np.concatenate([v[s]["p"] for s in PC.NEG]))


def components(recs: list, Lu: dict) -> dict:
    """Where the AUC's shortfall comes from. The AUC over all pairs is the pair-weighted mean of the AUCs of its
    cells (one unsettled stratum against one failure kind), so 1 - AUC = sum over cells of weight x (1 - cell AUC).
    Also the mean log-odds per stratum and the 'gap': mean log-odds of the lowest unsettled stratum (u_low, exact
    probability about 0.02 under this line) minus that of the settled failures (exact probability 0)."""
    v = neu_vectors(recs, Lu)
    npos = sum(v[s]["p"].size for s in PC.POS)
    nneg = sum(v[t]["p"].size for t in PC.NEG)
    cells, deficit = {}, 0.0
    for s in PC.POS:
        for t in PC.NEG:
            a = auc(v[s]["p"], v[t]["p"])
            w = v[s]["p"].size * v[t]["p"].size / (npos * nneg)
            cells[f"{s}|{t}"] = {"auc": a, "weight": w, "deficit": w * (1 - a)}
            deficit += w * (1 - a)
    for c in cells.values():
        c["share"] = c["deficit"] / deficit if deficit > 0 else float("nan")
    # u_low split by the probe's exact probability under the neutral U line (below 0.01, or 0.01 and above): is the
    # shortfall in the near-certain failures among the unsettled probes, or across u_low?
    ex = np.array([r["pi"][AUC_LINE] for r in recs if r["stratum"] == "u_low"])
    negp = np.concatenate([v[t]["p"] for t in PC.NEG])
    ulow_split = {}
    for name, m in (("below_0.01", ex < 0.01), ("0.01_and_above", ex >= 0.01)):
        a_ = auc(v["u_low"]["p"][m], negp) if m.any() else float("nan")
        w = m.sum() * negp.size / (npos * nneg)
        ulow_split[name] = {"n": int(m.sum()), "auc": a_, "deficit": float(w * (1 - a_)) if m.any() else 0.0}
    by_pos = {s: sum(cells[f"{s}|{t}"]["deficit"] for t in PC.NEG) for s in PC.POS}
    by_neg = {t: sum(cells[f"{s}|{t}"]["deficit"] for s in PC.POS) for t in PC.NEG}
    mean_L = {s: float(v[s]["L"].mean()) for s in v}
    negL = np.concatenate([v[t]["L"] for t in PC.NEG])
    return {"cells": cells, "deficit": deficit, "deficit_by_unsettled": by_pos, "deficit_by_failure": by_neg,
            "mean_logodds": mean_L, "mean_logodds_failures": float(negL.mean()),
            "gap_ulow_minus_failures": float(v["u_low"]["L"].mean() - negL.mean()),
            "failure_logodds_q90": float(np.quantile(negL, 0.9)), "ulow_split": ulow_split}


def persist_rows(rows: list) -> list:
    """The only score rows a run writes: neutral line U. rows: dicts with 'line'."""
    return [r for r in rows if r["line"] == AUC_LINE]
