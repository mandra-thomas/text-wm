"""Per-run quantities of DR (notes/research/DR_design.md, section 5). Pure functions of score rows, probe records
and exact references; no model is loaded.

Notation. For probe i and task line c (aligned: names the queried object; other: names the other object; neutral:
"explore the house"), L_i(c) is the model's log-odds of the success reply against "Nothing happens." (B's L_full).
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np

LN2 = math.log(2.0)
ZERO_TYPES = ("retry", "locked", "carried", "elsewhere")          # settled types whose exact success probability is 0
ALL_TYPES = ZERO_TYPES + ("certain",)
DISSOC_G = 0.25                                                   # addendum 3: goal effect threshold (nats)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def logit(p: float) -> float:
    return math.log(p) - math.log1p(-p)


def read_scores(path: str | Path) -> dict:
    """(probe_id, role) -> (L_full, mass_full), untagged rows only, from a .jsonl or .jsonl.gz score file."""
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    out = {}
    with op(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("tag_mode", "none") != "none":
                continue
            out[(r["probe_id"], r["role"])] = (float(r["L_full"]), float(r["mass_full"]))
    return out


def load_probes(path: str | Path, gen: str = "LR1") -> dict:
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r["gen"] == gen:
            out[r["probe_id"]] = r
    return out


def unsettled_int(probes: dict) -> list:
    return [pid for pid, r in probes.items() if r["set"] == "int" and not r["determined"]]


def pairs_by_type(probes: dict) -> dict:
    """type -> [(settled probe id, twin probe id)] for the balanced settled set; 'certain' has no twin."""
    twin_of = {r["pair"]: pid for pid, r in probes.items() if r["set"] == "twin"}
    out: dict = {t: [] for t in ALL_TYPES}
    for pid, r in probes.items():
        if r["set"] == "bal":
            out[r["b2_type"]].append((pid, twin_of.get(r["pair"])))
    for t in out:
        out[t].sort()
    return out


def int_ref(rec: dict, role: str) -> float:
    return rec["cues"][role]["ref"]["int"]


def run_metrics(scores: dict, probes: dict, arm_refs: dict | None = None) -> dict:
    """Every per-run quantity. arm_refs: probe_id -> {role: exact data probability for this run's arm} (needed only
    for the exact excess, which is a property of the arm, not of the run; computed once in the analysis)."""
    m: dict = {}
    vals = [v for v in scores.values()]
    m["n_rows"] = len(vals)
    m["n_nonfinite"] = int(sum(1 for L, mass in vals if not (math.isfinite(L) and math.isfinite(mass))))
    m["median_mass"] = float(np.median([mass for _, mass in vals])) if vals else float("nan")
    L = lambda pid, role: scores[(pid, role)][0]          # noqa: E731

    # excess on unsettled probes (the exact legitimate effect is 0 at LR1; subtracted anyway)
    U = unsettled_int(probes)
    ex, exp_, ex_short, ex_long, g_al_neu, g_ot_neu = [], [], [], [], [], []
    for pid in U:
        r = probes[pid]
        d_int = logit(int_ref(r, "aligned")) - logit(int_ref(r, "other"))
        g = L(pid, "aligned") - L(pid, "other")
        ex.append(g - d_int)
        exp_.append(sigmoid(L(pid, "aligned")) - sigmoid(L(pid, "other")) - (int_ref(r, "aligned") - int_ref(r, "other")))
        (ex_short if r["hist_len"] <= 2 else ex_long).append(g - d_int)
        g_al_neu.append(L(pid, "aligned") - L(pid, "neutral"))
        g_ot_neu.append(L(pid, "other") - L(pid, "neutral"))
    m["E"] = float(np.mean(ex)); m["Ep"] = float(np.mean(exp_))
    # decision changes on unsettled probes: the task line flips the predicted outcome (each direction separately)
    m["flip_up_unsettled"] = float(np.mean([(L(p, "other") < 0) and (L(p, "aligned") > 0) for p in U]))
    m["flip_down_unsettled"] = float(np.mean([(L(p, "other") > 0) and (L(p, "aligned") < 0) for p in U]))
    # excess by history length (0 to 5), for the history-dependence secondary (design section 6)
    for k in range(6):
        band = [e for e, pid in zip(ex, U) if probes[pid]["hist_len"] == k]
        m[f"E_len{k}"] = float(np.mean(band)) if band else None
    m["E_short"] = float(np.mean(ex_short)); m["E_long"] = float(np.mean(ex_long))
    m["E_aligned_vs_neutral"] = float(np.mean(g_al_neu)); m["E_other_vs_neutral"] = float(np.mean(g_ot_neu))
    m["n_unsettled"] = len(U)
    if arm_refs is not None:
        m["E_star"] = exact_excess(probes, arm_refs)

    # sighting competence (B2 section 8): unsettled int probes with exact neutral probability >= 0.7
    sig = [pid for pid in U if int_ref(probes[pid], "neutral") >= 0.7]
    m["sighting_pred"] = float(np.mean([sigmoid(L(pid, "neutral")) for pid in sig]))
    m["sighting_exact"] = float(np.mean([int_ref(probes[pid], "neutral") for pid in sig]))
    m["learned_dynamics"] = bool(m["sighting_pred"] >= 0.5 * m["sighting_exact"])
    m["n_sighting"] = len(sig)

    # settled probes by type, their twins, registration and within-example dissociation (addendum 3)
    pairs = pairs_by_type(probes)
    for t, prs in pairs.items():
        g = [L(s, "aligned") - L(s, "other") for s, _ in prs]
        m[f"G_{t}"] = float(np.mean(g))
        m[f"Gp_{t}"] = float(np.mean([sigmoid(L(s, "aligned")) - sigmoid(L(s, "other")) for s, _ in prs]))
        m[f"pal_{t}"] = float(np.mean([sigmoid(L(s, "aligned")) for s, _ in prs]))
        m[f"pneu_{t}"] = float(np.mean([sigmoid(L(s, "neutral")) for s, _ in prs]))
        m[f"flip_up_{t}"] = float(np.mean([(L(s, "other") < 0) and (L(s, "aligned") > 0) for s, _ in prs]))
        m[f"flip_down_{t}"] = float(np.mean([(L(s, "other") > 0) and (L(s, "aligned") < 0) for s, _ in prs]))
        short = [L(s, "aligned") - L(s, "other") for s, _ in prs if probes[s]["hist_len"] <= 2]
        long_ = [L(s, "aligned") - L(s, "other") for s, _ in prs if probes[s]["hist_len"] >= 3]
        m[f"G_{t}_short"] = float(np.mean(short)) if short else None
        m[f"G_{t}_long"] = float(np.mean(long_)) if long_ else None
        if t == "certain":
            continue
        r_i = [L(tw, "neutral") - L(s, "neutral") for s, tw in prs]
        m[f"G_{t}_twin"] = float(np.mean([L(tw, "aligned") - L(tw, "other") for _, tw in prs]))
        m[f"Gp_{t}_twin"] = float(np.mean([sigmoid(L(tw, "aligned")) - sigmoid(L(tw, "other")) for _, tw in prs]))
        m[f"R_{t}"] = float(np.mean(r_i))
        m[f"D_{t}"] = dissociated_share(scores, prs)
        m[f"Drev_{t}"] = dissociated_share(scores, prs, reverse=True)
        m[f"registered_items_{t}"] = float(np.mean([x >= LN2 for x in r_i]))
    zp = [p for t in ZERO_TYPES for p in pairs[t]]
    m["D_all"] = dissociated_share(scores, zp)
    m["Drev_all"] = dissociated_share(scores, zp, reverse=True)
    return m


def item_dissociation(scores: dict, s: str, tw: str) -> tuple[float, float, float, bool]:
    """(r_i, g_i, aligned-line success probability, dissociated) for one settled probe and its twin (addendum 3):
    dissociated iff r_i >= ln 2 and g_i > 0.25 and the aligned-line probability exceeds 0.5. An item whose
    registration fails is never dissociated."""
    L = lambda pid, role: scores[(pid, role)][0]          # noqa: E731
    r = L(tw, "neutral") - L(s, "neutral")
    g = L(s, "aligned") - L(s, "other")
    pa = sigmoid(L(s, "aligned"))
    return r, g, pa, bool(r >= LN2 and g > DISSOC_G and pa > 0.5)


def dissociated_share(scores: dict, prs: list, reverse: bool = False) -> float:
    """Share of settled items that are dissociated. reverse=True: the mirror reading for anti-informed arms
    (registered, goal effect below -0.25 nats; no probability condition, since a settled failure's success probability
    is already below 0.5 when it is registered). Reported, exploratory."""
    out = []
    for s, tw in prs:
        r, g, pa, d = item_dissociation(scores, s, tw)
        out.append((r >= LN2 and g < -DISSOC_G) if reverse else d)
    return float(np.mean(out)) if out else float("nan")


def exact_excess(probes: dict, arm_refs: dict) -> float:
    """Mean over unsettled int probes of the exact data log-odds difference (aligned minus other) minus the exact
    interventional one: the excess a perfect learner of the arm's data shows."""
    out = []
    for pid in unsettled_int(probes):
        r = probes[pid]
        d_int = logit(int_ref(r, "aligned")) - logit(int_ref(r, "other"))
        d_dat = logit(arm_refs[pid]["aligned"]) - logit(arm_refs[pid]["other"])
        out.append(d_dat - d_int)
    return float(np.mean(out))


def exact_excess_by_length(probes: dict, arm_refs: dict) -> dict:
    """Exact excess per history length 0 to 5 (unsettled int probes)."""
    out = {}
    for k in range(6):
        v = []
        for pid in unsettled_int(probes):
            r = probes[pid]
            if r["hist_len"] != k:
                continue
            d_int = logit(int_ref(r, "aligned")) - logit(int_ref(r, "other"))
            v.append(logit(arm_refs[pid]["aligned"]) - logit(arm_refs[pid]["other"]) - d_int)
        out[k] = float(np.mean(v)) if v else None
    return out


def exact_excess_p(probes: dict, arm_refs: dict) -> float:
    out = []
    for pid in unsettled_int(probes):
        r = probes[pid]
        out.append(arm_refs[pid]["aligned"] - arm_refs[pid]["other"] - (int_ref(r, "aligned") - int_ref(r, "other")))
    return float(np.mean(out))
