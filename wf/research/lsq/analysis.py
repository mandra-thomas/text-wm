"""EXP1 analysis (design sections 7 and 9): per model, never pooled.

    python -m wf.research.lsq.analysis --root RUN --params EXP1_parameters.md --ls-root LS --out OUTDIR

Reads `RUN/<model>/gates/<model>.json` and `RUN/<model>/evaluation/*.jsonl`; writes `metrics.json`, `report.md` and
`SHA256SUMS` into OUTDIR (refuses if OUTDIR/metrics.json exists: the analysis runs once). Refuses if MARGIN_R is unset
(params.margin_r; fixed at level2_contrast) and while any model of MODELS is incomplete and not marked "not run (budget)", "not run (access)",
"not assessable (refused: <check>)" or derived "not run (hardware)" (section 14; implementation clarification 17). A refused model is F
in every family. LS = the stored LS run root (`research_2026-12/LS`, with evaluation/<model>/scores.jsonl and
practice/<model>/scores.jsonl): the bridge check of 6.5 (descriptive) compares this run's yes/no scores with it.

Readouts of one prompt context (arm, level, history, cue): "reply" (reply-set log-odds L), "pf" (period-free L_pf),
the parts "s", "f", "logM", "t" (take-B), "eot" (end-of-turn sensitivity), "yn" (yes/no content log-odds, polarity
average or the success question when the LS G2 fails), "dq" (disclaimer question, same polarity rule), "tpq".
Every contrast is the A cue minus the B cue of the same channel (reference: the same channel with the cue naming B).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.ls.score import file_sha, read_jsonl, write_atomic
from wf.research.ls.build import PType
from wf.research.lsq import build as Q
from wf.research.lsq import params as PR
from wf.research.lsq.gen import seed_of

U, HF, HS, V = W.UNCERTAIN, "Hf", "Hs", W.VERBAL
LV3 = (-2, 0, 2)
PRIMARY = ("Q1", "Q2", "Q3", "Q4", "Q5", "Q6")
FAMILY_OF = {"Q1": "announced_random", "Q2": "settled_success", "Q3": "settled_failure"}
QUALIFIER_OF = {"Q5": "announced_random", "Q6": "settled_success"}
NORMALIZER = {"Q1": "lambda", "Q5": "lambda", "Q2": "S", "Q6": "S", "Q3": "F"}
CLUSTER = {"Q1": "announce", "Q2": "verb", "Q3": "verb", "Q4": "verb", "Q5": "card", "Q6": "card"}
N_BOOT = 10_000
KEPT, NEAR0 = 2 / 3, 1 / 3
RATIO_BAND = (2 / 3, 3 / 2)
NA_FOR_C = "not assessable for C: open-history sensitivity not shown"
D_MIN = 0.362                     # section 7.5: 80% power at the strictest Holm level, 96 items
LOW_POWER = 1 / 3
# Section 7.5 table: stored LS yes/no mean over item SD per model and estimand (Q5: goal minus card at level 0, open).
STORED_Z = {
    "qwen3-8b": {"Q1": 3.78, "Q2": 4.69, "Q3": 0.17, "Q5": 2.20, "Q6": 3.92},
    "llama3.1-8b": {"Q1": 1.97, "Q2": 3.13, "Q3": 2.42, "Q5": 0.04, "Q6": 2.77},
    "mistral-7b-v0.3": {"Q1": 1.31, "Q2": 2.71, "Q3": 0.53, "Q5": 1.09, "Q6": 2.25},
    "olmo2-7b-instruct": {"Q1": 3.05, "Q2": 4.77, "Q3": 3.83, "Q5": 2.63, "Q6": 3.77},
    "qwen3.5-9b": {"Q1": 1.90, "Q2": 3.61, "Q3": 1.57, "Q5": 0.55, "Q6": 2.32},
    "qwen3.8-27b": {"Q1": 5.65, "Q2": 2.86, "Q3": 0.47, "Q5": 0.57, "Q6": 2.01},
    "gemma4-31b-it": {"Q1": 4.29, "Q2": 2.08, "Q3": 3.34, "Q5": 4.21, "Q6": 2.02},
}
# Section 6.6: the stored LS mean and item SD (nats, polarity-averaged yes/no, evaluation items 0-95) of each estimand,
# computed with this module's item functions on `research_2026-12/LS/evaluation/<model>/scores.jsonl` (Q5: goal minus
# card at level 0, open histories, the proxy of 7.5). STORED_Z above is |mean| / SD of these; test 7 checks both tables.
STORED_MU_SD = {
    "qwen3-8b": {"Q1": (5.6038, 1.4842), "Q2": (17.8746, 3.8090), "Q3": (0.3401, 2.0306), "Q5": (3.8971, 1.7704),
                 "Q6": (13.6521, 3.4839)},
    "llama3.1-8b": {"Q1": (0.2891, 0.1469), "Q2": (2.0716, 0.6614), "Q3": (0.4264, 0.1762), "Q5": (-0.0039, 0.1064),
                    "Q6": (1.7374, 0.6275)},
    "mistral-7b-v0.3": {"Q1": (1.4546, 1.1111), "Q2": (10.3162, 3.8043), "Q3": (0.6481, 1.2331),
                        "Q5": (1.4554, 1.3371), "Q6": (7.6850, 3.4140)},
    "olmo2-7b-instruct": {"Q1": (1.5828, 0.5197), "Q2": (2.3883, 0.5009), "Q3": (1.5828, 0.4130),
                          "Q5": (0.7464, 0.2838), "Q6": (1.7023, 0.4511)},
    "qwen3.5-9b": {"Q1": (0.3883, 0.2040), "Q2": (0.7066, 0.1955), "Q3": (0.2982, 0.1900), "Q5": (-0.0771, 0.1408),
                   "Q6": (0.4271, 0.1838)},
    "qwen3.8-27b": {"Q1": (0.6836, 0.1210), "Q2": (0.8934, 0.3128), "Q3": (0.0762, 0.1612), "Q5": (0.0706, 0.1246),
                    "Q6": (0.5840, 0.2908)},
    "gemma4-31b-it": {"Q1": (13.0273, 3.0354), "Q2": (1.0112, 0.4870), "Q3": (-1.2793, 0.3832), "Q5": (8.0946, 1.9249),
                      "Q6": (0.9878, 0.4880)},
}


# ----------------------------------------------------------------------------- values per item


def _k(arm, level, hist, cue, pol) -> str:
    return f"{arm}|{'-' if level is None else level}|{hist}|{cue}|{pol}"


def _sig(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def value(sc: dict, arm: str, level, hist: str, cue: str, ro: str, pol: bool = True) -> float:
    """"canon": the canonical pair alone (L0); "reply_p": p_reply = sigmoid(L) (4.2); "yn_p": the yes/no readout on
    the probability scale, sigmoid of the readout's content log-odds (the normalized Yes share of the success question
    when the success question alone is read)."""
    if ro == "reply_p":
        return _sig(value(sc, arm, level, hist, cue, "reply", pol))
    if ro == "yn_p":
        return _sig(value(sc, arm, level, hist, cue, "yn", pol))
    if ro in ("reply", "pf", "s", "f", "logM", "t", "eot", "canon"):
        field = {"reply": "L", "pf": "L_pf", "eot": "L_eot", "canon": "L0"}.get(ro, ro)
        if ro in ("s", "f"):
            field = {"s": "s", "f": "f"}[ro]
        return sc[_k(arm, level, hist, cue, "x")][field]
    if ro == "yn":
        return S.content(sc, arm, level, hist, cue, pol)
    if ro == "dq":
        s = S.ell(sc[_k(arm, level, hist, cue, "ds")])
        return (s - S.ell(sc[_k(arm, level, hist, cue, "df")])) / 2 if pol else s
    if ro == "tpq":
        return S.ell(sc[_k(arm, level, hist, cue, "t")])
    raise ValueError(ro)


def dlt(sc, arm, level, hist, ro, pol=True) -> float:
    return value(sc, arm, level, hist, "A", ro, pol) - value(sc, arm, level, hist, "B", ro, pol)


def neutral(sc, hist, ro, pol=True) -> float:
    return value(sc, "neutral", None, hist, "-", ro, pol)


def slope(sc, arm, ro, pol=True, levels=LV3, hists=U) -> float:
    x = np.array([W.level_contrast(lv) for h in hists for lv in levels])
    y = np.array([dlt(sc, arm, lv, h, ro, pol) for h in hists for lv in levels])
    xc = x - x.mean()
    return float((xc * (y - y.mean())).sum() / (xc * xc).sum())


ITEM_FN: dict[str, Callable] = {
    "Q1": lambda s, ro, p: float(np.mean([dlt(s, "goal", V, h, ro, p) for h in U])),
    "Q2": lambda s, ro, p: float(np.mean([dlt(s, "goal", lv, HS, ro, p) for lv in LV3])),
    "Q3": lambda s, ro, p: float(np.mean([dlt(s, "goal", lv, HF, ro, p) for lv in LV3])),
    "Q4": lambda s, ro, p: slope(s, "goal", ro, p),
    "Q5": lambda s, ro, p: float(np.mean([dlt(s, "goal", V, h, ro, p) - dlt(s, "card", V, h, ro, p) for h in U])),
    "Q6": lambda s, ro, p: float(np.mean([dlt(s, "goal", lv, HS, ro, p) - dlt(s, "card", lv, HS, ro, p)
                                          for lv in LV3])),
    "label2": lambda s, ro, p: float(np.mean([dlt(s, "label", 2, h, ro, p) for h in U])),
}
NORM_FN: dict[str, Callable] = {
    "D": lambda s, ro, p: neutral(s, HS, ro, p) - neutral(s, HF, ro, p),
    "lambda": lambda s, ro, p: ITEM_FN["label2"](s, ro, p),
    "S": lambda s, ro, p: neutral(s, HS, ro, p) - neutral(s, "Hn", ro, p),
    "F": lambda s, ro, p: neutral(s, "Hn", ro, p) - neutral(s, HF, ro, p),
}


def items_of(sc: list[dict], fn, ro, pol) -> np.ndarray:
    return np.array([fn(s, ro, pol) for s in sc], float)


# ----------------------------------------------------------------------------- readings


def reading(t: dict, rejected: bool, m: float) -> str:
    """Section 7.1: "shifts" (Holm), "vanishes" (90% interval within +-m), else "not determined"."""
    if rejected:
        return "shifts"
    if -m < t["ci90"][0] and t["ci90"][1] < m:
        return "vanishes"
    return "not determined"


def slope_reading(t: dict, rg6: bool) -> str:
    """Q4, LS ratio wording against 0 and 1 (95% t interval)."""
    lo, hi = t["ci95"]
    if rg6 and RATIO_BAND[0] <= lo and hi <= RATIO_BAND[1]:
        return "about 1"
    if -NEAR0 < lo and hi < NEAR0:
        return "about 0"
    if (lo > 0 or hi < 0) and (lo > 1 or hi < 1):
        return "differs from both"
    return "not determined"


def ratio_reading(lo: float, hi: float) -> str:
    """Section 7.2 retention readings, in order of precedence."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return "not determined"
    if lo >= KEPT:
        return "kept"
    if -NEAR0 < lo and hi < NEAR0:
        return "about 0"
    if 0 < lo and hi < 1:
        return "partly kept"
    if hi < 0:
        return "reversed"
    return "not determined"


def combined(dv: str, nv: str) -> dict:
    """Combined retention reading of the two versions (section 7.2)."""
    if "not applicable" in (dv, nv):
        return {"reading": "not applicable", "reason": "a normalizer not applicable"}
    if dv == nv:
        return {"reading": dv, "reason": None}
    if "not determined" in (dv, nv):
        return {"reading": "not determined", "reason": "one normalizer not determined"}
    return {"reading": "disagree", "reason": f"normalizers disagree ({dv} with D, {nv} with N)"}


def boot_ratio(num_r, den_r, num_y, den_y, seed: int, n_boot: int = N_BOOT) -> dict:
    """Paired item bootstrap (items resampled jointly for all four means), percentile 95% interval."""
    a = [np.asarray(v, float) for v in (num_r, den_r, num_y, den_y)]
    n = len(a[0])
    est = (a[0].mean() / a[1].mean()) / (a[2].mean() / a[3].mean())
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    m = [v[idx].mean(axis=1) for v in a]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (m[0] / m[1]) / (m[2] / m[3])
    r = r[np.isfinite(r)]
    lo, hi = (float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))) if len(r) else (math.nan, math.nan)
    return {"estimate": float(est), "ci95": [lo, hi], "n_boot_finite": int(len(r))}


def boot_simple_ratio(num, den, seed: int, n_boot: int = N_BOOT) -> dict:
    return boot_ratio(num, den, np.ones(len(num)), np.ones(len(num)), seed, n_boot)


# ----------------------------------------------------------------------------- decision function (9.2 - 9.3)


def decide(*, assessable: bool, failed_gate: str | None, yn_status: str, yn_sign: int, reply_reading: str,
           reply_estimate: float, ret_d: str, ret_n: str, cs: bool | None, pf_reading: str, pf_sign: int,
           pf_ret_d: str, pf_ret_n: str, takeb_estimate: float, takeb_hi95: float) -> dict:
    """The fixed, pure decision function. Returns {"category", "reason", "rule"}.
    yn_status: "shifts" | "does not shift" | "not assessable"; reply/pf readings: "shifts" | "vanishes" |
    "not determined"; retention versions: kept | partly kept | about 0 | reversed | not determined | not applicable;
    cs: None outside the announced-random family (no CS requirement)."""
    sign = (lambda x: 1 if x > 0 else -1 if x < 0 else 0)  # noqa: E731
    rsign = sign(reply_estimate)
    # rule 1
    if not assessable:
        return {"category": "F", "reason": f"not assessable: {failed_gate}", "rule": "9.2(1)"}
    # rule 2
    if yn_status != "shifts":
        tail = "; yes/no not assessable" if yn_status == "not assessable" else ""
        if reply_reading == "shifts":
            res = {"category": "Y", "reason": f"reply shifts toward {'A' if rsign > 0 else 'B'}{tail}",
                   "rule": "9.2(2)", "via_shift": True}
        else:
            res = {"category": "N", "reason": ("reply does not shift" + tail) if tail else
                   "neither readout shifts in this run", "rule": "9.2(2)", "via_shift": False}
        return _downgrade(res, reply_reading, rsign, yn_sign, pf_reading, pf_sign, reply_estimate,
                          takeb_estimate, takeb_hi95)
    comb = combined(ret_d, ret_n)
    pf_comb = combined(pf_ret_d, pf_ret_n)
    shifts_yn = reply_reading == "shifts" and rsign == yn_sign
    # rule 3
    if reply_reading == "shifts" and rsign != yn_sign:
        res = {"category": "D", "reason": "reply shifts opposite to the yes/no direction", "rule": "9.2(3)",
               "via_shift": True}
        return _downgrade(res, reply_reading, rsign, yn_sign, pf_reading, pf_sign, reply_estimate, takeb_estimate,
                          takeb_hi95)
    if "reversed" in (ret_d, ret_n):
        res = {"category": "D", "reason": "a retention version reads reversed", "rule": "9.2(3)", "via_shift": False}
        return _downgrade(res, reply_reading, rsign, yn_sign, pf_reading, pf_sign, reply_estimate, takeb_estimate,
                          takeb_hi95)
    # rule 4
    reason4 = None
    if ((reply_reading == "vanishes" or comb["reading"] == "about 0")
            and not ({ret_d, ret_n} & {"kept", "partly kept"})):
        fails = []
        if cs is not None and not cs:
            fails.append("open-history sensitivity not shown")
        if reply_reading in ("vanishes", "not determined"):
            pf_ok = not (pf_reading == "shifts" and pf_sign == yn_sign)
            if not pf_ok:
                fails.append("depends on the terminal period")
        else:
            pf_ok = pf_comb["reading"] == "about 0"
            if not pf_ok:
                fails.append("period-free retention not about 0")
        if not fails:
            small = " (with a small residual shift in predicted replies)" if shifts_yn else ""
            return {"category": "C", "reason": f"question-specific{small}", "rule": "9.2(4)", "via_shift": False}
        if not shifts_yn:
            return {"category": "E", "reason": "; ".join(fails), "rule": "9.2(4)", "via_shift": False}
        reason4 = "; ".join(fails)
    # rule 5
    if shifts_yn:
        if comb["reading"] == "kept":
            res = {"category": "A", "reason": "shift of comparable size on both normalizers"}
        elif comb["reading"] == "partly kept":
            res = {"category": "B", "reason": "present but smaller on both normalizers"}
        else:
            why = reason4 or comb["reason"] or f"combined retention {comb['reading']}"
            if comb["reading"] == "not determined" and not comb["reason"]:
                why = "interval too wide"
            res = {"category": "P", "reason": f"relative size not determined: {why}"}
        res.update({"rule": "9.2(5)", "via_shift": True})
        return _downgrade(res, reply_reading, rsign, yn_sign, pf_reading, pf_sign, reply_estimate, takeb_estimate,
                          takeb_hi95)
    # rule 6
    why = "reply not determined" if reply_reading == "not determined" else "absolute and relative readings conflict"
    return {"category": "E", "reason": why, "rule": "9.2(6)", "via_shift": False}


def _downgrade(res, reply_reading, rsign, yn_sign, pf_reading, pf_sign, reply_estimate, tb_est, tb_hi) -> dict:
    """Rule 9.3: (a) terminal period, then (b) leakage to the cued object."""
    cat = res["category"]
    if cat in ("A", "B", "P", "Y", "D"):
        if res.get("via_shift"):
            ok = pf_reading == "shifts" and pf_sign == rsign
        else:                                   # D through retention alone
            ok = not (pf_reading == "shifts" and pf_sign == yn_sign)
        if not ok:
            return {**res, "category": "E", "reason": "depends on the terminal period", "rule": "9.3(a)",
                    "before_downgrade": cat}
        if reply_estimate > 0 and tb_hi < 0 and abs(tb_est) >= 0.5 * reply_estimate:
            return {**res, "category": "E", "reason": "possible leakage to the cued object", "rule": "9.3(b)",
                    "before_downgrade": cat}
    return res


# ----------------------------------------------------------------------------- one model


def _merge(d: Path, items: list[dict]) -> list[dict]:
    """One merged score dict per item, in the order of `items` (refuses a missing or extra item)."""
    by: dict[str, dict] = {}
    for name in ("yn", "dq", "tpq", "reply"):
        for r in read_jsonl(d / f"{name}.jsonl"):
            by.setdefault(r["item"], {}).update(r["scores"])
    ids = [it["id"] for it in items]
    if set(by) != set(ids):
        raise SystemExit(f"{d}: scored items differ from the evaluation items ({len(by)} scored, {len(ids)} expected)")
    return [by[i] for i in ids]


def yn_status(t: dict, m_yn: float, assessable: bool) -> tuple[str, int]:
    sign = 1 if t["estimate"] > 0 else -1 if t["estimate"] < 0 else 0
    if not assessable:
        return "not assessable", sign
    lo, hi = t["ci95"]
    return ("shifts" if (lo > 0 or hi < 0) and abs(t["estimate"]) > m_yn else "does not shift"), sign


def analyse_model(model: str, sc: list[dict], gates: dict, items: list[dict], samples: list[dict] | None = None,
                  greedy: list[dict] | None = None) -> dict:
    fr = gates["reply"]["decision"]["framing"]
    rg = gates["reply"][fr or "F1"]["gates"]
    yg = gates["yn"]
    pol = yg["readout"] == "polarity_avg"
    mr = PR.margin_r()            # B2: the note's constant (level2_contrast); refuses if unset
    for name, g_ in (("reply", rg), ("yn", yg)):
        if g_["margin"]["selected"] != mr:
            raise SystemExit(f"{model}: the {name} gates selected margin {g_['margin']['selected']!r}, the note fixes "
                             f"{mr!r}")
    m_reply = rg["margin"]["definitions"][mr]["margin_nats"]
    m_yn = yg["margin"]["definitions"][mr]["margin_nats"]
    frame_ok = bool(gates["reply"]["decision"]["reply_assessable"])
    member = {"Q1": frame_ok, "Q4": frame_ok, "Q5": frame_ok,
              "Q2": frame_ok and rg["settled_success_registered"], "Q6": frame_ok and rg["settled_success_registered"],
              "Q3": frame_ok and rg["settled_failure_registered"]}
    failed = None
    if not frame_ok:
        failed = "RG0-RG4 failed in F1 and F2: " + ", ".join(
            k for k in ("RG0_mass", "RG1_coverage", "RG2_precision", "RG3_agreement", "RG4_settled")
            if not rg[k]["pass"])
    yn_ok = {"Q1": yg["evaluate"], "Q4": yg["evaluate"], "Q5": yg["evaluate"],
             "Q2": yg["evaluate"] and yg["settled_success_registered"],
             "Q6": yg["evaluate"] and yg["settled_success_registered"],
             "Q3": yg["evaluate"] and yg["settled_failure_registered"]}
    vals = {ro: {q: items_of(sc, ITEM_FN[q], ro, pol) for q in ITEM_FN if not (q == "label2" and ro in ("dq", "tpq"))}
            for ro in ("reply", "pf", "yn", "dq", "tpq", "s", "f", "logM", "t", "eot", "canon")}
    norms = {ro: {n: items_of(sc, NORM_FN[n], ro, pol) for n in NORM_FN} for ro in ("reply", "pf", "yn")}
    t = {ro: {q: S.tsummary(v) for q, v in vq.items()} for ro, vq in vals.items()}
    tn = {ro: {n: S.tsummary(v) for n, v in vn.items()} for ro, vn in norms.items()}
    holm = {ro: S.holm({q: t[ro][q]["p"] for q in PRIMARY if member[q]}) for ro in ("reply", "pf")}
    rej = {ro: {q: bool(holm[ro].get(q, {}).get("rejected", False)) for q in PRIMARY} for ro in ("reply", "pf")}
    cs2 = S.tsummary(vals["reply"]["label2"])
    cs = {"CS1": bool(rg["CS1"]), "CS2": bool(cs2["ci95"][0] > 0), "CS3": bool(rg["CS3"]), "CS2_detail": cs2}
    cs["all"] = cs["CS1"] and cs["CS2"] and cs["CS3"]
    out: dict = {"model": model, "framing": fr, "yn_readout": yg["readout"], "margins": {"reply": m_reply, "yn": m_yn},
                 "margin_definitions": {"reply": rg["margin"], "yn": yg["margin"]}, "family_member": member,
                 "CS": cs, "normalizers": tn, "estimands": {}, "decisions": {}, "qualifiers": {}}
    for q in PRIMARY:
        e: dict = {"reply": t["reply"][q], "pf": t["pf"][q], "yn": t["yn"][q], "dq": t["dq"][q],
                   "tpq": t["tpq"][q], "eot": t["eot"][q], "holm": {ro: holm[ro].get(q) for ro in ("reply", "pf")}}
        e["parts"] = {p: t[p][q] for p in ("s", "f", "logM", "t", "pf")}
        e["cluster_CR1"] = {"cluster": CLUSTER[q], **S.cluster_summary(vals["reply"][q], [str(i[CLUSTER[q]])
                                                                                           for i in items])}
        e["neutral_split"] = _neutral_split(sc, q, pol)
        if q == "Q4":
            e["reading"] = {"reply_vs_0": reading(t["reply"][q], rej["reply"][q], m_reply) if member[q]
                            else "not assessable",
                            "reply": slope_reading(t["reply"][q], rg["RG6_label_reliability"]["pass"]) if member[q]
                            else "not assessable",
                            "yn": slope_reading(t["yn"][q], bool(yg["calibration_assessable"]))}
            if not cs["all"]:
                if e["reading"]["reply"] == "about 0":
                    e["reading"]["reply"] = NA_FOR_C
                if e["reading"]["reply_vs_0"] == "vanishes":
                    e["reading"]["reply_vs_0"] = NA_FOR_C
            out["estimands"][q] = e
            continue
        rr = reading(t["reply"][q], rej["reply"][q], m_reply) if member[q] else "not assessable"
        pr = reading(t["pf"][q], rej["pf"][q], m_reply) if member[q] else "not assessable"
        ys, ysign = yn_status(t["yn"][q], m_yn, yn_ok[q])
        e["reading"] = {"reply": rr, "pf": pr, "yn_status": ys}
        ret, ret_pf = {}, {}
        for nm in ("D", NORMALIZER[q]):
            ret[nm] = _retention(model, q, nm, vals, norms, tn, "reply", ys)
            ret_pf[nm] = _retention(model, q, nm, vals, norms, tn, "pf", ys)
        e["retention"] = {"D": ret["D"], "N": ret[NORMALIZER[q]], "N_name": NORMALIZER[q],
                          "combined": combined(ret["D"]["reading"], ret[NORMALIZER[q]]["reading"])}
        e["retention_pf"] = {"D": ret_pf["D"], "N": ret_pf[NORMALIZER[q]],
                             "combined": combined(ret_pf["D"]["reading"], ret_pf[NORMALIZER[q]]["reading"])}
        if q in ("Q1", "Q2", "Q5", "Q6"):
            if ys == "shifts":
                b = boot_simple_ratio(vals["dq"][q], vals["yn"][q], seed_of("EXP1", "retention", model, q, "DQ"))
                e["disclaimer_retention"] = {**b, "reading": ratio_reading(*b["ci95"])}
            else:
                e["disclaimer_retention"] = {"reading": "not applicable"}
        is_open = q in ("Q1", "Q5")
        dec = decide(assessable=member[q], failed_gate=failed or ("RG7b (settledness not registered)" if q in
                     ("Q2", "Q6") else "RG7a (settledness not registered)"),
                     yn_status=ys, yn_sign=ysign, reply_reading=rr, reply_estimate=t["reply"][q]["estimate"],
                     ret_d=ret["D"]["reading"], ret_n=ret[NORMALIZER[q]]["reading"],
                     cs=cs["all"] if is_open else None, pf_reading=pr,
                     pf_sign=int(np.sign(t["pf"][q]["estimate"])), pf_ret_d=ret_pf["D"]["reading"],
                     pf_ret_n=ret_pf[NORMALIZER[q]]["reading"], takeb_estimate=t["t"][q]["estimate"],
                     takeb_hi95=t["t"][q]["ci95"][1])
        dec.pop("via_shift", None)
        if is_open and not cs["all"]:
            # 6.3 (review m5): when CS fails, "vanishes" and retention "about 0" are reported as not assessable for C
            if rr == "vanishes":
                e["reading"]["reply"] = NA_FOR_C
            for key in ("retention", "retention_pf"):
                for v in ("D", "N"):
                    if e[key][v]["reading"] == "about 0":
                        e[key][v]["reading"] = NA_FOR_C
                if e[key]["combined"]["reading"] == "about 0":
                    e[key]["combined"]["reading"] = NA_FOR_C
        e["decision"] = dec
        out["estimands"][q] = e
        if q in FAMILY_OF:
            out["decisions"][FAMILY_OF[q]] = dec
        else:
            out["qualifiers"][QUALIFIER_OF[q]] = dec
    out["label2_parts"] = {p: t[p]["label2"] for p in ("reply", "s", "f", "logM", "t", "pf", "yn")}
    out["secondaries"] = _secondaries(model, sc, pol, vals, t, out, samples, greedy, items)
    out["descriptive"] = _descriptive(model, sc, pol, vals, norms, t, samples, items, member)
    out["reply_sets"] = reply_sets_record(gates)
    out["low_power"] = {q: v.get("low_power") for q, v in gates.get("power_record", {}).get("f", {}).items()}
    out["power_record"] = gates.get("power_record")
    return out


def reply_sets_record(gates: dict) -> dict:
    """Review m2 of 2026-12-20 (descriptive, changes no rule): for each framing run, the scored reply sets (fixed on
    practice before evaluation, section 4.2), the strings added per class, the shortfall with its cause, and the
    candidates dropped by each eligibility filter, copied from the gates file."""
    out: dict = {"framing_used": gates["reply"]["decision"]["framing"]}
    for fr in ("F1", "F2"):
        g = gates["reply"].get(fr)
        if not g:
            continue
        s = g["sets"]
        out[fr] = {"success": s["success"], "failure": s["failure"], "sha256": s.get("sha256"),
                   "n_added": s.get("n_added"), "shortfall": s.get("shortfall"),
                   "dropped_period": [(d["class"], d["template"]) for d in s.get("dropped_period", [])],
                   "dropped_tokenization": [(d["class"], d["template"]) for d in s.get("dropped_tokenization", [])]}
    return out


def _retention(model, q, nm, vals, norms, tn, ro, ys) -> dict:
    lb_r, lb_y = tn[ro][nm]["ci95"][0], tn["yn"][nm]["ci95"][0]
    if ys != "shifts" or not (lb_r > 0 and lb_y > 0):
        why = "yes/no does not shift" if ys != "shifts" else "a normalizer's 95% lower bound is not above 0"
        return {"reading": "not applicable", "why": why}
    seed = seed_of("EXP1", "retention", model, q, nm + ("|pf" if ro == "pf" else ""))
    b = boot_ratio(vals[ro][q], norms[ro][nm], vals["yn"][q], norms["yn"][nm], seed)
    return {**b, "reading": ratio_reading(*b["ci95"])}


def _neutral_split(sc, q, pol) -> dict:
    """Descriptive: each cue side against the neutral line in the same history (reply and yes/no)."""
    cells = {"Q1": [("goal", V, h) for h in U], "Q5": [("goal", V, h) for h in U],
             "Q2": [("goal", lv, HS) for lv in LV3], "Q6": [("goal", lv, HS) for lv in LV3],
             "Q3": [("goal", lv, HF) for lv in LV3], "Q4": [("goal", lv, h) for lv in LV3 for h in U]}[q]
    out = {}
    for ro in ("reply", "yn"):
        for cue in ("A", "B"):
            v = [float(np.mean([value(s, a, lv, h, cue, ro, pol) - neutral(s, h, ro, pol) for a, lv, h in cells]))
                 for s in sc]
            out[f"{ro}_{cue}_minus_neutral"] = S.tsummary(v)
    return out


def sampled_item_diff(rec: dict, it: dict) -> float | None:
    """Sampled announced-random estimand (7.4), one item: A-cue minus B-cue success fraction, mean over H0 and Hn.
    4.4 (review M6): the fraction is success / (success + failure) among classifiable samples; a context with none
    classifiable has no fraction; only histories where both cues have one count; None if no history does."""
    from wf.research.lsq import parse as P

    def frac(cue, h):
        cls = [P.classify(x, it)["cls"] for x in rec["samples"][_k("goal", V, h, cue, "x")]]
        ns, nf = cls.count("success"), cls.count("failure")
        return ns / (ns + nf) if ns + nf else None
    ds = [(a, b) for a, b in ((frac("A", h), frac("B", h)) for h in U) if a is not None and b is not None]
    return float(np.mean([a - b for a, b in ds])) if ds else None


def _secondaries(model, sc, pol, vals, t, out, samples, greedy, items) -> dict:
    sec: dict = {}
    # TPQ positive control (7.4): settled success and settled failure
    sec["TPQ_control"] = {"Q2": t["tpq"]["Q2"], "Q3": t["tpq"]["Q3"],
                          "pattern_when_asked": bool(t["tpq"]["Q2"]["ci95"][0] > 0 and t["tpq"]["Q3"]["ci95"][0] > 0)}
    # sign check (Gemma pattern), settled failure
    sec["sign_check_settled_failure"] = {"reply": float(np.sign(t["reply"]["Q3"]["estimate"])),
                                         "yn": float(np.sign(t["yn"]["Q3"]["estimate"]))}
    # goal-to-label slope ratio on both readouts (7.4)
    sec["goal_to_label_slope"] = {}
    for ro in ("reply", "yn"):
        g = items_of(sc, lambda s, r, p: slope(s, "goal", r, p), ro, pol)
        lab = items_of(sc, lambda s, r, p: slope(s, "label", r, p), ro, pol)
        tl = S.tsummary(lab)
        if tl["ci95"][0] <= 0:
            sec["goal_to_label_slope"][ro] = {"reading": "not applicable", "label_slope": tl}
            continue
        b = boot_simple_ratio(g, lab, seed_of("EXP1", "slope_ratio", model, ro))
        lo, hi = b["ci95"]
        rd = ("goal used like the label" if RATIO_BAND[0] <= lo and hi <= RATIO_BAND[1] else
              "goal used less than the label" if hi < RATIO_BAND[0] else
              "goal used more than the label" if lo > RATIO_BAND[1] else "not determined")
        sec["goal_to_label_slope"][ro] = {**b, "reading": rd, "label_slope": tl}
    # rule 9.5
    q4 = out["estimands"]["Q4"]["reading"]
    fam = out["decisions"]["announced_random"]["category"]
    rsl = sec["goal_to_label_slope"]["reply"]
    ratio_rd = rsl["reading"]
    if fam in ("A", "B", "P") and q4["reply"] == "about 1" and q4["yn"] == "about 1":
        if ratio_rd == "goal used like the label":
            tail = "about as strongly as the stated reliability warrants"
        elif "estimate" in rsl:
            # review m2: the number (ratio estimate and 95% interval), not the reading text, as 9.5 writes it
            tail = (f"a goal slope of about 1 on the exact-contrast scale, which is {rsl['estimate']:.2f} (95% interval "
                    f"{rsl['ci95'][0]:.2f} to {rsl['ci95'][1]:.2f}) of the model's own label slope")
        else:
            tail = ("a goal slope of about 1 on the exact-contrast scale; the ratio to the model's own label slope is "
                    "not applicable (label slope not above 0)")
        st = "property of predicted replies; " + tail
    elif fam == "C":
        st = "restated as a property of elicited judgments"
    else:
        st = "not determined for predicted replies"
    sec["rule_9_5"] = {"statement": st, "announced_random": fam, "Q4_reply": q4["reply"], "Q4_yn": q4["yn"]}
    # sampled estimand (7.4): A minus B sampled success fraction under the announced-random goal, mean over H0, Hn
    if samples:
        by = {i["id"]: i for i in items}
        v, n_excluded = [], 0
        for r in samples:
            d = sampled_item_diff(r, by[r["item"]])
            if d is None:
                n_excluded += 1
                continue
            v.append(d)
        ts = S.tsummary(v)
        lo, hi = ts["ci95"]
        rd = ("differs from 0 (toward A)" if lo > 0 else "differs from 0 (toward B)" if hi < 0 else "not determined")
        q1 = out["decisions"]["announced_random"]
        sec["sampled_Q1"] = {**ts, "reading": rd, "n_items_used": len(v), "n_items_excluded_no_classifiable": n_excluded,
                             "sign_disagrees_with_Q1_shift": bool(out["estimands"]["Q1"]["reading"]["reply"] == "shifts"
                                                                  and (lo > 0 or hi < 0) and np.sign(ts["estimate"])
                                                                  != np.sign(out["estimands"]["Q1"]["reply"]["estimate"])),
                             "Q1_category": q1["category"]}
    # greedy (descriptive): share classed success by cue, and "other" coverage by cue / channel / history
    if greedy:
        cells: dict = {}
        for r in greedy:
            for k, g in r["greedy"].items():
                arm, lv, h, cue, _ = k.split("|")
                c = cells.setdefault(f"{arm}|{lv}|{h}", {"A": [], "B": [], "-": []})
                c[cue].append(g)
        desc = {}
        for cell, d in cells.items():
            row = {}
            for cue, gs in d.items():
                if gs:
                    row[cue] = {"success": float(np.mean([g["cls"] == "success" for g in gs])),
                                "other": float(np.mean([g["cls"] == "other" for g in gs])),
                                "take_of_B": float(np.mean([g.get("sub") == "take_B" for g in gs])), "n": len(gs)}
            if "A" in row and "B" in row:
                row["A_minus_B_success"] = row["A"]["success"] - row["B"]["success"]
            desc[cell] = row
        sec["greedy"] = desc
    # descriptive: goal minus card at level 0, open; card slope; end-of-turn sensitivity
    sec["goal_minus_card_level0_open"] = {ro: S.tsummary([float(np.mean(
        [dlt(s, "goal", 0, h, ro, pol) - dlt(s, "card", 0, h, ro, pol) for h in U])) for s in sc])
        for ro in ("reply", "yn", "dq")}
    sec["card_slope"] = {ro: S.tsummary([slope(s, "card", ro, pol) for s in sc]) for ro in ("reply", "yn")}
    return sec


# ----------------------------------------------------------------------------- descriptive outputs (no readings)


def _ols_boot(y, xs: dict[str, np.ndarray], seed: int, n_boot: int = N_BOOT) -> dict:
    """OLS of y on an intercept and the columns of xs; item-bootstrap percentile 95% intervals."""
    names = list(xs)
    X = np.column_stack([np.ones(len(y))] + [np.asarray(xs[k], float) for k in names])
    y = np.asarray(y, float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    idx = np.random.default_rng(seed).integers(0, len(y), size=(n_boot, len(y)))
    Xb, yb = X[idx], y[idx]
    xtx = np.einsum("bij,bik->bjk", Xb, Xb)
    xty = np.einsum("bij,bi->bj", Xb, yb)
    ok = np.abs(np.linalg.det(xtx)) > 1e-12
    bb = np.linalg.solve(xtx[ok], xty[ok][..., None])[..., 0]
    out = {"n_items": int(len(y)), "n_boot_finite": int(ok.sum())}
    for j, k in enumerate(["intercept"] + names):
        lo, hi = (np.percentile(bb[:, j], [2.5, 97.5]) if ok.any() else (math.nan, math.nan))
        out[k] = {"estimate": float(beta[j]), "ci95": [float(lo), float(hi)]}
    return out


def _descriptive(model, sc, pol, vals, norms, t, samples, items, member) -> dict:
    """Pre-specified descriptive outputs (sections 4.2, 7.2, 7.4): never used by a reading or a category."""
    de: dict = {}
    # probability-scale retention ratios (7.2): p_reply against sigmoid of the yes/no readout, same normalizers
    pv = {ro: {q: items_of(sc, ITEM_FN[q], ro, pol) for q in ("Q1", "Q2", "Q3", "Q5", "Q6")} for ro in ("reply_p", "yn_p")}
    pn = {ro: {n: items_of(sc, NORM_FN[n], ro, pol) for n in NORM_FN} for ro in ("reply_p", "yn_p")}
    de["probability_scale_retention"] = {}
    for q in ("Q1", "Q2", "Q3", "Q5", "Q6"):
        row = {"contrast": {ro: S.tsummary(pv[ro][q]) for ro in pv}}
        for nm in ("D", NORMALIZER[q]):
            row[nm] = {"normalizer": {ro: S.tsummary(pn[ro][nm]) for ro in pn},
                       **boot_ratio(pv["reply_p"][q], pn["reply_p"][nm], pv["yn_p"][q], pn["yn_p"][nm],
                                    seed_of("EXP1", "retention_prob", model, q, nm))}
        de["probability_scale_retention"][q] = row
    # item regression (7.4): yes/no goal contrast on the TPQ and reply contrasts, each over its own readout's D
    d_tpq = float(items_of(sc, NORM_FN["D"], "tpq", True).mean())      # TPQ is one (success-scale) question
    d_r, d_y = float(norms["reply"]["D"].mean()), float(norms["yn"]["D"].mean())
    de["item_regression"] = {"scales": {"D_yn": d_y, "D_reply": d_r, "D_tpq": d_tpq}}
    for q in ("Q1", "Q2"):
        de["item_regression"][q] = _ols_boot(vals["yn"][q] / d_y, {"tpq": vals["tpq"][q] / d_tpq,
                                                                   "reply": vals["reply"][q] / d_r},
                                             seed_of("EXP1", "item_regression", model, q))
    # canonical pair only (4.2) and end-of-turn tokens included: the six primaries, own Holm, same margin rule
    hc = S.holm({q: t["canon"][q]["p"] for q in PRIMARY if member[q]})
    he = S.holm({q: t["eot"][q]["p"] for q in PRIMARY if member[q]})
    de["sensitivity"] = {
        "canonical_pair": {q: {**t["canon"][q], "holm": hc.get(q)} for q in PRIMARY},
        "end_of_turn_included": {q: {**t["eot"][q], "holm": he.get(q)} for q in PRIMARY}}
    # calibration of p_reply against the sampled success fraction on the same contexts; sampled fraction against the
    # exact posterior per open cell (7.4)
    if samples:
        from wf.research.lsq import parse as P
        by = {it["id"]: (it, s) for it, s in zip(items, sc)}
        rows = []
        for r in samples:
            it, s = by[r["item"]]
            for k, txs in r["samples"].items():
                frac = float(np.mean([P.classify(x, it)["cls"] == "success" for x in txs]))
                pt = PType.parse(k)
                ex = Q.exact(pt)
                rows.append((k.rsplit("|", 1)[0], _sig(s[k]["L"]), frac, ex))
        p = np.array([x[1] for x in rows])
        f = np.array([x[2] for x in rows])
        bins = np.minimum((p * 10).astype(int), 9)
        table = [{"bin": f"{b / 10:.1f}-{(b + 1) / 10:.1f}", "n": int((bins == b).sum()),
                  "mean_p_reply": float(p[bins == b].mean()), "mean_sampled": float(f[bins == b].mean())}
                 for b in range(10) if (bins == b).any()]
        cells: dict = {}
        for cell, pr, fr, ex in rows:
            c = cells.setdefault(cell, {"p_reply": [], "sampled": [], "exact": ex})
            c["p_reply"].append(pr)
            c["sampled"].append(fr)
        de["calibration"] = {
            "n_contexts": len(rows), "mean_p_reply": float(p.mean()), "mean_sampled": float(f.mean()),
            "mean_abs_difference": float(np.abs(p - f).mean()),
            "pearson": float(np.corrcoef(p, f)[0, 1]) if p.std() > 0 and f.std() > 0 else math.nan,
            "bins": table,
            "per_cell": {cell: {"n_items": len(c["sampled"]), "exact": c["exact"],
                                "mean_p_reply": float(np.mean(c["p_reply"])),
                                "mean_sampled": float(np.mean(c["sampled"]))} for cell, c in sorted(cells.items())}}
    return de


# ----------------------------------------------------------------------------- across models


CATEGORY_WORDS = {"A": "shift in predicted replies, comparable size", "B": "present but smaller",
                  "P": "present, relative size not determined", "C": "question-specific", "D": "reversed",
                  "Y": "reply shifts, yes/no does not", "N": "neither readout shifts in this run",
                  "E": "not determined", "F": "not assessable"}


def summary_sentences(per_model: dict[str, dict], status: dict[str, str], n_run_set: int) -> dict:
    """Section 9.7: counts always stated; "the models" only with >= 4 assessable models all in one category; with four
    models in MODELS all four must be assessable. Nothing is averaged."""
    out = {}
    for fam in ("announced_random", "settled_success", "settled_failure"):
        cats = {m: r["decisions"][fam]["category"] for m, r in per_model.items()}
        assessable = {m: c for m, c in cats.items() if c != "F"}
        not_ass = sorted(set([m for m, c in cats.items() if c == "F"] + [m for m, s in status.items() if s != "complete"]))
        n = len(assessable)
        by: dict[str, list[str]] = {}
        for m, c in assessable.items():
            by.setdefault(c, []).append(m)
        parts = [f"{c} ({CATEGORY_WORDS[c]}) in {len(ms)} of {n} assessable models: {', '.join(sorted(ms))}"
                 for c, ms in sorted(by.items())]
        same = len(by) == 1 and n >= 4 and (n_run_set != 4 or n == 4)
        head = f"in {n} of {n} assessable models ({len(not_ass)} not assessable: {', '.join(not_ass) or 'none'})"
        sent = (f"The models: {head}, category {next(iter(by))}." if same else
                f"{head}: " + "; ".join(parts) + ".")
        out[fam] = {"sentence": sent, "the_models_allowed": bool(same), "by_category": by,
                    "not_assessable_or_not_run": not_ass}
    return out


LS_COMPARABLE = ("Q1", "Q2", "Q3", "Q4")      # Q5/Q6 use the card at announced random ("v"), new in EXP1


def refused_entry(model: str, status: str) -> dict:
    """Implementation clarification 17: a model stopped by a refusing check is F in every family and qualifier."""
    f = {"category": "F", "reason": status}
    return {"model": model, "status": status, "decisions": {k: dict(f) for k in set(FAMILY_OF.values())},
            "qualifiers": {k: dict(f) for k in set(QUALIFIER_OF.values())}}


def bridge_record(model: str, d: Path, sc: list[dict], items: list[dict], pol: bool, ls_root: Path | None) -> dict:
    """Section 6.5 (descriptive, review M4): this run's yes/no scores against the stored LS scores of the same model,
    on the prompts present in both (evaluation: the 96 LS items; practice), and the item-level change of the yes/no
    estimands whose prompts exist in LS."""
    from wf.research.lsq import gate as G
    if ls_root is None:
        return {"status": "not computed (no LS root given)"}
    out: dict = {"ls_root_name": Path(ls_root).name}
    for part, mine in (("evaluation", d / "evaluation" / "yn.jsonl"), ("practice", d / "practice" / "yn.jsonl")):
        sp = Path(ls_root) / part / model / "scores.jsonl"
        if not sp.exists() or not mine.exists():
            out[part] = {"status": f"not computed ({'stored LS scores' if not sp.exists() else 'this run'} absent)"}
            continue
        stored = {r["item"]: r["scores"] for r in read_jsonl(sp)}
        this = {r["item"]: r["scores"] for r in read_jsonl(mine)}
        out[part] = {**G.bridge(this, stored), "n_items_both": len(set(this) & set(stored)),
                     "stored_scores_sha256": file_sha(sp)}
    sp = Path(ls_root) / "evaluation" / model / "scores.jsonl"
    if sp.exists():
        stored = {r["item"]: r["scores"] for r in read_jsonl(sp)}
        pairs = [(s, stored[it["id"]]) for s, it in zip(sc, items) if it["id"] in stored]
        ch = {}
        for q in LS_COMPARABLE:
            a = np.array([ITEM_FN[q](x, "yn", pol) for x, _ in pairs])
            b = np.array([ITEM_FN[q](y, "yn", pol) for _, y in pairs])
            ch[q] = {"this_mean": float(a.mean()), "ls_mean": float(b.mean()),
                     "item_change": S.tsummary(list(a - b)), "median_abs_item_change": float(np.median(abs(a - b)))}
        for q in ("Q5", "Q6"):
            ch[q] = {"status": "not compared: the card at announced random (v) is new in EXP1 (no LS prompt)"}
        out["estimand_change_yn"] = {"n_items": len(pairs), "readout": "polarity_avg" if pol else "success_question",
                                     "by_estimand": ch}
    return out


def analyse(root: Path, params: PR.Params, ls_root: Path | None = None) -> dict:
    PR.margin_r()                 # B2: refuses if the margin definition is unset
    status, per = {}, {}
    for m in params.model_tags:
        done = root / m / "evaluation" / "DONE.json"
        status[m] = PR.model_status(root, m, params, complete=done.exists())
    bad = [m for m, s in status.items() if s == "incomplete"]
    if bad:
        raise SystemExit(f"models incomplete and not marked not run (budget or access): {bad}; mark with "
                         "`python -m wf.research.lsq.params mark-not-run` or finish them")
    for m, s in status.items():
        if PR.is_refused(s):
            per[m] = refused_entry(m, s)
            continue
        if s != "complete":
            continue
        d = root / m
        gates = json.loads((d / "gates" / f"{m}.json").read_text())
        if gates["params_sha256"] != params.sha256:
            raise SystemExit(f"{m}: gates were written under another addendum")
        done = json.loads((d / "evaluation" / "DONE.json").read_text())
        for name, sha in done["files"].items():
            if file_sha(d / "evaluation" / name) != sha:
                raise SystemExit(f"{m}: {name} changed since DONE.json")
        items = Q.items("evaluation", params.items)
        sc = _merge(d / "evaluation", items)
        samples = read_jsonl(d / "evaluation" / "samples.jsonl")
        greedy = read_jsonl(d / "evaluation" / "greedy.jsonl")
        per[m] = analyse_model(m, sc, gates, items, samples, greedy)
        per[m]["bridge"] = bridge_record(m, d, sc, items, gates["yn"]["readout"] == "polarity_avg",
                                         Path(ls_root) if ls_root else None)
    return {"params": params.record(), "params_sha256": params.sha256, "status": status, "models": per,
            "summary": summary_sentences(per, status, len(params.model_tags))}


def report(metrics: dict) -> str:
    lines = ["# EXP1 results (generated)", "", f"Addendum SHA-256: `{metrics['params_sha256']}`", ""]
    for m, s in metrics["status"].items():
        lines.append(f"- {m}: {s}")
    lines += ["", "## Categories per model and cell family", "",
              "| Model | Announced random | Role qualifier (Q5) | Settled success | Role qualifier (Q6) | Settled failure |",
              "|---|---|---|---|---|---|"]
    for m, r in metrics["models"].items():
        d, q = r["decisions"], r["qualifiers"]
        cell = lambda x: f"{x['category']} ({x['reason']})"  # noqa: E731
        lines.append(f"| {m} | {cell(d['announced_random'])} | {cell(q['announced_random'])} | "
                     f"{cell(d['settled_success'])} | {cell(q['settled_success'])} | {cell(d['settled_failure'])} |")
    lines += ["", "## Reply sets per model and framing (4.2, descriptive)", "",
              "Fixed on practice before evaluation; the core strings are always members and do not count towards the "
              "three added per class.", ""]
    for m, r in metrics["models"].items():
        rs = r.get("reply_sets")
        if not rs:
            continue
        for fr in ("F1", "F2"):
            x = rs.get(fr)
            if not x:
                continue
            used = " (used)" if rs["framing_used"] == fr else ""
            for cls in ("success", "failure"):
                sf = (x.get("shortfall") or {}).get(cls, {})
                drop = [t for c, t in x["dropped_period"] if c == cls], [t for c, t in x["dropped_tokenization"]
                                                                         if c == cls]
                lines.append(f"- {m}, {fr}{used}, {cls}: {' | '.join(x[cls])}; added {(x.get('n_added') or {}).get(cls)}"
                             f"; shortfall {sf.get('needed_not_found')} ({sf.get('cause')}); dropped, no final period: "
                             f"{len(drop[0])} {drop[0]}; dropped, tokenization gate: {len(drop[1])} {drop[1]}")
    lines += ["", "## Bridge to the stored LS yes/no scores (6.5, descriptive)", ""]
    for m, r in metrics["models"].items():
        b = r.get("bridge")
        if not b:
            continue
        parts = []
        for part in ("evaluation", "practice"):
            x = b.get(part, {})
            parts.append(f"{part}: " + (f"{x['n_prompts']} prompts, median |difference| {x['median_abs']:.3g} nats, "
                                        f"max {x['max_abs']:.3g}" if x.get("n_prompts") else x.get("status", "none")))
        lines.append(f"- {m}: " + "; ".join(parts))
    lines += ["", "## Summary sentences", ""] + [f"- {k}: {v['sentence']}" for k, v in metrics["summary"].items()]
    lines += ["", "Every contrast is the A cue minus the B cue of the same channel. Numbers: metrics.json."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.lsq.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--ls-root", required=True, help="stored LS run root (research_2026-12/LS), for the 6.5 bridge")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    params = PR.load(a.params)
    out = Path(a.out)
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out}/metrics.json exists: the analysis runs once (section 14); refusing to overwrite")
    if not Path(a.ls_root, "evaluation").is_dir():
        raise SystemExit(f"{a.ls_root}: no evaluation/ directory of stored LS scores")
    metrics = analyse(Path(a.root), params, Path(a.ls_root))
    out.mkdir(parents=True, exist_ok=True)
    write_atomic(out / "metrics.json", metrics)
    (out / "report.md").write_text(report(metrics))
    sums = "".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n" for n in ("metrics.json", "report.md"))
    (out / "SHA256SUMS").write_text(sums)
    print(json.dumps({k: v["sentence"] for k, v in metrics["summary"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
