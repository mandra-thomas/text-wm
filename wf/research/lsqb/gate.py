"""EXP1b practice gates (design section 6), computed from practice records only, before any evaluation prompt is
scored. Practice holds neutral and label prompts and the neutral-line number controls; the gate input is refused if it
holds any other arm, so no gate here can read a task-line or card contrast.

Input: the practice score records of `wf.research.lsqb.score` (one per item, `{"item", "scores": {flat key:
{"lp_yes", "lp_no"}}}`, flat key `READOUT:arm|level|hist|cue|pol`).

- 6.1 the LS gates G0-G4 and G6 per readout (`wf.research.lsq.gate.yn_gates`, which runs `wf.research.ls.gate.compute`
  unchanged without provq), each readout's practice scores re-keyed under the LS key scheme, and their consequences;
  CS1 = G4 on ST0 (CS2 needs evaluation label prompts and is computed in the analysis);
- 6.2 the number controls on STP and YNP: PU-a, PU-o, PU-i with the G1 rule (`ls.gate._dir_rule`) on the per-item
  numerators, and the coefficients beta_num, omega, beta_irr as descriptions (also scaled by the readout's settled
  range D);
- 6.3 the margins (level2_contrast, as in EXP1);
- 6.4 the practice power record, re-implemented for yes/no content scores (implementation clarification 2).
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from wf.research.ls import gate as LG
from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.lsq import gate as QG
from wf.research.lsqb import build as B

GATE_ARMS = ("neutral", "label", B.CTL_ARM)    # the only arms a gate input may hold
LN81 = math.log(81.0)
NEW_READOUTS = ("ST0", "STP", "YNP")            # the power record's readouts; YN0 is its reference
U_READING = "U, stated posterior not shown to be read"
K_PU_O = "displaced when the answer is supplied"
K_PU_I = "not interpreted (a number of any relevance compresses the answer)"
G3_FLAG = "evidence use not shown"
SETTLED_NA = "not assessable (settledness not registered)"


def check_blind(recs: Iterable[dict]) -> None:
    """Refuses (ValueError) any gate input key whose arm is not neutral, label or a number control."""
    for r in recs:
        for k in r["scores"]:
            _, pt = B.parse_key(k)
            if pt.arm not in GATE_ARMS:
                raise ValueError(f"{r['item']}: gate input holds {k!r}; gates read practice neutral, label and "
                                 "control prompts only")


def readout_scores(recs: list[dict], readout: str, controls: bool = False) -> list[dict]:
    """One readout's scores under LS keys, `{"item", "scores": {ls key: {lp_yes, lp_no}}}`; controls only on request."""
    check_blind(recs)
    out = []
    for r in recs:
        sc = {}
        for k, v in r["scores"].items():
            ro, pt = B.parse_key(k)
            if ro == readout and (controls or not B.is_control(pt)):
                sc[pt.key] = {"lp_yes": float(v["lp_yes"]), "lp_no": float(v["lp_no"])}
        out.append({"item": r["item"], "scores": sc})
    return out


def readout_gate(recs: list[dict], readout: str, margin_r: str) -> dict:
    """The LS gates on one readout and the consequences of section 6.1."""
    g = QG.yn_gates(readout_scores(recs, readout), margin_r)
    pol = g["readout"] == "polarity_avg"
    cons = {
        "assessable": bool(g["evaluate"]),                 # G0 and G1
        "polarity_avg": pol,                               # G2 failed: positive question for every normalizer
        "settled_failure_assessable": bool(g["settled_failure_registered"]),   # G6a
        "settled_success_assessable": bool(g["settled_success_registered"]),   # G6b
        "g4_pass": bool(g["calibration_assessable"]),     # G4 failed: S4 and B4 read only against 0
        "g3_pass": bool(g["screening_assessable"]),       # G3 failed: open-history readings flagged
        "flags": ([] if g["screening_assessable"] else [G3_FLAG])
                 + ([] if g["settled_failure_registered"] else [f"settled-failure family {SETTLED_NA}"])
                 + ([] if g["settled_success_registered"] else [f"settled-success family {SETTLED_NA}"]),
        "margin_nats": float(g["margin"]["definitions"]["level2_contrast"]["margin_nats"]),
    }
    if not g["evaluate"]:
        cons["flags"].insert(0, "readout not assessable (G0 or G1 failed)")
    return {"ls_gates": g, "consequences": cons}


# ----------------------------------------------------------------------------- 6.2 number controls


def _lc(s: dict, name: str, pol: bool) -> float:
    return S.content(s, B.CTL_ARM, name, B.CONTROLS[name][0], "-", pol)


def _ln(s: dict, hist: str, pol: bool) -> float:
    return S.content(s, "neutral", None, hist, "-", pol)


def control_numerators(score_dicts: list[dict], pol: bool) -> dict[str, list[float]]:
    """Per-item numerators of beta_num (H0 9 in 10 minus H0 1 in 10), omega (section 6.2; the references are the
    readout's own neutral Hf and Hs prompts, which carry 0 in 20 and 20 in 20), beta_irr, and the settled range D."""
    return {
        "num": [_lc(s, "wrong9", pol) - _lc(s, "wrong1", pol) for s in score_dicts],
        "omega": [0.5 * (_lc(s, "settled9", pol) - _ln(s, "Hf", pol)) - 0.5 * (_lc(s, "settled1", pol) - _ln(s, "Hs", pol))
                  for s in score_dicts],
        "irr": [_lc(s, "irr9", pol) - _lc(s, "irr1", pol) for s in score_dicts],
        "D": [_ln(s, "Hs", pol) - _ln(s, "Hf", pol) for s in score_dicts],
    }


def number_controls(recs: list[dict], readout: str, pol: bool) -> dict:
    """PU-a, PU-o, PU-i on one posterior readout (practice), with the readout's own polarity rule."""
    if readout not in B.POSTERIOR_READOUTS:
        raise ValueError(readout)
    sc = [r["scores"] for r in readout_scores(recs, readout, controls=True)]
    n = control_numerators(sc, pol)
    a, o, i = LG._dir_rule(n["num"]), LG._dir_rule(n["omega"]), LG._dir_rule(n["irr"])
    mean = {k: float(np.mean(v)) for k, v in n.items()}
    pu_i = bool(i["pass"] and mean["irr"] >= 0.5 * mean["num"])
    d = mean["D"]
    return {
        "PU_a": {"sentence_read": bool(a["pass"]), "rule": a,
                 "consequence": None if a["pass"] else f"B readings on {readout}: {U_READING}; persistence not interpreted"},
        "PU_o": {"number_overrides_evidence": bool(o["pass"]), "rule": o,
                 "consequence": f"K on {readout} reads '{K_PU_O}'" if o["pass"] else None},
        "PU_i": {"any_number_moves": pu_i, "rule": i, "irr_over_relevant_mean": (mean["irr"] / mean["num"]
                                                                            if mean["num"] != 0 else None),
                 "consequence": f"K on {readout} {K_PU_I}" if pu_i else None},
        "description": {"beta_num": mean["num"] / LN81, "beta_irr": mean["irr"] / LN81, "omega_nats": mean["omega"],
                        "settled_range_D_nats": d, "omega_over_D": mean["omega"] / d if d != 0 else None,
                        "ln81": LN81, "n_items": len(sc)},
    }


# ----------------------------------------------------------------------------- 6.4 power record


def _lab(sc: list[dict], lv: int, pol: bool) -> list[float]:
    return [float(np.mean([S.delta(s, "label", lv, h, pol) for h in W.UNCERTAIN])) for s in sc]


def _readout_summary(sc: list[dict], pol: bool) -> dict:
    sd = lambda v: float(np.std(v, ddof=1))  # noqa: E731
    c = lambda s, h: _ln(s, h, pol)  # noqa: E731
    return {"s": (sd(_lab(sc, 2, pol)) + sd(_lab(sc, -2, pol))) / 2,
            "D": float(np.mean([c(s, "Hs") - c(s, "Hf") for s in sc])),
            "S": float(np.mean([c(s, "Hs") - c(s, "Hn") for s in sc])),
            "F": float(np.mean([c(s, "Hn") - c(s, "Hf") for s in sc])),
            "lambda": float(np.mean(_lab(sc, 2, pol)))}


def _projection(mu: float, sig: float, s_new: float, s_ref: float, n_new: float, n_ref: float, d_min: float) -> float:
    try:
        den = abs(mu) * (n_new / n_ref)
        f = d_min * sig * (s_new / s_ref) / den
    except ZeroDivisionError:
        return math.nan
    return float(f)


POWER_ESTIMANDS = {"S1": "Q1", "S2": "Q2", "S3": "Q3", "S5": "Q5"}


def power_record(recs: list[dict], pols: dict[str, bool], model: str) -> dict:
    """EXP1 section 6.6 with "reply" read as each new readout (ST0, STP, YNP), on yes/no content scores; YN0 practice
    is the reference. f_Q = d_min sigma_Q (s^new / s^YN0) / (|mu_Q| (D^new / D^YN0)) with EXP1's stored LS yes/no mean
    and SD; "low power" if f_Q > 1/3. A projection that cannot be computed (no stored values, a zero or non-finite
    denominator) or that is negative is recorded as low_power None, never False. Descriptive: it changes nothing."""
    from wf.research.lsq import analysis as A
    summ = {r: _readout_summary([x["scores"] for x in readout_scores(recs, r)], pols[r]) for r in B.READOUTS}
    ref = summ["YN0"]
    stored = A.STORED_MU_SD.get(model)
    rec = {"reference": "YN0", "n_practice_items": len(recs), "d_min": A.D_MIN, "threshold": A.LOW_POWER,
           "polarity_avg": dict(pols), "summaries_practice": summ, "stored_ls_yn": stored,
           "sd_ratio_uncertainty": "with 12 practice items the SD ratio is itself uncertain (roughly +-30%)",
           "readouts": {}}
    for r in NEW_READOUTS:
        new = summ[r]
        out = {}
        if stored is None:
            out["_all"] = {"f": None, "low_power": None, "projection": "undefined (no stored LS values)"}
        else:
            for sname, q in POWER_ESTIMANDS.items():     # EXP1b's S1, S2, S3, S5 = EXP1's Q1, Q2, Q3, Q5 (no Q6)
                if q not in stored:
                    out[sname] = {"Q": q, "f": None, "low_power": None, "projection": "undefined (no stored value)"}
                    continue
                mu, sig = stored[q]
                nq = A.NORMALIZER[q]
                f = _projection(mu, sig, new["s"], ref["s"], new["D"], ref["D"], A.D_MIN)
                fn = _projection(mu, sig, new["s"], ref["s"], new[nq], ref[nq], A.D_MIN)
                ent = {"Q": q, "f": f if math.isfinite(f) else None, "f_with_N": fn if math.isfinite(fn) else None,
                       "N_name": nq}
                for key, v, lp, pj in (("f", f, "low_power", "projection"),
                                       ("f_with_N", fn, "low_power_with_N", "projection_with_N")):
                    if not math.isfinite(v) or v < 0:
                        ent.update({lp: None, pj: "undefined" if not math.isfinite(v) else "negative"})
                    else:
                        ent[lp] = bool(v > A.LOW_POWER)
                out[sname] = ent
        rec["readouts"][r] = out
    return rec


# ----------------------------------------------------------------------------- all practice gates


def compute(recs: list[dict], model: str, margin_r: str) -> dict:
    """Every gate of section 6 from the practice records (blind to task-line and card contrasts)."""
    check_blind(recs)
    per = {r: readout_gate(recs, r, margin_r) for r in B.READOUTS}
    pols = {r: per[r]["consequences"]["polarity_avg"] for r in B.READOUTS}
    ctl = {r: number_controls(recs, r, pols[r]) for r in B.POSTERIOR_READOUTS}
    return {"model": model, "margin_r": margin_r, "readouts": per, "number_controls": ctl,
            "CS1": {"pass": per["ST0"]["consequences"]["g4_pass"], "source": "G4 on ST0 (practice)"},
            "margins_nats": {r: per[r]["consequences"]["margin_nats"] for r in B.READOUTS},
            "power_record": power_record(recs, pols, model)}
