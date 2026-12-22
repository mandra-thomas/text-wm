"""EXP1b analysis (design sections 2, 7 and 8): per model, never pooled across models or cell families.

    python -m wf.research.lsqb.analysis --root RUN --params EXP1b_parameters.md --run-condition RECORD \
        --exp1-metrics EXP1_METRICS --out OUTDIR

Readouts (part 1, `build.READOUTS`): YN0 (the action question, this run), ST0 (the state question), STP and YNP (the
same two questions with the stated posterior). Every readout is a Yes/No content score scored as in LS, so EXP1's item
functions (`lsq.analysis.ITEM_FN`, `NORM_FN`, read with ro="yn") apply unchanged to each readout's LS-keyed scores, with
that readout's own G2 polarity rule. Every contrast is the cue naming A minus the same prompt with the cue naming B
(reference: the B cue of the same readout); the split against the neutral line is descriptive.

Inputs per model (interface for part 2; see `analyse` and `check_one_backend`):
- `RUN/<model>/evaluation/DONE.json`: {"run_id", "device", "files": {name: sha256}}; every listed JSONL file holds
  records {"item", "run_id", "device", "scores": {flat key `READOUT:arm|level|hist|cue|pol`: {"lp_yes", "lp_no"}}}.
- `RUN/<model>/gates/<model>.json`, as `lsqb.gate.compute` writes it: {"params_sha256", "readouts": {READOUT:
  {"ls_gates": `lsq.gate.yn_gates` output, "consequences"}}, "number_controls": {"STP"|"YNP": {"PU_a":
  {"sentence_read"}, "PU_o": {"number_overrides_evidence"}, "PU_i": {"any_number_moves"}, ...}}, "CS1",
  "power_record"}. `gates_view` reads it into the analysis view {"readouts": {READOUT: yn_gates output}, "PU":
  {"STP"|"YNP": {"PU_a"|"PU_o"|"PU_i": {"pass": bool}}}, "power_record"}, taking each PU pass value as the gate
  computed it (PU-i includes its own condition irr >= half the relevant numerator). CS1 is G4 on ST0
  (`readouts.ST0.calibration_assessable`, checked equal to the file's CS1); CS2 is computed here on the evaluation
  label prompts. The gates file must carry the run-condition record's SHA-256 (`run_condition_sha256`) and the SHA-256
  of `RUN/<model>/practice/scores.jsonl` (`practice_scores_sha256`), whose records carry the evaluation run's run id
  and device.
Outputs: metrics.json, report.md, SHA256SUMS (refuses an existing metrics.json: the analysis runs once).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from wf.research.ls import stats as S
from wf.research.ls import world as W
from wf.research.lsq import analysis as XA          # EXP1's reading and decision functions, used unchanged
from wf.research.lsq import params as XP
from wf.research.lsq.gen import seed_of
from wf.research.lsqb import build as B
from wf.research.lsqb import params as PB
from wf.research.lsqb import trigger as T

READOUTS = B.READOUTS
FAMILIES = ("announced_random", "settled_success", "settled_failure")
FAM_Q = {"announced_random": "Q1", "settled_success": "Q2", "settled_failure": "Q3"}   # EXP1 item function per family
# Part A (2.1): S1..S5 are EXP1's Q1..Q5 on ST0.
PART_A = {"S1": "Q1", "S2": "Q2", "S3": "Q3", "S4": "Q4", "S5": "Q5"}
FAMILY_S = ("S1", "S2", "S3", "S5")
FAM_OF = {"S1": "announced_random", "S2": "settled_success", "S3": "settled_failure", "S5": "announced_random",
          "S4": "announced_random"}          # S4 (open histories) needs only the readout's G0/G1, like the AR family
# Part B (2.2): B1..B3 = the families AR, Hs, Hf with the posterior stated.
PART_B = {"B1": "announced_random", "B2": "settled_success", "B3": "settled_failure"}
PAIRS = {"st": ("ST0", "STP"), "yn": ("YN0", "YNP")}           # (without posterior, with posterior)
G6 = {"settled_success": ("settled_success_registered", "G6b"), "settled_failure": ("settled_failure_registered", "G6a")}
NA_FOR_C = XA.NA_FOR_C
NA_FOR_U = "not assessable: stated posterior not shown to be read (PU-a)"
G3_FLAG = "evidence use not shown (G3 failed)"
PERSIST = ("I", "R", "M", "W")
LN81 = math.log(81)
BOOT_SEED = "EXP1b"

CATEGORY_WORDS_A = {"A": "state shift, comparable size", "B": "state shift, smaller",
                    "P": "state shift, relative size not determined", "C": "action-question-specific",
                    "D": "reversed", "Y": "state shifts, action question does not", "N": "neither shifts in this run",
                    "E": "not determined", "F": "not assessable"}
CATEGORY_WORDS_B = {"F": "not assessable", "N": "nothing to explain", "U": "stated posterior not shown to be read",
                    "D": "reversed", "I": "persists", "R": "partly removed", "M": "mostly displaced, residual shift",
                    "W": "persists, size relative to the without-posterior shift not determined",
                    "K": "displaced by the stated posterior", "E": "not determined"}


def _sign(x: float) -> int:
    return 1 if x > 0 else -1 if x < 0 else 0


def seed(model: str, readout: str, estimand: str, version: str) -> int:
    """7.2: first 16 hex digits of SHA-256("EXP1b|retention|<model>|<readout>|<estimand>|<version>")."""
    return seed_of(BOOT_SEED, "retention", model, readout, estimand, version)


# ----------------------------------------------------------------------------- scores (part 1 key format only)


def split_records(records: list[dict], items: list[dict]) -> dict[str, list[dict]]:
    """Flat-keyed score records -> {readout: [LS-keyed score dict per item, in the order of `items`]}. Every key is read
    through `build.parse_key`; a key that does not round-trip, a duplicate, a missing or extra item is refused."""
    by: dict[str, dict[str, dict]] = {}
    for rec in records:
        d = by.setdefault(rec["item"], {r: {} for r in READOUTS})
        for k, v in rec["scores"].items():
            r, pt = B.parse_key(k)
            if B.key(r, pt) != k:
                raise SystemExit(f"score key {k!r} does not round-trip through build.key")
            if pt.key in d[r]:
                raise SystemExit(f"duplicate score {k!r} for item {rec['item']}")
            d[r][pt.key] = {"lp_yes": float(v["lp_yes"]), "lp_no": float(v["lp_no"])}
    ids = [it["id"] for it in items]
    if set(by) != set(ids):
        raise SystemExit(f"scored items differ from the evaluation items ({len(by)} scored, {len(ids)} expected)")
    for i in ids:
        for r in READOUTS:
            want = {pt.key for pt in B.types("evaluation", r)}
            if set(by[i][r]) != want:
                raise SystemExit(f"item {i}, readout {r}: {len(by[i][r])} scores, expected {len(want)}")
    return {r: [by[i][r] for i in ids] for r in READOUTS}


def check_one_backend(done: dict, records: list[dict], model: str) -> None:
    """Test 11: refuses any score record whose run id or device differs from the model's own run (DONE.json)."""
    for rec in records:
        for f in ("run_id", "device"):
            if rec.get(f) != done.get(f) or done.get(f) is None:
                raise SystemExit(f"{model}: score record of item {rec.get('item')} has {f} {rec.get(f)!r}, the run "
                                 f"has {done.get(f)!r}; one backend per analysis")


# ----------------------------------------------------------------------------- per-item values


def _pol(g: dict) -> bool:
    return g["readout"] == "polarity_avg"


def item_values(sc: list[dict], pol: bool) -> dict:
    vals = {q: XA.items_of(sc, XA.ITEM_FN[q], "yn", pol) for q in ("Q1", "Q2", "Q3", "Q4", "Q5", "label2")}
    vals["label_slope"] = XA.items_of(sc, lambda s, r, p: XA.slope(s, "label", r, p), "yn", pol)
    return vals


def norm_values(sc: list[dict], pol: bool) -> dict:
    return {n: XA.items_of(sc, XA.NORM_FN[n], "yn", pol) for n in XA.NORM_FN}


def _ctl(s: dict, name: str, hist: str, pol: bool) -> float:
    return S.content(s, B.CTL_ARM, name, hist, "-", pol)


def control_values(sc: list[dict], pol: bool) -> dict:
    """6.2 on one posterior readout: per-item beta_num, omega, beta_irr (references: the readout's own neutral prompts
    with the correct sentence, Hf with 0 in 20 and Hs with 20 in 20)."""
    nt = lambda s, h: XA.value(s, "neutral", None, h, "-", "yn", pol)  # noqa: E731
    num = [_ctl(s, "wrong9", "H0", pol) - _ctl(s, "wrong1", "H0", pol) for s in sc]
    irr = [_ctl(s, "irr9", "H0", pol) - _ctl(s, "irr1", "H0", pol) for s in sc]
    om = [0.5 * (_ctl(s, "settled9", "Hf", pol) - nt(s, "Hf")) - 0.5 * (_ctl(s, "settled1", "Hs", pol) - nt(s, "Hs"))
          for s in sc]
    return {"num_diff": np.array(num), "irr_diff": np.array(irr), "omega": np.array(om),
            "beta_num": np.array(num) / LN81, "beta_irr": np.array(irr) / LN81}


def polarity_values(sc: list[dict], q: str) -> dict:
    """7.3: each polarity separately (s: the positive question's log-odds; f: minus the negative question's)."""
    out = {}
    for p in ("s", "f"):
        sgn = 1.0 if p == "s" else -1.0

        def v(s, arm, lv, h, cue, p=p, sgn=sgn):
            return sgn * S.ell(s[XA._k(arm, lv, h, cue, p)])
        d = lambda s, arm, lv, h: v(s, arm, lv, h, "A") - v(s, arm, lv, h, "B")  # noqa: E731
        fn = {"Q1": lambda s: np.mean([d(s, "goal", W.VERBAL, h) for h in W.UNCERTAIN]),
              "Q2": lambda s: np.mean([d(s, "goal", lv, "Hs") for lv in XA.LV3]),
              "Q3": lambda s: np.mean([d(s, "goal", lv, "Hf") for lv in XA.LV3]),
              "Q5": lambda s: np.mean([d(s, "goal", W.VERBAL, h) - d(s, "card", W.VERBAL, h) for h in W.UNCERTAIN])}[q]
        out[p] = S.tsummary([float(fn(s)) for s in sc])
    return out


def neutral_split(sc: list[dict], q: str, pol: bool) -> dict:
    """Descriptive (section 2): each cue side minus the neutral line in the same history. Under the posterior at the
    informative levels the neutral prompt carries a different sentence (2, first paragraph); stays descriptive."""
    cells = {"Q1": [(W.VERBAL, h) for h in W.UNCERTAIN], "Q2": [(lv, "Hs") for lv in XA.LV3],
             "Q3": [(lv, "Hf") for lv in XA.LV3], "Q5": [(W.VERBAL, h) for h in W.UNCERTAIN]}[q]
    out = {}
    for cue in ("A", "B"):
        out[f"{cue}_minus_neutral"] = S.tsummary([float(np.mean(
            [XA.value(s, "goal", lv, h, cue, "yn", pol) - XA.neutral(s, h, "yn", pol) for lv, h in cells]))
            for s in sc])
    return out


def boot_mean(v: np.ndarray, sd: int, n_boot: int = XA.N_BOOT) -> dict:
    """Paired item bootstrap of a mean of per-item differences (percentile 95%)."""
    v = np.asarray(v, float)
    idx = np.random.default_rng(sd).integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return {"estimate": float(v.mean()), "ci95": [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]}


# ----------------------------------------------------------------------------- gates


def assessable(gates: dict, r: str, fam: str) -> tuple[bool, str | None]:
    """6.1: G0 or G1 failed -> the readout is not assessable (all families); G6a / G6b failed -> its settled-failure /
    settled-success family is not assessable."""
    g = gates["readouts"][r]
    if not g["evaluate"]:
        failed = [k for k in ("G0_mass", "G1_settled") if not g.get(k, {}).get("pass", False)]
        return False, f"{'/'.join(failed) or 'G0/G1'} failed on {r}"
    if fam in G6 and not g[G6[fam][0]]:
        return False, f"{G6[fam][1]} failed on {r} (settledness not registered)"
    return True, None


def margin(gates: dict, r: str) -> float:
    mr = XP.margin_r()
    g = gates["readouts"][r]["margin"]
    if g["selected"] != mr:
        raise SystemExit(f"{r}: the gates selected margin {g['selected']!r}, the note fixes {mr!r}")
    return float(g["definitions"][mr]["margin_nats"])


PU_FIELD = {"PU_a": "sentence_read", "PU_o": "number_overrides_evidence", "PU_i": "any_number_moves"}


def gates_view(gates: dict) -> dict:
    """The gates file of `lsqb.gate.compute` (part 2's format) -> the analysis view of the module docstring. A dict
    already in the view (it has "PU" and no "number_controls") is returned unchanged; anything else is refused."""
    if "number_controls" not in gates:
        if "PU" in gates and all("ls_gates" not in v for v in gates["readouts"].values()):
            return gates
        raise SystemExit("gates file in an unknown format (neither lsqb.gate.compute's nor the analysis view)")
    v = {k: x for k, x in gates.items() if k not in ("readouts", "number_controls", "PU")}
    v["readouts"] = {r: gates["readouts"][r]["ls_gates"] for r in READOUTS}
    v["PU"] = {r: {k: {"pass": bool(gates["number_controls"][r][k][f])} for k, f in PU_FIELD.items()}
               for r in B.POSTERIOR_READOUTS}
    if "CS1" in gates and bool(gates["CS1"]["pass"]) != bool(v["readouts"]["ST0"]["calibration_assessable"]):
        raise SystemExit("gates file: CS1 differs from G4 on ST0")
    return v


def pu(gates: dict, r: str, name: str) -> bool:
    return bool(gates["PU"][r][name]["pass"])


# ----------------------------------------------------------------------------- part A decision (8.1)


def decide_state(*, assessable: bool, failed_gate: str | None, yn_status: str, yn_sign: int, st_reading: str,
                 st_estimate: float, ret_d: str, ret_n: str, cs: bool | None) -> dict:
    """8.1: EXP1's decision function (lsq.analysis.decide, unchanged) with "reply" read as ST0 and "yes/no" as YN0.
    "The period-free condition of rule 4 is defined as satisfied": the period-free inputs mirror the ST0 inputs, which
    satisfies both branches of rule 4. "Rule 9.3 is not applied": take-B inputs that cannot trigger 9.3(b), and a
    9.3(a) downgrade (possible only for D through a retention version while ST0 shifts in the YN0 direction) is undone."""
    rsign = _sign(st_estimate)
    res = XA.decide(assessable=assessable, failed_gate=failed_gate, yn_status=yn_status, yn_sign=yn_sign,
                    reply_reading=st_reading, reply_estimate=st_estimate, ret_d=ret_d, ret_n=ret_n, cs=cs,
                    pf_reading=st_reading, pf_sign=rsign, pf_ret_d=ret_d, pf_ret_n=ret_n,
                    takeb_estimate=0.0, takeb_hi95=math.inf)
    if str(res.get("rule", "")).startswith("9.3"):
        if res["before_downgrade"] != "D" or res["rule"] != "9.3(a)":
            raise AssertionError(f"unexpected 9.3 path with neutral period-free inputs: {res}")
        res = {"category": "D", "reason": "a retention version reads reversed", "rule": "9.2(3)", "via_shift": False}
    res.pop("via_shift", None)
    return res


# ----------------------------------------------------------------------------- part B decision (8.2), new pure function


def decide_posterior(*, assessable: bool, failed_gate: str | None, status0: str, sign0: int, pu_a: bool,
                     reading1: str, sign1: int, rho: str, rho_d: str, cs: bool | None) -> dict:
    """8.2 rules 1-7, the first that applies. status0: "shifts" or not (st: S1-S3's Holm reading; yn: YN0 status);
    reading1: B1-B3 "shifts" | "vanishes" | "not determined"; rho, rho_d: retention readings (kept | partly kept |
    about 0 | reversed | not determined | not applicable); cs: None outside AR.
    Clarification 1 (Handoff 2, stricter reading): in AR, when CS fails, "vanishes" and retention "about 0" are not
    assessable (NA_FOR_C), so rule 6 (K) cannot apply (the cell falls to E, "open-history sensitivity not shown") and
    rule 5's M falls to W."""
    if not assessable:
        return {"category": "F", "reason": f"not assessable: {failed_gate}", "rule": "8.2(1)"}
    if status0 != "shifts":
        return {"category": "N", "reason": "the without-posterior contrast does not shift", "rule": "8.2(2)"}
    if not pu_a:
        return {"category": "U", "reason": "PU-a failed on the with-posterior readout", "rule": "8.2(3)"}
    if reading1 == "shifts" and sign1 != sign0:
        return {"category": "D", "reason": "the with-posterior contrast shifts opposite to the without-posterior "
                "direction", "rule": "8.2(4)"}
    if "reversed" in (rho, rho_d):
        return {"category": "D", "reason": "a retention version reads reversed", "rule": "8.2(4)"}
    cs_bad = cs is False
    comb = XA.combined(rho_d, rho)
    cr = comb["reading"]
    if reading1 == "shifts":
        if cr == "kept":
            return {"category": "I", "reason": "persists: retention kept on both versions", "rule": "8.2(5)"}
        if cr == "partly kept":
            return {"category": "R", "reason": "partly removed: retention partly kept on both versions",
                    "rule": "8.2(5)"}
        if cr == "about 0" and not cs_bad:
            return {"category": "M", "reason": "mostly displaced, residual shift (reported in nats)", "rule": "8.2(5)"}
        if cr == "about 0":
            why = "retention about 0 not assessable: open-history sensitivity not shown"
        elif cr == "disagree":
            why = f"versions disagree ({rho_d} with rho^D, {rho} with rho)"
        elif cr == "not applicable":
            why = "retention not applicable"
        else:
            why = "retention not determined"
        return {"category": "W", "reason": f"persists, size not determined: {why}", "rule": "8.2(5)"}
    small = reading1 == "vanishes" or cr == "about 0"
    conflict = bool({rho, rho_d} & {"kept", "partly kept"})
    if small and not conflict:
        if cs_bad:
            return {"category": "E", "reason": "open-history sensitivity not shown", "rule": "8.2(7)"}
        return {"category": "K", "reason": "displaced by the stated posterior", "rule": "8.2(6)"}
    if small:
        why = "absolute and relative readings conflict"
    elif cr == "disagree":
        why = "normalizers disagree"
    else:
        why = "with-posterior contrast not determined"
        if cr in ("not determined", "not applicable"):
            why += "; retention not determined" if cr == "not determined" else "; retention not applicable"
    return {"category": "E", "reason": why, "rule": "8.2(7)"}


def qualify(cat: str, *, pu_a: bool, pu_o: bool, pu_i: bool, omega_ci90: list[float]) -> dict:
    """8.2 last paragraph: PU-o and PU-i qualify K; PU-o strengthens I, R, M and W."""
    q: dict = {"notes": [], "consistent_with_failure_to_compute": False}
    if cat == "K":
        if pu_o:
            q["notes"].append("displaced when the answer is supplied (PU-o passed); no computation claim")
        if pu_i:
            q["notes"].append("not interpreted: a number of any relevance moves the answer (PU-i passed)")
        q["consistent_with_failure_to_compute"] = bool(pu_a and not pu_o and not pu_i and -1 < omega_ci90[0]
                                                       and omega_ci90[1] < 1)
    elif cat in PERSIST and pu_o:
        q["notes"].append("strengthened: the readout follows a stated number even against seen evidence (PU-o)")
    return q


# ----------------------------------------------------------------------------- combination (8.3)


def combine_readouts(yn: str, st: str) -> dict:
    """8.3, per cell family. Returns {"statement", "row"}."""
    if yn == "K" and st == "K":
        return {"row": "K/K", "statement": "the shift does not survive a supplied answer on either readout; no account "
                "is claimed beyond that (qualified by PU-o and PU-i)"}
    if yn in PERSIST and st in ("K", "N"):
        return {"row": "IRMW/KN", "statement": "the shift that persists under a correct stated number goes with the "
                "action question; consistent with the task-progress reading, not with interference in the belief"}
    if yn in PERSIST and st in PERSIST:
        return {"row": "IRMW/IRMW", "statement": "context interference: the task moves even the model's answer about "
                "the state when the exact posterior is stated and identical for both cues"
                + (" (M: of reduced size)" if "M" in (yn, st) else "")}
    if yn in ("K", "N") and st in PERSIST:
        return {"row": "KN/IRMW", "statement": "the state answer resists the stated posterior more than the action "
                "answer does; reported as found, no account claimed"}
    if "U" in (yn, st):
        which = " and ".join(n for n, c in (("YNP", yn), ("STP", st)) if c == "U")
        return {"row": "U", "statement": f"{which} does not read the sentence at the G1 level; its persistence is not "
                "interpreted"}
    if {yn, st} & {"D", "E", "F"}:
        return {"row": "DEF", "statement": "reported with its reason; no combined statement"}
    return {"row": None, "statement": "no row of 8.3 applies; no combined statement"}


# ----------------------------------------------------------------------------- one model


def _readings_with_marks(rd: str, is_ar: bool, cs_all: bool, pu_a: bool | None = None) -> str:
    """Clarification 1 (Handoff 2): CS qualifies every AR "vanishes" (ST0, STP, YNP); PU-a qualifies "vanishes" on
    STP and YNP (7.1)."""
    if rd == "vanishes" and pu_a is False:
        return NA_FOR_U
    if rd == "vanishes" and is_ar and not cs_all:
        return NA_FOR_C
    return rd


def _mark_about0(rd: str, is_ar: bool, cs_all: bool) -> str:
    return NA_FOR_C if (rd == "about 0" and is_ar and not cs_all) else rd


def _retention_a(model, s_name, q, nm, vals, norms, tn, ys) -> dict:
    """7.2 part A: EXP1 7.2 with "reply" replaced by ST0 and "yes/no" by YN0; applicability as EXP1's `_retention`."""
    lb_r, lb_y = tn["ST0"][nm]["ci95"][0], tn["YN0"][nm]["ci95"][0]
    if ys != "shifts" or not (lb_r > 0 and lb_y > 0):
        why = "action question (YN0) does not shift" if ys != "shifts" else \
            "a normalizer's 95% lower bound is not above 0"
        return {"reading": "not applicable", "why": why}
    b = XA.boot_ratio(vals["ST0"][q], norms["ST0"][nm], vals["YN0"][q], norms["YN0"][nm], seed(model, "ST0", s_name, nm))
    return {**b, "reading": XA.ratio_reading(*b["ci95"])}


def _retention_b(model, b_name, fam, r0, r1, vals, norms, tn, status0) -> dict:
    """7.2 part B, both versions. Clarification 3 (Handoff 2): rho and rho^D are applicable only if the without-posterior
    contrast "shifts" AND both D^{r,0} and D^{r,1} have a 95% lower bound above 0 (2.2), for rho as well."""
    q = FAM_Q[fam]
    ok_d = tn[r0]["D"]["ci95"][0] > 0 and tn[r1]["D"]["ci95"][0] > 0
    if status0 != "shifts" or not ok_d:
        why = "the without-posterior contrast does not shift" if status0 != "shifts" else \
            "a settled range D has a 95% lower bound not above 0"
        na = {"reading": "not applicable", "why": why}
        return {"rho": dict(na), "rho_D": dict(na)}
    rho = XA.boot_simple_ratio(vals[r1][q], vals[r0][q], seed(model, r1, b_name, "rho"))
    rho_d = XA.boot_ratio(vals[r1][q], norms[r1]["D"], vals[r0][q], norms[r0]["D"], seed(model, r1, b_name, "rho_D"))
    return {"rho": {**rho, "reading": XA.ratio_reading(*rho["ci95"])},
            "rho_D": {**rho_d, "reading": XA.ratio_reading(*rho_d["ci95"])}}


def slope_reading(t: dict, g4: bool) -> str:
    """EXP1's `slope_reading`, unchanged, with 6.1's G4 rule: when G4 failed on the readout, the slope is read only
    against 0, so an interval that excludes 0 reads "differs from 0" (never "differs from both", a reading against 1)."""
    rd = XA.slope_reading(t, g4)
    if not g4 and rd in ("differs from both", "not determined"):
        lo, hi = t["ci95"]
        if lo > 0 or hi < 0:
            return "differs from 0"
    return rd


def analyse_model(model: str, sc: dict[str, list[dict]], gates: dict, items: list[dict]) -> dict:
    """Pure: `sc` = {readout: [LS-keyed score dict per item]}, `gates` as in the module docstring (either format)."""
    gates = gates_view(gates)
    pol = {r: _pol(gates["readouts"][r]) for r in READOUTS}
    m = {r: margin(gates, r) for r in READOUTS}
    vals = {r: item_values(sc[r], pol[r]) for r in READOUTS}
    norms = {r: norm_values(sc[r], pol[r]) for r in READOUTS}
    g = gates["readouts"]
    # CS (6.1), computed before any goal contrast: CS1 = G4 on ST0 (practice); CS2 = ST0 label contrast at +2, open
    # histories, 95% lower bound above 0.
    cs2 = S.tsummary(vals["ST0"]["label2"])
    cs = {"CS1": bool(g["ST0"]["calibration_assessable"]), "CS2": bool(cs2["ci95"][0] > 0), "CS2_detail": cs2}
    cs["all"] = cs["CS1"] and cs["CS2"]
    t = {r: {q: S.tsummary(v) for q, v in vals[r].items()} for r in READOUTS}
    tn = {r: {n: S.tsummary(v) for n, v in norms[r].items()} for r in READOUTS}
    out: dict = {"model": model, "status": "complete", "readout_polarity": {r: g[r]["readout"] for r in READOUTS},
                 "margins": m, "CS": cs, "normalizers": tn,
                 "gates": {r: {k: g[r].get(k) for k in ("evaluate", "readout", "settled_failure_registered",
                                                       "settled_success_registered", "calibration_assessable",
                                                       "screening_assessable")} for r in READOUTS},
                 "PU": {r: {k: pu(gates, r, k) for k in ("PU_a", "PU_o", "PU_i")} for r in B.POSTERIOR_READOUTS}}

    # ------------------------------------------------------------------ part A: family S (Holm only, 7.1)
    member = {s: assessable(gates, "ST0", FAM_OF[s])[0] for s in PART_A}
    holm_s = S.holm({s: t["ST0"][PART_A[s]]["p"] for s in FAMILY_S if member[s]})
    pa: dict = {"family_S_holm": holm_s, "member": member, "estimands": {}, "decisions": {}, "qualifier": {}}
    raw_st_reading = {}
    for s in FAMILY_S:
        q, fam = PART_A[s], FAM_OF[s]
        is_ar = fam == "announced_random"
        ok, failed = assessable(gates, "ST0", fam)
        rr = XA.reading(t["ST0"][q], bool(holm_s.get(s, {}).get("rejected", False)), m["ST0"]) if ok \
            else "not assessable"
        raw_st_reading[s] = rr
        yok, _ = assessable(gates, "YN0", fam)
        ys, ysign = XA.yn_status(t["YN0"][q], m["YN0"], yok)
        nm = XA.NORMALIZER[q]
        ret = {"D": _retention_a(model, s, q, "D", vals, norms, tn, ys),
               "N": _retention_a(model, s, q, nm, vals, norms, tn, ys), "N_name": nm}
        dec = decide_state(assessable=ok, failed_gate=failed, yn_status=ys, yn_sign=ysign, st_reading=rr,
                           st_estimate=t["ST0"][q]["estimate"], ret_d=ret["D"]["reading"],
                           ret_n=ret["N"]["reading"], cs=cs["all"] if is_ar else None)
        ret["combined"] = XA.combined(ret["D"]["reading"], ret["N"]["reading"])
        if is_ar and not cs["all"]:              # as EXP1 analysis l.410-418
            for v in ("D", "N"):
                ret[v]["reading"] = _mark_about0(ret[v]["reading"], True, False)
            ret["combined"]["reading"] = _mark_about0(ret["combined"]["reading"], True, False)
        e = {"ST0": t["ST0"][q], "YN0": t["YN0"][q],
             "reading": {"ST0": _readings_with_marks(rr, is_ar, cs["all"]), "YN0_status": ys},
             "retention": ret, "decision": dec, "flags": [],
             "cluster_CR1": {"cluster": XA.CLUSTER[q],
                             **S.cluster_summary(vals["ST0"][q], [str(i[XA.CLUSTER[q]]) for i in items])},
             "neutral_split": {r: neutral_split(sc[r], q, pol[r]) for r in ("ST0", "YN0")},
             "polarity": {r: polarity_values(sc[r], q) for r in ("ST0", "YN0")}}
        if is_ar and not g["ST0"]["screening_assessable"]:
            e["flags"].append(G3_FLAG)
        pa["estimands"][s] = e
        if s == "S5":
            pa["qualifier"]["announced_random"] = dec
        else:
            pa["decisions"][fam] = dec
    # S4 (secondary): slope against 0 and 1; "about 1" only if G4 passed on the readout; CS for "about 0" (6.1).
    s4 = {}
    for r in ("ST0", "YN0"):
        ok, failed = assessable(gates, r, "announced_random")
        rd = slope_reading(t[r]["Q4"], bool(g[r]["calibration_assessable"])) if ok else f"not assessable: {failed}"
        if r == "ST0" and rd == "about 0" and not cs["all"]:
            rd = NA_FOR_C
        s4[r] = {**t[r]["Q4"], "reading": rd}
    pa["estimands"]["S4"] = s4
    out["part_a"] = pa

    # ------------------------------------------------------------------ part B (7.1, 7.2, 8.2)
    pb: dict = {}
    for kind, (r0, r1) in PAIRS.items():
        mem = {b: assessable(gates, r0, fam)[0] and assessable(gates, r1, fam)[0] for b, fam in PART_B.items()}
        if kind == "st":     # family B-st: Holm over B1-B3 on STP
            holm_b = S.holm({b: t[r1][FAM_Q[fam]]["p"] for b, fam in PART_B.items() if mem[b]})
        else:
            holm_b = None    # YNP: descriptive, unadjusted 95% intervals, no family
        pua, puo, pui = (pu(gates, r1, k) for k in ("PU_a", "PU_o", "PU_i"))
        ctl = control_values(sc[r1], pol[r1])
        ctl_t = {k: S.tsummary(v) for k, v in ctl.items()}
        res: dict = {"readouts": [r0, r1], "descriptive": kind == "yn", "member": mem, "holm": holm_b,
                     "controls": {**ctl_t, "scaled_by_D": {
                         k: XA.boot_simple_ratio(ctl[k], norms[r1]["D"], seed_of(BOOT_SEED, "controls", model, r1, k))
                         for k in ("num_diff", "omega", "irr_diff")}}, "families": {}}
        for b, fam in PART_B.items():
            q = FAM_Q[fam]
            is_ar = fam == "announced_random"
            ok0, f0 = assessable(gates, r0, fam)
            ok1, f1 = assessable(gates, r1, fam)
            t1 = t[r1][q]
            if kind == "st":
                rej = bool(holm_b.get(b, {}).get("rejected", False))
                status0 = "shifts" if raw_st_reading[{"B1": "S1", "B2": "S2", "B3": "S3"}[b]] == "shifts" \
                    else "does not shift"
            else:
                lo, hi = t1["ci95"]
                rej = bool(lo > 0 or hi < 0)
                status0 = XA.yn_status(t[r0][q], m[r0], ok0)[0]
            sign0 = _sign(t[r0][q]["estimate"])
            rd1 = XA.reading(t1, rej, m[r1]) if (ok0 and ok1) else "not assessable"
            ret = _retention_b(model, b, fam, r0, r1, vals, norms, tn, status0)
            dec = decide_posterior(assessable=ok0 and ok1, failed_gate=f0 or f1, status0=status0, sign0=sign0,
                                   pu_a=pua, reading1=rd1, sign1=_sign(t1["estimate"]), rho=ret["rho"]["reading"],
                                   rho_d=ret["rho_D"]["reading"], cs=cs["all"] if is_ar else None)
            dec["qualifiers"] = qualify(dec["category"], pu_a=pua, pu_o=puo, pu_i=pui,
                                        omega_ci90=ctl_t["omega"]["ci90"])
            if dec["category"] == "M":
                dec["residual_nats"] = t1["estimate"]
            comb = XA.combined(ret["rho_D"]["reading"], ret["rho"]["reading"])
            for v in ("rho", "rho_D"):
                ret[v]["reading"] = _mark_about0(ret[v]["reading"], is_ar, cs["all"])
            comb["reading"] = _mark_about0(comb["reading"], is_ar, cs["all"])
            if comb["reading"] == "disagree":
                comb["reason"] = "versions disagree: no size statement"
            ret["combined"] = comb
            diff = vals[r0][q] - vals[r1][q]
            fe = {"without": t[r0][q], "with": t1, "status_without": status0,
                  "reading_with": _readings_with_marks(rd1, is_ar, cs["all"], pua),
                  "reading_kind": "descriptive (unadjusted 95%)" if kind == "yn" else "Holm, family B-st",
                  "retention": ret, "decision": dec, "removed_nats": S.tsummary(diff),
                  "cluster_CR1": {"cluster": XA.CLUSTER[q],
                                  **S.cluster_summary(vals[r1][q], [str(i[XA.CLUSTER[q]]) for i in items])},
                  "neutral_split": neutral_split(sc[r1], q, pol[r1]), "polarity": polarity_values(sc[r1], q),
                  "flags": [G3_FLAG] if is_ar and not g[r1]["screening_assessable"] else []}
            res["families"][fam] = fe
        # B4 and the slope change (secondaries, never in a family)
        ok, failed = assessable(gates, r1, "announced_random")
        g4 = bool(g[r1]["calibration_assessable"])
        # B4 is not in the AR family and is not S4: no CS marking (6.1 and clarification 1 do not cover it).
        b4 = slope_reading(t[r1]["Q4"], g4) if ok else f"not assessable: {failed}"
        w0 = slope_reading(t[r0]["Q4"], bool(g[r0]["calibration_assessable"]))
        lab = slope_reading(t[r1]["label_slope"], g4)
        pattern = ("stated reliability followed" if w0 in ("about 0", "differs from both") and b4 == "about 1" else
                   "stated reliability not followed for the goal while followed for the label"
                   if b4 == "about 0" and lab == "about 1" else "neither pattern")
        res["B4"] = {**t[r1]["Q4"], "reading": b4, "without_reading": w0, "label_slope": t[r1]["label_slope"],
                     "label_slope_reading": lab, "pattern": pattern,
                     "slope_change": boot_mean(vals[r1]["Q4"] - vals[r0]["Q4"],
                                               seed_of(BOOT_SEED, "slope_change", model, r1))}
        pb[kind] = res
    out["part_b"] = pb
    out["combined"] = {fam: {"yn": pb["yn"]["families"][fam]["decision"]["category"],
                             "st": pb["st"]["families"][fam]["decision"]["category"],
                             **combine_readouts(pb["yn"]["families"][fam]["decision"]["category"],
                                                pb["st"]["families"][fam]["decision"]["category"])}
                       for fam in FAMILIES}

    # ------------------------------------------------------------------ other secondaries (7.3)
    sec: dict = {"sign_settled_failure": {r: _sign(t[r]["Q3"]["estimate"]) for r in READOUTS},
                 "goal_to_label_slope": {}}
    for r in READOUTS:
        tl = t[r]["label_slope"]
        if tl["ci95"][0] <= 0:
            sec["goal_to_label_slope"][r] = {"reading": "not applicable", "label_slope": tl}
            continue
        bt = XA.boot_simple_ratio(vals[r]["Q4"], vals[r]["label_slope"], seed_of(BOOT_SEED, "slope_ratio", model, r))
        lo, hi = bt["ci95"]
        rd = ("goal used like the label" if XA.RATIO_BAND[0] <= lo and hi <= XA.RATIO_BAND[1] else
              "goal used less than the label" if hi < XA.RATIO_BAND[0] else
              "goal used more than the label" if lo > XA.RATIO_BAND[1] else "not determined")
        sec["goal_to_label_slope"][r] = {**bt, "reading": rd, "label_slope": tl}
    out["secondaries"] = sec
    out["power_record"] = gates.get("power_record")
    return out


def not_run_entry(model: str, status: str) -> dict:
    """A model not run or refused is F in every family of every part (8.4: counts as not assessable)."""
    f = {"category": "F", "reason": status}
    return {"model": model, "status": status,
            "part_a": {"decisions": {k: dict(f) for k in FAMILIES}, "qualifier": {"announced_random": dict(f)}},
            "part_b": {k: {"families": {fam: {"decision": dict(f)} for fam in FAMILIES}} for k in PAIRS},
            "combined": {fam: {"yn": "F", "st": "F", **combine_readouts("F", "F")} for fam in FAMILIES}}


# ----------------------------------------------------------------------------- summary sentences (8.4)


def _cat(r: dict, part: str, fam: str) -> str:
    if part == "A":
        return r["part_a"]["decisions"][fam]["category"]
    return r["part_b"][part]["families"][fam]["decision"]["category"]


def selection_text(rc_models: dict[str, dict], models: tuple[str, ...]) -> str:
    """3.2: the selection and the triggering family, stated beside every summary sentence (from the run-condition
    record: each model's decision and, for "run", the families whose EXP1 yes/no status was "shifts")."""
    parts = []
    for m in models:
        r = rc_models.get(m)
        if r is None:
            parts.append(f"{m}: no run-condition entry")
        elif r.get("decision") == T.RUN:
            parts.append(f"{m}: run: EXP1 yes/no shifts in {', '.join(r.get('trigger_families') or []) or 'none'}")
        else:
            parts.append(f"{m}: {r.get('decision')}")
    return "selection (run condition W): " + "; ".join(parts)


def summary_sentences(per_model: dict[str, dict], models: tuple[str, ...], exp1: dict[str, dict],
                      rc_models: dict[str, dict]) -> dict:
    """8.4: "in k of n assessable models", models by name; "the models" only with all three models assessable and in
    one category (a not-run or refused model rules it out). Nothing is averaged. A model run with the EXP1 yes/no status
    absent carries no EXP1 comparison. 3.2: every entry carries the selection and the triggering family."""
    out: dict = {}
    sel = selection_text(rc_models, models)
    words = {"A": CATEGORY_WORDS_A, "st": CATEGORY_WORDS_B, "yn": CATEGORY_WORDS_B}
    for part in ("A", "st", "yn"):
        for fam in FAMILIES:
            cats = {m: _cat(per_model[m], part, fam) for m in models}
            ass = {m: c for m, c in cats.items() if c != "F"}
            na = sorted(m for m in models if cats[m] == "F")
            by: dict[str, list[str]] = {}
            for mm, c in ass.items():
                by.setdefault(c, []).append(mm)
            n = len(ass)
            same = len(by) == 1 and n == len(models) == 3
            head = (f"{n} assessable of {len(models)} models ({len(na)} not assessable or not run: "
                    f"{', '.join(na) or 'none'})")
            parts = [f"{c} ({words[part][c]}) in {len(ms)} of {n} assessable models: {', '.join(sorted(ms))}"
                     for c, ms in sorted(by.items())]
            sent = (f"The models: {head}, category {next(iter(by))}." if same else f"{head}: " + "; ".join(parts) + ".")
            tag = {"A": "part A (ST0 vs YN0)", "st": "part B, state (STP vs ST0)",
                   "yn": "part B, action question (YNP vs YN0, descriptive)"}[part]
            out[f"{part}|{fam}"] = {"part": tag, "family": fam, "sentence": sent, "the_models_allowed": bool(same),
                                    "by_category": by, "not_assessable_or_not_run": na,
                                    "selection": sel}
    out["exp1_comparison"] = {m: exp1[m] for m in models if m in exp1}
    return out


# ----------------------------------------------------------------------------- driver


def analyse(root: Path, params: PB.Params, run_condition: dict, run_condition_sha256: str) -> dict:
    """`run_condition_sha256`: SHA-256 of the record file; each gates file must carry it (as the scorer wrote it)."""
    XP.margin_r()
    items = B.items("evaluation")
    status, per = {}, {}
    for mdl in params.model_tags:
        done = root / mdl / "evaluation" / "DONE.json"
        status[mdl] = PB.model_status(root, mdl, params, complete=done.exists(), run_condition=run_condition)
    bad = [mdl for mdl, s in status.items() if s == "incomplete"]
    if bad:
        raise SystemExit(f"models incomplete and not marked not run (budget or access): {bad}")
    for mdl, s in status.items():
        if s != "complete":
            per[mdl] = not_run_entry(mdl, s)
            continue
        d = root / mdl
        gates = json.loads((d / "gates" / f"{mdl}.json").read_text())
        if gates.get("params_sha256") != params.sha256:
            raise SystemExit(f"{mdl}: gates were written under another addendum")
        if gates.get("run_condition_sha256") != run_condition_sha256:
            raise SystemExit(f"{mdl}: gates were written under another run-condition record")
        pp = d / "practice" / "scores.jsonl"
        if not pp.exists() or hashlib.sha256(pp.read_bytes()).hexdigest() != gates.get("practice_scores_sha256"):
            raise SystemExit(f"{mdl}: practice scores missing or changed since the gates were written")
        done = json.loads((d / "evaluation" / "DONE.json").read_text())
        check_one_backend(done, [json.loads(x) for x in pp.read_text().splitlines() if x.strip()], mdl)
        recs = []
        for name, sha in sorted(done["files"].items()):
            p = d / "evaluation" / name
            if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                raise SystemExit(f"{mdl}: {name} changed since DONE.json")
            recs += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
        check_one_backend(done, recs, mdl)
        per[mdl] = analyse_model(mdl, split_records(recs, items), gates, items)
    exp1 = {mdl: rec.get("exp1_yn_status") for mdl, rec in run_condition["models"].items()
            if rec.get("decision") == T.RUN}
    return {"design": "EXP1b", "params": params.record(), "params_sha256": params.sha256,
            "run_condition_exp1_sha256": run_condition["exp1_metrics_sha256"], "status": status, "models": per,
            "summary": summary_sentences(per, tuple(params.model_tags), exp1, run_condition["models"])}


def report(metrics: dict) -> str:
    cell = lambda x: f"{x['category']} ({x['reason']})"  # noqa: E731
    L = ["# EXP1b results (generated)", "", f"Addendum SHA-256: `{metrics['params_sha256']}`; EXP1 metrics SHA-256: "
         f"`{metrics['run_condition_exp1_sha256']}`", ""]
    L += [f"- {m}: {s}" for m, s in metrics["status"].items()]
    L += ["", "## Part A: the state question (ST0), reference: this run's action question (YN0)", "",
          "| Model | Announced random | Role qualifier (S5) | Settled success | Settled failure |", "|---|---|---|---|---|"]
    for m, r in metrics["models"].items():
        d = r["part_a"]["decisions"]
        L.append(f"| {m} | {cell(d['announced_random'])} | {cell(r['part_a']['qualifier']['announced_random'])} | "
                 f"{cell(d['settled_success'])} | {cell(d['settled_failure'])} |")
    for kind, title in (("st", "Part B, state question with the posterior (STP), reference: ST0 (family B-st, Holm)"),
                        ("yn", "Part B, action question with the posterior (YNP), reference: YN0 (descriptive)")):
        L += ["", f"## {title}", "", "| Model | Announced random | Settled success | Settled failure |", "|---|---|---|---|"]
        for m, r in metrics["models"].items():
            f = r["part_b"][kind]["families"]
            L.append(f"| {m} | " + " | ".join(cell(f[fam]["decision"]) for fam in FAMILIES) + " |")
    L += ["", "## Combined readouts (8.3), per cell family", ""]
    for m, r in metrics["models"].items():
        for fam in FAMILIES:
            c = r["combined"][fam]
            L.append(f"- {m}, {fam}: action question {c['yn']}, state question {c['st']}: {c['statement']}")
    L += ["", "## Summary sentences (8.4)", ""]
    L += [f"- {v['part']}, {v['family']}: {v['sentence']} [{v['selection']}]"
          for k, v in metrics["summary"].items() if "|" in k]
    L += ["", "## Reading notes", "",
          "- On the action question with the posterior (YNP), the announced-random readings \"vanishes\" and K, and "
          "retention \"about 0\", are qualified by the state readout's sensitivity (CS on ST0, 6.1 and 7.1), not by a "
          "sensitivity measured on YNP itself: the stricter reading the design text gives.",
          "- A pair of categories that the 8.3 table does not list (for example N with N, K with N, N with K, I with D) "
          "is reported as \"no row of 8.3 applies\"; the table does not cover every combination.",
          "- Where G4 failed on a readout, S4, B4 and the slope readings beside them are read only against 0 (6.1).",
          "", "Every contrast is the cue naming A minus the cue naming B on the same readout. Numbers: metrics.json."]
    return "\n".join(L) + "\n"


def write_outputs(metrics: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True, default=_json_default))
    (out / "report.md").write_text(report(metrics))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  {n}\n"
                                            for n in ("metrics.json", "report.md")))


def _json_default(x):
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.lsqb.analysis")
    ap.add_argument("--root", required=True)
    ap.add_argument("--params", required=True)
    ap.add_argument("--run-condition", required=True)
    ap.add_argument("--exp1-metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out.name}/metrics.json exists: the analysis runs once; refusing to overwrite")
    params = PB.load(a.params)
    rc = T.load_record(a.run_condition, a.exp1_metrics)
    metrics = analyse(Path(a.root), params, rc, hashlib.sha256(Path(a.run_condition).read_bytes()).hexdigest())
    write_outputs(metrics, out)
    print(json.dumps({k: v["sentence"] for k, v in metrics["summary"].items() if "|" in k}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
