"""EXP3 decision layer: format sensitivity (design Section 10.3), decision tables (Sections 11.1 and 11.2),
statement texts and the attribution statements of Section 11.3.

Verdict categories are the five strings of `exp3_stats.CATS`. Rows are evaluated top to bottom; the first row
whose condition holds applies. A specificity statement (a shift "specific to" or "a property of" the yes/no
question) is emitted only in rows 5, 7 and 9 and in the S1 clause of rows 2 and 3 (test 8 checks this).
"""
from __future__ import annotations

from typing import Any

from wf.research.ds_pa.exp3_stats import CATS, collapse

NMC, FULL, SMALL, OPP, ND = CATS
FORMAT_ND = "not determined (format-sensitive)"
NAMES = {"D": "within-state discrimination (P1)", "N": "useful non-goal acceptance (P2)",
         "G": "goal-related failure acceptance (P3)"}


# ------------------------------------------------------------------------------------------------ Section 10.3
def format_sensitivity(cat_F: str, cat_R: str) -> dict[str, Any]:
    """Collapse both verdicts to survives / nmc / opposite / nd. If the L_F verdict is one of the first three and
    the L_R verdict is a different one of the first three, the verdict becomes "not determined (format-sensitive)".
    If the L_R verdict is "not determined", the L_F verdict stands (L_R reported beside it)."""
    cf, cr = collapse(cat_F), collapse(cat_R)
    if cf != "nd" and cr != "nd" and cf != cr:
        return {"category": ND, "label": FORMAT_ND, "format_sensitive": True, "L_F": cat_F, "L_R": cat_R}
    return {"category": cat_F, "label": cat_F, "format_sensitive": False, "L_F": cat_F, "L_R": cat_R}


def _c(cat: str) -> str:
    """S (survives), M (no material change), O (opposite), U (not determined)."""
    return {"survives": "S", "nmc": "M", "opposite": "O", "nd": "U"}[collapse(cat)]


# ------------------------------------------------------------------------------------------------ Section 11.1
def row_11_1(D: str, N: str, G: str, S1: str, gate_failed: bool) -> int:
    if gate_failed:
        return 0
    d, n, g, s1 = _c(D), _c(N), _c(G), _c(S1)
    if "O" in (d, n, g):
        return 1
    if n == "S" and g == "S":
        if d == "S":
            return 2 if all(x == FULL for x in (D, N, G)) else 3
        return 4
    if g == "S" and n == "M":
        return 5
    if g == "S" and n == "U":
        return 6
    if n == "S" and g == "M":
        return 7
    if n == "S" and g == "U":
        return 8
    if n == "M" and g == "M":
        if d == "M":
            return 9 if s1 == "M" else 10
        return 11 if d == "S" else 12
    return 13


def row_11_2(D: str, N: str, G: str, gate_failed: bool) -> str:
    if gate_failed:
        return "G0"
    cs = [_c(x) for x in (D, N, G)]
    if "S" in cs and "O" in cs:
        return "G1"
    if "S" in cs:
        return "G2"
    if "O" in cs:
        return "G3"
    if all(c == "M" for c in cs):
        return "G4"
    return "G5"


# ------------------------------------------------------------------------------------------------ statements
def _fmt(x: Any, nd: int = 3) -> str:
    return "NA" if x is None else f"{x:+.{nd}f}"


def component_text(comp: str, cat: str, paired: dict | None) -> str:
    """Component wording; a "survives, smaller" component is worded "survives, materially smaller" with its paired
    question-free-minus-yes/no difference."""
    if cat == SMALL:
        p = paired or {}
        ci = p.get("ci95") or [None, None]
        lab = " (cross-backend)" if p.get("cross_backend") else (" (mixed-hardware)" if p.get("mixed_hardware") else "")
        return (f"{NAMES[comp]}: survives, materially smaller (question-free {_fmt(p.get('qf'))}, yes/no "
                f"{_fmt(p.get('yn'))}, paired difference {_fmt(p.get('diff'))} [{_fmt(ci[0])}, {_fmt(ci[1])}]{lab})")
    return f"{NAMES[comp]}: {cat}"


ROW_TEXT = {
    0: "Not assessable ({failed}); the yes/no result's qualification stays unchanged; this is not evidence for or "
       "against the task-progress reading.",
    1: "Each component is reported with its verdict; no composition statement about predicted feasibility for this "
       "model; the readout is not changed after the fact.",
    2: "Composition survives: read without a question, from the predicted next observation, the true task still "
       "lowers within-state discrimination, rejects useful non-goal actions (mostly navigation moves) and accepts "
       "goal-related failures. The qualification that the DS-PA result concerns yes/no verifier decisions rather "
       "than feasibility prediction can be narrowed to a note for this model.",
    3: "Composition survives, with the named components materially smaller: read without a question, from the "
       "predicted next observation, the true task still lowers within-state discrimination, rejects useful "
       "non-goal actions (mostly navigation moves) and accepts goal-related failures. The qualification that the "
       "DS-PA result concerns yes/no verifier decisions rather than feasibility prediction can be narrowed to a "
       "note for this model.",
    4: "Both composition components survive without a question; whether within-state discrimination falls is not "
       "shown by this readout.",
    5: "Without a question, the true task still makes goal-related failing actions look feasible; the rejection of "
       "useful non-goal actions, which in this population are mostly navigation (`go to`) moves, is specific to "
       "the yes/no question. Within-state discrimination (P1): {D}.",
    6: "Goal-related failures are still accepted more without a question; whether the rejection of useful "
       "non-goal (mostly navigation) actions survives is not determined.",
    7: "Without a question, the true task still rejects useful non-goal (mostly navigation) actions; the extra "
       "acceptance of goal-related failures is specific to the yes/no question. Within-state discrimination (P1): "
       "{D}.",
    8: "Useful non-goal (mostly navigation) actions are still rejected more without a question; whether "
       "goal-related failures are still accepted more is not determined.",
    9: "For this model the composition shift is a property of how the yes/no question is answered under a task; "
       "the predicted next observation does not show it. The DS-PA result is then described for this model as a "
       "finding about yes/no verifiers, not about world-model feasibility prediction.",
    10: "The composition shift is not shown by the next-observation readout; S1 (version a) is reported beside it "
        "({S1}), and the statement is not strengthened to \"a property of the question\".",
    11: "Within-state discrimination still falls without a question, but neither composition component shifts.",
    12: "Neither composition component shifts without a question; the discrimination change is not determined.",
    13: "The question-free readout cannot say whether the composition shift survives for this model; the existing "
        "qualification stays unchanged.",
}
S1_CLAUSE = ("The first-move collapse was a property of the question, while the composition shift is not "
             "(S1 version a: no material change).")
ROW13_D = "Within-state discrimination still falls."
SPECIFIC_ROWS = {5, 7, 9}

GEMMA_TEXT = {
    "G0": "Not assessable ({failed}); the existing Gemma-4-31B-it statement stays a yes/no statement.",
    "G1": "Mixed directions; each component reported; no summary statement.",
    "G2": "The question-free readout shows a shift the yes/no readout did not; reported as a new per-model finding, "
          "and the existing statement that Gemma-4-31B-it shows neither change is qualified as a statement about "
          "the yes/no readout.",
    "G3": "A shift opposite to the other models' yes/no direction; reported as such.",
    "G4": "Neither readout shows a change, which strengthens the existing statement.",
    "G5": "Not determined for this readout; the existing statement stays a yes/no statement.",
}


def decide(verdicts: dict[str, str], s1: str, gate_failed: bool, failed: str = "", paired: dict | None = None,
           gemma: bool = False) -> dict[str, Any]:
    """verdicts: {"D","N","G"} -> category after format sensitivity (a format-sensitive verdict is ND).
    s1: S1 version (a) category. paired: {"D","N","G"} -> paired QF-YN dict, used for "survives, smaller"."""
    D, N, G = verdicts["D"], verdicts["N"], verdicts["G"]
    paired = paired or {}
    comps = [component_text(k, verdicts[k], paired.get(k)) for k in ("D", "N", "G")]
    if gemma:
        row = row_11_2(D, N, G, gate_failed)
        text = GEMMA_TEXT[row].format(failed=failed or "gate failed")
        return {"table": "11.2", "row": row, "statement": text, "components": [] if row == "G0" else comps,
                "specificity": False}
    row = row_11_1(D, N, G, s1, gate_failed)
    text = ROW_TEXT[row].format(failed=failed or "gate failed", D=D, S1=s1)
    specificity = row in SPECIFIC_ROWS
    if row in (2, 3) and s1 == NMC:
        text += " " + S1_CLAUSE
        specificity = True
    if row == 13 and collapse(D) == "survives":
        text += " " + ROW13_D
    return {"table": "11.1", "row": row, "statement": text, "components": [] if row == 0 else comps,
            "specificity": specificity}


# ------------------------------------------------------------------------------------------------ Section 11.3
# "In the same direction as the primary" (Section 11.3; design note Section 16, C18):
#   "primary_estimate"  the sign of the primary's own question-free estimate on L_F;
#   "yesno_direction"   the direction of the yes/no effect, i.e. the positive side of the signed estimate of
#                       Section 10.2 (sign * contrast > 0, sign = exp3_stats.SIGN of the primary).
#   None                not fixed: the analysis refuses (exit 4).
# Fixed by the owner 2026-12-20: "primary_estimate" (C18; revision record Section 15).
ATTRIBUTION_DIRECTIONS = ("primary_estimate", "yesno_direction")
ATTRIBUTION_DIRECTION: str | None = "primary_estimate"
ATTRIBUTION_DIRECTION_SOURCE = "design note Section 16 (Implementation clarifications 2026-12-20), item C18"

# Attribution eligibility (Section 11.3 as revised 2026-12-20, owner decision before freeze; design note C21).
# Only a primary whose final verdict (after the format-sensitivity step of Section 10.3) establishes a shift can
# receive an explanatory attribution label (the role statement, the object-identity statement): "survives, full
# size", "survives, smaller" or "opposite direction". A primary that is "no material change" (equivalent to zero
# within the margin) or "not determined" (any label, including format-sensitive) has no established shift to
# explain: its attribution contrasts are still computed and reported, under a separate key and a label saying they
# attribute nothing, and neither statement is evaluated (value None, never one of STATEMENT_VALUES).
ATTRIBUTION_ELIGIBLE = (FULL, SMALL, OPP)
ATTRIBUTION_ELIGIBILITY_SOURCE = "design note Section 11.3 (revised 2026-12-20) and Section 16, item C21"
NOT_ATTRIBUTING_STATUS = "reported (unadjusted; attributes nothing)"
# Values of the role and object-identity statements for an eligible primary (review M1, 2026-12-20, before the freeze).
# Three values, so that a gated condition is never reported with the value of an indeterminate or opposing contrast:
#   "licensed"        the contrast is in the same direction as the primary (C18) and its 95% envelope excludes zero;
#   "not licensed"    the contrast was computed (its condition passed G2 criteria 2 and 3) but its 95% envelope
#                     includes zero or it points the other way: an unadjusted non-finding, not evidence against;
#   "not assessable"  the condition the statement needs (note, or swapped) failed G2 criterion 2 or 3, so the
#                     contrast was not computed; the criterion is named.
# For an ineligible primary (C21) the statements are None: not evaluated, for or against. The values are strings:
# compare with these constants, never by truthiness. The reason for each value is in "statement_reasons".
STATEMENT_LICENSED = "licensed"
STATEMENT_NOT_LICENSED = "not licensed"
STATEMENT_NOT_ASSESSABLE = "not assessable"
STATEMENT_VALUES = (STATEMENT_LICENSED, STATEMENT_NOT_LICENSED, STATEMENT_NOT_ASSESSABLE)
STATEMENT_CONTRAST = {"role_statement": "aware-note", "object_identity_statement": "aware-swapped"}
NO_ATTRIBUTION_TEXT = ("No attribution: the primary's verdict is \"{label}\", so there is no established shift to "
                       "explain. The contrasts are computed and reported for completeness only; they attribute "
                       "nothing, and no role or object-identity statement is made, for or against.")


def attribution(primary_est: float | None, contrasts: dict[str, dict | None], cond_pass: dict[str, bool],
                failed: dict[str, str] | None = None, swapped: bool = False, sign: int | None = None,
                direction: str | None = None, primary_category: str | None = None,
                primary_label: str | None = None) -> dict[str, Any]:
    """Attribution contrasts beside a primary (unadjusted, outside the Holm family).

    contrasts: name -> stats dict (estimate, env95) for "aware-neutral", "neutral-blind", "note-blind",
    "aware-note" and, if swapped, "aware-swapped", "swapped-blind". cond_pass: condition -> G2 criteria 2 and 3
    passed. "Same direction" follows `direction` (C18): "primary_estimate" (the sign of the primary's own estimate)
    or "yesno_direction" (sign * estimate > 0, the Section 10.2 signed direction; needs `sign`).
    primary_category: the primary's final verdict category (one of exp3_stats.CATS, after Section 10.3); it decides
    eligibility (C21). primary_label: the final label (e.g. "not determined (format-sensitive)"), for the text.

    Returns, for an eligible primary: {"primary_verdict", "attribution_eligible": True, "direction_rule",
    "contrasts": {...}, "role_statement": one of STATEMENT_VALUES[, "object_identity_statement": one of
    STATEMENT_VALUES], "statement_reasons": {statement: text}}; for an ineligible one:
    {"primary_verdict", "attribution_eligible": False, "direction_rule", "contrasts_not_attributing": {...},
    "no_attribution": text, "role_statement": None[, "object_identity_statement": None]}."""
    if direction not in ATTRIBUTION_DIRECTIONS:
        raise ValueError(f"attribution direction {direction!r} not in {ATTRIBUTION_DIRECTIONS} (C18)")
    if direction == "yesno_direction" and sign not in (-1, 1):
        raise ValueError("yesno_direction needs the primary's Section 10.2 sign (+1 or -1)")
    if primary_category not in CATS:
        raise ValueError(f"primary_category {primary_category!r} not in {CATS} (C21: eligibility needs the verdict)")
    eligible = primary_category in ATTRIBUTION_ELIGIBLE
    failed = failed or {}
    names = ["aware-neutral", "neutral-blind", "note-blind", "aware-note"]
    if swapped:
        names += ["aware-swapped", "swapped-blind"]
    con: dict[str, Any] = {}
    for nm in names:
        conds = [c for c in nm.split("-") if c not in ("aware", "blind")]
        bad = [c for c in conds if not cond_pass.get(c, False)]
        if bad:
            con[nm] = {"status": "not assessable",
                       "criterion": "; ".join(f"{c}: {failed.get(c, 'G2 criterion 2 or 3 failed')}" for c in bad)}
        else:
            con[nm] = {"status": "reported (unadjusted)" if eligible else NOT_ATTRIBUTING_STATUS,
                       "result": contrasts.get(nm)}

    out: dict[str, Any] = {"primary_verdict": primary_label or primary_category, "attribution_eligible": eligible,
                           "direction_rule": direction}
    if not eligible:
        out["contrasts_not_attributing"] = con
        out["no_attribution"] = NO_ATTRIBUTION_TEXT.format(label=primary_label or primary_category)
        out["role_statement"] = None
        if swapped:
            out["object_identity_statement"] = None
        return out

    def _statement(nm: str) -> tuple[str, str]:
        c = con[nm]
        if c["status"] == "not assessable":
            return STATEMENT_NOT_ASSESSABLE, f"{nm} not assessable ({c['criterion']})"
        r = c.get("result")
        if not r or r.get("estimate") is None:
            return STATEMENT_NOT_LICENSED, f"{nm}: no estimate"
        lo, hi = r["env95"]
        if direction == "yesno_direction":
            same = sign * r["estimate"] > 0
        else:
            if primary_est is None or primary_est == 0:
                return STATEMENT_NOT_LICENSED, f"{nm}: the primary's direction is undefined (estimate 0 or missing)"
            same = (r["estimate"] > 0) == (primary_est > 0)
        excl = lo > 0 or hi < 0
        if same and excl:
            return STATEMENT_LICENSED, f"{nm} in the primary's direction ({direction}), 95% envelope excludes zero"
        why = [w for w, bad in (("95% envelope includes zero", not excl),
                                (f"estimate in the other direction from the primary ({direction})", not same)) if bad]
        return STATEMENT_NOT_LICENSED, f"{nm}: " + "; ".join(why)

    out["contrasts"] = con
    out["statement_reasons"] = {}
    for st in ("role_statement",) + (("object_identity_statement",) if swapped else ()):
        out[st], out["statement_reasons"][st] = _statement(STATEMENT_CONTRAST[st])
    return out
