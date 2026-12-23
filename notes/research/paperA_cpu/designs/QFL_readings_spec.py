"""QFL reading layer (design sections 5 and 11), written as standalone predicates.

Frozen with the design note QFL_question_free_closed_loop.md (tag research-QFL-design-frozen-2026-12-23).
Changes from the v3 reading module (confirming review of design v3; numbers are that review's items):
  * Finding 1: the two significant interaction readings are named by sign only ("outcome-readout contrast
    smaller" / "larger"; codes SM / LG, were QP / OL). The Sec. 6 interaction clause is a function of
    (R, I, Y), not of I alone. Every Section 11 row carries an ASSERTS predicate: what its text claims about
    the readings. The checks assert that whenever a row fires, its claims hold (FIRES implies ASSERTS).
  * Finding 1 (related) and 5: explanation Q's wording is "depends on the yes/no question" at every location;
    explanation C is one definition (cost reading and interaction "readout-invariant" or "larger").
  * Finding 1 (found by the new assertion check): the l.381 "reword" row also requires a yes/no cost.
  * Finding 2: compose() writes the two-reference text at every location, including rows that differ while the
    primary readings agree.
  * Minor 9: "readout-invariant" is "strictly inside" (-H, H), as the code always was.
Predicates for the contrast and replication readings are unchanged from v3.

This module is the specification that `wf/research/qfl/analyze.py` must reproduce (design section 12, test 7).
The p-value given to every predicate is the frozen analyze_dscl.holm output on p_flip_raw, as reported (4 decimals);
estimates and bounds are the 4-decimal values reported by analyze_dscl.paired_boot_and_flip (design section 5).
Constants: margin M = 0.25 interactions, half-interaction bound H = 0.5, ALPHA = 0.05 on Holm-adjusted p.
"""
from __future__ import annotations

M, H, ALPHA = 0.25, 0.5, 0.05

# ---- contrast readings: primary family (outcome readout) and yes/no family (unchanged from v3) ----
def _sig_cost(d, p):    return p < ALPHA and d >= M
def _sig_benefit(d, p): return p < ALPHA and d <= -M

CONTRAST_READINGS = {
    "cost present":                      lambda d, lo, hi, p: _sig_cost(d, p) and hi >= H,
    "small cost":                        lambda d, lo, hi, p: _sig_cost(d, p) and hi < H,
    "benefit":                           lambda d, lo, hi, p: _sig_benefit(d, p),
    "bounded below half an interaction": lambda d, lo, hi, p: hi < H and not _sig_cost(d, p) and not _sig_benefit(d, p),
    "not determined":                    lambda d, lo, hi, p: hi >= H and not _sig_cost(d, p) and not _sig_benefit(d, p),
}
CONTRAST_CODE = {"cost present": "CP", "small cost": "SC", "benefit": "BEN",
                 "bounded below half an interaction": "BND", "not determined": "ND"}

# ---- readout-interaction readings (I = outcome contrast minus yes/no contrast, same reference) ----
# Named by sign only (finding 1): a reading is a statement about the estimate, not a causal claim.
def _sm(d, p): return p < ALPHA and d <= -M
def _lg(d, p): return p < ALPHA and d >= M
def _inside(lo, hi): return lo > -H and hi < H          # strictly inside (minor 9)

INTERACTION_READINGS = {
    "outcome-readout contrast smaller": lambda d, lo, hi, p: _sm(d, p),
    "outcome-readout contrast larger":  lambda d, lo, hi, p: _lg(d, p),
    "readout-invariant":                lambda d, lo, hi, p: _inside(lo, hi) and not _sm(d, p) and not _lg(d, p),
    "not determined":                   lambda d, lo, hi, p: not _inside(lo, hi) and not _sm(d, p) and not _lg(d, p),
}
INTERACTION_CODE = {"outcome-readout contrast smaller": "SM", "outcome-readout contrast larger": "LG",
                    "readout-invariant": "RI", "not determined": "ND"}
V3_INTERACTION_NAME = {"outcome-readout contrast smaller": "question accounts for part of the cost",
                       "outcome-readout contrast larger": "outcome cost larger",
                       "readout-invariant": "readout-invariant", "not determined": "not determined"}

# ---- replication reading (unchanged from v3) ----
def replication_interval(q_est, q_lo, q_hi, d_est, d_lo, d_hi):
    se = (((q_hi - q_lo) / 3.92) ** 2 + ((d_hi - d_lo) / 3.92) ** 2) ** 0.5
    diff = q_est - d_est
    return diff, diff - 1.96 * se, diff + 1.96 * se

REPLICATION_READINGS = {
    "consistent with DS-CL": lambda lo, hi: lo <= 0 <= hi,
    "smaller than DS-CL":    lambda lo, hi: hi < 0,
    "larger than DS-CL":     lambda lo, hi: lo > 0,
}

DSCL = {
    "qwen3.5-9b":      {"B": (2.6778, 2.3722, 2.9944), "N": (2.8722, 2.5387, 3.2278)},
    "mistral-7b-v0.3": {"B": (-0.2222, -0.4889, 0.0612), "N": (-0.15, -0.4167, 0.1278)},
    "qwen3-8b":        {"B": (-2.0167, -2.4167, -1.6222), "N": (1.0111, 0.6556, 1.35)},
    "gemma4-31b-it":   {"B": (0.0889, -0.0611, 0.2389), "N": (0.0944, -0.0389, 0.2333)},
}


def which(readings: dict, *args) -> list[str]:
    return [k for k, f in readings.items() if f(*args)]


# ---- Section 11 ----
# Codes: contrast CP SC BEN BND ND NA; interaction SM LG RI ND NA; replication CONS SMALLER LARGER NA;
# recovery class (blind-referenced, only when R_B = CP) SUP BOTH NONE.
COST = {"CP", "SC"}
NOCOST = {"BND", "BEN"}


def q_supported(R, I, Y):
    """Explanation Q: no outcome cost, a yes/no cost, and the outcome-readout contrast significantly smaller."""
    return R in NOCOST and Y in COST and I == "SM"


def c_supported(R, I):
    """Explanation C (one definition, finding 5): a cost without the question, at the yes/no size or larger."""
    return R in COST and I in ("RI", "LG")


# Each row: (FIRES, ASSERTS, text). Arguments of every lambda: (R, I, Y, Rep, RB, rec).
# ASSERTS encodes what the row's text claims; it must hold whenever FIRES holds (Part B2 of the checks).
T = True
LOCATIONS = {
    # Sec. 6 l.300-303, base sentence, by R (unchanged from v3)
    "S6": {
        "S6.cost":    (lambda R, I, Y, Rep, RB, rec: R == "CP",  lambda R, I, Y, Rep, RB, rec: R == "CP",
                       "The cost reappears without the question"),
        "S6.small":   (lambda R, I, Y, Rep, RB, rec: R == "SC",  lambda R, I, Y, Rep, RB, rec: R == "SC",
                       "The cost reappears without the question, below half an interaction (under a fifth of DS-CL's 2.68)"),
        "S6.bounded": (lambda R, I, Y, Rep, RB, rec: R == "BND", lambda R, I, Y, Rep, RB, rec: R == "BND",
                       "No cost of half an interaction or more without the question"),
        "S6.benefit": (lambda R, I, Y, Rep, RB, rec: R == "BEN", lambda R, I, Y, Rep, RB, rec: R == "BEN",
                       "Without the question, the true objective saves interactions"),
        "S6.nd":      (lambda R, I, Y, Rep, RB, rec: R == "ND",  lambda R, I, Y, Rep, RB, rec: R == "ND",
                       "Not determined without the question"),
        "S6.na":      (lambda R, I, Y, Rep, RB, rec: R == "NA",  lambda R, I, Y, Rep, RB, rec: R == "NA",
                       "Not assessable (gate)"),
    },
    # Sec. 6 appended interaction clause: a function of (R, I, Y) (finding 1)
    "S6.I": {
        "I.part":   (lambda R, I, Y, Rep, RB, rec: I == "SM" and Y in COST and R in COST,
                     lambda R, I, Y, Rep, RB, rec: I == "SM" and Y in COST and R in COST,
                     "The question accounts for part of the yes/no cost; a cost remains without it (interaction and interval given)"),
        "I.Q":      (lambda R, I, Y, Rep, RB, rec: q_supported(R, I, Y),
                     lambda R, I, Y, Rep, RB, rec: I == "SM" and Y in COST and R in NOCOST,
                     "The yes/no cost depends on the yes/no question (explanation Q; interaction and interval given)"),
        "I.larger": (lambda R, I, Y, Rep, RB, rec: I == "LG" and R in COST,
                     lambda R, I, Y, Rep, RB, rec: I == "LG" and R in COST,
                     "The cost is larger without the question (interaction and interval given)"),
        "I.ri":     (lambda R, I, Y, Rep, RB, rec: I == "RI",
                     lambda R, I, Y, Rep, RB, rec: I == "RI",
                     "The outcome-readout and yes/no contrasts differ by less than half an interaction (interaction and interval given)"),
        "I.nd":     (lambda R, I, Y, Rep, RB, rec: I == "ND",
                     lambda R, I, Y, Rep, RB, rec: I == "ND",
                     "The difference between the readouts is not determined (interaction and interval given)"),
        "I.diff":   (lambda R, I, Y, Rep, RB, rec: (I == "SM" and not (Y in COST and (R in COST or R in NOCOST)))
                                                    or (I == "LG" and R not in COST),
                     lambda R, I, Y, Rep, RB, rec: I in ("SM", "LG"),
                     "The outcome-minus-yes/no difference is [I] [interval] (no cost claim)"),
        "I.na":     (lambda R, I, Y, Rep, RB, rec: I == "NA",
                     lambda R, I, Y, Rep, RB, rec: I == "NA",
                     "(no clause)"),
    },
    # Sec. 6 in-loop yes/no figure (+2.68), by Y and Rep (unchanged from v3)
    "YN": {
        "YN.replicated":     (lambda R, I, Y, Rep, RB, rec: Y in COST and Rep == "CONS",
                              lambda R, I, Y, Rep, RB, rec: Y in COST and Rep == "CONS",
                              "Add: replicated on fresh episodes (QFL, N = 900, estimate and interval); 2.68 kept"),
        "YN.differs":        (lambda R, I, Y, Rep, RB, rec: Y in COST and Rep in ("SMALLER", "LARGER"),
                              lambda R, I, Y, Rep, RB, rec: Y in COST and Rep in ("SMALLER", "LARGER"),
                              "Sec. 6 gives both runs, naming each"),
        "YN.not_replicated": (lambda R, I, Y, Rep, RB, rec: Y in NOCOST,
                              lambda R, I, Y, Rep, RB, rec: Y in NOCOST,
                              "The in-loop yes/no cost did not replicate on fresh episodes (QFL value given)"),
        "YN.nd":             (lambda R, I, Y, Rep, RB, rec: Y == "ND", lambda R, I, Y, Rep, RB, rec: Y == "ND",
                              "Replication not determined (QFL value given); DS-CL figure kept with this noted"),
        "YN.na":             (lambda R, I, Y, Rep, RB, rec: Y == "NA", lambda R, I, Y, Rep, RB, rec: Y == "NA",
                              "Yes/no arms not assessable (gate); no change"),
    },
    # Limitations l.381: task-progress caveat for crafting
    "L381": {
        "L381.drop":   (lambda R, I, Y, Rep, RB, rec: c_supported(R, I),
                        lambda R, I, Y, Rep, RB, rec: c_supported(R, I),
                        "Drop the task-progress caveat for crafting (explanation C)"),
        "L381.reword": (lambda R, I, Y, Rep, RB, rec: R in COST and I == "SM" and Y in COST,
                        lambda R, I, Y, Rep, RB, rec: R in COST and I == "SM" and Y in COST,
                        "Reword: part of the crafting cost is the question; a cost remains without it"),
        "L381.Q":      (lambda R, I, Y, Rep, RB, rec: q_supported(R, I, Y),
                        lambda R, I, Y, Rep, RB, rec: q_supported(R, I, Y),
                        "The crafting cost is not shown without the question; it depends on the yes/no question (explanation Q)"),
        "L381.keep":   (lambda R, I, Y, Rep, RB, rec: not c_supported(R, I) and not (R in COST and I == "SM" and Y in COST)
                                                      and not q_supported(R, I, Y),
                        lambda R, I, Y, Rep, RB, rec: T, "Caveat unchanged"),
    },
    # Abstract, closed-loop clause
    "ABS": {
        "ABS.unreplicated": (lambda R, I, Y, Rep, RB, rec: Y in NOCOST or Y == "ND",
                             lambda R, I, Y, Rep, RB, rec: Y in NOCOST or Y == "ND",
                             "The closed-loop cost was found in one run (DS-CL) and was not replicated, or not determined, in a second (QFL)"),
        "ABS.Q":            (lambda R, I, Y, Rep, RB, rec: q_supported(R, I, Y),
                             lambda R, I, Y, Rep, RB, rec: q_supported(R, I, Y),
                             "The 30% figure depends on the yes/no question (explanation Q)"),
        "ABS.holds":        (lambda R, I, Y, Rep, RB, rec: Y in COST and c_supported(R, I),
                             lambda R, I, Y, Rep, RB, rec: Y in COST and c_supported(R, I),
                             "The cost holds with or without the question (outcome-readout figure given; explanation C)"),
        "ABS.both":         (lambda R, I, Y, Rep, RB, rec: Y in COST and R in COST and I == "SM",
                             lambda R, I, Y, Rep, RB, rec: Y in COST and R in COST and I == "SM",
                             "Give the outcome-readout figure beside the yes/no figure"),
        "ABS.keep":         (lambda R, I, Y, Rep, RB, rec: Y == "NA" or (Y in COST and not q_supported(R, I, Y)
                                                          and not c_supported(R, I) and not (R in COST and I == "SM")),
                             lambda R, I, Y, Rep, RB, rec: T, "Unchanged"),
    },
    # Abstract figure (30% / 2.68), unchanged
    "ABSFIG": {
        "FIG.keep":  (lambda R, I, Y, Rep, RB, rec: Y in COST and Rep == "CONS",
                      lambda R, I, Y, Rep, RB, rec: Y in COST and Rep == "CONS", "Figure kept"),
        "FIG.both":  (lambda R, I, Y, Rep, RB, rec: Y in COST and Rep in ("SMALLER", "LARGER"),
                      lambda R, I, Y, Rep, RB, rec: Y in COST and Rep in ("SMALLER", "LARGER"), "Both runs' figures"),
        "FIG.byABS": (lambda R, I, Y, Rep, RB, rec: Y not in COST, lambda R, I, Y, Rep, RB, rec: T,
                      "Set by the abstract clause"),
    },
    # Intro l.68 (mechanism sentence)
    "INTRO68": {
        "68.Q":    (lambda R, I, Y, Rep, RB, rec: q_supported(R, I, Y),
                    lambda R, I, Y, Rep, RB, rec: q_supported(R, I, Y), "Depends on the yes/no question (explanation Q)"),
        "68.both": (lambda R, I, Y, Rep, RB, rec: not q_supported(R, I, Y) and RB == "CP" and rec == "BOTH",
                    lambda R, I, Y, Rep, RB, rec: RB == "CP" and rec == "BOTH", "Both mechanisms matter in the loop"),
        "68.keep": (lambda R, I, Y, Rep, RB, rec: not q_supported(R, I, Y) and not (RB == "CP" and rec == "BOTH"),
                    lambda R, I, Y, Rep, RB, rec: T, "Unchanged"),
    },
    # l.319-320 recovery (blind-referenced; only when R_B = CP), unchanged
    "L319": {
        "319.sup":    (lambda R, I, Y, Rep, RB, rec: RB == "CP" and rec == "SUP",
                       lambda R, I, Y, Rep, RB, rec: RB == "CP" and rec == "SUP", "Suppression sentence"),
        "319.both":   (lambda R, I, Y, Rep, RB, rec: RB == "CP" and rec == "BOTH",
                       lambda R, I, Y, Rep, RB, rec: RB == "CP" and rec == "BOTH", "Same sentence plus intro edit"),
        "319.none":   (lambda R, I, Y, Rep, RB, rec: RB == "CP" and rec == "NONE",
                       lambda R, I, Y, Rep, RB, rec: RB == "CP", "Figures reported, no mechanism sentence"),
        "319.absent": (lambda R, I, Y, Rep, RB, rec: RB != "CP", lambda R, I, Y, Rep, RB, rec: T, "No recovery sentence"),
    },
}

# The per-reference readings each location's rows depend on (verified by Part B4 of the checks).
LOC_ARGS = {"S6": {"R"}, "S6.I": {"R", "I", "Y"}, "YN": {"Y", "Rep"}, "L381": {"R", "I", "Y"},
            "ABS": {"R", "I", "Y"}, "ABSFIG": {"Y", "Rep"}, "INTRO68": {"R", "I", "Y"}, "L319": set()}

DISAGREEMENT = {   # direction sentences, applied when R_B != R_N (unchanged from v3)
    "line presence (explanation N)": lambda RB, RN: RB in COST and RN in NOCOST,
    "goal-blind prompt atypical":    lambda RB, RN: RN in COST and RB in NOCOST,
    "size differs by reference":     lambda RB, RN: (RB in COST and RN in COST) or (RB in NOCOST and RN in NOCOST),
    "one reference not determined or not assessable":
                                     lambda RB, RN: RB in ("ND", "NA") or RN in ("ND", "NA"),
}


def row(loc, R, I, Y, Rep, RB, rec):
    hits = [k for k, (f, a, t) in LOCATIONS[loc].items() if f(R, I, Y, Rep, RB, rec)]
    assert len(hits) == 1, (loc, R, I, Y, Rep, RB, rec, hits)
    return hits[0]


def compose(loc, blind: dict, neutral: dict, RB, rec):
    """Combination rule of Section 11 (v4). blind / neutral: dicts with keys R, I, Y, Rep for that reference
    (blind["R"] == RB). Returns a dict describing the text; raises if the text is not well defined."""
    rb = row(loc, blind["R"], blind["I"], blind["Y"], blind["Rep"], RB, rec)
    rn = row(loc, neutral["R"], neutral["I"], neutral["Y"], neutral["Rep"], RB, rec)
    if rb == rn:
        return {"kind": "same", "row": rn}
    differing = sorted(k for k in LOC_ARGS[loc] if blind[k] != neutral[k])
    assert differing, ("rows differ but no reading this location uses differs", loc, blind, neutral)
    out = {"kind": "differ", "claim": rn, "beside": rb, "stated_per_reference": differing}
    if blind["R"] != neutral["R"]:
        d = which(DISAGREEMENT, blind["R"], neutral["R"])
        assert len(d) == 1, ("direction sentence not unique", blind["R"], neutral["R"], d)
        out["direction"] = d[0]
    else:
        out["direction"] = None          # primary readings agree: no direction sentence (finding 2)
    return out


# ---- v3's Sec. 6 interaction clause and l.381 reword row, with what their text claims (for the
# discrimination check: the v4 assertion check must find violations in v3's rows) ----
V3_S6I = {   # fires on I alone (v3 codes QP == SM, OL == LG)
    "I.qp": (lambda R, I, Y: I == "SM", "The question accounts for part of the yes/no cost"),
    "I.ol": (lambda R, I, Y: I == "LG", "The cost is larger without the question"),
    "I.ri": (lambda R, I, Y: I == "RI", "Its size does not depend on the readout"),
    "I.nd": (lambda R, I, Y: I == "ND", "The size comparison between readouts is not determined"),
    "I.na": (lambda R, I, Y: I == "NA", "(no clause)"),
}
# Claims of each v3 clause. "reviewer": the reading of the confirming review of v3 (qp claims a yes/no cost; ol claims an
# outcome cost). "strict": qp's "part" also claims that a cost remains without the question.
V3_S6I_ASSERTS = {
    "reviewer": {"I.qp": lambda R, I, Y: Y in COST, "I.ol": lambda R, I, Y: R in COST},
    "strict":   {"I.qp": lambda R, I, Y: Y in COST and R in COST, "I.ol": lambda R, I, Y: R in COST},
}
V3_L381_REWORD = (lambda R, I, Y: R in COST and I == "SM", lambda R, I, Y: Y in COST)
