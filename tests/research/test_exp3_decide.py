"""EXP3 design Section 13 test 8: verdict and decision tables (Sections 10.3, 11.1, 11.2, 11.3)."""
from __future__ import annotations

import itertools

import pytest

from wf.research.ds_pa import exp3_decide as X
from wf.research.ds_pa.exp3_stats import CATS

NMC, FULL, SMALL, OPP, ND = CATS
S_ = (FULL, SMALL)


def _disjoint_11_1(D, N, G, S1):
    """Independent, mutually exclusive restatement of rows 1-13 (the note's exhaustiveness paragraph)."""
    sv = lambda x: x in S_
    hits = []
    if OPP in (D, N, G):
        hits.append(1)
    else:
        if sv(N) and sv(G) and sv(D) and D == N == G == FULL:
            hits.append(2)
        if sv(N) and sv(G) and sv(D) and not (D == N == G == FULL):
            hits.append(3)
        if sv(N) and sv(G) and D in (NMC, ND):
            hits.append(4)
        if sv(G) and N == NMC:
            hits.append(5)
        if sv(G) and N == ND:
            hits.append(6)
        if sv(N) and G == NMC:
            hits.append(7)
        if sv(N) and G == ND:
            hits.append(8)
        if N == G == D == NMC and S1 == NMC:
            hits.append(9)
        if N == G == D == NMC and S1 != NMC:
            hits.append(10)
        if N == G == NMC and sv(D):
            hits.append(11)
        if N == G == NMC and D == ND:
            hits.append(12)
        if N in (NMC, ND) and G in (NMC, ND) and ND in (N, G):
            hits.append(13)
    return hits


def test8_every_combination_maps_to_one_row_11_1():
    seen = set()
    for D, N, G, S1 in itertools.product(CATS, CATS, CATS, CATS):
        hits = _disjoint_11_1(D, N, G, S1)
        assert len(hits) == 1, (D, N, G, S1, hits)
        r = X.decide({"D": D, "N": N, "G": G}, S1, gate_failed=False)
        assert r["row"] == hits[0]
        seen.add(r["row"])
        assert X.decide({"D": D, "N": N, "G": G}, S1, gate_failed=True, failed="G1 Q1")["row"] == 0
    assert seen == set(range(1, 14))


def _disjoint_11_2(D, N, G):
    cs = [x for x in (D, N, G)]
    s = sum(c in S_ for c in cs)
    o = sum(c == OPP for c in cs)
    hits = []
    if s and o:
        hits.append("G1")
    if s and not o:
        hits.append("G2")
    if o and not s:
        hits.append("G3")
    if not s and not o and all(c == NMC for c in cs):
        hits.append("G4")
    if not s and not o and ND in cs:
        hits.append("G5")
    return hits


def test8_every_combination_maps_to_one_row_11_2():
    seen = set()
    for D, N, G, S1 in itertools.product(CATS, CATS, CATS, CATS):
        hits = _disjoint_11_2(D, N, G)
        assert len(hits) == 1
        r = X.decide({"D": D, "N": N, "G": G}, S1, gate_failed=False, gemma=True)
        assert r["row"] == hits[0] and r["specificity"] is False
        seen.add(r["row"])
    assert X.decide({"D": FULL, "N": FULL, "G": FULL}, NMC, True, gemma=True)["row"] == "G0"
    assert seen == {"G1", "G2", "G3", "G4", "G5"}


SPEC_WORDS = ("specific to", "property of")


def test8_specificity_only_where_licensed():
    for D, N, G, S1 in itertools.product(CATS, CATS, CATS, CATS):
        r = X.decide({"D": D, "N": N, "G": G}, S1, gate_failed=False)
        txt = r["statement"]
        has_words = any(w in txt and "not strengthened" not in txt for w in SPEC_WORDS)
        assert has_words == r["specificity"], (r["row"], txt)
        if r["specificity"]:
            assert r["row"] in (2, 3, 5, 7, 9)
            rests = {5: [N], 7: [G], 9: [D, N, G, S1], 2: [S1], 3: [S1]}[r["row"]]
            assert all(x == NMC for x in rests)
            assert ND not in rests
        if r["row"] in (2, 3):
            assert r["specificity"] == (S1 == NMC)


def test8_smaller_worded_with_paired_difference():
    paired = {"N": {"qf": -0.04, "yn": -0.168, "diff": 0.128, "ci95": [0.05, 0.2]}}
    r = X.decide({"D": FULL, "N": SMALL, "G": FULL}, ND, False, paired=paired)
    assert r["row"] == 3
    t = [c for c in r["components"] if "P2" in c][0]
    assert "survives, materially smaller" in t and "+0.128" in t and "-0.168" in t
    r2 = X.decide({"D": FULL, "N": FULL, "G": FULL}, ND, False)
    assert r2["row"] == 2 and not any("materially smaller" in c for c in r2["components"])


@pytest.mark.parametrize("F,R,expect", [
    (FULL, NMC, ND), (FULL, OPP, ND), (NMC, OPP, ND), (OPP, SMALL, ND),
    (FULL, SMALL, FULL), (SMALL, FULL, SMALL), (NMC, NMC, NMC),
    (FULL, ND, FULL), (NMC, ND, NMC), (OPP, ND, OPP), (ND, FULL, ND),
])
def test8_format_sensitivity(F, R, expect):
    r = X.format_sensitivity(F, R)
    assert r["category"] == expect
    conflict = X._c(F) in "SMO" and X._c(R) in "SMO" and X._c(F) != X._c(R)
    assert r["format_sensitive"] == conflict
    if conflict:
        assert r["label"] == "not determined (format-sensitive)"


def test8_format_downgrade_feeds_table():
    v = {k: X.format_sensitivity(f, r)["category"] for k, f, r in
         (("D", FULL, FULL), ("N", FULL, NMC), ("G", FULL, FULL))}
    assert X.decide(v, ND, False)["row"] == 6   # N downgraded to not determined, G survives


def test_attribution_rules():
    env = lambda e, lo, hi: {"estimate": e, "env95": [lo, hi]}
    con = {"aware-neutral": env(-.05, -.09, -.01), "neutral-blind": env(0, -.02, .02),
           "note-blind": env(-.01, -.03, .01), "aware-note": env(-.04, -.07, -.01),
           "aware-swapped": env(-.03, -.06, .002), "swapped-blind": env(-.02, -.04, 0)}
    ok = {"neutral": True, "note": True, "swapped": True}
    a = X.attribution(-0.06, con, ok, swapped=True, direction="primary_estimate", primary_category=FULL)
    assert a["role_statement"] is True and a["object_identity_statement"] is False
    a2 = X.attribution(-0.06, con, {"neutral": True, "note": False, "swapped": True}, {"note": "criterion 2"},
                       direction="primary_estimate", primary_category=FULL)
    c2 = a2["contrasts"]
    assert c2["note-blind"]["status"] == "not assessable" and c2["aware-note"]["status"] == "not assessable"
    assert c2["aware-neutral"]["status"].startswith("reported") and a2["role_statement"] is False
    assert "aware-swapped" not in c2 and "object_identity_statement" not in a2
    assert X.attribution(+0.06, con, ok, direction="primary_estimate",
                         primary_category=FULL)["role_statement"] is False   # opposite sign


def test_attribution_direction_readings_c18():
    """C18 (fixed 2026-12-20: primary_estimate): the two readings agree when the primary's estimate has the yes/no
    direction and differ when it does not. Under the eligibility rule (C21) they can differ only for an "opposite
    direction" primary; an estimate of 0 can never belong to an eligible primary. Yes/no direction of P1/P2 is
    negative (SIGN -1). aware-note = -0.04 with an envelope excluding zero."""
    assert X.ATTRIBUTION_DIRECTION == "primary_estimate"
    env = lambda e, lo, hi: {"estimate": e, "env95": [lo, hi]}
    con = {"aware-note": env(-.04, -.07, -.01), "note-blind": env(0, -.02, .02),
           "aware-neutral": env(0, -.02, .02), "neutral-blind": env(0, -.02, .02)}
    ok = {"neutral": True, "note": True}
    for cat in (FULL, SMALL):                              # primary in the yes/no direction: both readings license
        assert X.attribution(-0.06, con, ok, sign=-1, direction="primary_estimate",
                             primary_category=cat)["role_statement"] is True
        assert X.attribution(-0.06, con, ok, sign=-1, direction="yesno_direction",
                             primary_category=cat)["role_statement"] is True
    # an "opposite direction" primary (+0.08, against the yes/no direction): the shipped reading follows the
    # established shift, so aware-note = -0.04 (against it) is not licensed; the yes/no reading would license it
    assert X.attribution(+0.08, con, ok, sign=-1, direction="primary_estimate",
                         primary_category=OPP)["role_statement"] is False
    assert X.attribution(+0.08, con, ok, sign=-1, direction="yesno_direction",
                         primary_category=OPP)["role_statement"] is True
    # estimate 0 or small and not established: no label under either reading (C21)
    for est, cat in ((0.0, NMC), (+0.01, ND), (0.0, ND)):
        for d in X.ATTRIBUTION_DIRECTIONS:
            assert X.attribution(est, con, ok, sign=-1, direction=d, primary_category=cat)["role_statement"] is None
    assert X.attribution(-0.06, con, ok, sign=-1, direction="yesno_direction",
                         primary_category=FULL)["direction_rule"] == "yesno_direction"
    for bad in (None, "other"):
        with pytest.raises(ValueError):
            X.attribution(-0.06, con, ok, sign=-1, direction=bad, primary_category=FULL)
    with pytest.raises(ValueError):
        X.attribution(-0.06, con, ok, direction="yesno_direction", primary_category=FULL)   # needs the sign


# ---------------------------------------------------------------- C21: attribution eligibility (owner, 2026-12-20)
_ENV = lambda e, lo, hi: {"estimate": e, "env95": [lo, hi]}
# contrasts that WOULD license both statements for a negative primary estimate (aware-note and aware-swapped
# negative with envelopes excluding zero), so any missing label comes from the eligibility rule alone
_LICENSING = {"aware-neutral": _ENV(-.05, -.09, -.01), "neutral-blind": _ENV(0, -.02, .02),
              "note-blind": _ENV(-.01, -.03, .01), "aware-note": _ENV(-.04, -.07, -.01),
              "aware-swapped": _ENV(-.05, -.08, -.02), "swapped-blind": _ENV(0, -.02, .02)}
_OK = {"neutral": True, "note": True, "swapped": True}


@pytest.mark.parametrize("cat,label,eligible", [
    (FULL, FULL, True),                                            # supported, yes/no direction, full size
    (SMALL, SMALL, True),                                          # supported, yes/no direction, smaller
    (OPP, OPP, True),                                              # supported, opposite (negative) direction
    (NMC, NMC, False),                                             # equivalent to zero within the margin
    (ND, ND, False),                                               # indeterminate
    (ND, "not determined (threshold-fragile, game-fragile)", False),
    (ND, "not determined (format-sensitive)", False),
])
@pytest.mark.parametrize("direction", ["primary_estimate", "yesno_direction"])
def test_c21_attribution_only_for_an_established_primary(cat, label, eligible, direction):
    """An indeterminate or equivalent-to-zero primary never receives an explanatory label (neither True nor False),
    whatever its contrasts show and under either direction reading; its contrasts are still computed and reported,
    unchanged in value, under a separate key whose status says they attribute nothing."""
    est = -0.06
    a = X.attribution(est, _LICENSING, _OK, swapped=True, sign=-1, direction=direction, primary_category=cat,
                      primary_label=label)
    assert a["attribution_eligible"] is eligible and a["primary_verdict"] == label
    if eligible:
        assert "contrasts_not_attributing" not in a and "no_attribution" not in a
        assert isinstance(a["role_statement"], bool) and isinstance(a["object_identity_statement"], bool)
        assert a["role_statement"] is True and a["object_identity_statement"] is True
        assert all(v["status"] == "reported (unadjusted)" for v in a["contrasts"].values())
    else:
        assert "contrasts" not in a
        assert a["role_statement"] is None and a["object_identity_statement"] is None
        assert label in a["no_attribution"] and "attribute nothing" in a["no_attribution"]
        sep = a["contrasts_not_attributing"]
        assert set(sep) == set(_LICENSING)
        assert all(v["status"] == X.NOT_ATTRIBUTING_STATUS for v in sep.values())
        assert all(sep[n]["result"] == _LICENSING[n] for n in sep)            # computed and reported, unchanged
        ref = X.attribution(est, _LICENSING, _OK, swapped=True, sign=-1, direction=direction, primary_category=FULL)
        assert {n: v["result"] for n, v in sep.items()} == {n: v["result"] for n, v in ref["contrasts"].items()}


def test_c21_gated_condition_stays_not_assessable_in_both_blocks():
    """A condition that failed G2 criteria 2/3 stays "not assessable" with its criterion named, in the attributing
    and in the non-attributing block (the gate distinction is not overwritten by the eligibility label)."""
    ok = {"neutral": True, "note": False, "swapped": True}
    for cat, key in ((FULL, "contrasts"), (NMC, "contrasts_not_attributing"), (ND, "contrasts_not_attributing")):
        a = X.attribution(-0.06, _LICENSING, ok, {"note": "G2 criterion 3 (note)"}, swapped=True,
                          direction="primary_estimate", primary_category=cat)
        assert a[key]["aware-note"] == {"status": "not assessable", "criterion": "note: G2 criterion 3 (note)"}
        assert a[key]["aware-neutral"]["status"] != "not assessable"


def test_c21_requires_the_primary_verdict():
    for bad in (None, "survives", "not determined (format-sensitive)"):
        with pytest.raises(ValueError):
            X.attribution(-0.06, _LICENSING, _OK, direction="primary_estimate", primary_category=bad)


def test_c21_attribution_never_changes_the_row():
    """Section 11.3: the attribution does not change the row; the eligibility rule adds no input to decide()."""
    import inspect
    assert "attribution" not in inspect.signature(X.decide).parameters
