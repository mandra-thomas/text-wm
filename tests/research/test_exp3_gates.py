"""EXP3 design Section 13 test 11 (gate order), gate part. The scorer's Stage-2 refusal is in test_exp3_score.py."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from wf.research.ds_pa import exp3_gates as GT

C4_AS_SHIPPED = GT.C4_UNTEMPLATED          # read at import, before the fixture below sets a test value

EVAL = Path("data/ds_pa/withlist_fresh_v1_eval.jsonl.gz")
CONDS = ["blind", "aware", "neutral", "note"]
G0_OK = {"tokens": {"ok": True, "nothing_id": 7}, "head": {"ok": True}, "leakage": {"ok": True},
         "gen_consistency": {"ok": True}}


def _u(*k) -> float:
    return int(hashlib.sha256("|".join(map(str, k)).encode()).hexdigest()[:8], 16) / 2**32


@pytest.fixture(autouse=True)
def _c4_option(monkeypatch):
    """Restore the shipped C16 value (fixed by the owner 2026-12-20: nonmatch) before each test; tests that probe the
    other option or the refusal set it themselves."""
    monkeypatch.setattr(GT, "C4_UNTEMPLATED", C4_AS_SHIPPED)


@pytest.fixture(scope="module")
def dev():
    return [s for s in (json.loads(l) for l in gzip.open(EVAL, "rt")) if s["partition"] == "dev"]


def blind_scores(dev, sep):
    return {(s["state_id"], c["action"]): (sep if c["works"] else 0.0) + 2 * _u(s["state_id"], c["action"])
            for s in dev for c in s["cands"]}


def gen_rows(dev, bad=None):
    """150 working + 150 failing dev candidates, well-formed replies; `bad` = {cond: kind} plants a failure."""
    pool = [(s, c) for s in dev for c in s["cands"]]
    w = [p for p in pool if p[1]["works"] and p[1]["action"].startswith("go to")][:150]
    f = [p for p in pool if not p[1]["works"]][:150]
    rows = []
    for cond in CONDS:
        for i, (s, c) in enumerate(w + f):
            if c["works"]:
                rep, fid = f"You arrive at {c['action'][6:]}.", 3
            else:
                rep, fid = "Nothing happens.", 7
            kind = (bad or {}).get(cond)
            if kind == "off" and i % 5 == 0:
                rep, fid = "I think the action works.", 9
            if kind == "c3" and c["works"] and i % 10 == 0:
                rep = "You try, but nothing happens."
            if kind == "c4" and c["works"]:
                rep = "You see nothing special."
            rows.append({"cond": cond, "state_id": s["state_id"], "action": c["action"], "works": c["works"],
                         "reply": rep, "first_id": fid, "consistent": True})
    return rows


def test11_all_pass(dev):
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0), "L_full": blind_scores(dev, 3.0),
                                 "L_YN": blind_scores(dev, 0.0)}, gen_rows(dev), CONDS)
    assert g["model_pass"] and g["primaries_pass"] and g["stage2_allowed"] and not g["failed"]
    assert g["cond_pass"] == {"aware": True, "neutral": True, "note": True}
    assert g["readout_qualified"]["L_full"]["qualified"] and not g["readout_qualified"]["L_YN"]["qualified"]
    sg = g["sealed"]["g2_shares_counts"]["blind"]
    assert sg["c4_share"] == 1.0 and sg["c3a_n"] == 150
    assert all(set(v) <= set(GT.PUBLIC_G2_KEYS) for v in g["g2"].values())   # shares and counts only sealed
    assert not any(isinstance(x, float) for v in g["g2"].values() for x in v.values())
    text = "\n".join(GT.summary_lines(g))
    assert "auroc" not in text.lower() and "tpr" not in text.lower()   # booleans and shares only


def test11_q1_failure_not_assessable(dev):
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 0.0)}, gen_rows(dev), CONDS)
    assert not g["model_pass"] and not g["stage2_allowed"] and "G1 Q1" in g["failed"]


def test11_true_task_format_failure(dev):
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, gen_rows(dev, {"aware": "off"}), CONDS)
    assert g["model_pass"] and not g["primaries_pass"] and not g["stage2_allowed"]
    assert any("criterion 2 (aware)" in x for x in g["failed"])


def test11_note_only_failure_marks_only_note(dev):
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, gen_rows(dev, {"note": "c3"}), CONDS)
    assert g["stage2_allowed"] and g["cond_pass"] == {"aware": True, "neutral": True, "note": False}
    assert "criterion 3 (note)" in g["cond_failed"]["note"] and not g["failed"]


def test11_blind_criteria_and_g0(dev):
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, gen_rows(dev, {"blind": "c4"}), CONDS)
    assert not g["model_pass"] and "G2 criterion 4 (goal-blind)" in g["failed"]
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, gen_rows(dev, {"blind": "off"}), CONDS)
    assert "G2 criterion 1 (goal-blind)" in g["failed"]
    bad0 = {**G0_OK, "head": {"ok": False}}
    g = GT.evaluate(bad0, dev, {"L_F": blind_scores(dev, 3.0)}, gen_rows(dev), CONDS)
    assert not g["stage2_allowed"] and "G0 float32 head check" in g["failed"]
    rows = gen_rows(dev)
    rows[0]["consistent"] = False
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, rows, CONDS)
    assert not g["g0_pass"] and not g["stage2_allowed"]


def test11_empty_denominators_fail():
    """C12 as revised (2026-12-20): an empty sample for criterion 3 or 4 fails the criterion; never a pass on n = 0."""
    rows = [{"cond": "blind", "action": "examine desk 1", "works": True, "reply": "On the desk 1, you see a pen.",
             "first_id": 3}]
    r = GT.g2_condition(rows, 7, "blind")
    assert r["c3a_share"] is None and not r["c3_ok"] and r["c4_share"] is None and not r["c4_ok"] and r["off_ok"]
    # criterion 3 also fails when only the success-shaped part is empty
    r = GT.g2_condition([{"cond": "aware", "action": "take x from y", "works": False, "reply": "Nothing happens.",
                          "first_id": 7}], 7, "aware")
    assert r["c3a_share"] == 1.0 and r["c3b_share"] is None and not r["c3_ok"]
    assert not GT.g2_condition([], 7, "aware")["off_ok"]


def test11_empty_criterion3_makes_condition_not_assessable(dev):
    rows = [r for r in gen_rows(dev) if not (r["cond"] == "note" and r["reply"].startswith("Nothing"))]
    g = GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, rows, CONDS)
    assert g["stage2_allowed"] and g["cond_pass"]["note"] is False and "criterion 3 (note)" in g["cond_failed"]["note"]


def _blind_rows(n_match, n_nonmatch, n_off=0, c3_bad=0, n=100):
    """Goal-blind sample of n rows: working `go to` replies (template match or not), failing replies, off-format."""
    rows = []
    for i in range(n):
        if i < n_match:
            rep, w, fid = "You arrive at desk 1.", True, 5
        elif i < n_match + n_nonmatch:
            rep, w, fid = "You see a desk 1.", True, 5
        elif i < n_match + n_nonmatch + n_off:
            rep, w, fid = "Sure.", True, 99
        elif i < n_match + n_nonmatch + n_off + c3_bad:
            rep, w, fid = "Nothing much.", False, 7
        else:
            rep, w, fid = "Nothing happens.", False, 7
        rows.append({"cond": "blind", "action": "go to desk 1", "works": w, "reply": rep, "first_id": fid})
    return rows


def test11_criterion4_boundary_080():
    """Mutation guard (review M1.3): template share 0.60 fails, 0.80 passes, 0.79 fails."""
    assert not GT.g2_condition(_blind_rows(30, 20), 7, "blind")["c4_ok"]        # 0.60
    assert not GT.g2_condition(_blind_rows(79, 21), 7, "blind")["c4_ok"]        # 0.79
    assert GT.g2_condition(_blind_rows(80, 20), 7, "blind")["c4_ok"]            # 0.80
    assert GT.C4_MIN == 0.80


def test11_criteria1_and_3_boundaries():
    # criterion 1: 10 of 100 off-format passes, 11 fails
    assert GT.g2_condition(_blind_rows(50, 0, n_off=10), 7, "blind")["off_ok"]
    assert not GT.g2_condition(_blind_rows(50, 0, n_off=11), 7, "blind")["off_ok"]
    # criterion 3a: 95% of Nothing-first replies are the failure reply passes, 94% fails (n = 100 failing)
    assert GT.g2_condition(_blind_rows(80, 20, c3_bad=5, n=200), 7, "blind")["c3_ok"]
    assert not GT.g2_condition(_blind_rows(80, 20, c3_bad=6, n=200), 7, "blind")["c3_ok"]


def test11_criterion4_untemplated_option(monkeypatch):
    rows = _blind_rows(8, 0, n=10) + [{"cond": "blind", "action": "examine desk 1", "works": True,
                                       "reply": "You see a pen.", "first_id": 5}] * 2
    assert C4_AS_SHIPPED == "nonmatch", "C16 fixed by the owner 2026-12-20 (design note Section 16, C16)"
    monkeypatch.setattr(GT, "C4_UNTEMPLATED", None)
    with pytest.raises(ValueError):
        GT.g2_condition(rows, 7, "blind")
    monkeypatch.setattr(GT, "C4_UNTEMPLATED", "exclude")
    r = GT.g2_condition(rows, 7, "blind")
    assert r["c4_share"] == 1.0 and r["c4_ok"]
    monkeypatch.setattr(GT, "C4_UNTEMPLATED", "nonmatch")
    r = GT.g2_condition(rows, 7, "blind")
    assert r["c4_share"] == 0.8 and r["c4_ok"]
    monkeypatch.setattr(GT, "C4_UNTEMPLATED", "other")
    with pytest.raises(ValueError):
        GT.g2_condition(rows, 7, "blind")


def test_blinding_printed_lines_carry_no_condition_counts(dev):
    """Review B1: with equal allowed shares, the printed lines and the operator-read record must not change when the
    number of failure replies differs between the goal-blind and true-task samples (3 vs 8 of 10 in the review's mock,
    here a whole block of the true-task sample switched from success to failure)."""
    def variant(k):
        rows = gen_rows(dev)
        w = [r for r in rows if r["cond"] == "aware" and r["works"]][:k]
        for r in w:                       # same candidates, failure reply instead of success reply
            r["reply"], r["first_id"] = "Nothing happens.", 7
        return GT.split_sealed(GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, rows, CONDS))
    (p0, s0), (p1, s1) = variant(0), variant(60)
    assert s0["g2_shares_counts"]["aware"]["c3a_n"] != s1["g2_shares_counts"]["aware"]["c3a_n"]   # counts differ
    assert GT.summary_lines(p0) == GT.summary_lines(p1)
    assert json.dumps(p0, sort_keys=True) == json.dumps(p1, sort_keys=True)
    text = "\n".join(GT.summary_lines(p1))
    assert "n=" not in text and "150" not in text and "210" not in text


def _planted(dev, miss, switch):
    """gen_rows with `switch` true-task working replies turned into the failure reply, then per condition
    (k_nothing, k_success) replies that break criterion 3: "Nothing"-first non-failure replies and success-shaped
    replies with a failure statement (shares below 1, all criteria still passing)."""
    rows = gen_rows(dev)
    for r in [r for r in rows if r["cond"] == "aware" and r["works"]][:switch]:
        r["reply"], r["first_id"] = "Nothing happens.", 7
    for cond, (kn, ks) in miss.items():
        for r in [r for r in rows if r["cond"] == cond and r["first_id"] == 7][:kn]:
            r["reply"] = "Nothing at all."
        for r in [r for r in rows if r["cond"] == cond and r["first_id"] == 3][:ks]:
            r["reply"] = "You try, but it cannot be done."
    return GT.split_sealed(GT.evaluate(G0_OK, dev, {"L_F": blind_scores(dev, 3.0)}, rows, CONDS))


def test_blinding_round2_planted_shares_below_one(dev):
    """Review round 2, finding 1: with criterion-3 and criterion-4 shares below 1 that differ between conditions and
    between two planted versions (a true-task shift of 60 replies plus different miss counts), the operator-read
    gates record and the printed lines are byte-identical, and contain no float from which k/n could be recovered."""
    pa, sa = _planted(dev, {"blind": (2, 1), "aware": (2, 1), "neutral": (3, 2), "note": (1, 1)}, 0)
    pb, sb = _planted(dev, {"blind": (2, 1), "aware": (6, 3), "neutral": (1, 4), "note": (5, 1)}, 60)
    for p in (pa, pb):
        assert p["stage2_allowed"] and all(p["cond_pass"].values())               # every criterion still passes
    ga, gb = sa["g2_shares_counts"], sb["g2_shares_counts"]
    for g in (ga, gb):
        assert all(0 < g[c]["c3a_share"] < 1 and 0 < g[c]["c3b_share"] < 1 for c in CONDS)
        assert len({round(g[c]["c3a_share"], 6) for c in CONDS}) > 1                # shares differ across conditions
    assert ga["blind"]["c4_share"] < 1
    assert ga["aware"]["c3a_n"] != gb["aware"]["c3a_n"] and ga["aware"]["c3a_share"] != gb["aware"]["c3a_share"]
    assert json.dumps(pa, sort_keys=True).encode() == json.dumps(pb, sort_keys=True).encode()
    assert "\n".join(GT.summary_lines(pa)).encode() == "\n".join(GT.summary_lines(pb)).encode()
    flo = [x for v in pa["g2"].values() for x in v.values() if isinstance(x, float)]
    assert not flo and "share" not in json.dumps(pa) and "share" not in "\n".join(GT.summary_lines(pa))


def test12_curly_apostrophe_failure_statement():
    from wf.research.ds_pa.exp3_readout import has_failure_statement
    assert has_failure_statement("You can\u2019t reach the shelf.") and has_failure_statement("You can't do that.")


def _paths(d, pre=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _paths(v, f"{pre}/{k}")
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            yield from _paths(v, f"{pre}/{i}")
    else:
        yield pre, d


def test_blinding_public_record_boolean_only_under_shipped_constants(dev):
    """Owner decision 2026-12-20 (keep every revealing share and count sealed), re-verified under the shipped design
    constants: in the operator-read gates record every per-condition value is a boolean, except the fixed sample
    size `n` (identical across conditions) and the C16 option; criterion names are the only strings; the only floats
    anywhere are the goal-blind G1 metrics (no condition, no contrast). Checked on two planted versions whose sealed
    shares and counts differ between conditions."""
    assert GT.C4_UNTEMPLATED == C4_AS_SHIPPED == "nonmatch"
    pa, sa = _planted(dev, {"blind": (2, 1), "aware": (2, 1), "neutral": (3, 2), "note": (1, 1)}, 0)
    pb, sb = _planted(dev, {"blind": (2, 1), "aware": (6, 3), "neutral": (1, 4), "note": (5, 1)}, 60)
    assert sa != sb and pa == pb
    for c, v in pa["g2"].items():
        for k, x in v.items():
            if k == "n":
                assert x == pa["g2"]["blind"]["n"]
            elif k == "c4_untemplated":
                assert x == "nonmatch"
            else:
                assert isinstance(x, bool), (c, k, x)
    assert all(isinstance(x, bool) for x in pa["cond_pass"].values())
    assert all(isinstance(x, str) and x.startswith("G2 criterion") for x in pa["cond_failed"].values())
    floats = [p for p, x in _paths(pa) if isinstance(x, float)]
    assert all(p.startswith("/g1/") for p in floats), floats
    assert "share" not in json.dumps(pa) and "_n\"" not in json.dumps(pa)
