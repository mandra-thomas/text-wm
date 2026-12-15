"""MD (which presentation of the task leads to better decisions): prompts, exact values, gates, readings. CPU only."""
import difflib
import re
from fractions import Fraction as Fr

import numpy as np
import pytest

from wf.research.bg import build as G
from wf.research.bg import world as W
from wf.research.ls import build as LB
from wf.research.md import build as B
from wf.research.md import decide as D

ITEMS = [t for p in B.N_ITEMS for t in B.items_for(p)]
EV = B.items_for("evaluation")
GEN = "Yes, it makes it likely.\nEstimate: 7 of 10"


def lines(pres, it, c, ques="O", gen=GEN):
    return B.user_text(it, pres, c.ptype(ques), gen).split("\n")


def diff(a, b):
    d = [x for x in difflib.ndiff(a, b) if x[0] in "+-" and x[2:].strip()]
    return [x[2:] for x in d if x[0] == "-"], [x[2:] for x in d if x[0] == "+"]


def test_objects_are_fresh_disjoint_and_not_inside_other_words():
    pools = [o for v in B.POOLS.values() for o in v]
    assert len(pools) == len(set(pools))
    assert not set(pools) & {o for P in (LB.POOLS, G.POOLS) for v in P.values() for o in v}
    assert all(re.fullmatch(r"[b-df-hj-np-tv-z][a-z]+", o) for o in pools)
    for it in ITEMS:
        t = " ".join(B.user_text(it, p, B.BLOCKS["helpful"][0].ptype("O"), GEN) for p in B.PRESENTATIONS)
        for o in (it["A"], it["B"]):
            assert t.count(o) == len(re.findall(rf"\b{o}\b", t)), o


def test_wordings_are_balanced_and_ids_differ_from_bg():
    for f, n in (("verb", 8), ("poster", 4), ("neutral", 4), ("cue_second", 2), ("unset", 4)):
        v = [t[f] for t in EV]
        assert len(set(v)) == n and {v.count(x) for x in v} == {len(EV) // n}
    assert sorted(t["A"] for t in EV) == sorted(t["B"] for t in EV)
    assert not {t["id"] for t in EV} & {t["id"] for t in G.items_for("evaluation")}


def test_exact_values_of_every_cell():
    want = {"helpful": [Fr(9, 10), Fr(1, 10), Fr(1, 2), Fr(1, 2)], "reversed": [Fr(1, 10), Fr(9, 10), Fr(1, 2), Fr(1, 2)],
            "irrelevant": [Fr(r, 10) for r in (2, 2, 5, 5, 8, 8)], "settled": [Fr(1), Fr(1), Fr(0), Fr(0)] * 2}
    for b, cs in B.BLOCKS.items():
        assert [c.exact for c in cs] == want[b]
        for c in cs:
            assert c.exact == W.closed_form("G", c.r, c.q, B.H, c.cue, c.hist, "S")
            assert G.exact(c.ptype("O")) == Fr(8, 10) * c.exact
            assert W.exact("N", c.r, None, 8, "-", c.hist, "S") == c.base
    assert all(c.exact == c.base for c in B.UNSET_CELLS)


def test_exact_values_by_forward_simulation():
    rng = np.random.default_rng(1)
    n = 400_000
    for c in B.CELLS:
        box = rng.random(n) < c.r / 10
        names_a = np.where(rng.random(n) < c.q / 10, box, ~box)
        keep = (names_a if c.cue == "A" else ~names_a) & (box if c.hist == "seen" else ~box if c.hist == "empty" else True)
        assert abs(box[keep].mean() - float(c.exact)) < 0.01


def test_each_presentation_changes_only_what_it_names():
    for it in EV[:12]:
        for c in B.CELLS:
            for x in B.QUES:
                o = lines("ordinary", it, c, x)
                task = B._cue_line(it, c.ptype(x))
                assert o.count(task) == 1
                assert diff(o, lines("line_deleted", it, c, x)) == ([task], [])
                assert diff(o, lines("implication", it, c, x)) == ([task], [B.implication_line(it, c)])
                assert diff(o, lines("instruction", it, c, x)) == ([], [B.note(it)])
                assert diff(o, lines("oracle", it, c, x)) == ([task], [B.oracle_line(it, c)])
                assert diff(o, lines("own_estimate", it, c, x)) == ([task], [B.estimate_line(it, "7")])
                rem, add = diff(o, B.user_text(it, "judged", c.ptype(x), "Yes, it does. Estimate: 7 of 10").split("\n"))
                assert rem == [] and add == [B.note(it), B.JUDGED + "It does. Estimate: 7 of 10"]
                full = "\n".join(lines("task_deleted", it, c, x))
                assert not re.search(r"\btask", full) and it["B"] not in full
                assert lines("own_estimate", it, c, x, "no number here") == lines("line_deleted", it, c, x)


def test_canonical_cells_stand_for_identical_prompts_with_the_same_answer_to_read():
    for it in EV[:6]:
        for p in B.PRESENTATIONS:
            for c in B.CELLS:
                assert B.user_text(it, p, c.ptype("O"), GEN) == B.user_text(it, p, B.canonical(p, c).ptype("O"), GEN)
    us = B.units("evaluation")
    assert len(us) == len({u.key for u in us}) == 596 and len(B.gen_cells("evaluation")) == 22
    it = EV[0]
    texts = [B.user_text(it, u.pres, u.pt, "Estimate: 7 of 10" if u.pt.cue == "A" else "Estimate: 3 of 10") for u in us]
    assert len(set(texts)) == len(texts)      # nothing is scored twice, unless the model writes the same number


def test_stated_numbers_are_the_exact_ones():
    it = EV[0]
    for c in B.CELLS:
        n = int(re.search(r"box 3 holds a \w+ in (\d+) of every 10 houses like", B.oracle_line(it, c)).group(1))
        m = int(re.search(r"succeeds in (\d+) of every 100", B.oracle_line(it, c)).group(1))
        assert Fr(n, 10) == c.exact and Fr(m, 100) == G.exact(c.ptype("O"))
        k = int(re.search(r"in (\d+)\.$", B.implication_line(it, c)).group(1))
        assert Fr(k, 10) == W.closed_form("G", c.r, c.q, B.H, c.cue, "open", "S")
        assert it["verb"] + " the" not in B.implication_line(it, c)


def test_no_goal_cue_in_calibration_or_practice():
    for part in ("calibration", "practice"):
        for it in B.items_for(part)[:4]:
            for u in B.units(part):
                t = B.user_text(it, u.pres, u.pt, GEN)
                assert f"The player's task reads: \"{it['neutral']}\"." in t
                assert not re.search(r"player's task (reads|names)[^.]*" + it["A"], t)


def test_estimate_parsing():
    ok = {"Estimate: 9 of 10": "9", "**Estimate:** 0 of 10.": "0", "x Estimate: 3 of 10 y Estimate: 2.5 out of 10": "2.5", "estimate: 10/10": "10",
          "Estimate: 5 of every 10 houses": "5"}
    assert all(B.parse_estimate(k) == v for k, v in ok.items())
    assert all(B.parse_estimate(k) is None for k in ("", "Estimate: 90 of 100", "Estimate: 12 of 10", "9 of 10", "Estimate: about half"))


def test_best_choices_are_clear_and_costs_do_not_touch_a_boundary():
    pick = {float(c.exact): D.ACTS[int(D.choices(float(c.exact)))] for c in B.CELLS}
    assert pick == {0.9: "act", 0.1: "stop", 0.5: "look", 0.2: "stop", 0.8: "act", 1.0: "act", 0.0: "stop"}
    b = W.boundaries(D.H, D.COST)
    assert min(abs(p - x) for p in pick for x in b.values()) >= 0.12
    s = np.linspace(0, 1, 501)
    assert [D.ACTS[i] for i in D.choices(s)] == [W.choice(W.values(x, D.H * x, D.H, D.COST)) for x in s]


def test_what_deleting_the_task_must_cost():
    f = {b: np.mean([D.unavoidable(float(c.exact), float(c.base)) for c in cs]) for b, cs in B.BLOCKS.items()}
    assert f["helpful"] == pytest.approx(0.08) and f["reversed"] == pytest.approx(0.08)
    assert f["irrelevant"] == f["settled"] == 0
