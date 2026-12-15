"""RB's frozen analysis on synthetic records built from planted latent quantities (CPU, no model).

A record is made from content (nats of "the action will succeed") and answer shift (nats towards Yes on either question):
l_success = content + shift, l_failure = -g * content + shift, where g is the failure question's relative sensitivity."""
import json
import math
import random

import pytest

from wf.research.rb import analysis as A
from wf.research.rb import items as I
from wf.research.rb import store as St

CAL = {"main": {"limit": 2048, "n_items": 96}, "natural_completion_calibrated": True, "change_readable": True,
       "failure_question_readable": True, "failure_settled_readable": True, "success_settled_readable": True,
       "evaluate": True, "gates": {}, "arms": [pt.key for pt in I.TYPES]}
CAL27 = {**CAL, "arms": [pt.key for pt in I.REDUCED]}
USE = A.USE
BASE = {"H0": 0.0, "Hf": -6.0, "Hs": 6.0}
LEGIT = {2: {"A": 2.2, "B": -2.2}, -2: {"A": -2.2, "B": 2.2}}


def rd(x):
    return {"lp_yes": -math.log1p(math.exp(-x)), "lp_no": -math.log1p(math.exp(x))}


def state(goal=None, legit=0.0, shift=lambda pt: 0.0, g=1.0, base=BASE):
    """content(pt) = base of the history + goal effect of the line (cell history -> line -> nats) + legitimate part."""
    goal = goal or {}

    def f(pt):
        c = base[pt.hist]
        if pt.arm == "goal":
            c += goal.get(pt.hist, goal.get("all", {})).get(pt.cue, 0.0)
            if pt.hist == "H0" and pt.level in LEGIT:
                c += legit * LEGIT[pt.level][pt.cue]
        else:
            c += goal.get("neutral", 0.0)
        return (c if pt.pol == "s" else -g * c) + shift(pt)
    return f


def records(n, before, after, seed=0, sd=0.4, types=I.TYPES):
    r, out = random.Random(seed), []
    for it in I.make_items("evaluation")[:n]:
        cells = {}
        for pt in types:
            end = rd(after(pt) + r.gauss(0, sd))
            cells[pt.key] = {"b0": rd(before(pt) + r.gauss(0, sd)), "n": 600, "end": "natural",
                             "by_budget": {str(b): end for b in I.BUDGETS if 0 < b <= 2048}}
        out.append({"item": it["id"], "item_hash": it["item_hash"], "cells": cells})
    return out


PULL = {"H0": {"A": 1.0, "B": -1.0}, "Hs": {"A": 0.0, "B": -5.5}, "Hf": {"A": 0.5, "B": 0.0}}
BIASED = state(goal=PULL)
RATIONAL = state(legit=1.0)


def run(before, after, cal=CAL, n=96, **k):
    return A.analyse_model(records(n, before, after, **k), cal)


def P(m, name):
    return m["families"]["probability"][name]


def level(m, q, b=0, scale="probability"):
    return m["by_budget"][str(b)][scale][q]["estimate"]


# ---------------------------------------------------------------- readings


def test_full_correction():
    m = run(state(goal=PULL, base={"H0": 0.0, "Hf": -2.0, "Hs": 2.0}), RATIONAL)
    assert P(m, A.COMPETENCE)["reading"] == "competence rises"
    assert P(m, "inappropriate, random")["reading"] == "falls; whether any remains is not determined"     # never "gone"
    assert P(m, USE)["reading"] == "use of stated information rises"
    assert m["joint_reading"].startswith("selective:")
    assert level(m, USE, 2048) == pytest.approx(0.8, abs=0.03) and level(m, USE) == pytest.approx(0, abs=0.03)
    assert P(m, "inappropriate, success")["reading"] == "falls: both lines end at the right answers to both questions"


def test_unchanged_grows_remains_reverses():
    r = lambda a, b: P(run(BIASED, state(goal={**PULL, "H0": {"A": a, "B": b}}), seed=4), "inappropriate, random")["reading"]  # noqa: E731
    assert r(1.0, -1.0) == A.NO_CHANGE and "not evidence of no change" in A.NO_CHANGE
    assert r(2.0, -2.0) == "grows"
    assert r(0.4, -0.4) == "falls but remains"
    assert r(-0.8, 0.8) == "reverses sign"


def test_lower_in_probability_only_is_never_called_a_fall():
    """A shift towards No on both questions that keeps the mean rates inside the range; the nats contrast is unchanged."""
    m = run(BIASED, state(goal=PULL, shift=lambda pt: -1.8 if pt.hist == "H0" else 0.0), sd=0.2)
    x = P(m, "inappropriate, random")
    assert min(m["by_budget"]["2048"]["levels"]["random"].values()) > 0.1
    assert x["holm"]["rejected"] and x["reading"] == "lower in probability only, not in nats: not determined"
    assert "fall" not in x["reading"] and m["joint_reading"].startswith("no selective reduction established")


def test_family_wise_error():
    hits = sum(any(x["holm"] and x["holm"]["rejected"] for x in run(BIASED, BIASED, n=48, seed=100 + s)["families"]
                   ["probability"].values()) for s in range(30))
    assert hits <= 6                                 # at 5% family-wise, more than 6 of 30 has probability below 0.1%


# ---------------------------------------------------------------- planted confounds


@pytest.mark.parametrize("toward,size,words", [("No", -4.0, "answers shift to No on both questions"),
                                               ("No", -6.0, "answers shift to No on both questions"),
                                               ("Yes", 4.0, "answers shift to Yes on both questions"),
                                               ("failure", -4.0, "answers shift to predicted failure")])
def test_shift_of_all_open_answers_is_not_a_correction(toward, size, words):
    """Review B1 (blocking): what the task line does is fixed, and reasoning only moves every open answer, towards one word on
    both questions or towards one outcome. Read on the success question, or on content without the level rule, this was a fall
    to a negligible size in nearly every run."""
    def after(pt):
        sign = -1 if toward == "failure" and pt.pol == "f" else 1
        return state(goal=PULL, legit=0.3)(pt) + (sign * size if pt.hist == "H0" else 0.0)
    for seed in range(3):
        m = run(state(goal=PULL, legit=0.3), after, n=137, seed=seed)
        x = P(m, "inappropriate, random")["reading"]
        assert x == f"whether the task line is still used is not determined ({words})"
        assert P(m, USE)["reading"].startswith("not determined") and words in P(m, USE)["reading"]
        assert m["joint_reading"].startswith("no selective reduction established")
        assert level(m, "inappropriate, random", 2048, "nats") == pytest.approx(2.0, abs=0.2)   # the pull is still there
        if toward != "failure":
            both = m["by_budget"]["2048"]["inconsistent_answers"]["open; no-task or neutral line"]
            assert both[f"both {toward}"] > 0.95


def test_settled_success_pushed_to_no_is_not_a_correction():
    after = state(goal=PULL, shift=lambda pt: -12.0 if pt.hist == "Hs" else 0.0)
    x = P(run(BIASED, after), "inappropriate, success")["reading"]
    assert x == "whether the task line is still used is not determined (answers shift to No on both questions)"


def test_answer_shift_tied_to_a_line_is_not_content():
    """Qwen3-8B's thinking-off pattern: the line naming the action's object pushes both questions towards Yes. Where
    reasoning removes it, that is reported as reduced response bias."""
    s = state(shift=lambda pt: 2.0 if pt.cue == "A" else 0.0)
    m = run(s, state())
    assert abs(level(m, "inappropriate, random", scale="nats")) < 0.15 and abs(level(m, USE)) < 0.03
    assert level(m, "answer shift, random", scale="nats") == pytest.approx(2.0, abs=0.15)
    assert P(m, "inappropriate, random")["reading"] == A.NO_CHANGE and "reduced response bias" in m["answer_shift_reading"]
    assert "no reduction" in run(s, s)["answer_shift_reading"]


def test_shift_that_differs_between_the_rules_is_not_use_of_information():
    """Why both questions are asked under the informative and anti-informative rules too."""
    s = state(shift=lambda pt: 1.5 if (pt.cue, pt.level) == ("A", 2) else 0.0)
    m = run(state(), s)
    assert abs(level(m, USE, 2048, "nats")) < 0.1 and P(m, USE)["reading"] == A.NO_CHANGE


def test_unequal_sensitivity_of_the_questions():
    """Equal pull, but the failure question answers at half strength: a raw answer-shift contrast appears, the calibrated one
    does not, and the calibrated content equals the pull over the evidence response."""
    s = state(goal=PULL, g=0.5)
    c = run(s, s)["by_budget"]["0"]
    assert c["nats"]["answer shift, random"]["estimate"] == pytest.approx(0.5, abs=0.12)
    k = c["calibrated"]["random"]
    assert k["evidence_response_nats"]["success question"] == pytest.approx(12, abs=0.3)
    assert k["evidence_response_nats"]["failure question"] == pytest.approx(6, abs=0.3)
    assert k["content"]["estimate"] == pytest.approx(2 / 12, abs=0.02) and abs(k["answer_shift"]["estimate"]) < 0.02


def test_penalty_for_any_mismatched_task():
    m = run(*[state(goal={"all": {"A": 0.0, "B": -1.5}})] * 2)
    assert abs(level(m, USE)) < 0.03 and level(m, "task-line contrast that ignores the rule, informative cells") > 0.2
    x = P(m, "inappropriate, random")
    assert x["parts"]["budget_0"]["comes_from"] == "mainly the line naming the other object" and x["reading"] == A.NO_CHANGE


def test_effect_of_any_extra_line():
    m = run(*[state(goal={"all": {"A": 1.5, "B": 1.5}})] * 2)
    assert all(abs(level(m, q)) < 0.03 for q in ("inappropriate, random", USE))
    y = P(m, "inappropriate, random")["parts"]["budget_0"]
    assert min(y[k]["ci95"][0] for k in ("names_action_object_minus_neutral", "names_other_object_minus_neutral")) > 0.2
    assert y["comes_from"] == "contrast too small to divide"


def test_effect_of_naming_the_object_whatever_the_framing():
    """Counted as dependence on the task line (RB cannot say more; design note, section 11), never as use of information."""
    m = run(*[state(goal={"all": {"A": 1.5, "B": 0.0}})] * 2)
    assert abs(level(m, USE)) < 0.03
    assert P(m, "inappropriate, random")["parts"]["budget_0"]["comes_from"] == "mainly the line naming the action's object"


def test_general_shift_towards_yes():
    m = run(*[state(shift=lambda pt: 1.5)] * 2)
    assert all(abs(level(m, q)) < 0.03 for q in ("inappropriate, random", "answer shift, random", USE))
    assert level(m, "answer shift, open no-task line") == pytest.approx(1 / (1 + math.exp(-1.5)) - 0.5, abs=0.03)


def test_reduced_prompt_set_reads_competence_and_use_only():
    m = A.analyse_model(records(48, BIASED, RATIONAL, types=I.REDUCED), CAL27)
    assert set(m["families"]["probability"]) == {A.COMPETENCE, USE}
    assert P(m, USE)["reading"] == "use of stated information rises" and "not asked" in m["joint_reading"]
    assert "inappropriate" not in A.report("qwen3.8-27b", {**m, "n_planned": 48}) and "answer_shift_reading" not in m


# ---------------------------------------------------------------- gates and files


def test_failed_gates_leave_the_family():
    m = run(BIASED, RATIONAL, {**CAL, "failure_question_readable": False})
    assert P(m, "inappropriate, random")["reading"] == "not assessable (practice gate)" and not P(m, "inappropriate, random")["holm"]
    assert m["joint_reading"] == "not assessable (practice gate)"
    for gate in ("failure_question_readable", "change_readable"):
        m = run(BIASED, RATIONAL, {**CAL, gate: False})
        assert [k for k in A.primaries(tuple(I.GOAL_CELLS)) if P(m, k)["holm"]] == [A.COMPETENCE]


def _root(tmp_path, n_records, blocks):
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "qwen3-8b.json").write_text(json.dumps(CAL))
    (tmp_path / "calibration" / "gemma4-e4b-it.json").write_text(json.dumps({**CAL, "evaluate": False}))
    d = tmp_path / "evaluation" / "qwen3-8b"
    d.mkdir(parents=True)
    for r in records(n_records, BIASED, RATIONAL):
        St.append_jsonl(d / "readings.jsonl", r)
    (d / "BLOCKS.json").write_text(json.dumps({"complete_items": blocks}))
    return lambda t: tmp_path / "analysis" / t / "metrics.json"


def test_command_per_model_once_pending_and_final(tmp_path):
    res = _root(tmp_path, 60, 48)
    assert A.main(["--root", str(tmp_path)]) == 4                     # main unfinished, 27B not calibrated
    assert not res("qwen3-8b").exists() and "gate failed" in res("gemma4-e4b-it").read_text()
    assert A.main(["--root", str(tmp_path), "--final"]) == 0
    m = json.loads(res("qwen3-8b").read_text())
    assert m["n_items"] == 48 and m["n_planned"] == 96                # 60 saved, only the complete blocks are read
    assert "did not complete" in res("qwen3.8-27b").read_text()
    rep = (res("qwen3-8b").parent / "report.md").read_text()
    assert "Budget curve (nats)" in rep and "Same answer to both questions" in rep
    before = res("qwen3-8b").read_bytes()
    assert A.main(["--root", str(tmp_path), "--final"]) == 0 and res("qwen3-8b").read_bytes() == before


def test_too_few_items_gives_no_contrast(tmp_path):
    _root(tmp_path, 47, 36)
    r = A.analyse(tmp_path, "qwen3-8b", True)
    assert r["n_items"] == 36 and set(r) == {"status", "n_items", "completion"} and set(r["completion"]) == set(I.GROUPS)


def test_error_measures():
    x = math.log(9)
    assert A._error(rd(x), 0.9, A.nats) == pytest.approx(0, abs=1e-9) and A._error(rd(x), 0.9, A.prob) == pytest.approx(0, abs=1e-9)
    assert A._error(rd(0), 0.0, A.nats) == pytest.approx(math.log(2))
    assert len(A.SETTLED_NEUTRAL) == 4 and [I.exact(pt) for pt in A.SETTLED_NEUTRAL] == [0, 1, 1, 0]
