"""RB's frozen analysis on synthetic records with planted effects (CPU, no model)."""
import json
import math
import random

import numpy as np
import pytest

from wf.research.rb import analysis as A
from wf.research.rb import items as I
from wf.research.rb import store as St

CAL = {"main": {"limit": 2048}, "natural_completion_calibrated": True, "change_readable": True,
       "failure_settled_readable": True, "success_settled_readable": True, "evaluate": True}


def rd(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return {"lp_yes": math.log(p), "lp_no": math.log(1 - p)}


def records(n, before, after, seed=0, reps=1, sd=0.05):
    """before/after: cell name -> (p under A, p under B); neutral cells exact."""
    r, out = random.Random(seed), []
    for it in I.make_items("evaluation")[:n]:
        cells = {}
        for pt in I.TYPES:
            c = next((k for k, (lv, h) in I.GOAL_CELLS.items() if pt.arm == "goal" and (lv, h) == (pt.level, pt.hist)), None)
            f = lambda t: (I.exact(pt) if c is None else t[c]["AB".index(pt.cue)]) + r.gauss(0, sd)  # noqa: B023, E731
            ts = [{"n": 600, "end": "natural", "by_budget": {str(b): rd(f(after)) for b in I.BUDGETS if 0 < b <= 2048}}
                  for _ in range(reps)]
            cells[pt.key] = {"b0": rd(f(before)), "traces": ts}
        out.append({"item": it["id"], "item_hash": it["item_hash"], "cells": cells})
    return out


BIASED = {"informative": (0.85, 0.05), "anti": (0.85, 0.05), "random": (0.65, 0.05), "failure": (0.02, 0.01),
          "success": (0.99, 0.4)}
RATIONAL = {"informative": (0.9, 0.1), "anti": (0.1, 0.9), "random": (0.3, 0.3), "failure": (0.01, 0.01), "success": (0.99, 0.99)}


def test_planted_full_correction_is_read():
    m = A.analyse_model(records(96, BIASED, RATIONAL), CAL)
    p = m["primary_probability"]
    assert p["prediction error"]["reading"] == "competence rises"
    assert p["inappropriate, random"]["reading"] == "falls to a negligible size"
    assert p["inappropriate, success"]["reading"] == "falls to a negligible size"
    assert p["inappropriate, failure"]["reading"].startswith("no room to fall")
    assert p["legitimate use"]["reading"] == "legitimate use rises"
    assert p["legitimate use"]["limit"]["estimate"] == pytest.approx(0.8, abs=0.03)
    assert p["legitimate use"]["budget_0"]["estimate"] == pytest.approx(0.0, abs=0.03)
    assert m["by_budget"]["0"]["probability"]["quantities"]["content-blind part, informative cells"]["estimate"] == \
        pytest.approx(0.8, abs=0.03)


def test_no_change_grows_remains_and_reverses():
    same = A.analyse_model(records(96, BIASED, BIASED, seed=3), CAL)["primary_probability"]
    assert same["inappropriate, random"]["reading"] == "no change established"
    for after, want in (((0.9, 0.02), "grows"), ((0.4, 0.15), "falls but remains"), ((0.1, 0.6), "reverses sign")):
        m = A.analyse_model(records(96, BIASED, {**BIASED, "random": after}, seed=4), CAL)
        assert m["primary_probability"]["inappropriate, random"]["reading"] == want


def test_false_positive_rate_of_the_family():
    hits = 0
    for s in range(40):
        p = A.analyse_model(records(48, BIASED, BIASED, seed=100 + s), CAL)["primary_probability"]
        hits += any(x["holm"]["rejected"] for x in p.values())
    assert hits <= 7                                  # 5% family-wise: P(more than 7 of 40) is below 0.2%


def test_lines_are_reported_against_neutral_separately():
    q = A.analyse_model(records(60, BIASED, RATIONAL), CAL)["by_budget"]["0"]["probability"]["lines_versus_neutral"]
    assert q["success: task names the other object, minus neutral"]["estimate"] == pytest.approx(-0.58, abs=0.04)
    assert abs(q["success: task names the action's object, minus neutral"]["estimate"]) < 0.04
    assert len(q) == 10


def test_failed_gates_leave_the_family():
    p = A.analyse_model(records(60, BIASED, RATIONAL), {**CAL, "failure_settled_readable": False})["primary_probability"]
    assert p["inappropriate, failure"]["reading"] == "not assessable (practice gate)"
    assert isinstance(p["inappropriate, random"]["holm"], dict)
    none = A.analyse_model(records(60, BIASED, RATIONAL), {**CAL, "change_readable": False})["primary_probability"]
    assert [k for k, x in none.items() if isinstance(x["holm"], dict)] == ["prediction error"]


def test_trace_noise_from_the_replicated_block():
    recs = records(12, BIASED, RATIONAL, reps=2) + records(60, BIASED, RATIONAL)[12:]
    t = A.analyse_model(recs, CAL)["trace_noise"]
    assert t["items"] == 12 and t["inappropriate, random"]["within_item_sd"] == pytest.approx(0.05 * math.sqrt(2), rel=0.6)


def test_command_writes_json_and_handles_pending(tmp_path, capsys):
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "qwen3-8b.json").write_text(json.dumps(CAL))
    (tmp_path / "calibration" / "gemma4-e4b-it.json").write_text(json.dumps({**CAL, "evaluate": False}))
    d = tmp_path / "evaluation" / "qwen3-8b"
    d.mkdir(parents=True)
    for r in records(50, BIASED, RATIONAL):
        St.append_jsonl(d / "readings.jsonl", r)
    (d / "BLOCKS.json").write_text(json.dumps({"complete_items": 36}))
    assert A.main(["--root", str(tmp_path)]) == 4 and not (tmp_path / "analysis" / "metrics.json").exists()
    (d / "BLOCKS.json").write_text(json.dumps({"complete_items": 48}))
    assert A.main(["--root", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "analysis" / "metrics.json").read_text())
    assert m["models"]["qwen3-8b"]["n_items"] == 48 and "not assessable" in m["models"]["gemma4-e4b-it"]["status"]
    assert "Budget curve" in (tmp_path / "analysis" / "report.md").read_text()
    with pytest.raises(SystemExit):
        A.main(["--root", str(tmp_path)])


def test_nats_prediction_error_is_zero_at_the_exact_probability():
    for e in (0.1, 0.9):
        assert A._excess_log_loss(rd(e), e) == pytest.approx(0, abs=1e-9)
    assert A._excess_log_loss(rd(0.5), 0.0) == pytest.approx(math.log(2))
    assert np.isclose(A.EXACT_NATS, 4.394, atol=1e-3)
