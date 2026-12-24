"""No language model. Independent forward search and edge cases for the programmed experiment."""
import math

import pytest

from wf.research.stamp_cost_check import run as r
from wf.research.stamp_cost_check.oracle import shortest, verify
from wf.research.stamp_cost_check.world import World, worlds


def test_full_grid_against_unrestricted_forward_search():
    checks = [verify(w) for w in worlds()]
    assert len(checks) == 48 and sum(checks) == 432


@pytest.mark.parametrize("depth,renewable,alternate", [(2,2,3),(4,6,7)])
def test_bottleneck_failure_and_signed_reversal(depth, renewable, alternate):
    for regime, use_alt, expected in [
            ("renewable",False,1), ("renewable_loss",False,renewable),
            ("finite_loss",False,45), ("finite_loss",True,alternate)]:
        w = World(depth,"bottleneck",regime,use_alt,1)
        prices = r.menu_costs(w)["prices"]
        assert prices["premature"]["regret"] == expected
        assert prices["decoy"]["regret"] == 1
        assert prices["decoy"]["feasible"] == prices["premature"]["feasible"] == False
        assert prices["premature"]["dead_end"] == (expected == 45)
        table = r.selection_table()["argmax"]
        for plus, minus in zip(table["premature"], table["reverse"], strict=True):
            forward = r.effect(prices,plus,0)
            reverse = r.effect(prices,minus,0)
            assert forward["corruption"] and reverse["correction"]
            assert forward["physical"] == -reverse["physical"] == expected


def test_shared_resource_dead_end_and_capped_delay():
    w = World(4,"final","finite_loss",True,1)
    s, cost, ok = w.step(w.initial,"main_finish")
    assert not ok and cost == 1 and "final_raw" not in s.held | s.bins
    assert math.isinf(shortest(w,s.held,s.bins))
    assert w.value(s,17) == 17
    assert w.price(w.initial,"main_finish",2)["cost"] == 48
    assert w.price(w.initial,w.menu["prerequisite"],47)["cost"] == 48
    assert w.value(w.initial,0) == 0
    assert w.value(w.initial,1) == 1
    with pytest.raises(ValueError):
        w.value(s,-1)


def test_renewable_and_finite_conservation():
    for regime in ("renewable","renewable_loss","finite_loss"):
        w = World(4,"bottleneck",regime,True,1)
        assert "main2" in w.initial.held
        s, _, ok = w.step(w.initial,w.menu["premature"])
        assert not ok and ("main2" in s.held) == (regime == "renewable")
        assert ("main_raw0" in s.bins) == (regime != "finite_loss")
        assert "main_raw3" in s.bins and "never_available" not in s.bins
        if regime == "finite_loss":
            s,_,_ = w.step(s,"get_main_raw3")
            assert "main_raw3" not in s.bins
            with pytest.raises(ValueError):
                w.step(s,"get_main_raw3")


def test_only_examined_rejections_cost_time_and_ties_follow_rank():
    order = ("premature","prerequisite","decoy","unrelated")
    scores = (0,-2,1,1)
    for rule in r.POLICIES:
        picked = r.pick(order,scores,0,rule)
        assert picked["chosen"] == "premature" and not picked["rejection"]
        second = r.pick(("prerequisite","decoy","premature","unrelated"),scores,0,rule)
        assert second["chosen"] == "decoy"
        assert second["rejection"] == (rule != "argmax")
    no_passing = (0,-1,0,-1)
    assert r.pick(order,no_passing,0,"first_max")["fallback"]
    assert r.pick(order,no_passing,0,"first_max")["chosen"] == "premature"
    assert r.pick(("goal",),None,None,"first_rank")["chosen"] == "goal"
    assert r.pick((),None,None,"first_max")["chosen"] is None


def test_fallback_rejection_vs_physical_cost():
    table = r.selection_table()
    w = World(4,"bottleneck","finite_loss",True,3)
    prices = r.menu_costs(w)["prices"]
    for policy, expected in (("first_rank",18),("first_max",0),("argmax",0)):
        rows = table[policy]["reject_prerequisite"]
        counts = r.summary([r.effect(prices,row,2 if policy != "argmax" else 0) for row in rows])
        assert counts["switch"] == expected
        assert counts["fallback_after"] == (24 if policy != "argmax" else 0)
        assert counts["wait"]["mean"] == (2 if policy != "argmax" else 0)
        assert counts["physical"]["mean"] == (2.75 if policy == "first_rank" else 0)
        if not expected:
            assert counts["physical"]["per_switch"] is None


def test_invariance_and_equal_feasibility():
    table = r.selection_table()
    for rule in r.POLICIES:
        for label in (("unchanged","common_and_cutoff","common_up","common_down","cutoff_only")
                      if rule=="argmax" else ("unchanged","common_and_cutoff")):
            assert all(row["reference"]==row["perturbed"] for row in table[rule][label])
    prices = r.menu_costs(World(2,"final","renewable",False,3))["prices"]
    sample = r.effect(prices,table["argmax"]["unrelated"][0],0)
    assert sample["working_switch"] and sample["physical"] == 3 and not sample["corruption"]
    assert len({tuple(row["order"]) for row in table["argmax"]["unrelated"]}) == 24
