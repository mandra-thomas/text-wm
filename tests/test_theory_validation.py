"""Planted-effect tests for scripts/research/theory_validation_A.py and theory_validation_B.py (no real data)."""
import importlib.util
import math
import random
from pathlib import Path

import pytest

pytest.importorskip("scipy")


def load(name):
    p = Path(__file__).resolve().parents[1] / "scripts/research" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


A = load("theory_validation_A")


def step(action, obs, fail, goal, det=True, reason=None):
    return {"action": action, "obs": obs, "fail": fail, "targets_goal_object": goal, "context_determined": det,
            "determination_reason": reason}


def test_counts_recover_planted_odds_ratio():
    steps = ([step("take mug 1 from desk 1", "You pick up the mug 1.", False, True)] * 90
             + [step("take mug 1 from desk 2", "Nothing happens.", True, True, reason="away_from_receptacle")] * 10
             + [step("take pen 1 from desk 1", "You pick up the pen 1.", False, False)] * 5
             + [step("take pen 1 from desk 2", "Nothing happens.", True, False, reason="hands_full")] * 95)
    tr = list(A.transitions([{"steps": steps}], {}, lambda e: "mug"))
    assert all(t[4] == t[7] for t in tr)
    c = A.count(tr)
    assert c.lam(("verb", "take")) == pytest.approx(math.log((90.5 / 10.5) / (5.5 / 95.5)), abs=1e-9)
    assert c.mix(("verb", "take")) == pytest.approx(math.log((90.5 / 101) / (5.5 / 101)), abs=1e-9)
    # missed-fact cell for "away": every success, only the away failures
    assert c.c[(("fact", "take", "away"), True)] == [90.0, 10.0]
    assert c.c[(("fact", "take", "away"), False)] == [5.0, 0.0]


def test_weights_and_named_flag():
    w = {"take|det": {"succ": 2.0, "fail": 3.0}}
    steps = [step("take mug 1 from desk 1", "You see a pen 2.", False, True),
             step("take pen 2 from desk 1", "Nothing happens.", True, False, reason="hands_full"),
             step("go to desk 1", "x", False, False)]
    tr = list(A.transitions([{"steps": steps}], w, lambda e: "mug"))
    assert [t[5] for t in tr] == [2.0, 3.0] and [t[2] for t in tr] == [False, True]


def test_bayes_reader_effect_is_the_log_odds_ratio_for_any_error_rate():
    """The identity the pre-registration rests on: the task effect is the same whatever was read and however noisy."""
    n = {(1, "s"): 90, (1, "f"): 10, (0, "s"): 5, (0, "f"): 95}
    lam = math.log(90 / 10) - math.log(5 / 95)
    for eta in (0.001, 0.05, 0.4):
        for read in ("s", "f"):
            lo = {}
            for m in (0, 1):
                ls, lf = ((1 - eta, eta) if read == "s" else (eta, 1 - eta))
                lo[m] = math.log(n[(m, "s")] * ls) - math.log(n[(m, "f")] * lf)
            assert lo[1] - lo[0] == pytest.approx(lam)


def test_prediction_falls_back_when_unsupported():
    c = A.Counts()
    for i in range(50):
        c.add(("verb", "take"), i % 2 == 0, 1.0, i % 4 == 0)
    items = [{"action_type": "take", "goal_object": "mug", "determination_reason": "hands_full", "history_pairs": []}]
    m, vals, fell = A.predict(c, items, "verb x object", lambda t: False)
    assert fell == 1 and m == pytest.approx(c.lam(("verb", "take")))


def test_every_verdict_branch():
    rng = random.Random(0)
    def near(mu, n=5, sd=0.05):
        return [mu * math.exp(rng.gauss(0, sd)) for _ in range(n)]
    t = {"a": A.level_test(near(2.0), [2.0] * 5), "b": A.level_test(near(1.0), [6.0] * 5),
         "c": A.level_test(near(2.0), [4.0] * 5), "d": A.level_test(near(0.05), [0.0] * 5),
         "e": A.level_test([1.1, 1.2, 1.0, 1.15, 0.9], [0.1] * 5)}
    v = A.verdicts(t)
    assert [v[k]["verdict"] for k in "abcde"] == ["met", "contradicted", "not determined", "met", "contradicted"]
    assert A.direction_test(-0.5, [0.2, 0.22, 0.21], [0.1, 0.11, 0.1])["p_contradicted"] < 0.01
    assert A.direction_test(0.5, [0.2, 0.22, 0.21], [0.1, 0.11, 0.1])["p_met"] < 0.01
    assert A.direction_test(0.01, [0.2, 0.3], [0.1, 0.2])["p_met"] == 1.0
    assert A.ratio_test([1.0, 1.1, 0.9, 1.05], [1.0, 1.0, 1.0, 1.0])["p_met"] < 0.01
    assert A.ratio_test([0.1, 0.12, 0.08, 0.1], [1.0, 1.0, 1.0, 1.0])["p_contradicted"] < 0.01


def test_holm_is_monotone_and_corrects():
    h = A.holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert h == {"a": pytest.approx(0.03), "b": pytest.approx(0.04), "c": pytest.approx(0.5)}


def test_effects_scales():
    L = {("fail", "x", "aligned"): 2.0, ("fail", "x", "swapped"): 0.0}
    n, p, lp = A.effects(L, "fail", ["x"])["x"]
    assert n == 2.0 and p == pytest.approx(A.sig(2) - 0.5) and lp == pytest.approx(math.log(A.sig(2)) - math.log(0.5))
