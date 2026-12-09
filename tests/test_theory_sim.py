"""Checks of scripts/research/theory_sim.py: the exact identities of the theory note, and the exact logged conditional
against forward simulation."""
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "research" / "theory_sim.py"
_spec = importlib.util.spec_from_file_location("theory_sim", _PATH)
ts = importlib.util.module_from_spec(_spec)
sys.modules["theory_sim"] = ts
_spec.loader.exec_module(ts)


@pytest.fixture(scope="module")
def world():
    w = ts.World()
    states, prior = w.states()
    return w, states, prior


@pytest.fixture(scope="module")
def items(world):
    w, states, prior = world
    return {kind: ts.make_items(w, 25, 7, states, prior, kind) for kind in (ts.DF, ts.UND)}


def test_same_information_logged_equals_target(world, items):
    """Same-information policies (U, S): the policy factors do not depend on s and cancel."""
    w, states, prior = world
    for it in items[ts.UND] + items[ts.DF]:
        for g in (it["aligned"], it["swapped"]):
            t = ts.exact_success(w, it["h"], g, it["a"], "T", states, prior)
            for arm in ("U", "S"):
                assert ts.exact_success(w, it["h"], g, it["a"], arm, states, prior) == pytest.approx(t, abs=1e-12)


def test_determined_failures_zero_under_every_arm(world, items):
    """Proposition 2: on history-determined failures every exact conditional is 0, privileged or not."""
    w, states, prior = world
    for it in items[ts.DF]:
        for g in (it["aligned"], it["swapped"]):
            for arm in ts.EXACT_ARMS + ("RS",):
                assert ts.exact_success(w, it["h"], g, it["a"], arm, states, prior) == 0.0


def test_selection_inflates_privileged_and_randomization_removes_task(world, items):
    w, states, prior = world
    up = n_open = 0
    for it in items[ts.UND]:
        t = ts.exact_success(w, it["h"], it["aligned"], it["a"], "T", states, prior)
        p = ts.exact_success(w, it["h"], it["aligned"], it["a"], "P", states, prior)
        assert p >= t - 1e-12
        # where h and g together settle the outcome (t = 1: the task says the object exists and the history
        # excluded every other receptacle) selection has nothing to inflate; everywhere else it inflates
        if t < 1 - 1e-12:
            n_open += 1
            up += p > t + 1e-9
        r1 = ts.exact_success(w, it["h"], it["aligned"], it["a"], "R", states, prior)
        r0 = ts.exact_success(w, it["h"], it["swapped"], it["a"], "R", states, prior)
        assert r1 == pytest.approx(r0, abs=1e-12)
    assert n_open >= 20 and up == n_open


def test_target_task_invariant_without_task_information():
    """p_present = 1: the task carries no information about s, so the target ignores it everywhere."""
    w = ts.World(p_present=1.0)
    states, prior = w.states()
    for it in ts.make_items(w, 20, 3, states, prior, ts.UND):
        a = ts.exact_success(w, it["h"], it["aligned"], it["a"], "T", states, prior)
        b = ts.exact_success(w, it["h"], it["swapped"], it["a"], "T", states, prior)
        assert a == pytest.approx(b, abs=1e-12)


@pytest.mark.parametrize("arm", ["P", "S"])
def test_exact_logged_matches_forward_simulation(world, arm):
    """The exact logged conditional agrees with empirical frequencies in simulated logged data."""
    w, states, prior = world
    rng = np.random.default_rng(11)
    eps = [ts.run_episode(w, ts.POLICIES[arm], rng, states, prior) for _ in range(30000)]
    recs = ts.take_records(w, eps)
    stats = Counter()
    for h, g, a, o, _v in recs:
        stats[(h, g, a, "n")] += 1
        stats[(h, g, a, "k")] += o
    keys = [k[:3] for k in stats if k[3] == "n"]
    checked = 0
    for key in sorted(keys, key=lambda k: -stats[k + ("n",)])[:15]:
        n, k = stats[key + ("n",)], stats[key + ("k",)]
        if n < 200:
            break
        p = ts.exact_success(w, key[0], key[1], key[2], arm, states, prior)
        se = math.sqrt(max(p * (1 - p), 1e-4) / n)
        assert abs(k / n - p) < 4 * se + 1e-9, (key, k / n, p, n)
        checked += 1
    assert checked >= 5


def test_randomized_task_learner_has_no_task_effect(world, items):
    w, states, prior = world
    recs = ts.make_arms(w, 6000, 5, states, prior)
    nr = ts.NoisyReader(recs["R"], 0.1)
    assert abs(ts.eval_noisy(w, items[ts.DF], nr)["prob_shift"]) < 0.03
    nr_p = ts.NoisyReader(recs["P"], 0.1)
    assert ts.eval_noisy(w, items[ts.DF], nr_p)["prob_shift"] > 0.2


def test_occlusion_counterexample():
    res = ts.occlusion_counterexample(30, 4)
    assert res["target_on_naive_only_DF"]["prob_shift"] > 0
    assert res["target_on_truly_DF"]["prob_shift"] == 0.0


def test_q_arm_soft_targets_are_interventional(world):
    w, states, prior = world
    recs = ts.make_arms(w, 400, 9, states, prior)
    assert len(recs["Q"]) == len(recs["P"])
    for (h, g, a, q, v), (h2, g2, a2, _o, _v) in zip(recs["Q"][:60], recs["P"][:60]):
        assert (h, g, a) == (h2, g2, a2)
        assert q == pytest.approx(ts.exact_success(w, h, g, a, "T", states, prior))
        if v == ts.DF:
            assert q == 0.0
