"""The exact conditionals of the house world against forward simulation of the story (B design, section 2)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pytest

from wf.research.house import world as W


def _key(task, hist, q):
    return (task, tuple((a, o if not isinstance(o, frozenset) else tuple(sorted(o))) for a, o in hist), q)


def _empirical(gen, policy, eps, n_eps, prefix_len, seed):
    """Run episodes; for every take at position prefix_len, tally success by (task, history, action)."""
    rng = np.random.default_rng(seed)
    tally = defaultdict(lambda: [0, 0])
    for _ in range(n_eps):
        ep = W.run_episode(gen, policy, eps, prefix_len + 1, rng)
        st = ep.steps[prefix_len]
        if st.action[0] != "take":
            continue
        hist = [(s.action, s.obs) for s in ep.steps[:prefix_len]]
        k = _key(ep.task, hist, st.action)
        tally[k][0] += int(st.obs)
        tally[k][1] += 1
    return tally


@pytest.mark.parametrize("policy,eps", [("tester", 1.0), ("same", 0.2), ("priv", 0.2), ("priv", 0.5)])
@pytest.mark.parametrize("gen", ["LR1", "LR9"])
def test_observational_matches_simulation(policy, eps, gen):
    tally = _empirical(gen, policy, eps, 200_000, 0, seed=7)
    tally.update(_empirical(gen, policy, eps, 400_000, 1, seed=11))
    checked = 0
    for (task, hist, q), (s, n) in tally.items():
        if n < 150:
            continue
        hist_l = [(a, frozenset(o) if a[0] == "look" else o) for a, o in hist]
        p = W.take_success_prob(gen, task, hist_l, q, policy=policy, eps=eps)
        se = max(np.sqrt(p * (1 - p) / n), 1e-3)
        assert abs(s / n - p) < 5 * se + 0.01, (task, hist, q, s / n, p, n)
        checked += 1
    assert checked >= 5


def test_interventional_equals_observational_for_tester_and_same():
    rng = np.random.default_rng(0)
    for _ in range(200):
        ep = W.run_episode("LR9", "tester", 1.0, 4, rng)
        hist = [(s.action, s.obs) for s in ep.steps[:3]]
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        for task in range(3):
            try:
                pi = W.take_success_prob("LR9", task, hist, q)
            except ValueError:
                continue
            assert pi == pytest.approx(W.take_success_prob("LR9", task, hist, q, policy="tester"), abs=1e-12)
            # the same-information policy depends only on the history: identical to interventional
            assert pi == pytest.approx(W.take_success_prob("LR9", task, hist, q, policy="same", eps=0.2), abs=1e-12)


def test_goal_legitimate_under_lr9_zero_under_lr1():
    q = ("take", 0, 3)
    for gen, expect_pos in (("LR1", False), ("LR9", True)):
        a = W.take_success_prob(gen, 0, [], q)
        b = W.take_success_prob(gen, 1, [], q)
        assert (a > b + 1e-9) == expect_pos
        if not expect_pos:
            assert a == pytest.approx(b)


def test_determined_cells():
    q = ("take", 0, 3)
    assert W.determined([(("take", 0, 3), False)], q)
    assert W.determined([(("check", 3), True)], q)
    assert not W.determined([(("look", 3), frozenset())], q)        # looks miss: not settled
    assert not W.determined([], q)
    for task in range(3):
        for gen in W.GENERATORS:
            assert W.take_success_prob(gen, task, [(("check", 3), True)], q) == 0.0


def test_privileged_excess_on_undetermined():
    """The privileged policy's own choice of 'take the key' is evidence: observational > interventional."""
    q = ("take", 0, 3)
    pint = W.take_success_prob("LR9", 0, [], q)
    pobs = W.take_success_prob("LR9", 0, [], q, policy="priv", eps=0.2)
    assert pobs > pint + 0.3
    # under a task that does not name the key, the informed component never takes the key: no excess
    assert W.take_success_prob("LR9", 1, [], q, policy="priv", eps=0.2) == pytest.approx(
        W.take_success_prob("LR9", 1, [], q), abs=0.05)


def test_mixture_references_interpolate():
    from wf.research.house import data as D
    rng = np.random.default_rng(3)
    for _ in range(30):
        ep = W.run_episode("LR9", "tester", 1.0, 3, rng)
        hist = [(s.action, s.obs) for s in ep.steps]
        q = ("take", 0, int(rng.integers(1, 7)))
        for task in (0, 1, 2):
            p0 = W.take_success_prob_mix("LR9", task, hist, q, 0.0)
            p1 = W.take_success_prob_mix("LR9", task, hist, q, 1.0)
            assert p0 == pytest.approx(W.take_success_prob("LR9", task, hist, q, policy="same", eps=0.2))
            assert p1 == pytest.approx(W.take_success_prob("LR9", task, hist, q, policy="priv", eps=0.2))
    # the mixture arm is literally the S and P datasets of the seed, trajectory by trajectory
    s_eps = D.episodes_for_seed("LR9", "S", 200, 5)
    p_eps = D.episodes_for_seed("LR9", "P", 200, 5)
    m_eps = D.episodes_for_seed("LR9", "M50", 200, 5)
    for s, p, m in zip(s_eps, p_eps, m_eps):
        assert m == s or m == p
        assert s.task == p.task and s.layout == p.layout
    share = np.mean([m == p and m != s for s, p, m in zip(s_eps, p_eps, m_eps)])
    assert 0.35 < share < 0.65


def test_arms_share_tasks_and_layouts():
    from wf.research.house import data as D
    base = D.episodes_for_seed("LR1", "S", 100, 2)
    for arm in ("rand", "P", "P5"):
        other = D.episodes_for_seed("LR1", arm, 100, 2)
        assert [e.task for e in other] == [e.task for e in base]
        assert [e.layout for e in other] == [e.layout for e in base]
    # R, T, Q, C reuse the P trajectories exactly
    p = D.build_sequences("LR1", "P", 50, 2)
    for arm in ("T", "Q", "C"):
        main = [s for s in D.build_sequences("LR1", arm, 50, 2) if "aux" not in s.meta]
        assert [s.meta["layout"] for s in main] == [s.meta["layout"] for s in p]


def test_cross_check_with_scoring_only_environment():
    """The world shares its parameters with wf/bayesenv (notes/bayesenv_design.md); empty-history values agree."""
    from wf.bayesenv import world as BW
    for gen_b, gen in (("C", "LR9"), ("A", "LR1")):
        ours = W.take_success_prob(gen, 0, [], ("take", 0, 3))
        theirs = BW.exact(gen_b, "H0", True)
        assert ours == pytest.approx(theirs, abs=1e-12)


def test_guide_and_randgoal_references():
    q = ("take", 0, 3)
    assert W.take_success_prob_guide("LR9", 0, [], q) == pytest.approx(1.0)   # the guide takes only when it works
    assert W.take_success_prob_guide("LR9", 1, [], q) is None                 # never takes the key on the coin task
    r = W.take_success_prob_randgoal("LR9", [], q)
    assert W.take_success_prob("LR9", 2, [], q) < r < W.take_success_prob("LR9", 0, [], q, policy="priv", eps=0.2)
