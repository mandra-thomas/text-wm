"""Tests for wf/research/theory_ae (CPU, a few seconds)."""
import math

import numpy as np

from wf.research.theory_ae import model as M
from wf.research.theory_ae.iterated import Loop, World, regret, run


def test_tilted_logging_adds_beta_in_log_odds():
    # Enumerate: a state succeeds with probability q; the tilted policy chooses the take with weight theta or 1.
    for q in (0.1, 0.37, 0.8):
        for beta in (-math.log(8), 0.0, 0.7):
            theta = math.exp(beta)
            logged, interv, bias = M.selection_bias([1.0, 0.0], [q, 1 - q], [theta, 1.0])
            assert abs(interv - q) < 1e-12
            assert abs(M.logit(logged) - (M.logit(q) + beta)) < 1e-10
            assert abs(logged - interv - bias) < 1e-12


def test_same_information_has_no_selection_bias():
    logged, interv, bias = M.selection_bias([0.9, 0.2, 0.5], [0.2, 0.5, 0.3], [0.4, 0.4, 0.4])
    assert abs(bias) < 1e-12 and abs(logged - interv) < 1e-12


def test_settled_outcome_unaffected_by_selection():
    # every state consistent with the history gives the same outcome: no reweighting changes it
    logged, interv, _ = M.selection_bias([0.0, 0.0, 0.0], [0.2, 0.5, 0.3], [0.9, 0.1, 0.5])
    assert logged == interv == 0.0


def test_dose_slopes():
    arms = list(M.RHO)
    x = [M.X_EXACT_DR[a] for a in arms]
    assert abs(M.dose_slope(x, x) - 1.0) < 1e-12
    ch = M.channel_only_excess()
    assert abs(M.dose_slope(x, [ch[a] for a in arms]) - 1.16) < 0.01      # DR design's value
    assert abs(M.dose_slope(x, M.learner_excess(x, 0.2)) - 0.8) < 1e-12


def test_threshold_regret_zero_without_bias_and_positive_with_crossing():
    q = np.array([0.3, 0.45, 0.7])
    w = np.ones(3)
    assert M.threshold_regret(q, w, 0.0, 0.5) == 0.0
    r = M.threshold_regret(q, w, 0.5, 0.5)           # +0.5 nat: 0.45 crosses the threshold, 0.3 does not
    assert abs(r - (0.5 - 0.45) / 3) < 1e-12
    assert M.premature_share(q, w, 0.5, 0.5) == 0.5


def test_iterated_same_information_corrects_with_exploration_and_locks_without():
    one = World(q=[0.6], w=[1.0], cls=[0], c=0.5)
    r = run(one, Loop(eps=0.05, N=1000, R=900), [0.3], T=5000)
    assert abs(r["p"][0] - 0.6) < 1e-8
    r = run(one, Loop(eps=0.0, N=1000, R=900), [0.3], T=50)
    assert abs(r["p"][0] - 0.3) < 1e-12 and abs(regret(one, r["p"]) - 0.1) < 1e-12
    r = run(one, Loop(eps=0.0, N=1000, R=900), [0.9], T=5000)    # optimism is tested and corrected
    assert abs(r["p"][0] - 0.6) < 1e-8


def test_iterated_privileged_fixed_point_is_logged_conditional():
    w = World(q=[0.6], w=[1.0], cls=[0], c=0.5)
    r = run(w, Loop(eps=0.05, beta=math.log(8), N=1000, R=900), [0.6], T=5000)
    assert abs(M.logit(r["p"][0]) - (M.logit(0.6) + math.log(8))) < 1e-6


def test_coarse_learner_two_cycle():
    w = World(q=[0.9, 0.2], w=[0.5, 0.5], cls=[0, 0], signal=[1.0, -1.0], c=0.5)
    r = run(w, Loop(eps=0.05, N=1000, R=0), [0.3], T=40)
    t = r["traj"][:, 0]
    assert abs(t[-1] - t[-3]) < 1e-12 and abs(t[-1] - t[-2]) > 0.3      # period 2


def test_prior_makes_loop_bistable():
    w = World(q=[0.6], w=[1.0], cls=[0], c=0.55)
    loop = Loop(eps=0.01, N=1000, R=900, A=100, p0=0.5)
    lo = run(w, loop, [0.3], T=20000)["p"][0]
    hi = run(w, loop, [0.9], T=20000)["p"][0]
    assert abs(lo - (1000 * 0.01 * 0.6 + 100 * 0.5) / (1000 * 0.01 + 100)) < 1e-8      # pessimistic lock-in
    assert abs(hi - (1000 * 0.6 + 100 * 0.5) / (1000 + 100)) < 1e-8                    # correct-decision point
    assert lo < 0.55 < hi
