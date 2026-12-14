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


# ---------------------------------------------------------------------------------------- added 2026-12-14

from wf.research.theory_ae import iterated as IT


def test_dilution_lemma_coupling_decreases_in_same_information_takes():
    a = np.linspace(0.0, 1.0, 101)
    for pi1, pi0 in ((0.05, 0.5), (0.5, 0.05), (0.9, 0.2)):
        m = IT.Mixed(pi1=pi1, pi0=pi0)
        b = np.abs(IT.coupling(a, m))
        assert np.all(np.diff(b) < 0)
        assert abs(IT.coupling(0.0, m) - math.log(pi1 / pi0)) < 1e-12        # undiluted coupling at a = 0


def test_anti_informed_mixed_collector_amplifies_and_is_bounded():
    m = IT.Mixed(q=0.6, lam=0.5, pi1=0.05, pi0=0.5)
    r = IT.mixed_run(m, T=200)
    bias = M.logit(r["p"]) - M.logit(m.q)
    assert bias[0] < 0 and abs(bias[-1]) > 2 * abs(bias[0])
    assert np.all(np.diff(bias) <= 1e-12)                                      # monotone growth of the pessimism
    assert abs(bias[-1]) <= abs(IT.coupling(m.eps, m)) + 1e-12                # bounded by the least-diluted coupling


def test_informed_mixed_collector_damped_or_cycles():
    m = IT.Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05)
    b = M.logit(IT.mixed_run(m, T=400)["p"]) - M.logit(m.q)
    assert np.all(np.sign(np.diff(b[:6])) == np.array([-1, 1, -1, 1, -1]))   # alternation
    assert abs(b[-1]) < abs(b[0])
    ms = IT.Mixed(q=0.4, lam=0.5, pi1=0.5, pi0=0.05, tau=0.01)
    p = IT.mixed_run(ms, T=60)["p"]
    assert abs(p[-1] - p[-3]) < 1e-9 and abs(p[-1] - p[-2]) > 0.05          # period 2
    fp = IT.mixed_fixed_points(ms)
    assert len(fp) == 1 and not fp[0]["stable"]


def test_trajectory_mixture_is_source_posterior_mixture():
    from wf.research.house import world as W
    hist = [(("look", 2), frozenset({0})), (("check", 3), False)]
    for q in (("take", 0, 2), ("take", 0, 4)):
        for lam in (0.25, 0.5, 0.75):
            mix, w, pp, ps = M.mixture_by_source_posterior("LR1", 0, hist, q, lam)
            assert abs(mix - W.take_success_prob_mix("LR1", 0, hist, q, lam)) < 1e-12
            assert 0 < w < 1


def test_anti_policy_action_probabilities_sum_to_one():
    from wf.research.house import world as W
    from wf.research.theory_ae.house_loop import AntiSoftPolicy
    pol = AntiSoftPolicy(None, priv_mix=0.5)
    know = W.Know()
    know.update(("look", 1), frozenset())
    tot = sum(np.asarray(pol.action_prob(0, know, [(("look", 1), frozenset())], ai)) * np.ones(W.N_STATES)
              for ai in range(W.N_ACTIONS))
    assert np.allclose(tot, 1.0)


def test_preregistered_predictions_reproduce():
    from wf.research.theory_ae.prereg import predictions
    p = predictions()
    side = p["H_side (constant side-specific fractions 0.83 informed, 0.96 anti-informed at every length)"]
    assert abs(side["A_L"][0] - (-0.2673)) < 1e-4
