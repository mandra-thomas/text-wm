"""IL3: the array world, policies, exact references, deployment tree and learners against the frozen scalar modules."""
from __future__ import annotations

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.il3 import world as V
from wf.research.iterated import exact as X
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor
from wf.research.w6 import tester as T6


def scalar_history(act, obs):
    return [(W.ACTIONS[a], V.obs_value(a, o)) for a, o in zip(act, obs) if a >= 0]


def random_prefixes(n, seed):
    ep = V.collect(V.Policy("tester"), n, [seed, 5])
    rng = np.random.default_rng(seed)
    ln = rng.integers(0, 6, n)
    act, obs = ep["act"].copy(), ep["obs"].copy()
    for i in range(n):
        act[i, ln[i]:] = -1; obs[i, ln[i]:] = -1
    return ep["task"], act, obs, ln


CASES = [(0.0, "informed", 0.2), (0.5, "informed", 0.2), (0.5, "anti", 0.05), (1.0, "informed", 0.2)]


@pytest.mark.parametrize("lam,kind,eps", CASES)
def test_rows_and_exact_match_scalar_modules(lam, kind, eps):
    task, act, obs, ln = random_prefixes(60, 3)
    tr = V.Trie(task, act, obs, ln)
    pred, sp = V.ExactPredictor(1.0), PlantedPredictor("LR1", 1.0)
    pol = V.Policy("planner", pred, eps, lam, kind)
    ref = PlannerPolicy(sp, "soft", eps, lam, kind)
    rng = np.random.default_rng(0)
    q = rng.integers(6, 18, 60)
    phat = V.ExactLearner._phat(tr, pred)
    got = V.exact(tr, tr.node_of, q, [(3.0, pol, phat)])
    rows, _, _ = [None, None, None] if False else tr.weights(pol, phat)
    for i in range(60):
        h = scalar_history(act[i], obs[i])
        assert got["p_int"][i] == pytest.approx(X.interventional("LR1", int(task[i]), h, W.ACTIONS[q[i]]), abs=1e-10)
        o = X.observational("LR1", int(task[i]), h, W.ACTIONS[q[i]], ref)
        assert got["p_obs"][i] == pytest.approx(o, abs=1e-9)
        w = X.joint_weights("LR1", int(task[i]), h, W.ACTIONS[q[i]], ref)
        assert got["count"][i] == pytest.approx(w.sum(), rel=1e-9)


def test_tester_probabilities_match_followups():
    task, act, obs, ln = random_prefixes(300, 4)
    tr = V.Trie(task, act, obs, ln)
    rows = V.tester_rows(tr.know)
    for i in range(300):
        h = scalar_history(act[i], obs[i])
        fu = T6.followups(X.know_of(h), h)
        p = np.full(24, 1 / 24)
        if fu:
            p = 0.5 * p
            for c, inst in fu.items():
                for a in inst:
                    p[W.ACTION_INDEX[a]] += 0.5 / len(fu) / len(inst)
        np.testing.assert_allclose(rows[tr.node_of[i]], p, atol=1e-12)


@pytest.mark.parametrize("lam,kind", [(0.0, "informed"), (0.5, "informed"), (0.5, "anti")])
def test_collect_frequencies_match_exact_counts(lam, kind):
    """The sampled counts and success rates of the commonest (task line, history, take) cells agree with `exact`."""
    pol = V.Policy("planner", V.ExactPredictor(), 0.2, lam, kind)
    n = 60000
    ep = V.collect(pol, n, [1, 2])
    cells: dict = {}
    for t in range(3):
        for i in range(n):
            a = ep["act"][i, t]
            if 6 <= a < 18:
                k = (ep["task"][i], tuple(ep["act"][i, :t]), tuple(ep["obs"][i, :t]), a)
                c = cells.setdefault(k, [0, 0]); c[0] += 1; c[1] += ep["obs"][i, t] == V.OK
    top = sorted(cells.items(), key=lambda kv: -kv[1][0])[:80]
    m = len(top)
    act, obs = np.full((m, 6), -1), np.full((m, 6), -1)
    for j, ((_, a, o, _q), _c) in enumerate(top):
        act[j, :len(a)], obs[j, :len(o)] = a, o
    task = np.array([k[0] for k, _ in top]); q = np.array([k[3] for k, _ in top])
    tr = V.Trie(task, act, obs, np.array([len(k[1]) for k, _ in top]))
    r = V.exact(tr, tr.node_of, q, [(n, pol, V.ExactLearner._phat(tr, pol.predictor))])
    cnt = np.array([c[0] for _, c in top]); suc = np.array([c[1] for _, c in top])
    z = (cnt - r["count"]) / np.sqrt(r["count"])
    zs = (suc - cnt * r["p_obs"]) / np.sqrt(np.maximum(cnt * r["p_obs"] * (1 - r["p_obs"]), 0.5))
    assert np.abs(z).max() < 4.5 and abs(z).mean() < 1.1
    assert np.abs(zs).max() < 4.5 and abs(zs).mean() < 1.1


def test_settle_kind_matches_scalar():
    task, act, obs, ln = random_prefixes(400, 8)
    tr = V.Trie(task, act, obs, ln)
    q = np.random.default_rng(1).integers(6, 18, 400)
    r = V.exact(tr, tr.node_of, q, [])
    k = V.settle_kind(tr, tr.node_of, q, r["p_int"])
    names = {1: "retry", 2: "carried", 3: "locked", 4: "other"}
    for i in range(400):
        s = W.settle_type(scalar_history(act[i], obs[i]), W.ACTIONS[q[i]])
        if k[i] == 5:
            assert s is not None
        else:
            assert names.get(int(k[i])) == s


def test_deploy_matches_simulation():
    """The exact tree against simulated episodes of the same planner on a shifted predictor."""
    from wf.research.il3 import measure as M
    pred = V.ExactPredictor(1.3)                       # optimistic enough to take too early
    d = M.deploy(pred)
    rng = np.random.default_rng(0)
    n = 4000
    task, loc, locks = V.sample_worlds(n, rng)
    task = np.arange(n) % 2
    act, obs = np.full((n, 6), -1), np.full((n, 6), -1)
    kn, i = V.Know(n), np.arange(n)
    fails = np.zeros(n)
    for t in range(6):
        ph = pred.goal_p(task, act[:, :t], obs[:, :t], kn)
        live = V.active(task, kn)
        best = ph.argmax(1)
        look = np.where(kn.looked.all(1), 0, (~kn.looked).argmax(1))
        a = np.where(ph[i, best] >= M.TAU, 6 + 6 * task + best, look)
        b = a % 6
        here = (loc == (b + 1)[:, None]) & ~kn.carried
        rep = here & (rng.random((n, 2)) >= W.MISS)
        o = np.where(a < 6, rep[:, 0] + 2 * rep[:, 1], np.where(here[i, task] & ~locks[i, b], V.OK, V.FAIL))
        fails += live & (a >= 6) & (o == V.FAIL)
        act[:, t], obs[:, t] = np.where(live, a, 0), np.where(live, o, 0)      # finished episodes keep looking
        kn.update(np.where(live, a, -1), o)
    got = kn.carried[i, task].mean()
    assert d["premature"] > 0.5
    assert abs(got - d["obtained"]) < 4 * np.sqrt(0.25 / n)
    assert abs(fails.mean() - d["failed"]) < 5 * fails.std() / np.sqrt(n)


def test_reference_values():
    from wf.research.il3 import measure as M
    r = M.reference_value()
    assert r["premature"] == r["retries"] == r["missed"] == 0
    assert r["value"] <= r["best_value"] < r["value"] + 0.05


def test_decomposition_is_exact_and_exact_learner_has_no_learner_error():
    from wf.research.il3 import measure as M
    P = M.Probes(40, seed=3)
    pol = V.Policy("planner", V.ExactPredictor(), 0.2, 0.5, "informed")
    q = V.ExactLearner([(10, pol), (4, V.Policy("tester"))])
    ref = V.exact(P.trie, P.node, P.q, [(n, s, V.ExactLearner._phat(P.trie, s.predictor) if s.needs_predictor() else None)
                                        for n, s in q.comps])
    m = M.probe_measures(P, q.takes(P.trie, P.node, P.q), ref)
    assert abs(m["excess_learner"]) < 1e-9 and m["kl_obs"] < 1e-5 and m["excess_logged"] > 0.3
    m = M.probe_measures(P, np.full(len(P.q), 0.3), ref)
    assert m["excess"] == pytest.approx(m["excess_logged"] + m["excess_learner"])
