"""CPU tests for W9 v2 (notes/research/W9v2_design.md): planners, learners, regime classifier, house loop, neural loop.
One process, under two minutes."""
from __future__ import annotations

import json

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.iterated import exact as X
from wf.research.iterated import house_dynamics as H
from wf.research.iterated import learners as LR
from wf.research.iterated import regimes as RG
from wf.research.iterated.collectors import RealCollector
from wf.research.iterated.planners import PlannerPolicy, PlantedPredictor, deployment, fast_interventional
from wf.research.iterated.policies import SoftPolicy
from wf.research.iterated.predictors import ExactInterventional, ExactLearner
from wf.research.theory_ae.house_loop import AntiSoftPolicy

GEN = "LR1"


def _histories(n, seed, max_len=5, policy="tester", eps=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        task = int(rng.integers(0, 3))
        ep = W.run_episode(GEN, policy, eps, int(rng.integers(0, max_len + 1)), rng, task=task)
        out.append((task, tuple((s.action, s.obs) for s in ep.steps),
                    ("take", int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1)))))
    return out


@pytest.fixture(scope="module")
def fx():
    return H.Fixed(GEN, n_probes=24, n_deploy=40, n_seen=8, n_other=8)


# ------------------------------------------------------------------------------------------------ planners


def test_fast_interventional_matches_exact():
    for task, h, q in _histories(150, 1) + _histories(100, 2, policy="same", eps=0.3):
        assert fast_interventional(GEN, task, h, q) == pytest.approx(X.interventional(GEN, task, list(h), q),
                                                                    abs=1e-12)


def test_planted_predictor_shifts_only_unsettled_aligned_takes():
    ex, sh = PlantedPredictor(GEN, 0.0), PlantedPredictor(GEN, -2.0)
    for task, h, q in _histories(120, 3):
        p0, p1 = ex.p_success(task, h, q), sh.p_success(task, h, q)
        assert p0 == pytest.approx(X.interventional(GEN, task, list(h), q), abs=1e-12)
        if task == q[1] and 0 < p0 < 1:
            assert np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0)) == pytest.approx(-2.0, abs=1e-9)
        else:
            assert p1 == p0


def test_soft_planner_equals_W9_rule_and_anti_equals_house_loop():
    pred = ExactInterventional(GEN)
    for lam in (0.0, 0.5):
        a, b = PlannerPolicy(pred, "soft", 0.2, lam, "informed"), SoftPolicy(pred, eps=0.2, priv_mix=lam)
        c, d = PlannerPolicy(pred, "soft", 0.2, lam, "anti"), AntiSoftPolicy(pred, eps=0.2, look_value=0.2,
                                                                            temperature=0.05, priv_mix=lam)
        for task, h, _ in _histories(25, 4):
            know = X.know_of(list(h))
            for ai in range(W.N_ACTIONS):
                assert np.allclose(a.action_prob(task, know, list(h), ai), b.action_prob(task, know, list(h), ai))
                assert np.allclose(c.action_prob(task, know, list(h), ai), d.action_prob(task, know, list(h), ai))


@pytest.mark.parametrize("planner,lam,kind", [("soft", 0.0, "informed"), ("threshold", 0.0, "informed"),
                                              ("threshold", 0.5, "anti"), ("soft", 1.0, "informed")])
def test_action_probabilities_sum_to_one(planner, lam, kind):
    pol = PlannerPolicy(PlantedPredictor(GEN, 1.0), planner, 0.1, lam, kind)
    for task, h, _ in _histories(20, 5):
        know = X.know_of(list(h))
        tot = sum(np.asarray(pol.action_prob(task, know, list(h), ai), float) for ai in range(W.N_ACTIONS))
        assert np.allclose(tot, 1.0)


def test_threshold_planner_takes_when_exact_and_never_when_pessimistic():
    """After seeing the key in box 2 (not tried, lock unknown), the exact success is 0.8: the threshold planner takes it;
    shifted by -3 nats (0.18) it looks instead, so a planner without exploration never produces that take."""
    h = ((("look", 2), frozenset({0})),)
    know = X.know_of(list(h))
    take = W.ACTION_INDEX[("take", 0, 2)]
    good = PlannerPolicy(PlantedPredictor(GEN, 0.0), "threshold", eps=0.0)
    bad = PlannerPolicy(PlantedPredictor(GEN, -3.0), "threshold", eps=0.0)
    assert good.informed_same(0, know, list(h))[take] == 1.0
    assert bad.informed_same(0, know, list(h))[take] == 0.0
    assert bad.informed_same(0, know, list(h))[W.ACTION_INDEX[("look", 1)]] == 1.0


def test_privileged_collector_does_not_depend_on_the_predictor():
    a = PlannerPolicy(PlantedPredictor(GEN, 3.0), "soft", 0.2, 1.0, "informed")
    b = PlannerPolicy(PlantedPredictor(GEN, -3.0), "threshold", 0.2, 1.0, "informed")
    for task, h, _ in _histories(15, 6):
        know = X.know_of(list(h))
        for ai in range(W.N_ACTIONS):
            assert np.allclose(a.action_prob(task, know, list(h), ai), b.action_prob(task, know, list(h), ai))


# ------------------------------------------------------------------------------------------------ learners


def test_population_learner_without_prior_equals_W9_exact_learner():
    pol = PlannerPolicy(PlantedPredictor(GEN, 0.5), "soft", 0.2, 0.5, "informed")
    chain = LR.Chain(GEN, 1000)
    chain.policies.append(pol)
    pop = LR.PopulationLearner(chain, 0, 0.0, 0.0, None, PlantedPredictor(GEN, 0.0))
    ex = ExactLearner(GEN, pol)
    for task, h, q in _histories(30, 7):
        assert pop.p_success(task, h, q) == pytest.approx(ex.p_success(task, list(h), q), abs=1e-10)


def test_sample_counts_match_population_expected_counts():
    """Takes at short histories: the summed counts over 4,000 episodes against N * P(task) * P(history, take)."""
    pol = PlannerPolicy(PlantedPredictor(GEN, 0.0), "soft", 0.2)
    N = 4000
    eps = RealCollector(GEN, N).collect(pol, np.random.default_rng(8))
    counts = LR.count_round(eps, "full")
    chain = LR.Chain(GEN, N)
    chain.policies.append(pol)
    cells = [c for c in counts if len(c[1]) <= 1]
    exp = np.array([chain.mass(0, t, h, q)[0] for t, h, q in cells])
    obs = np.array([counts[c][0] for c in cells])
    assert exp.sum() > 300
    assert abs(obs.sum() - exp.sum()) / np.sqrt(exp.sum()) < 4
    # successes against the exact logged success
    es = np.array([chain.mass(0, t, h, q)[0] * chain.mass(0, t, h, q)[1] for t, h, q in cells])
    os_ = np.array([counts[c][1] for c in cells])
    assert abs(os_.sum() - es.sum()) / np.sqrt(max(es.sum(), 1)) < 4


def test_retention_prior_and_fallback_formula():
    class Const:
        def __init__(self, v):
            self.v = v

        def p_success(self, *a):
            return self.v
    cell = (0, (), ("take", 0, 1))
    k = LR.cell_key("full", *cell)
    rounds = [{k: [10.0, 2.0]}, {k: [5.0, 5.0]}, {}]
    prior, prev = Const(0.3), Const(0.77)
    fresh = LR.SampleLearner(rounds, 1, "full", 0.0, 0.0, prior, prev)
    assert fresh.p_success(*cell) == pytest.approx(1.0)
    kept = LR.SampleLearner(rounds, 1, "full", 1.0, 4.0, prior, prev)
    assert kept.p_success(*cell) == pytest.approx((7.0 + 4 * 0.3) / (15.0 + 4.0))
    half = LR.SampleLearner(rounds, 2, "full", 0.5, 0.0, prior, prev)
    assert half.p_success(*cell) == pytest.approx((0.25 * 2 + 0.5 * 5) / (0.25 * 10 + 0.5 * 5))
    nodata = LR.SampleLearner(rounds, 2, "full", 0.0, 0.0, prior, prev)
    assert nodata.p_success(*cell) == pytest.approx(0.77)


# ------------------------------------------------------------------------------------------------ regimes


def test_planted_regimes_recovered_without_noise():
    for seed in range(5):
        for reg, rs in RG.planted_runs(np.random.default_rng(seed)).items():
            if reg in ("bistability", "drift"):
                if reg == "drift":
                    continue                              # drift needs replicates; checked statistically below
                assert RG.classify_config(rs)["label"] == reg
            else:
                for r in rs:
                    assert RG.classify_run(r["x"], r["support"], r["sigma"]).label == reg, (reg, r["x"])


def test_planted_regimes_and_near_misses_with_noise_at_used_lengths():
    """Recall of every planted regime, and near misses kept out of their confusable labels, at the run lengths of the
    neural LoRA (7 values) and CPU (11 values) runs (review finding 8)."""
    tab = RG.confusion(n_seeds=25, lengths=(7, 11), noises=(0.1,))
    for key, d in tab.items():
        for reg, share in d["recall"].items():
            floor = {"drift": 0.5, "bistability": 0.6}.get(reg, 0.85)
            assert share >= floor, (key, reg, share)
        for name, v in d["near_misses"].items():
            assert v["share_ok"] >= 0.85, (key, name, v)
        assert d["false_positive_rate"].get("oscillation", 0.0) <= 0.02, key
        assert d["false_positive_rate"].get("amplification", 0.0) <= 0.02, key


def test_minimum_run_length():
    x = np.r_[-3.0, np.zeros(6)]
    assert RG.classify_run(x).label == "correction"
    assert RG.classify_run(x[:-1]).label == "undetermined"


def test_theory_scenarios_recovered():
    for K in (6, 10):
        for reg, rs in RG.theory_runs(K).items():
            lab = RG.classify_config(rs)["label"]
            if reg == "not bistability":
                assert lab != "bistability"
            elif K == 6 and reg == "correction":
                # S1 with replay corrects at rate 0.947 per round below the threshold: within six rounds the pessimistic
                # run has barely moved (one run reads as lock-in), so only the label set is checked
                assert lab in ("correction", "mixed")
            else:
                assert lab == reg, (K, reg, lab)


def test_neutral_lock_in_continuum_is_not_bistability():
    """Runs that each keep their own start (no data, eps 0) end at different values but nothing converges."""
    K = 10
    runs = [{"x": np.full(K + 1, s), "support": np.r_[np.nan, np.zeros(K)], "sigma": 0.0, "start": s}
            for s in (-3.0, -1.5, 0.0)]
    assert RG.classify_config(runs)["label"] != "bistability"


def test_pure_noise_is_not_called_a_dynamic():
    bad = 0
    for seed in range(200):
        x = 0.1 * np.random.default_rng(seed).standard_normal(13)
        lab = RG.classify_run(x, None, 0.1).label
        bad += lab in ("amplification", "oscillation", "lock-in", "preservation")
    assert bad <= 10


# ------------------------------------------------------------------------------------------------ house loop


def test_house_loop_lock_in_and_correction(fx):
    lock = H.run_config(H.Config(planner="threshold", eps=0.0, key="summary", N=150, start=-3.0, rounds=2), fx)
    x, s = H.trajectory(lock)
    assert np.allclose(x, -3.0) and np.allclose(s[1:], 0.0)
    corr = H.run_config(H.Config(planner="threshold", eps=0.0, learner="population", N=1000, start=-3.0, rounds=1,
                                 priv_mix=0.0), fx)
    assert corr["rounds"][0]["error_seen"] == pytest.approx(-3.0)       # no take on seen cells: nothing to learn
    soft = H.run_config(H.Config(planner="soft", eps=0.2, learner="population", N=1000, start=-3.0, rounds=1), fx)
    assert abs(soft["rounds"][0]["error_seen"]) < 1e-6                   # exact learner, every cell visited


def test_frozen_control_keeps_the_start_policy(fx):
    """A frozen control plans on the start predictor in every round, whatever it learned: here a pessimistic
    threshold planner never takes, so no round gets data and the error stays at the start."""
    r = H.run_config(H.Config(planner="threshold", eps=0.0, key="summary", N=100, start=-3.0, rounds=2, freeze=True),
                     fx)
    assert all(rr["support_seen"] == 0.0 for rr in r["rounds"])
    assert all(rr["error_seen"] == pytest.approx(-3.0) for rr in r["rounds"])


def test_seen_takes_counts_only_seen_situations():
    look = ("look", 2)
    ep = W.Episode(GEN, 0, None, [W.Step(look, frozenset({0}), "informed"), W.Step(("take", 0, 3), False, "explore"),
                                  W.Step(("take", 0, 2), True, "informed")], "x", 0.0)
    assert H.seen_takes([ep]) == 1
    ep2 = W.Episode(GEN, 0, None, [W.Step(("check", 2), True, "informed"), W.Step(look, frozenset({0}), "informed"),
                                   W.Step(("take", 0, 2), False, "informed")], "x", 0.0)
    assert H.seen_takes([ep2]) == 0                                       # the box was reported locked


def test_fixed_prior_centre_is_used_where_there_are_no_data():
    prior = PlantedPredictor(GEN, -3.0)
    lr = LR.SampleLearner([{}], 0, "summary", 0.0, 20.0, prior, PlantedPredictor(GEN, 0.0))
    q = ("take", 0, 2)
    h = ((("look", 2), frozenset({0})),)
    assert lr.p_success(0, h, q) == pytest.approx(prior.p_success(0, h, q))


# ------------------------------------------------------------------------------------------------ neural loop


def test_lockstep_deployment_equals_sequential(fx):
    from wf.research.iterated import neural as NN
    from wf.research.iterated.neural_run import _NoFetch
    pred = PlantedPredictor(GEN, -1.0)
    pol = deployment(PlannerPolicy(pred, "soft", 0.0))
    assert NN.deploy_value_lockstep(GEN, pol, _NoFetch(pred), fx.deploy_specs, 0) == \
        H.deploy_value(GEN, pol, fx.deploy_specs, 0)


def test_lockstep_collection_shares_worlds_across_collectors():
    from wf.research.iterated import neural as NN
    from wf.research.iterated.neural_run import _NoFetch
    p1, p2 = PlantedPredictor(GEN, 0.0), PlantedPredictor(GEN, -3.0)
    a = NN.collect_lockstep(GEN, PlannerPolicy(p1, "soft", 0.2), _NoFetch(p1), 30, 3, 1)
    b = NN.collect_lockstep(GEN, PlannerPolicy(p2, "threshold", 0.0, 0.5, "anti"), _NoFetch(p2), 30, 3, 1)
    assert [(e.task, e.layout) for e in a] == [(e.task, e.layout) for e in b]


def test_neural_predictor_caches_and_batches():
    from wf.research.iterated import neural as NN
    calls = []

    def fn(keys):
        calls.append(len(keys))
        return [0.0] * len(keys)
    p = NN.NeuralPredictor(fn)
    keys = NN.goal_keys(0, ()) + NN.goal_keys(0, ())
    p.prefetch(keys)
    assert calls == [6] and p.p_success(0, [], ("take", 0, 3)) == pytest.approx(0.5) and calls == [6]


def test_tiny_backend_round_trip_and_resume(tmp_path, fx):
    pytest.importorskip("torch")
    import pickle

    from wf.research.iterated import neural_run as NR
    (tmp_path / "fixed_LR1.pkl").write_bytes(pickle.dumps(fx))
    plan = tmp_path / "plan.jsonl"
    plan.write_text(json.dumps({"name": "t", "cfg": {"gen": GEN, "planner": "soft", "eps": 0.2, "N": 60, "rounds": 2,
                                                     "seed": 0},
                                "backend_args": {"config": "xs", "steps": 10, "bs": 32}}) + "\n")
    base = ["--root", str(tmp_path), "--plan", str(plan), "--backend", "tiny", "--device", "cpu", "--smoke"]
    NR.main(base + ["--max-rounds-this-call", "1", "--smoke-call", "1"])
    assert (tmp_path / "runs" / "t" / "round_00" / "DONE").exists()
    assert not (tmp_path / "runs" / "t" / "round_01").exists()
    NR.main(base + ["--smoke-call", "2"])
    gate = NR.finalize_smoke(tmp_path, "tiny")
    assert gate["pass"], gate["checks"]
    m = json.loads((tmp_path / "runs" / "t" / "round_01" / "metrics.json").read_text())
    assert "error_seen" not in m and "regret" not in m                  # the smoke is contrast-blind


def test_plan_files_parse():
    from pathlib import Path

    from wf.research.iterated import neural_run as NR
    plans = sorted((Path(__file__).resolve().parents[2] / "pace" / "research" / "W9v2_plans").glob("*.jsonl"))
    assert plans
    for p in plans:
        for line in NR.read_plan(str(p)):
            cfg = H.Config(**{**line["cfg"], "learner": "neural"})
            assert cfg.rounds + 1 >= RG.MIN_LEN or p.name.startswith("smoke")
