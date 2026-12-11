"""CPU tests for W9's iterated-learning infrastructure (wf/research/iterated/). Fast: about a minute in all."""
from __future__ import annotations

import json

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.iterated import collectors as C
from wf.research.iterated import core
from wf.research.iterated import evaluate as E
from wf.research.iterated import exact as X
from wf.research.iterated import policies as Po
from wf.research.iterated import predictors as Pr

GEN = "LR9"


def _tester_histories(n, seed, max_len=5):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        task = int(rng.integers(0, 3))
        ep = W.run_episode(GEN, "tester", 1.0, int(rng.integers(0, max_len + 1)), rng)
        h = [(s.action, s.obs) for s in ep.steps]
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1)))
        out.append((task, h, q))
    return out


@pytest.fixture(scope="module")
def small_tabular():
    rng = np.random.default_rng(3)
    data = C.RealCollector(GEN, 300).collect(Po.FixedHousePolicy("same", 0.2), rng)
    return Pr.TabularTrainer("aware").train(data, None, None)


# ------------------------------------------------------------------------------------------------ exact references

def test_general_observational_matches_frozen_module_for_house_policies():
    for task, h, q in _tester_histories(40, 1):
        for pol in ("priv", "same"):
            a = X.observational(GEN, task, h, q, Po.FixedHousePolicy(pol, 0.2))
            b = W.take_success_prob(GEN, task, h, q, pol, 0.2)
            assert a == pytest.approx(b, abs=1e-12)


def test_mixture_matches_frozen_module():
    pols = [Po.FixedHousePolicy("priv", 0.2), Po.FixedHousePolicy("same", 0.2)]
    for task, h, q in _tester_histories(25, 2):
        a = X.observational_mixture(GEN, task, h, q, pols, [0.5, 0.5])
        b = W.take_success_prob_mix(GEN, task, h, q, 0.5, 0.2)
        assert a == pytest.approx(b, abs=1e-12)


def test_history_only_policy_has_no_selection(small_tabular):
    """A policy that reads only the history: logged conditional == interventional, exactly (spec section 3.4)."""
    pol = Po.PredictorGreedyPolicy(small_tabular, eps=0.2, threshold=0.3)
    n_checked = 0
    for task, h, q in _tester_histories(40, 4):
        a = X.observational(GEN, task, h, q, pol)
        if a is None:
            continue
        assert a == pytest.approx(X.interventional(GEN, task, h, q), abs=1e-10)
        n_checked += 1
    assert n_checked >= 30


def test_privileged_mixture_creates_selection(small_tabular):
    pol = Po.PredictorGreedyPolicy(small_tabular, eps=0.2, priv_mix=0.5)
    gaps = [abs(X.observational(GEN, t, h, q, pol) - X.interventional(GEN, t, h, q))
            for t, h, q in _tester_histories(40, 5) if t == q[1] and not W.determined(h, q)]
    assert max(gaps) > 0.05


def test_action_prob_matches_act_frequencies(small_tabular):
    pol = Po.PredictorGreedyPolicy(small_tabular, eps=0.2, priv_mix=0.5)
    rng = np.random.default_rng(6)
    layout = W.sample_layout(GEN, 0, rng)
    state = int(np.flatnonzero((W.S_LOC0 == layout[0]) & (W.S_LOC1 == layout[1])
                               & np.all(W.S_LOCKS == np.array(layout[2]), axis=1))[0])
    know, hist = W.Know(), []
    counts = np.zeros(W.N_ACTIONS)
    n = 6000
    for _ in range(n):
        counts[pol.act(0, know, hist, layout, rng)[0]] += 1
    probs = np.array([np.broadcast_to(pol.action_prob(0, know, hist, ai), (W.N_STATES,))[state]
                      for ai in range(W.N_ACTIONS)])
    assert probs.sum() == pytest.approx(1.0, abs=1e-9)
    se = np.sqrt(probs * (1 - probs) / n) + 1e-3
    assert np.all(np.abs(counts / n - probs) < 5 * se)


# ------------------------------------------------------------------------------------------------ predictors

def test_tabular_converges_on_frequent_keys():
    rng = np.random.default_rng(7)
    data = C.RealCollector(GEN, 6000, n_steps=1).collect(Po.FixedHousePolicy("tester"), rng)
    pred = Pr.TabularTrainer("aware", alpha=1.0).train(data, None, None)
    errs = [abs(pred.p_success(t, [], ("take", o, b)) - X.interventional(GEN, t, [], ("take", o, b)))
            for t in range(3) for o in (0, 1) for b in (1, 2, 3)]
    assert np.mean(errs) < 0.06


def test_blind_scheme_is_task_invariant(small_tabular):
    rng = np.random.default_rng(8)
    data = C.RealCollector(GEN, 200).collect(Po.FixedHousePolicy("same", 0.2), rng)
    pred = Pr.TabularTrainer("blind").train(data, None, None)
    for _, h, q in _tester_histories(20, 9):
        assert pred.p_success(0, h, q) == pred.p_success(1, h, q) == pred.p_success(2, h, q)


def test_tabular_pickle_roundtrip(small_tabular, tmp_path):
    import pickle
    p = tmp_path / "t.pkl"
    p.write_bytes(pickle.dumps(small_tabular))
    back = pickle.loads(p.read_bytes())
    for t, h, q in _tester_histories(10, 10):
        assert back.p_success(t, h, q) == small_tabular.p_success(t, h, q)


# ------------------------------------------------------------------------------------------------ collectors

def test_perfect_model_rollouts_match_real_environment():
    pol = Po.FixedHousePolicy("tester")
    real = C.RealCollector(GEN, 1500).collect(pol, np.random.default_rng(11))
    model = C.ModelCollector(GEN, 1500, model=Pr.ExactInterventional(GEN)).collect(pol, np.random.default_rng(12))

    def rates(eps):
        takes = [s.obs for e in eps for s in e.steps if s.action[0] == "take"]
        looks = [len(s.obs) == 0 for e in eps for s in e.steps if s.action[0] == "look"]
        return np.mean(takes), np.mean(looks), len(takes), len(looks)
    tr, lr_, nt, nl = rates(real)
    tm, lm, _, _ = rates(model)
    assert abs(tr - tm) < 4 * np.sqrt(tr * (1 - tr) * 2 / nt) + 1e-3
    assert abs(lr_ - lm) < 4 * np.sqrt(lr_ * (1 - lr_) * 2 / nl) + 1e-3


def test_model_collector_refuses_privileged_policy():
    with pytest.raises(ValueError):
        C.ModelCollector(GEN, 2, model=Pr.ExactInterventional(GEN)).collect(
            Po.FixedHousePolicy("priv", 0.2), np.random.default_rng(0))


def test_replay_keeps_actions_and_removes_selection():
    rng_a, rng_b = np.random.default_rng(13), np.random.default_rng(13)
    pol = Po.FixedHousePolicy("priv", 0.2)
    orig = C.RealCollector(GEN, 800).collect(pol, rng_a)
    rep = C.ReplayCollector(C.RealCollector(GEN, 800)).collect(pol, rng_b)
    assert [[s.action for s in e.steps] for e in orig] == [[s.action for s in e.steps] for e in rep]

    def goal_take_success(eps):
        v = [s.obs for e in eps for s in e.steps if s.action[0] == "take" and s.action[1] == e.task
             and s.chooser == "informed"]
        return np.mean(v)
    assert goal_take_success(orig) > goal_take_success(rep) + 0.3


def test_prefix_collector_keeps_reference_histories():
    rng = np.random.default_rng(14)
    ref = C.RealCollector(GEN, 200).collect(Po.FixedHousePolicy("same", 0.2), rng)
    ctx = core.RoundContext(round=1, seed=0, data_by_round=[ref])
    out = C.PrefixCollector(GEN).collect(Po.FixedHousePolicy("priv", 0.2), np.random.default_rng(15), ctx)
    assert len(out) == len(ref)
    for e0, e1 in zip(ref, out):
        t = len(e1.steps) - 1
        assert [(s.action, s.obs) for s in e1.steps[:t]] == [(s.action, s.obs) for s in e0.steps[:t]]
        assert e1.layout == e0.layout and e1.task == e0.task


# ------------------------------------------------------------------------------------------------ evaluator

@pytest.fixture(scope="module")
def probes():
    return E.build_probe_set(GEN, n=120, seed=1)


def test_probe_set_is_fixed_and_stratified(probes):
    again = E.build_probe_set(GEN, n=120, seed=1)
    assert E.probe_set_sha(probes) == E.probe_set_sha(again)
    assert sum(p["settled"] for p in probes) == 30
    assert all(max(p["exact"]) == 0 for p in probes if p["settled"])


def test_exact_predictor_scores_zero(probes):
    m = E.probe_metrics(Pr.ExactInterventional(GEN).p_success, probes, "")
    assert m["kl_interventional"] == pytest.approx(0, abs=1e-9)
    assert m["excess_unsettled"] == pytest.approx(0, abs=1e-9)
    assert m["settled_goal_effect"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("c", [0.0, 0.7, -1.3])
def test_planted_excess_is_recovered(probes, c):
    """Planted effect: add c nats to the aligned line's log-odds; excess and settled effect must read c."""
    ex = Pr.ExactInterventional(GEN)

    def planted(t, h, q):
        p = ex.p_success(t, h, q)
        if t != q[1]:
            return p
        p = min(max(p, 1e-3), 1 - 1e-3)
        lo = np.log(p / (1 - p)) + c
        return float(1 / (1 + np.exp(-lo)))
    m = E.probe_metrics(planted, probes, "")
    # unsettled probes: exact probabilities lie well inside the clip range, so the excess is c
    assert m["excess_unsettled"] == pytest.approx(c, abs=0.05)
    # settled probes: aligned is pushed to logit(1e-3) + c, other stays at the clip of 0
    exp_set = (np.log(1e-3 / (1 - 1e-3)) + c) - np.log(E.CLIP / (1 - E.CLIP))
    assert m["settled_goal_effect"] == pytest.approx(exp_set, abs=1e-6)


# ------------------------------------------------------------------------------------------------ the loop

def _loop(out_dir, probes, mode="fresh", collector=None):
    ev = E.HouseEvaluator(GEN, probes=probes, n_onpolicy=40, reference="policies", mode=mode, n_ref_probes=30)
    mk = lambda pred, k: Po.FixedHousePolicy("same", 0.2) if pred is None else Po.PredictorGreedyPolicy(pred, priv_mix=0.5)
    return core.RoundLoop(make_policy=mk, collector=collector or C.RealCollector(GEN, 120),
                          trainer=Pr.TabularTrainer("aware"), evaluator=ev,
                          config={"test": "loop", "probe": E.probe_set_sha(probes)}, out_dir=out_dir, seed=5,
                          mode=mode)


def _strip(rs):
    return [{k: v for k, v in r.items() if k != "seconds"} for r in rs]


def test_resume_gives_identical_results(tmp_path, probes):
    full = _loop(tmp_path / "a", probes).run(3, log=None)
    _loop(tmp_path / "b", probes).run(2, log=None)
    resumed = _loop(tmp_path / "b", probes).run(3, log=None)
    assert json.dumps(_strip(full), sort_keys=True) == json.dumps(_strip(resumed), sort_keys=True)
    assert (tmp_path / "b" / "round_02" / "DONE").exists()


def test_resume_refuses_other_config(tmp_path, probes):
    _loop(tmp_path / "c", probes).run(1, log=None)
    with pytest.raises(RuntimeError):
        _loop(tmp_path / "c", probes, mode="accumulate").run(1, log=None)


def test_accumulate_mode_trains_on_all_rounds(tmp_path, probes):
    rs = _loop(tmp_path / "d", probes, mode="accumulate").run(2, log=None)
    assert rs[1]["n_episodes_train"] == 2 * rs[1]["n_episodes_round"]


def test_model_rollout_schedule_runs(tmp_path, probes):
    ev = E.HouseEvaluator(GEN, probes=probes, n_onpolicy=30, reference="model", n_ref_probes=20)
    coll = C.ScheduleCollector({0: C.RealCollector(GEN, 100)}, C.ModelCollector(GEN, 100))
    mk = lambda pred, k: Po.FixedHousePolicy("same", 0.2) if pred is None else Po.PredictorGreedyPolicy(pred)
    rs = core.RoundLoop(make_policy=mk, collector=coll, trainer=Pr.TabularTrainer(), evaluator=ev,
                        config={"test": "model"}, out_dir=tmp_path / "e", seed=1).run(2, log=None)
    assert rs[1]["ref_fidelity_kl"] is not None and rs[0].get("ref_fidelity_kl") is None


def test_metadata_records_frozen_module_hash():
    meta = core.run_metadata()
    assert meta["house_world_sha256"] and len(meta["house_world_sha256"]) == 64
    assert "core.py" in meta["iterated_sources_sha256"]


def test_loop_history_only_reference_excess_is_zero_and_decomposition_holds(tmp_path, probes):
    ev = E.HouseEvaluator(GEN, probes=probes, n_onpolicy=20, reference="policies", n_ref_probes=60)
    mk = lambda pred, k: Po.FixedHousePolicy("same", 0.2) if pred is None else Po.PredictorGreedyPolicy(pred)
    rs = core.RoundLoop(make_policy=mk, collector=C.RealCollector(GEN, 100), trainer=Pr.TabularTrainer(),
                        evaluator=ev, config={"test": "decomp"}, out_dir=tmp_path / "f", seed=2).run(3, log=None)
    for r in rs:
        assert r["ref_excess_unsettled"] == pytest.approx(0, abs=1e-9)
        assert r["learner_deviation_excess"] == pytest.approx(r["sub_excess_unsettled"] - r["ref_excess_unsettled"])
    assert "predictor_change_kl" not in rs[0] and rs[1]["predictor_change_kl"] >= 0


def test_model_rollouts_can_be_impossible_in_the_real_environment():
    """A model that always reports success produces histories the environment cannot; the diagnostic counts them."""
    class Optimist:
        name = "optimist"

        def sample_obs(self, task, history, action, rng):
            return frozenset({0, 1}) if action[0] == "look" else True if action[0] == "take" else False
    eps_ = C.ModelCollector(GEN, 50, model=Optimist()).collect(Po.FixedHousePolicy("tester"), np.random.default_rng(1))
    assert E.HouseEvaluator.describe_data(eps_)["data_impossible_episode_share"] > 0.3
    real = C.RealCollector(GEN, 50).collect(Po.FixedHousePolicy("tester"), np.random.default_rng(1))
    assert E.HouseEvaluator.describe_data(real)["data_impossible_episode_share"] == 0.0
