"""CPU tests for W9's iterated-learning infrastructure (wf/research/iterated/)."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.iterated import collectors as C
from wf.research.iterated import core
from wf.research.iterated import evaluate as E
from wf.research.iterated import exact as X
from wf.research.iterated import policies as Po
from wf.research.iterated import predictors as Pr
from wf.research.iterated.episodes import training_transitions

GEN = "LR9"
EXACT = Pr.ExactInterventional(GEN)


def _tester_histories(n, seed, max_len=5):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        task = int(rng.integers(0, 3))
        ep = W.run_episode(GEN, "tester", 1.0, int(rng.integers(0, max_len + 1)), rng)
        out.append((task, [(s.action, s.obs) for s in ep.steps],
                    ("take", int(rng.integers(0, 2)), int(rng.integers(1, W.K + 1)))))
    return out


def _z(pairs):
    """z score of realised successes against their stated probabilities."""
    v = np.array(pairs, float)
    return (v[:, 0].sum() - v[:, 1].sum()) / np.sqrt(np.sum(v[:, 1] * (1 - v[:, 1])))


def _learned_takes(eps, p_fn, keep=lambda ep, h, a, ch: True):
    out = []
    for ep in eps:
        for h, a, y, ch in training_transitions(ep):
            if a[0] == "take" and keep(ep, h, a, ch):
                out.append((y, p_fn(ep.task, h, a)))
    return out


@pytest.fixture(scope="module")
def small_tabular():
    data = C.RealCollector(GEN, 300).collect(Po.FixedHousePolicy("same"), np.random.default_rng(3))
    return Pr.TabularTrainer("aware").train(data, None, None)


@pytest.fixture(scope="module")
def probes():
    return E.build_probe_set(GEN, n=120, seed=1)


# ------------------------------------------------------------------------------------------------ exact references

def test_general_observational_matches_frozen_module():
    for task, h, q in _tester_histories(40, 1):
        for pol in ("priv", "same"):
            assert X.observational(GEN, task, h, q, Po.FixedHousePolicy(pol)) == \
                pytest.approx(W.take_success_prob(GEN, task, h, q, pol, 0.2), abs=1e-12)
    pols = [Po.FixedHousePolicy("priv"), Po.FixedHousePolicy("same")]
    for task, h, q in _tester_histories(25, 2):
        assert X.observational_mixture(GEN, task, h, q, pols, [0.5, 0.5]) == \
            pytest.approx(W.take_success_prob_mix(GEN, task, h, q, 0.5, 0.2), abs=1e-12)


def test_history_only_reference_equals_interventional(small_tabular):
    pol = Po.SoftPolicy(small_tabular)
    for task, h, q in _tester_histories(30, 4):
        assert X.observational(GEN, task, h, q, pol) == pytest.approx(X.interventional(GEN, task, h, q), abs=1e-10)


@pytest.mark.parametrize("which", ["history_only", "privileged"])
def test_sampled_real_data_match_their_declared_reference(small_tabular, which):
    """The check that matters: realised outcomes of collected data against the reference the collector declares."""
    pol = Po.SoftPolicy(small_tabular, priv_mix=0.0 if which == "history_only" else 0.5)
    coll = C.RealCollector(GEN, 900, 4)
    ctx = core.RoundContext(round=0, seed=0, policies=[pol], collector=coll)
    data = coll.collect(pol, np.random.default_rng(21), ctx)
    ctx.data_by_round = [data]
    ref = coll.reference(ctx)
    assert abs(_z(_learned_takes(data, ref))) < 3.5
    if which == "privileged":                         # and the interventional one is clearly wrong for these data
        assert _z(_learned_takes(data, EXACT.p_success, lambda ep, h, a, ch: a[1] == ep.task)) > 6


@pytest.mark.parametrize("prefix", ["reference", "own"])
def test_decision_data_match_reference_and_history_only_choice_has_no_selection(small_tabular, prefix):
    s = Po.FixedHousePolicy("same")
    for pol in (Po.SoftPolicy(small_tabular), Po.SoftPolicy(small_tabular, priv_mix=0.5)):
        coll = C.DecisionCollector(GEN, 1500, s if prefix == "reference" else "own", 4)
        ctx = core.RoundContext(round=0, seed=0, policies=[pol], collector=coll)
        data = coll.collect(pol, np.random.default_rng(22), ctx)
        ctx.data_by_round = [data]
        assert all(len(list(training_transitions(ep))) == 1 for ep in data)
        assert abs(_z(_learned_takes(data, coll.reference(ctx)))) < 3.5
        if not pol.requires_layout:
            assert abs(_z(_learned_takes(data, EXACT.p_success))) < 3.5


def test_redraw_keeps_histories_and_removes_selection(small_tabular):
    pol = Po.SoftPolicy(small_tabular, priv_mix=0.5)
    real = C.RealCollector(GEN, 500).collect(pol, np.random.default_rng(23))
    red = C.RedrawCollector(C.RealCollector(GEN, 500)).collect(pol, np.random.default_rng(23))
    assert [[(s.action, s.obs) for s in e.steps] for e in real] == [[(s.action, s.obs) for s in e.steps] for e in red]
    assert abs(_z(_learned_takes(red, EXACT.p_success))) < 3.5
    goal = lambda ep, h, a, ch: a[1] == ep.task
    assert _z(_learned_takes(real, EXACT.p_success, goal)) > 6


def test_replay_data_are_interventional(small_tabular):
    pol = Po.SoftPolicy(small_tabular, priv_mix=0.5)
    rep = C.ReplayCollector(C.RealCollector(GEN, 900)).collect(pol, np.random.default_rng(24))
    assert abs(_z(_learned_takes(rep, EXACT.p_success))) < 3.5


def test_accumulated_reference_weights_rounds_by_their_size():
    pols = [Po.FixedHousePolicy("priv"), Po.FixedHousePolicy("same")]
    coll = C.RealCollector(GEN, 10)
    ctx = core.RoundContext(round=1, seed=0, policies=pols, collector=coll, mode="accumulate",
                            data_by_round=[[None] * 30, [None] * 10])
    ref = coll.reference(ctx)
    for task, h, q in _tester_histories(10, 25):
        assert ref(task, h, q) == pytest.approx(X.observational_mixture(GEN, task, h, q, pols, [0.75, 0.25]), abs=1e-12)


def test_wrong_reference_combinations_raise():
    ctx = core.RoundContext(round=1, seed=0, mode="accumulate", policies=[None, None], data_by_round=[[], []])
    with pytest.raises(NotImplementedError):
        C.ScheduleCollector({0: C.RealCollector(GEN, 5)}, C.ModelCollector(GEN, 5)).reference(ctx)
    with pytest.raises(NotImplementedError):
        C.DecisionCollector(GEN, 5, "own").reference(ctx)


# ------------------------------------------------------------------------------------------------ policies

def test_action_prob_matches_act_frequencies(small_tabular):
    pol = Po.SoftPolicy(small_tabular, priv_mix=0.5)
    rng = np.random.default_rng(6)
    layout = (2, 0, (0, 0, 0, 0, 1, 0))
    state = int(np.flatnonzero((W.S_LOC0 == 2) & (W.S_LOC1 == 0)
                               & np.all(W.S_LOCKS == np.array(layout[2]), axis=1))[0])
    for hist in ([], [(("look", 3), frozenset()), (("take", 0, 3), False)]):
        know, n = X.know_of(hist), 5000
        counts = np.bincount([pol.act(0, know, hist, layout, rng)[0] for _ in range(n)], minlength=W.N_ACTIONS)
        probs = np.array([np.broadcast_to(pol.action_prob(0, know, hist, i), (W.N_STATES,))[state]
                          for i in range(W.N_ACTIONS)])
        assert probs.sum() == pytest.approx(1, abs=1e-9)
        assert np.all(np.abs(counts / n - probs) < 5 * np.sqrt(probs * (1 - probs) / n) + 1e-3)


@pytest.mark.parametrize("gen", ["LR1", "LR9"])
def test_policy_responds_smoothly_and_increasingly_to_predictor_error(gen):
    g = E.policy_gain(gen, lambda pred: Po.SoftPolicy(pred), n_episodes=20)
    v = [g[k] for k in ("0.25", "0.5", "1", "1.5")]
    assert v[0] > 0.02 and all(b > a for a, b in zip(v, v[1:])) and v[-1] < 0.9


def test_policy_maps_freeze_and_use_previous_predictor():
    ctx = core.RoundContext(round=0, seed=0, predictors=["q0", "q1", "q2"])
    assert Po.PolicyMap().make(ctx, 0).predictor is None
    assert Po.PolicyMap().make(ctx, 3).predictor == "q2"
    assert Po.PolicyMap(freeze_after=1).make(ctx, 3).predictor == "q0"
    assert Po.PolicyMap(freeze_after=0).make(ctx, 3).predictor is None
    assert Po.PolicyMap(priv_mix=0.5).make(ctx, 0).requires_layout      # the arm's own policy class from round 0


# ------------------------------------------------------------------------------------------------ predictors

def test_tabular_converges_on_frequent_keys():
    data = C.RealCollector(GEN, 6000, n_steps=1).collect(Po.FixedHousePolicy("tester"), np.random.default_rng(7))
    pred = Pr.TabularTrainer("aware").train(data, None, None)
    errs = [abs(pred.p_success(t, [], ("take", o, b)) - EXACT.p_success(t, [], ("take", o, b)))
            for t in range(3) for o in (0, 1) for b in (1, 2, 3)]
    assert np.mean(errs) < 0.06


def test_tabular_learns_targets_not_recorded_replies():
    from wf.research.iterated.episodes import TrainEpisode
    a = ("take", 0, 1)
    ep = TrainEpisode(GEN, 0, None, [W.Step(a, False, "explore")] * 1, "x", 0.0, 0, [True])
    assert Pr.TabularTrainer("aware").train([ep] * 200, None, None).p_success(0, [], a) > 0.95
    ep2 = TrainEpisode(GEN, 0, None, [W.Step(a, True, "x"), W.Step(("take", 1, 1), True, "x")], "x", 0.0, 1, None)
    pred = Pr.TabularTrainer("aware").train([ep2] * 200, None, None)
    top = {k[2:] for k in pred.counts if k[0] == "T"}                     # (history summary, action) pairs learned from
    assert top == {(W._know_key(X.know_of([(a, True)])), W.ACTION_INDEX[("take", 1, 1)])}


def test_blind_scheme_is_task_invariant_and_pickles(small_tabular):
    data = C.RealCollector(GEN, 200).collect(Po.FixedHousePolicy("same"), np.random.default_rng(8))
    blind = Pr.TabularTrainer("blind").train(data, None, None)
    back = pickle.loads(pickle.dumps(small_tabular))
    for t, h, q in _tester_histories(20, 9):
        assert blind.p_success(0, h, q) == blind.p_success(1, h, q) == blind.p_success(2, h, q)
        assert back.p_success(t, h, q) == small_tabular.p_success(t, h, q)


def test_exact_learner_iterates(tmp_path, probes):
    """M1(a) machinery: two rounds of the exact-learner map; history-only stays interventional, privileged does not."""
    for lam in (0.0, 0.5):
        ev = E.HouseEvaluator(GEN, probes=probes[:10], n_onpolicy=4, compute_reference=False)
        core.RoundLoop(policy_map=Po.PolicyMap(priv_mix=lam), collector=C.RealCollector(GEN, 3),
                       trainer=Pr.ExactLearnerTrainer(GEN), evaluator=ev, config={}, out_dir=tmp_path / f"x{lam}",
                       seed=0).run(2, log=None)
        pred = pickle.loads((tmp_path / f"x{lam}" / "round_01" / "predictor.pkl").read_bytes())
        gap = [abs(pred.p_success(t, h, q) - EXACT.p_success(t, h, q)) for t, h, q in _tester_histories(8, 10, 2)]
        assert (max(gap) < 1e-9) if lam == 0 else (max(gap) > 0.02)
        assert pred.sample_obs(0, [], ("look", 1), np.random.default_rng(0)) in Pr.LOOK_OUTCOMES


# ------------------------------------------------------------------------------------------------ collectors

class _Memoryless:
    """A broken world model: it redraws the hidden state at every step, ignoring the history."""
    name = "memoryless"

    def sample_obs(self, task, history, action, rng):
        return X.posterior_sample_obs(GEN, task, [], action, rng)


def _retry_rate(eps):
    v = []
    for e in eps:
        failed = set()
        for s in e.steps:
            if s.action[0] == "take":
                if s.action in failed:
                    v.append(s.obs)
                if not s.obs:
                    failed.add(s.action)
    return np.mean(v), len(v)


def test_perfect_model_rollouts_respect_the_history():
    pol = Po.FixedHousePolicy("tester")
    good = C.ModelCollector(GEN, 1500, model=EXACT).collect(pol, np.random.default_rng(12))
    bad = C.ModelCollector(GEN, 1500, model=_Memoryless()).collect(pol, np.random.default_rng(12))
    assert _retry_rate(good)[0] == 0 and _retry_rate(good)[1] > 30       # retries after a failure never succeed
    assert _retry_rate(bad)[0] > 0                                       # and a memoryless model fails this check
    assert abs(_z(_learned_takes(good, EXACT.p_success))) < 3.5
    assert E.HouseEvaluator.describe_data(good)["data_impossible_episode_share"] == 0
    assert E.HouseEvaluator.describe_data(bad)["data_impossible_episode_share"] > 0


def test_model_collector_refuses_privileged_policy():
    with pytest.raises(ValueError):
        C.ModelCollector(GEN, 2, model=EXACT).collect(Po.FixedHousePolicy("priv"), np.random.default_rng(0))


def test_arms_share_tasks_and_layouts(small_tabular):
    key = lambda eps: [(e.task, e.layout) for e in eps]
    a = C.RealCollector(GEN, 40).collect(Po.FixedHousePolicy("same"), core.round_rng(0, 1, 1))
    b = C.RealCollector(GEN, 40).collect(Po.SoftPolicy(small_tabular, priv_mix=0.5), core.round_rng(0, 1, 1))
    c = C.RedrawCollector(C.RealCollector(GEN, 40)).collect(Po.FixedHousePolicy("priv"), core.round_rng(0, 1, 1))
    d = C.ModelCollector(GEN, 40, model=EXACT).collect(Po.FixedHousePolicy("same"), core.round_rng(0, 1, 1))
    assert key(a) == key(b) == key(c) and [e.task for e in d] == [e.task for e in a]
    assert key(a) != key(C.RealCollector(GEN, 40).collect(Po.FixedHousePolicy("same"), core.round_rng(0, 2, 1)))


# ------------------------------------------------------------------------------------------------ evaluator

def test_probe_set_is_fixed_and_stratified(probes):
    assert E.probe_set_sha(probes) == E.probe_set_sha(E.build_probe_set(GEN, n=120, seed=1))
    types = [p["settle_type"] for p in probes if p["settled"]]
    assert len(probes) == 120 and {t: types.count(t) for t in E.TYPES} == {t: 8 for t in E.TYPES}   # 30/4 rounds to 8
    assert all(max(p["exact"]) == 0 for p in probes if p["settled"])
    assert 5 <= sum(p["settled"] for p in probes[:60]) <= 27            # shuffled, so a prefix is mixed


def test_exact_predictor_scores_zero_and_is_competent(probes):
    m = E.probe_metrics(EXACT.p_success, probes, "")
    for k in ("kl_interventional", "excess_unsettled", "excess_unsettled_prob", "settled_task_effect"):
        assert m[k] == pytest.approx(0, abs=1e-9)
    assert m["auc_unsettled_vs_settled"] == 1.0 and m["kl_history_blind"] > 0.05


@pytest.mark.parametrize("c", [0.0, 0.7, -1.3])
def test_planted_effects_are_recovered(probes, c):
    def planted(t, h, q):
        p = EXACT.p_success(t, h, q)
        if p == 0:
            p = 0.1                                                    # a settled probe the predictor gets wrong
        return 1 / (1 + np.exp(-(E._logit(p) + (c if t == q[1] else 0))))
    m = E.probe_metrics(planted, probes, "")
    assert m["excess_unsettled"] == pytest.approx(c, abs=1e-6)
    assert m["excess_unsettled_rms"] == pytest.approx(abs(c), abs=1e-6)
    assert m["settled_task_effect"] == pytest.approx(c, abs=1e-6)
    for t in E.TYPES:
        assert m[f"settled_task_effect_{t}"] == pytest.approx(c, abs=1e-6)


def test_correction_compares_two_predictors_on_the_same_takes():
    class Bad:
        def p_success(self, t, h, q):
            return 0.9
    ev = E.HouseEvaluator(GEN, probes=[], n_onpolicy=80)
    pol = Po.SoftPolicy(Bad())                                        # it retries, so it chooses settled failing takes
    good = ev.on_policy(EXACT, Bad(), pol, np.random.default_rng(1))
    none = ev.on_policy(Bad(), Bad(), pol, np.random.default_rng(1))
    assert good["onpolicy_settled_chosen_n"] > 10
    assert good["onpolicy_settled_chosen_kl_correction"] > 1 and good["onpolicy_settled_chosen_optimism"] == 0
    assert none["onpolicy_settled_chosen_kl_correction"] == pytest.approx(0)


def test_competence_flag(probes):
    class Const:
        def p_success(self, t, h, q):
            return 0.1
    for pred, ok in ((EXACT, True), (Const(), False)):
        ev = E.HouseEvaluator(GEN, probes=probes, n_onpolicy=3, compute_reference=False)
        ctx = core.RoundContext(round=0, seed=0)
        assert ev.evaluate(pred, Po.FixedHousePolicy("same"), [], np.random.default_rng(0), ctx)["competence_pass"] is ok


# ------------------------------------------------------------------------------------------------ the loop

def _loop(out_dir, probes, mode="fresh", collector=None, policy_map=None, n_onpolicy=20):
    return core.RoundLoop(policy_map=policy_map or Po.PolicyMap(priv_mix=0.5), collector=collector or C.RealCollector(GEN, 80),
                          trainer=Pr.TabularTrainer("aware"), config={"test": 1}, out_dir=out_dir, seed=5, mode=mode,
                          evaluator=E.HouseEvaluator(GEN, probes=probes, n_onpolicy=n_onpolicy, n_ref_probes=30))


def _strip(rs):
    return [{k: v for k, v in r.items() if k not in ("seconds", "git_commit")} for r in rs]


def test_resume_gives_identical_results(tmp_path, probes):
    full = _loop(tmp_path / "a", probes).run(3, log=None)
    _loop(tmp_path / "b", probes).run(2, log=None)
    resumed = _loop(tmp_path / "b", probes).run(3, log=None)
    assert json.dumps(_strip(full), sort_keys=True) == json.dumps(_strip(resumed), sort_keys=True)


def test_resume_refuses_other_settings_or_code(tmp_path, probes):
    _loop(tmp_path / "c", probes).run(1, log=None)
    with pytest.raises(RuntimeError, match="config"):
        _loop(tmp_path / "c", probes, mode="accumulate").run(1, log=None)
    with pytest.raises(RuntimeError, match="config"):
        _loop(tmp_path / "c", probes, policy_map=Po.PolicyMap(priv_mix=0.4)).run(1, log=None)   # a setting nobody listed
    with pytest.raises(RuntimeError, match="config"):
        _loop(tmp_path / "c", probes, n_onpolicy=21).run(1, log=None)
    man = json.loads((tmp_path / "c" / "manifest.json").read_text())
    man["sources"]["iterated/core.py"] = "0" * 64
    (tmp_path / "c" / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match="source files changed"):
        _loop(tmp_path / "c", probes).run(1, log=None)


def test_accumulate_and_yoked_and_model_runs(tmp_path, probes):
    rs = _loop(tmp_path / "d", probes, mode="accumulate").run(2, log=None)
    assert rs[1]["n_episodes_train"] == 2 * rs[1]["n_episodes_round"]
    # yoked redraw: same policies as the reference run, hence the same histories and actions, only redrawn replies
    pm = Po.PolicyMap(priv_mix=0.5)
    _loop(tmp_path / "ref", probes, policy_map=pm).run(3, log=None)
    _loop(tmp_path / "yoke", probes, policy_map=Po.YokedMap(tmp_path / "ref", pm),
          collector=C.RedrawCollector(C.RealCollector(GEN, 80))).run(3, log=None)
    for k in range(3):
        a, b = (pickle.loads((tmp_path / d / f"round_0{k}" / "data.pkl").read_bytes()) for d in ("ref", "yoke"))
        assert [[(s.action, s.obs) for s in e.steps] for e in a] == [[(s.action, s.obs) for s in e.steps] for e in b]
    coll = C.ScheduleCollector({0: C.RealCollector(GEN, 80)}, C.ModelCollector(GEN, 80))
    rs = _loop(tmp_path / "m", probes, collector=coll, policy_map=Po.PolicyMap()).run(2, log=None)
    assert rs[0]["ref_excess_unsettled"] == pytest.approx(0, abs=1e-9)     # round 0 is real and history-only
    assert rs[1]["ref_fidelity_kl"] is not None
    once = C.ModelCollector(GEN, 5, source_round=0)
    ctx = core.RoundContext(round=3, seed=0, predictors=["q0", "q1", "q2"])
    assert once._model(ctx) == "q0" and C.ModelCollector(GEN, 5)._model(ctx) == "q2"


def test_history_only_loop_reference_excess_is_zero(tmp_path, probes):
    for r in _loop(tmp_path / "f", probes, policy_map=Po.PolicyMap()).run(3, log=None):
        assert r["ref_excess_unsettled"] == pytest.approx(0, abs=1e-9)
