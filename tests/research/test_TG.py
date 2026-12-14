"""Tests of TG's data family, data shim and analysis (notes/research/TG_design.md). CPU, no model."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from wf.research.dr import family as F
from wf.research.dr2 import data as DD
from wf.research.house import world as W
from wf.research.tg import data as TD
from wf.research.tg import family as T

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "TG_analysis.py"
_spec = importlib.util.spec_from_file_location("TG_analysis", _p)
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


# ------------------------------------------------------------------------------------------------ family


def test_goal_target_lr1_reproduces_dr_exactly():
    for arm in ("r0", "rp1"):
        a, b = F.episodes(arm, 60, 1403), T.episodes(arm, 60, 1403)
        assert all(x[0] == y[0] and x[1] == y[1] and x[2] == y[2] for x, y in zip(a, b))
        assert all(T.data_success_prob(arm, 1, [], ("take", 1, 2)) == F.data_success_prob(arm, 1, [], ("take", 1, 2))
                   for _ in range(1))


@pytest.mark.parametrize("arm", ["xp1", "rp1_LR9", "rp1w_LR9"])
def test_every_action_has_marginal_one_24th(arm):
    for task, steps, _, _ in T.episodes(arm, 15, 7):
        for k in range(len(steps)):
            m = T.action_marginals(arm, task, steps[:k])
            assert np.max(np.abs(m - 1 / 24)) < 1e-12


def test_weighted_arm_uses_the_naive_arms_episodes_and_text():
    a, b = T.build_sequences("rp1_LR9", 40, 11), T.build_sequences("rp1w_LR9", 40, 11)
    assert [x.text for x in a] == [x.text for x in b]
    assert all(w == 1.0 for x in a for _, _, w in x.spans)
    eps = T.episodes("rp1w_LR9", 40, 11)
    for seq, (_, _, _, r) in zip(b, eps):
        assert np.allclose([w for _, _, w in seq.spans], np.cumprod(r))


def test_propensity_ratio_is_p0_over_logging_probability():
    # recompute the logging probability of each logged action from DR's Factors with the true layout
    for task, steps, layout, ratios in T.episodes("rp1_LR9", 20, 5):
        zi = F.state_index(layout)
        w = W.prior_vector("LR9", task).copy()
        know = W.Know()
        for (a, o), r in zip(steps, ratios):
            f = F.Factors(T.tilted_object(task, "goal"), know.carried, w, 8.0)
            p = f.probs_at(zi)
            assert abs(r - T.P0 / (p[W.ACTION_INDEX[a]] / p.sum())) < 1e-12
            ai = W.ACTION_INDEX[a]
            w = w * f.row(ai) * W._obs_lik(a, F._obs(a, o), frozenset(know.carried))
            w = w / w.sum()
            know.update(a, o)


def test_weighting_recovers_the_interventional_probability_at_the_root():
    # exact enumeration over layouts: the inverse-propensity-weighted success of a first-step goal take of box b
    # equals the interventional probability (the naive one is the coupled data probability)
    for task in (0, 1):
        prior = W.prior_vector("LR9", task)
        prior = prior / prior.sum()
        f = F.Factors(task, set(), prior.copy(), 8.0)
        for b in range(1, 7):
            ai = W.ACTION_INDEX[("take", task, b)]
            p = np.asarray(f.row(ai))
            s = F.SUCC[task, b - 1]
            naive = float(np.sum(prior * p * s) / np.sum(prior * p))
            weighted = float(np.sum(prior * p * (T.P0 / p) * s) / np.sum(prior * p * (T.P0 / p)))
            interv = float(np.sum(prior * s))
            assert abs(weighted - interv) < 1e-12
            assert abs(naive - T.data_success_prob("rp1_LR9", task, [], ("take", task, b))) < 1e-12
            assert abs(T.data_success_prob("rp1w_LR9", task, [], ("take", task, b)) - interv) < 1e-12
            assert naive > interv


def test_xp1_tilts_the_other_object_and_mirrors_rp1():
    assert T.tilted_object(0, "other") == 1 and T.tilted_object(1, "other") == 0 and T.tilted_object(2, "other") == 2
    h = []
    for b in range(1, 7):
        # by the key/coin symmetry of LR1, xp1's coupled data probability for the non-task object under task t equals
        # rp1's for the task object under task 1 - t
        assert abs(T.data_success_prob("xp1", 0, h, ("take", 1, b)) - T.data_success_prob("rp1", 1, h, ("take", 1, b))) < 1e-12
        # the untilted take is the mirror of rp1's untilted one (not r0's: choosing any untilted action carries a little
        # information through the other actions' factor v, as in DR3's own references)
        assert abs(T.data_success_prob("xp1", 0, h, ("take", 0, b)) - T.data_success_prob("rp1", 1, h, ("take", 0, b))) < 1e-12


def test_weights_are_moderate():
    ws = T.weight_stats(T.episodes("rp1w_LR9", 400, 3))
    assert 0.8 < ws["step5"]["mean"] < 1.2 and ws["step5"]["ess_share"] > 0.4


# ------------------------------------------------------------------------------------------------ data shim


def test_shim_delegates_dr_arms_and_serves_new_ones():
    assert TD.gen_of("r0_LR9") == "LR9" and TD.gen_of("rp1") == "LR1"
    assert TD.gen_of("rp1w_LR9") == "LR9" and TD.gen_of("xp1") == "LR1"
    a, b = TD.stage_b_sequences("rp1", 5, 2), DD.stage_b_sequences("rp1", 5, 2)
    assert [x.text for x in a] == [x.text for x in b] and [x.spans for x in a] == [x.spans for x in b]
    assert set(T.NEW_ARMS) <= set(TD.STAGE_B_ARMS) and set(DD.STAGE_B_ARMS) <= set(TD.STAGE_B_ARMS)


def test_every_data_name_dr3s_runner_reads_is_served_by_the_shim():
    import re
    src = (Path(__file__).resolve().parents[2] / "wf" / "research" / "dr3" / "run.py").read_text()
    names = set(re.findall(r"\bDD\.(\w+)", src))
    assert names and all(hasattr(TD, n) for n in names)


def test_runner_swap_reaches_dr3s_runner():
    pytest.importorskip("torch")
    from wf.research.tg import run as TR
    R3 = TR.install()
    assert R3.DD is TD
    # what DR3's runner will train on for a new arm is TG's family, weights included
    a, b = R3.DD.stage_b_sequences("rp1w_LR9", 5, 3), T.build_sequences("rp1w_LR9", 5, 3)
    assert [x.spans for x in a] == [x.spans for x in b] and R3.DD.gen_of("rp1w_LR9") == "LR9"


def test_b_random_tester_shares_tasks_and_layouts_with_tg_lr9_streams():
    # DR3's r0_LR9 runs used B's random tester; its task and layout stream is TG's (review T9)
    from wf.research.house import data as BD
    b = BD.episodes_for_seed("LR9", "rand", 50, 1404)
    t = T.episodes("rp1_LR9", 50, 1404)
    assert [e.task for e in b] == [x[0] for x in t]
    assert [tuple(e.layout) for e in b] == [tuple(x[2]) for x in t]


# ------------------------------------------------------------------------------------------------ analysis


def _synthetic(seeds, noise, rng, probes1, probes9, refs, effect=None):
    """Score dictionaries of perfect learners of each arm's data, plus seed-level offsets on the aligned line."""
    lg = lambda p: math.log(min(max(p, 1e-4), 1 - 1e-4)) - math.log1p(-min(max(p, 1e-4), 1 - 1e-4))   # noqa: E731
    R = {}
    for s in seeds:
        for arm, pr in (("r0", probes1), ("rp1", probes1), ("xp1", probes1), ("r0_LR9", probes9),
                        ("rp1_LR9", probes9), ("rp1w_LR9", probes9)):
            off = rng.normal(0, noise)
            sc = {}
            for pid, r in pr.items():
                for role in ("aligned", "other", "neutral"):
                    p = refs[pid][arm][role] if pid in refs else r["cues"][role]["ref"]["int"]
                    e = off + rng.normal(0, noise) if role == "aligned" else 0.0
                    sc[(pid, role)] = (lg(p) + e, 0.99)
            R[(arm, s)] = sc
    return R


@pytest.fixture(scope="module")
def tiny():
    """A small probe set built with DR2's builder (both generators) and TG's references on it."""
    probes = DD.build_probes(seed=4321, gens=("LR1", "LR9"))
    p1 = {r["probe_id"]: r for r in probes if r["gen"] == "LR1"}
    p9 = {r["probe_id"]: r for r in probes if r["gen"] == "LR9"}
    refs = {}
    for pr, arms in ((p1, ("r0", "rp1", "xp1")), (p9, ("r0_LR9", "rp1_LR9", "rp1w_LR9"))):
        for pid, r in pr.items():
            hist = [(tuple(a), frozenset(o) if a[0] == "look" else o) for a, o in r["hist"]]
            refs[pid] = {arm: {role: T.data_success_prob(arm, r["cues"][role]["task"], hist, tuple(r["query"]))
                               for role in ("aligned", "other", "neutral")} for arm in arms}
    return p1, p9, refs


def test_perfect_learners_give_the_predicted_readings(tiny):
    p1, p9, refs = tiny
    from wf.research.dr import metrics as M
    seeds = list(range(1, 11))
    S = _synthetic(seeds, 0.02, np.random.default_rng(0), p1, p9, refs)
    xq = {a: M.exact_excess(p1, {k: refs[k][a] for k in p1}) for a in ("rp1", "xp1")}
    R = {}
    for (arm, s), sc in S.items():
        pr = p9 if arm.endswith("LR9") else p1
        row = {"competence": {"competent": True}}
        row.update(A.lr1_metrics(sc, pr, {k: refs[k][arm] for k in pr}) if pr is p1 else A.lr9_metrics(sc, pr, refs))
        R[("qwen", arm, s)] = row
        if arm in ("r0", "rp1", "xp1"):
            R[("scratch", arm, s)] = row
    ver = {"seeds": seeds, "scratch_seeds": seeds, "exact_excess_qwen": xq, "exact_excess_scratch": xq}
    Tt = A.families({"R": R, "version": ver})
    assert abs(xq["rp1"] + xq["xp1"]) < 1e-9
    assert A.core(Tt["Q1"]["reading"]) == "no difference"
    assert A.core(Tt["P2"]["reading"]) == "no difference"
    assert A.core(Tt["Q3"]["reading"]) == "no difference"
    assert A.core(Tt["Q3a"]["reading"]).startswith("difference (positive")
    assert A.core(Tt["Q3b"]["reading"]).startswith("difference (positive")
    assert A.core(Tt["MC1"]["reading"]).startswith("difference (positive")
    assert A.core(Tt["MC2"]["reading"]).startswith("difference (positive")
    o = A.outcome(Tt)
    assert o["association_vs_goal_relevance"].startswith("association: in the pretrained model")
    assert "scratch symmetry check passed" in o["association_vs_goal_relevance"]
    assert o["weighting"].startswith("inverse-propensity weighting brings the net average task dependence")
    assert o["weighted_vs_uncoupled_off_policy"].startswith("for an actor that chooses without layout knowledge the weighted model is as accurate")
    assert o["evaluation_reference_crossover"] == "crossover shown (descriptive)"
    # the legitimate and inappropriate coefficients of the perfect learners
    r9 = [R[("qwen", a, 1)] for a in ("r0_LR9", "rp1_LR9", "rp1w_LR9")]
    assert abs(r9[0]["inapp_coef"]) < 0.1 and abs(r9[2]["inapp_coef"]) < 0.1 and r9[1]["inapp_coef"] > 0.8
    assert "P3" not in Tt


def test_halved_goal_irrelevant_learning_reads_as_goal_relevance(tiny):
    p1, p9, refs = tiny
    from wf.research.dr import metrics as M
    seeds = list(range(1, 11))
    S = _synthetic(seeds, 0.02, np.random.default_rng(1), p1, p9, refs)
    xq = {a: M.exact_excess(p1, {k: refs[k][a] for k in p1}) for a in ("rp1", "xp1")}
    R = {}
    for (arm, s), sc in S.items():
        if arm.endswith("LR9"):
            continue
        if arm == "xp1":     # learns half of its coupling: mix xp1's and r0's references on the log-odds scale
            sc = {k: (0.5 * v[0] + 0.5 * S[("r0", s)][k][0], v[1]) for k, v in sc.items()}
        row = {"competence": {"competent": True}}
        row.update(A.lr1_metrics(sc, p1, {k: refs[k][arm] for k in p1}))
        R[("qwen", arm, s)] = row
        R[("scratch", arm, s)] = row
    ver = {"seeds": seeds, "scratch_seeds": seeds, "exact_excess_qwen": xq, "exact_excess_scratch": xq}
    Tt = A.families({"R": R, "version": ver})
    assert A.core(Tt["Q1"]["reading"]).startswith("difference (positive")
    assert Tt["P2"]["reading"] == "not computed"


def test_incompetent_run_removes_its_seed_from_the_tests_that_use_it():
    R = {("qwen", "rp1", 1): {"competence": {"competent": False}, "E": 1.0},
         ("qwen", "xp1", 1): {"competence": {"competent": True}, "E": -1.0},
         ("qwen", "r0", 1): {"competence": {"competent": True}, "E": 0.0}}
    assert A.paired(R, "qwen", [1], ("rp1", "xp1", "r0"), lambda m: 0.0) == []
    assert A.paired(R, "qwen", [1], ("xp1", "r0"), lambda m: 0.0) == [(1, 0.0)]


def test_smoke_gate_refuses_non_neutral_rows(tmp_path):
    for arm in A.K.QWEN_NEW_ARMS:
        d = tmp_path / arm
        d.mkdir()
        (d / "DONE").write_text("ok\n")
        role = "aligned" if arm == "xp1" else "neutral"
        (d / "scores_final.jsonl").write_text(json.dumps({"role": role, "L_full": 0.1, "mass_full": 0.99}) + "\n")
        (d / "train_log.jsonl").write_text(json.dumps({"loss": 1.0}) + "\n")
    with pytest.raises(SystemExit):
        A.smoke_gate(tmp_path, tmp_path / "gate.json")


def _smoke(tmp_path, weighted_sha="b", weighted_w=900.0):
    meta = {"xp1": ("x", 1000.0), "rp1_LR9": ("a", 1000.0), "rp1w_LR9": (weighted_sha, weighted_w)}
    for arm in A.K.QWEN_NEW_ARMS:
        d = tmp_path / arm
        d.mkdir()
        (d / "DONE").write_text("ok\n")
        (d / "scores_final.jsonl").write_text(json.dumps({"role": "neutral", "L_full": 0.1, "mass_full": 0.99}) + "\n")
        (d / "train_log.jsonl").write_text(json.dumps({"loss": 1.0}) + "\n")
        (d / "train_meta.json").write_text(json.dumps({"tokens": 5000, "data_sha": meta[arm][0],
                                                       "supervised_weight": meta[arm][1]}))


def test_smoke_gate_passes_clean_neutral_runs(tmp_path):
    _smoke(tmp_path)
    assert A.smoke_gate(tmp_path, tmp_path / "gate.json") == 0


def test_smoke_gate_fails_when_the_weights_do_not_reach_training(tmp_path):
    _smoke(tmp_path, weighted_sha="a", weighted_w=1000.0)
    assert A.smoke_gate(tmp_path, tmp_path / "gate.json") == 10


# ------------------------------------------------------------------------------------------------ joint readings


def _T(**readings):
    base = {"Q1": "no difference", "S_Q1": "no difference", "MC1": "difference (positive)",
            "S_MC1": "difference (positive)", "P2": "no difference", "MC2": "difference (positive)",
            "Q3": "no difference", "Q3a": "difference (positive)", "Q3b": "difference (positive)"}
    base.update({k.replace("_", "_"): v for k, v in readings.items()})
    return {k: {"reading": v} for k, v in base.items()}


NEG = "difference (positive, within the margin: negligible)"
NEGN = "seeds disagree in sign; difference (negative, within the margin: negligible)"


def test_negligible_q1_reads_as_association_not_goal_relevance():
    assert A.outcome(_T(Q1=NEG))["association_vs_goal_relevance"].startswith("association")


def test_negligible_p2_reads_as_within_the_margin():
    assert A.outcome(_T(P2=NEGN))["weighting"].startswith("inverse-propensity weighting brings the net")
    assert A.outcome(_T(P2=NEG))["weighting"].startswith("inverse-propensity weighting brings the net")


def test_negligible_manipulation_checks_do_not_pass():
    assert A.outcome(_T(MC1=NEG))["association_vs_goal_relevance"].startswith("not interpretable")
    assert A.outcome(_T(MC2=NEG))["weighting"].startswith("not interpretable")
    assert A.outcome(_T(Q3a=NEG))["evaluation_reference_crossover"] == "crossover not shown (descriptive)"


def test_scratch_asymmetry_stops_q1_and_scratch_needs_its_own_check():
    assert "Q1 is not read" in A.outcome(_T(S_Q1="difference (positive)"))["association_vs_goal_relevance"]
    o = A.outcome(_T(S_MC1="not determined"))["association_vs_goal_relevance"]
    assert o.startswith("association") and "scratch symmetry check not interpretable" in o


def test_q3_readings():
    assert "less accurate" in A.outcome(_T(Q3="difference (positive)"))["weighted_vs_uncoupled_off_policy"]
    assert "as accurate" in A.outcome(_T(Q3=NEG))["weighted_vs_uncoupled_off_policy"]


def test_anchor_flag_qualifies_every_reading():
    o = A.outcome(_T(), anchor_flag=True)
    assert all("qualifier: the anchor rerun" in v for v in o.values())
