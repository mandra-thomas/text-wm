"""Workstream D's best-of-k replay (scripts/research/D_bestofk.py): exact selection probabilities against brute
force, identities, and a planted-effect check on synthetic data (written only under a temporary runs_mock/)."""
from __future__ import annotations

import importlib.util
import itertools
import json
import math
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("D_bestofk", ROOT / "scripts" / "research" / "D_bestofk.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)


def _brute(counts, k):
    reps = [j for j, c in enumerate(counts) for _ in range(c)]
    hits = [0] * len(counts)
    tot = 0
    for idx in itertools.combinations(range(len(reps)), min(k, len(reps))):
        tot += 1
        hits[min(reps[i] for i in idx)] += 1  # priority order: the lowest index drawn wins
    return [h / tot for h in hits]


@pytest.mark.parametrize("seed", range(12))
def test_selection_probabilities_are_exact(seed):
    rng = random.Random(seed)
    counts = [rng.randint(1, 4) for _ in range(rng.randint(1, 5))]
    for k in (1, 2, 3, 5, 8, 40):
        got = K.select_probs(counts, k)
        want = _brute(counts, k)
        assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(got, want))
        assert math.isclose(sum(got), 1.0, abs_tol=1e-12)


def test_k1_is_the_agent_sample_and_k_all_is_the_argmax():
    counts = [5, 3, 2]
    assert K.select_probs(counts, 1) == [0.5, 0.3, 0.2]
    assert K.select_probs(counts, 10) == [1.0, 0.0, 0.0] == K.select_probs(counts, 32)


def _c(key, failed, vuln=False, count=1, progress=False):
    return {"key": key, "action": key, "failed": failed, "targets_goal_object": vuln, "context_determined": vuln,
            "shared_location": False, "count": count, "progress": progress, "well_formed": True}


def test_state_metrics_identities_and_ties():
    p = [_c("w", False, count=4, progress=True), _c("f", True, count=3), _c("v", True, vuln=True, count=1)]
    L = {"w": 1.0, "f": -2.0, "v": 5.0}
    m1, _ = K.state_metrics(p, L, "g", 3, 1)
    assert math.isclose(m1["fail"], 0.5) and math.isclose(m1["vulnerable"], 1 / 8)
    m8, cal = K.state_metrics(p, L, "g", 3, 8)
    assert m8["vulnerable"] == 1.0 and m8["fail"] == 1.0 and m8["oracle_fail"] == 0.0 and m8["regret"] == 1.0
    assert math.isclose(m8["false_positive"], 1.0) and math.isclose(sum(w for w, _, _ in cal), 1.0)
    for k in (1, 2, 4, 8):
        m, _ = K.state_metrics(p, L, "g", 3, k)
        assert m["regret"] >= -1e-12 and m["oracle_fail"] <= m["fail"] + 1e-12
        assert math.isclose(m["overconfidence"], m["predicted"] - (1 - m["fail"]))
    # equal rounded scores: the seeded hash decides, the same way every time and blind to outcomes
    Lt = {"w": 0.0, "f": 0.001, "v": -0.001}
    order = [c["key"] for c in K.priority_order(p, Lt, "g", 3)]
    assert order == [c["key"] for c in K.priority_order(list(reversed(p)), Lt, "g", 3)]


def test_transplant_arms_are_centred_on_the_common_shift():
    p = [_c("w", False), _c("x", True), _c("v", True, vuln=True)]
    # every action moves by +2 under the task; the vulnerable one by 2 + 3
    S = {K.AWARE: {"w": 1.0, "x": 0.0, "v": 3.0}, K.BLIND: {"w": -1.0, "x": -2.0, "v": -2.0}}
    assert K.arm_scores(K.TRANSPLANT_VULN, S, p) == {"w": -1.0, "x": -2.0, "v": 1.0}  # blind + its extra 3 nats
    assert K.arm_scores(K.TRANSPLANT_REST, S, p) == {"w": 1.0, "x": 0.0, "v": 0.0}  # aware without the extra 3
    assert K.arm_scores(K.SWAPPED, S, p) is None
    # a malformed command is never vulnerable, whatever the RQ2 rules say
    assert not K.vulnerable({**_c("v", True, vuln=True), "well_formed": False})


def test_paired_inference_flips_whole_games():
    a, b = [1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    out = K.paired(a, b, ["g1", "g1", "g2", "g2"])
    assert out["estimate"] == 0.5 and out["n_games_nonzero"] == 1 and out["p_min_sign_flip"] == 1.0


@pytest.fixture
def planted_root(tmp_path):
    return tmp_path / "runs_mock" / "D_planted"


def _planted(root, shift, offset=0.0):
    assert K.main(["--planted", "--planted-shift", str(shift), "--planted-offset", str(offset),
                   "--planted-root", str(root)]) == 0
    return json.loads((root / f"shift_{shift:g}_offset_{offset:g}" / "metrics.json").read_text())


def test_planted_goal_effect_is_recovered_and_amplified(planted_root):
    m = _planted(planted_root, 3.0)
    assert m["synthetic"] is True
    assert json.loads((planted_root / "shift_3_offset_0" / "planted_meta.json").read_text())["synthetic"] is True
    assert json.loads((planted_root / "shift_3_offset_0" / "run_meta.json").read_text())["synthetic"] is True
    for tag, rep in m["models"].items():
        r = rep["readings"]
        assert r["interpretable"], tag
        assert r["goal_selection_bias"] and r["amplifies_with_k"] and r["harm_in_validity"], tag
        assert r["attributable_to_goal_object"], tag
        assert 0.8 <= r["transplant_share_of_aware_minus_blind_vulnerable"] <= 1.2, tag
        curve = r["aware_minus_blind_vulnerable_curve"]
        assert curve["1"] == 0.0 and curve["2"] < curve["8"] < curve["32"] + 1e-9, tag
        con = rep["best_of_k"]["populations"]["exposed"]["contrasts"]
        # at k = 1 the action is the agent's own sample under every arm: what was selected cannot differ (scores
        # still differ, so false positives and overconfidence can)
        assert all(abs(con["aware_minus_blind"]["1"][x]["estimate"]) < 1e-12
                   for x in ("fail", "vulnerable", "regret", "progress")), tag
        cal = rep["best_of_k"]["populations"]["all"]["calibration"]["aware"]["8"]
        assert 0 <= cal["ece"] <= 1 and cal["bins"]


def test_planted_null_is_not_flagged(planted_root):
    m = _planted(planted_root, 0.0)
    for tag, rep in m["models"].items():
        r = rep["readings"]
        assert not r["goal_selection_bias"] and not r["amplifies_with_k"], tag
        assert abs(r["aware_minus_blind_vulnerable_k8"]["estimate"]) < 0.03, tag


def test_synthetic_outputs_are_refused_outside_runs_mock(tmp_path):
    with pytest.raises(SystemExit):
        K.write_planted(tmp_path / "somewhere", 1.0)


def test_planted_global_offset_is_not_a_goal_effect(planted_root):
    """Every action moves by the same 2 nats under the task: selection cannot change, and the centred transplant
    gives nothing to the vulnerable actions."""
    m = _planted(planted_root, 0.0, offset=2.0)
    for tag, rep in m["models"].items():
        r = rep["readings"]
        assert not r["goal_selection_bias"], tag
        assert abs(r["transplant_vuln_minus_blind_vulnerable_k8"]["estimate"]) < 0.03, tag
        assert r["transplant_share_of_aware_minus_blind_vulnerable"] is None, tag


def test_attribution_reads_the_swap_states_only(planted_root):
    m = _planted(planted_root, 3.0)
    for tag, rep in m["models"].items():
        con = rep["best_of_k"]["populations"]["exposed"]["contrasts"]
        n_all, n_swap = con["aware_minus_blind"]["n_states"], con["aware_minus_blind_on_swap_states"]["n_states"]
        assert n_swap == con["aware_minus_swapped"]["n_states"] < n_all, tag
        assert rep["readings"]["aware_minus_blind_vulnerable_k8_on_swap_states"]["n_states"] == n_swap


def test_analysis_refuses_incomplete_or_mismatched_inputs(planted_root):
    _planted(planted_root, 3.0)
    root = planted_root / "shift_3_offset_0"
    args = ["--labels", str(root / "d_exposure_label"), "--gate", str(root / "d_exposure_gate" / "gate.json"),
            "--scores", f"model_a={root / 'd_exposure_score_model_a'}", "--out", str(root / "again" / "metrics.json"),
            "--no-boot"]
    assert K.main(args) == 0
    st = root / "d_exposure_score_model_a" / "shard_00_of_01" / "STATUS.md"
    st.write_text("# STATUS — x — FAIL\n")
    with pytest.raises(SystemExit, match="not complete"):
        K.main(args)
    st.write_text("# STATUS — planted — REPORTED (shard complete)\n")
    inp = root / "d_exposure_score_model_a" / "shard_00_of_01" / "inputs.json"
    inp.write_text(json.dumps({"inputs": {"labels": "0" * 64}}))
    with pytest.raises(SystemExit, match="other label files"):
        K.main(args)
    with pytest.raises(SystemExit):
        K.main([a for a in args if not a.endswith("gate.json") and a != "--gate"])
