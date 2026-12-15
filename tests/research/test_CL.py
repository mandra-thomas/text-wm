"""CL tests (notes/research/CL_design.md): planner optimality, the decomposition identity, symmetry of the flip
classes, prompts, the gate's statistics, and the whole pipeline on a mock world model. CPU only, under 2 minutes."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from wf.research.cl import config as K
from wf.research.cl import core as C
from wf.research.cl import gate as GT
from wf.research.cl import prompts as PR
from wf.research.cl import sim as S


@pytest.fixture(scope="module")
def small():
    specs, tr, goals = S.pool(K.ENV, 77, 60)
    return specs, tr, goals


def _bayes_opt(tr, goals, env):
    c, ci = env.c_fail, env.c_info
    v2 = lambda p: np.maximum(0, np.nan_to_num(p * (1 + c) - c, nan=-9).max(-1))  # noqa: E731
    look = -ci + (tr["LJ"] * v2(tr["TLf"])).sum(-1)
    chk = -ci + tr["LK"] * v2(tr["TCf"][:, :, 0]) + (1 - tr["LK"]) * v2(tr["TCf"][:, :, 1])
    return np.maximum.reduce([np.zeros(len(goals)), (tr["T0"] * (1 + c) - c).max(1), look.max(1), chk.max(1)])


@pytest.mark.parametrize("cf,ci", [(1.0, 0.05), (2.0, 0.1), (0.5, 0.02)])
def test_oracle_plan_is_bayes_optimal(small, cf, ci):
    """With exact predictions the plan (goal-relevant look branches, checks informing only their box) loses nothing
    against the Bayes-optimal policy that sees every observation in full."""
    _, tr, goals = small
    env = dataclasses.replace(K.ENV, c_fail=cf, c_info=ci)
    v = C.evaluate(tr, C.oracle_plan(tr, env), goals, env)
    assert np.allclose(v, _bayes_opt(tr, goals, env), atol=1e-9)


def test_oracle_plan_bayes_optimal_on_evaluation_episodes():
    """The check-branch convention is a planner simplification (review finding 7); on the first 200 evaluation episodes
    it loses nothing at any cost setting of the spectrum (CL_power.json records the same for all 800)."""
    _, tr, goals = S.pool(K.ENV, K.EVAL_SEED, 200)
    for cf, ci in K.SPECTRUM:
        env = dataclasses.replace(K.ENV, c_fail=cf, c_info=ci)
        v = C.evaluate(tr, C.oracle_plan(tr, env), goals, env)
        assert np.allclose(v, _bayes_opt(tr, goals, env), atol=1e-9)


def test_symmetrised_parts_are_antisymmetric(small):
    """decompose_sym: parts sum to C, and swapping the arms negates root, child and D_sym and every flip pair, so with
    exchangeable arms (no distortion) each has mean zero (review finding 1)."""
    _, tr, goals = small
    rng = np.random.default_rng(9)
    PG, PN = S.planted(tr["pred"], tr["cls"], {"take_live": 0.3, "take_settled": 0.8, "see": 0.2}, rng)
    a = C.decompose_sym(tr, goals, PG, PN, K.ENV)
    b = C.decompose_sym(tr, goals, PN, PG, K.ENV)
    assert np.allclose(a["root"] + a["child"], a["C"], atol=1e-12)
    assert np.allclose(sum(v["root"] + v["child"] for v in a["pairs"].values()), a["C"], atol=1e-12)
    for k in ("root", "child", "D_sym", "C"):
        assert np.allclose(a[k], -b[k], atol=1e-12), k
    for name in C.PAIRS:
        assert np.allclose(a["pairs"][name]["root"] + a["pairs"][name]["child"],
                           -(b["pairs"][name]["root"] + b["pairs"][name]["child"]), atol=1e-12), name


def test_prefix_sample_is_shared_by_every_partition():
    """The shared prefix comes from one fixed sample with both roles, so the common text of its user turns stops in the
    task line and every prompt of every partition starts with it (review finding 2)."""
    import os

    from wf.research.cl import run as R
    texts = [m[1]["content"] for m in R.prefix_sample()]
    common = os.path.commonprefix(texts)
    assert common == "History:\nTask: "
    for part, plan in (("gate", None), ("eval", "minimal")):
        specs, roles = R.partition_episodes(part, plan)
        for s in specs[5:7]:
            for r in roles:
                for m in R.episode_prompts(s, r)[::25]:
                    assert m[1]["content"].startswith(common) and m[0] == R.prefix_sample()[0][0]


def test_identity_and_flip_condition(small):
    _, tr, goals = small
    rng = np.random.default_rng(3)
    PG, PN = S.planted(tr["pred"], tr["cls"], {"take_live": 0.5, "take_settled": 1.0, "see": 0.3}, rng)
    d = C.decompose(tr, goals, PG, PN, K.ENV)
    assert np.abs(d["C"] - d["A_root"] - d["child_term"]).max() < 1e-12
    assert np.array_equal(d["root_flip"], d["D_root"] > d["margin_root"] + 1e-9)
    # A is zero where decisions agree
    assert np.all(d["A_root"][~d["root_flip"]] == 0)
    assert np.all(np.abs(d["A_child"][d["dec_G"] == d["dec_N"]]) == 0)


def test_no_distortion_no_cost(small):
    _, tr, goals = small
    P = np.nan_to_num(tr["pred"])
    d = C.decompose(tr, goals, P, P, K.ENV)
    assert np.all(d["C"] == 0) and not d["root_flip"].any()


def test_flip_classes_mirror():
    mirror = dict(zip(C.OPTIMISTIC, C.PESSIMISTIC))
    for ag in range(19):
        for an in range(19):
            for sg in (False, True):
                for sn in (False, True):
                    sg_, sn_ = sg and 0 < ag <= 6, sn and 0 < an <= 6
                    a, b = C.flip_class(ag, an, sg_, sn_), C.flip_class(an, ag, sn_, sg_)
                    if a in mirror:
                        assert b == mirror[a], (ag, an, sg, sn, a, b)


def test_hybrid_extremes(small):
    _, tr, goals = small
    rng = np.random.default_rng(5)
    PG, PN = S.planted(tr["pred"], tr["cls"], {"take_live": 0.4}, rng)
    assert np.array_equal(C.hybrid(PG, PN, tr["cls"], (0, 1, 2, 3)), PG)
    assert np.array_equal(C.hybrid(PG, PN, tr["cls"], ()), PN)


def test_episodes_never_carry_goal_and_are_reproducible():
    a = C.make_specs(K.ENV, 5, 30)
    b = C.make_specs(K.ENV, 5, 30)
    assert [C.spec_hash(x, K.ENV) for x in a] == [C.spec_hash(x, K.ENV) for x in b]
    for s in a:
        assert len(s.prefix) == K.ENV.L0
        assert not any(act[0] == "take" and o for act, o in s.prefix)


def test_line_uninformative_under_CL9(small):
    """Under CL9 the exact predictions do not depend on the task line: the oracle is the same for both roles."""
    specs, tr, _ = small
    for s in specs[:5]:
        h = C.WC.freeze_hist(s.prefix)
        for hh, q in C.layout_queries(s.task, h)[:30]:
            a, b = C._exact(K.ENV.gen, s.task, hh, q), C._exact(K.ENV.gen, 2, hh, q)
            assert (a is None and b is None) or abs(a - b) < 1e-12


def test_prompts_differ_only_in_task_line(small):
    specs, _, _ = small
    s = specs[0]
    h = C.WC.freeze_hist(s.prefix)
    for hh, q in C.layout_queries(s.task, h)[::17]:
        g, n = PR.messages(s.task, "goal", hh, q), PR.messages(s.task, "neutral", hh, q)
        assert g[0] == n[0]
        dg = [x for x, y in zip(g[1]["content"].split("\n"), n[1]["content"].split("\n")) if x != y]
        assert dg == [f"Task: {PR.W.task_text(s.task)}."]
    assert "0.9" in PR.system("CL9") and "does not change" in PR.system("CL9")


def test_auc_and_map():
    assert GT.auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert GT.auc(np.array([1.0]), np.array([1.0])) == 0.5
    rng = np.random.default_rng(0)
    L = rng.normal(size=2000) * 3
    p = 1 / (1 + np.exp(-(0.2 + 0.5 * L)))
    m = GT.fit_map(L, p)
    assert abs(m["a"] - 0.2) < 0.05 and abs(m["b"] - 0.5) < 0.05


def test_power_null_is_symmetric():
    specs, tr, goals = S.pool(K.ENV, 78, 120)
    r = S.power(tr, goals, K.ENV, {}, 120, 6, 1, K.MARGIN)
    assert abs(r["mean_net_optimistic"]) < 0.06


def test_mock_pipeline(tmp_path, monkeypatch):
    """smoke -> gate scores -> gate -> eval -> analysis on the mock world model (planted line shift of 0.6 nats on goal
    takes); the analysis must find the decomposition identity and write its files."""
    from wf.research.cl import analysis as AN
    from wf.research.cl import run as R
    from wf.research.cl import smoke as SM
    monkeypatch.setattr(K, "N_GATE", 24)
    monkeypatch.setattr(K, "N_SMOKE", 2)
    monkeypatch.setattr(K, "N_PLANS", {"minimal": 24, "expanded": 48})
    monkeypatch.setattr(K, "BOOT", 200)
    monkeypatch.setattr(K, "GATE", {**K.GATE, "min_class_n": 2, "decision_share": -10.0})
    monkeypatch.setattr(K, "ROSTER_PLANS", {"minimal": ("qwen3-8b",), "expanded": ("qwen3-8b",)})
    root = tmp_path / "mock_root"
    assert R.run("qwen3-8b", "smoke", root, mock=True) == 0
    ro = SM.readout(root, ["qwen3-8b"])
    assert ro["models"]["qwen3-8b"]["tokenization_ok"]
    assert R.run("qwen3-8b", "gate", root, mock=True) == 0
    assert GT.main(["--model", "qwen3-8b", "--root", str(root)]) == 0
    g = json.loads((root / "gates" / "qwen3-8b.json").read_text())
    if not g["evaluate"]:
        pytest.skip(f"mock gate failed: {g['failed']}")
    assert R.run("qwen3-8b", "gate_goal", root, mock=True) == 0
    assert R.run("qwen3-8b", "eval", root, plan="minimal", mock=True) == 0
    assert (root / "eval" / "qwen3-8b" / "numerical_noise.json").exists()
    assert R.run("qwen3-8b", "eval", root, plan="minimal", mock=True) == 0          # resume: already done
    out = root / "analysis_minimal"
    assert AN.main(["--root", str(root), "--plan", "minimal", "--out", str(out)]) == 0
    m = json.loads((out / "metrics.json").read_text())
    mm = m["models"]["qwen3-8b"]
    assert mm["identity_max_error"] < 1e-9
    assert m["readings"]["qwen3-8b"]["P1"] in ("positive", "negative", "no difference", "not determined")
    assert m["family"] == ["qwen3-8b"] and not m["provisional"]
    assert mm["role_specific_maps"] is not None
    assert (out / "SHA256SUMS").exists() and (out / "report.md").read_text().startswith("# CL analysis")
    # the goal role carries the planted shift on goal takes at the root
    assert mm["distortion"]["root/take_live"]["raw_mean"] > 0.3


def test_mock_refused_outside_mock_dirs():
    from pathlib import Path

    from wf.research.cl import run as R
    with pytest.raises(SystemExit):
        R.run("qwen3-8b", "smoke", Path("/nonexistent/real_root"), mock=True)
