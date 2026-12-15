"""CL2 tests (CPU, no language model)."""
import json

import numpy as np
import pytest

from wf.research.cl import core as C
from wf.research.cl import models as MO
from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import gate as GT
from wf.research.cl2 import loop as LP
from wf.research.cl2 import planner as PL
from wf.research.cl2 import prompts as PR
from wf.research.cl2 import run as R
from wf.research.cl2 import smoke as SM
from wf.research.cl2 import world as WO
from wf.research.house import world as W

EYE = {k: {"a": 0.0, "b": 1.0} for k in WO.KINDS}


def specs(n=25, l0=K.L0, seed=71):
    return WO.make_specs(K.env(l0), seed, n)


@pytest.mark.parametrize("gen", ["CL9", "LR9"])
def test_exact_predictions_match_the_frozen_enumeration(gen):
    for l0 in (0, 3, 9):
        sp = specs(8, l0)
        for line, tl in (("goal", None), ("neutral", 2)):
            P = WO.exact_preds(WO.start(sp, 6, 2), WO.presence(gen, line))
            for e, s in enumerate(sp):
                h = C.WC.freeze_hist(s.prefix)
                ref = [C._exact(gen, s.task if tl is None else tl, h, q) for q in WO.questions(s.task)]
                assert np.allclose(P[e], ref, atol=1e-12)


def test_settled_rule_reads_only_the_history_and_equals_exact_zero():
    sp = specs(80)
    st = WO.start(sp, 6, 2)
    assert ((WO.exact_preds(st, .9)[:, :6] <= 1e-12) == WO.settled(st)).all()
    for e, s in enumerate(sp):
        assert [C.history_settled(C.WC.freeze_hist(s.prefix), s.task, b) for b in range(1, 7)] == list(WO.settled(st)[e])


def test_optimal_value_matches_brute_force():
    def brute(gen, goal, h, t, k):
        if t == 0 or k == 0:
            return 0.0
        best = 0.0
        for a in C.WC.planner_actions(goal):
            d = C.WC.obs_dist(gen, goal, h, a)
            if a[0] == "take":
                v = d[0] + (d[1] * (-1.0 + brute(gen, goal, h + ((a, False),), t - 1, k - 1)) if d[1] > 0 else 0)
            else:
                v = -.05 + sum(p * brute(gen, goal, h + ((a, o),), t - 1, k) for o, p in zip(C.WC.outcomes(a), d) if p > 0)
            best = max(best, v)
        return best
    opt = WO.Optimal(.9, 1.0, .05)
    for s in specs(4, 5):
        st = WO.start([s], 2, 2)
        assert abs(opt.value(st)[0] - brute("CL9", s.task, C.WC.freeze_hist(s.prefix), 2, 2)) < 1e-12
        assert abs(opt.q(st).max() - opt.value(st)[0]) < 1e-12


def test_planner_with_exact_predictions_is_nearly_optimal():
    sp = specs(60, 6)
    st = WO.start(sp, 4, 2)
    Q = WO.Optimal(.9, 1., .05).q(st)
    r, _ = GT.decision_regret(WO.exact_preds(st, .9), st, Q)
    assert r.min() >= -1e-12 and r.mean() < 0.003


def test_variants_differ_only_in_the_first_line():
    s = specs(1)[0]
    h = C.WC.freeze_hist(s.prefix)
    for q in WO.questions(s.task):
        m = {v: PR.messages(s.task, v, h, q, "CL9") for v in ("goal", "neutral", "swapped")}
        u = {v: x[1]["content"].split("\n") for v, x in m.items()}
        assert len({x[0]["content"] for x in m.values()}) == 1
        assert len({tuple(x[:1] + x[2:]) for x in u.values()}) == 1
        assert u["goal"][1] == f"Task: find the {W.OBJECTS[s.task]}." and u["neutral"][1] == "Task: explore the house."
        assert u["swapped"][1] == f"Task: find the {W.OBJECTS[1 - s.task]}."
        assert u["goal"][-2].endswith("Answer Yes or No.")


def test_line_carries_no_information_so_reference_corrected_equals_neutral():
    st = WO.start(specs(30), 6, 2)
    assert (A.legit_shift(st, "CL9") == 0).all() and (np.abs(A.legit_shift(st, "LR9")).max() > .1)
    x = np.random.default_rng(0).normal(size=(30, 18))
    assert (A.ARMS["reference_corrected"].combine({"neutral": x}, st, "CL9") == x).all()


def test_settled_corrected_changes_settled_takes_only():
    st = WO.start(specs(30), 6, 2)
    g, n = np.ones((30, 18)), np.zeros((30, 18))
    out = A.ARMS["settled_corrected"].combine({"goal": g, "neutral": n}, st, "CL9")
    assert ((out[:, :6] == 0) == WO.settled(st)).all() and (out[:, 6:] == 1).all()


def test_seeds_are_fresh_and_partitions_disjoint():
    from wf.research.cl import config as K1
    mine = {K.SMOKE_SEED, K.GATE_SEED, K.EVAL_SEED, K.POOL_SEED}
    assert len(mine) == 4 and not mine & {K1.GATE_SEED, K1.EVAL_SEED, K1.SMOKE_SEED, K1.POOL_SEED, 9101}
    sh = [{R.spec_sha(s) for s in R.specs_of(p, "preferred")} for p in ("smoke", "gate", "eval")]
    assert not (sh[0] & sh[1] or sh[0] & sh[2] or sh[1] & sh[2])


def test_smoke_and_gate_never_score_a_goal_line(tmp_path):
    class Spy(R.MockScorer):
        seen = []

        def score(self, ms):
            Spy.seen += [m[1]["content"].split("\n")[1] for m in ms]
            return super().score(ms)
        second_path = score
    root = tmp_path / "mock"
    for part in ("smoke", "gate"):
        assert R.run("qwen3-8b", part, root, mock=True, scorer=Spy()) == 0
    assert set(Spy.seen) == {"Task: explore the house."}
    with pytest.raises(SystemExit):
        R.run("qwen3-8b", "eval", root, "minimal", mock=True, scorer=Spy())


def test_a_nondeterministic_path_is_refused(tmp_path):
    class Jitter(R.MockScorer):
        c = 0

        def score(self, ms):
            Jitter.c += 1
            return [(a + .01 * Jitter.c, b) for a, b in super().score(ms)]
    with pytest.raises(SystemExit, match="not assessable"):
        R.run("qwen3-8b", "smoke", tmp_path / "mock", mock=True, scorer=Jitter())


def test_noise_bound_passes_tiny_noise_and_fails_large():
    sp = R.specs_of("gate", None)[:60]
    st = R.gate_state(sp)
    L = A.exact_logodds(st, "CL9")
    Q = WO.Optimal(.9, 1., .05).q(st)
    rng = np.random.default_rng(0)
    assert GT.noise_bound(L, 1e-4 * rng.normal(size=(20, 18)), EYE, st, Q, 400)["pass"]
    assert not GT.noise_bound(L, 2. * rng.normal(size=(20, 18)), EYE, st, Q, 400)["pass"]


def test_mock_pipeline_replays_resumes_and_reads_out(tmp_path, monkeypatch):
    monkeypatch.setitem(K.TIERS, "preferred", {**K.TIERS["preferred"], "n": 8})
    root, m = tmp_path / "mock", "qwen3-8b"
    assert R.run(m, "smoke", root, mock=True) == 0
    ro = SM.readout(root)
    assert ro["models"][m]["clean"] and "goal" not in json.dumps(ro["models"][m]["numerical_paths"])
    assert R.run(m, "gate", root, mock=True) == 0
    GT.main(["--model", m, "--root", str(root), "--tier", "preferred"])
    g = json.loads((root / "gates" / f"{m}.json").read_text())
    assert g["evaluate"], g["failed"]
    assert R.run(m, "gate_goal", root, mock=True) == 0
    assert R.run(m, "eval", root, "preferred", limit_s=-1, mock=True) == 3          # clean stop, nothing lost
    assert R.run(m, "eval", root, "preferred", mock=True) == 0
    f = root / "eval" / m / "scores.jsonl"
    full = f.read_text()
    lines = full.splitlines(True)
    f.write_text("".join(lines[:5]) + lines[5][:40])                                # torn write, then resume
    (root / "eval" / m / "DONE.json").unlink()
    assert R.run(m, "eval", root, "preferred", mock=True) == 0
    assert f.read_text() == full
    sp = {s.eid: s for s in R.specs_of("eval", "preferred")}
    for r in map(json.loads, full.splitlines()):
        c = LP.Cache(None, K.GEN, r["scores"])
        for a, rec in r["arms"].items():
            assert LP.run_arm(sp[r["eid"]], LP.lm_predict(A.ARMS[a], c, g["maps"], r["goal"], K.GEN)) == rec
            S, H = LP.visited(sp[r["eid"]], rec["actions"])
            assert len(S) == len(rec["actions"]) <= K.H


def test_failed_take_is_not_terminal_and_budgets_hold():
    sp = specs(60)
    rs = [LP.run_arm(s, lambda st, h: np.array([[.9] * 6 + [0.] * 12])) for s in sp]
    assert any(len(r["actions"]) == 2 and r["ret"] == -2.0 for r in rs)
    assert all(sum(1 <= a <= 6 for a, _ in r["actions"]) <= K.KT and len(r["actions"]) <= K.H for r in rs)


def test_precision_rule_covers_the_roster():
    for t in K.TIERS.values():
        for m in t["models"]:
            s = MO.ROSTER[m]
            assert K.PRECISION[m] == ("fp32" if s.params_b < 12 else "bf16")
