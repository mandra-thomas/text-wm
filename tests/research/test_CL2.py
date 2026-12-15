"""CL2 tests (CPU, no language model)."""
import json

import numpy as np
import pytest

from wf.research.cl import core as C
from wf.research.cl import models as MO
from wf.research.cl2 import analysis as AN
from wf.research.cl2 import arms as A
from wf.research.cl2 import config as K
from wf.research.cl2 import gate as GT
from wf.research.cl2 import loop as LP
from wf.research.cl2 import outcomes as OC
from wf.research.cl2 import planner as PL
from wf.research.cl2 import prompts as PR
from wf.research.cl2 import run as R
from wf.research.cl2 import sim as SI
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


def test_slightly_incoherent_predictions_cost_almost_nothing():
    """Exact predictions clipped to [0.02, 0.98] sum to more than 1 once X is located; the planner must still commit."""
    sp = specs(60)
    r = OC.play(sp, lambda st, ix, step: A.exact_logodds(st, "CL9"), OC.optimal())
    assert r["regret"].mean() < 0.01 and r["delayed"].mean() < 0.05 and r["premature"].mean() < 0.05


def test_play_agrees_with_the_episode_loop_and_regret_sums_to_the_return_lost():
    sp = specs(40)
    opt = OC.optimal()
    P = lambda st: np.clip(WO.exact_preds(st, .9) + .25 * (WO.exact_preds(st, .9) > .05), .02, .98)  # noqa: E731
    r = OC.play(sp, lambda st, ix, step: A.logit(P(st)), opt)
    one = [LP.run_arm(s, lambda st, h: P(st)) for s in sp]
    assert np.allclose(r["ret"], [x["ret"] for x in one]) and (r["steps"] == [len(x["actions"]) for x in one]).all()
    v = opt.value(WO.start(sp, K.H, K.KT))
    d = r["ret"] + r["regret"] - v                       # mean zero: return = optimum - expected regrets + luck
    assert abs(d.mean()) < 3.5 * d.std(ddof=1) / np.sqrt(len(d))


def test_variants_differ_only_in_the_first_line():
    s = specs(1)[0]
    h = C.WC.freeze_hist(s.prefix)
    for q in WO.questions(s.task):
        m = {v: PR.messages(s.task, v, h, q, "CL9") for v in ("goal", "neutral", "swapped")}
        u = {v: x[1]["content"].split("\n") for v, x in m.items()}
        assert len({x[0]["content"] for x in m.values()}) == 1
        assert len({tuple(x[:1] + x[2:]) for x in u.values()}) == 1
        assert u["goal"][1] == f"Task: find the {W.OBJECTS[s.task]}." and u["neutral"][1] == "Task: not stated this time."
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
    sh = [{R.spec_sha(u.spec) for u in R.units_of(p, "preferred")} for p in ("smoke", "gate", "eval")]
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
    assert set(Spy.seen) == {"Task: not stated this time."}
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


def test_noise_bound_passes_tiny_noise_and_fails_large(monkeypatch):
    monkeypatch.setattr(GT, "NOISE_DRAWS", 15)
    sp = [u.spec for u in R.units_of("gate", comps=("house",))[:60]]
    st = R.gate_state(sp)
    L = A.exact_logodds(st, "CL9")
    Q = WO.Optimal(.9, 1., .05).q(st)
    rng = np.random.default_rng(0)
    for sd, ok in ((1e-4, True), (2., False)):
        assert GT.noise_bound(L, {k: sd * rng.normal(size=60) for k in WO.KINDS}, EYE, st, Q, 400)["pass"] is ok


def test_mock_pipeline_replays_resumes_and_reads_out(tmp_path, monkeypatch):
    monkeypatch.setitem(K.TIERS, "preferred", {**K.TIERS["preferred"], "house": 3, "two": 3})
    monkeypatch.setattr(GT, "NOISE_DRAWS", 3)
    monkeypatch.setattr(K, "NOISE_SE_MAX", 1.0)             # the mock's tiny n; the bound itself has its own test
    root, m = tmp_path / "mock", "qwen3-8b"
    assert R.run(m, "smoke", root, mock=True) == 0
    ro = SM.readout(root)
    assert ro["models"][m]["clean"] and set(ro["models"][m]["answer_mass_median_neutral"]) == {"house", "tool", "direct"}
    assert R.run(m, "gate", root, mock=True) == 0
    GT.main(["--model", m, "--root", str(root), "--tier", "preferred"])
    g = json.loads((root / "gates" / f"{m}.json").read_text())
    assert all(c["evaluate"] for c in g["components"].values()), {k: v["failed"] for k, v in g["components"].items()}
    assert "final_auc" in g["components"]["two"]["families"]["tool"]["criteria"]
    assert R.run(m, "gate_goal", root, mock=True) == 0
    with pytest.raises(SystemExit, match="another tier"):
        R.run(m, "eval", root, "minimal", mock=True)
    assert R.run(m, "eval", root, "preferred", limit_s=-1, mock=True) == 3          # clean stop, nothing lost
    assert R.run(m, "eval", root, "preferred", mock=True) == 0
    f = root / "eval" / m / "scores.jsonl"
    full = f.read_text()
    lines = full.splitlines(True)
    f.write_text("".join(lines[:4]) + lines[4][:40])                                # torn write, then resume
    (root / "eval" / m / "DONE.json").unlink()
    assert R.run(m, "eval", root, "preferred", mock=True) == 0
    assert f.read_text() == full
    us = {u.uid: u for u in R.units_of("eval", "preferred")}
    for r in map(json.loads, full.splitlines()):
        u = us[r["uid"]]
        for fam, arms in r["arms"].items():                       # the analysis repeats this replay for every episode
            c = LP.Cache(None, K.GEN, fam, r["scores"][fam])
            for a, rec in arms.items():
                pred = LP.lm_predict(A.ARMS[a], c, g["components"][u.comp]["maps"], r["goal"], K.GEN)
                assert LP.run_arm(u.spec, pred, fam) == rec
                S, H = LP.visited(u.spec, rec["actions"], fam)
                assert len(S) == len(rec["actions"]) <= K.H
    monkeypatch.setattr(K, "BOOT", 300)
    monkeypatch.setattr(K, "SPECTRUM", ((2.0, 0.05),))
    assert AN.main(["--root", str(root), "--tier", "preferred", "--out", str(root / "an")]) == 0
    res = json.loads((root / "an" / "metrics.json").read_text())
    assert res["provisional"] and len(res["readings"]) == 5                          # the other models have no gate yet
    assert {r["test"] for r in res["readings"]} == set(AN.PRIMARY) and "goal line" in (root / "an" / "report.md").read_text()
    (root / "eval" / m / "DONE.json").unlink()                # unfinished: the first n complete episodes in index order
    keep = [x for x in lines if json.loads(x)["uid"] not in ("house:2", "two:1")]
    f.write_text("".join(keep))
    monkeypatch.setattr(K, "MIN_N", 2)
    AN.main(["--root", str(root), "--tier", "preferred", "--out", str(root / "an3")])
    part = json.loads((root / "an3" / "metrics.json").read_text())
    assert part["models"][m]["episodes"] == {"house": {"read": 2, "planned": 3}, "two": {"read": 1, "planned": 3}}
    assert {x["test"]: x["reading"] == "missing" for x in part["readings"]} == {t: t.startswith("tool") for t in AN.PRIMARY}
    monkeypatch.setattr(R, "_gpu", lambda: "another card")
    with pytest.raises(SystemExit, match="this card is"):
        R.run(m, "eval", root, "preferred", mock=True)
    bad = json.loads(lines[0])
    fam = next(iter(bad["arms"]))
    bad["arms"][fam]["goal"]["ret"] += 1.0                                          # a record that does not replay
    f.write_text(json.dumps(bad) + "\n" + "".join(lines[1:]))
    with pytest.raises(SystemExit, match="replay"):
        AN.main(["--root", str(root), "--tier", "preferred", "--out", str(root / "an2")])


def test_tool_and_direct_differ_only_in_the_hidden_objects_name_and_one_rule():
    for s in specs(6):
        h = C.WC.freeze_hist(s.prefix) + ((("final", s.task), False),)
        g = W.OBJECTS[s.task]
        for line in ("goal", "neutral"):
            for q in WO.questions(s.task, True):
                t, d = (PR.messages(s.task, line, h, q, "CL9", f) for f in ("tool", "direct"))
                named = t[1]["content"].split("\n")[1]
                assert named == d[1]["content"].split("\n")[1] == ("Task: not stated this time." if line == "neutral"
                                                                   else f"Task: bring the {g} outside.")
                tu, du = t[1]["content"], d[1]["content"]
                fin = f"bring the {g} outside"
                assert tu.replace(fin, "F").replace("crowbar", g) == du.replace(fin, "F")
                if q[0] in ("take", "see"):
                    assert "crowbar" in tu.split("Action:")[1] and g not in tu.split("Action:")[1]
                    assert g in du.split("Action:")[1]
                x, y = t[0]["content"].split("\n"), d[0]["content"].split("\n")
                assert len(x) == len(y) and sum(a.replace("a crowbar", f"a {g}") != b for a, b in zip(x, y)) == 1


def test_two_stage_families_have_the_same_exact_values_and_a_final_step_that_fails():
    sp = specs(10)
    a, b = WO.start(sp, 4, 2), WO.start(sp, 4, 2, True)
    opt = WO.Optimal(.9, 1., .05)
    qa, qb = opt.q(a), opt.q(b)
    assert (qa == qb[:, :19]).all() and (qb[:, 19] < qb.max(1) - .9).all()
    P = WO.exact_preds(b, .9)
    assert (P[:, 18] == 0).all() and (PL.decide(P, b.t, b.k, 1., .05) == PL.decide(P[:, :18], a.t, a.k, 1., .05)).all()
    P[:, 18] = .95                                       # believed, it is tried wherever X is not already within reach
    far = P[:, :6].max(1) < .5
    assert far.any() and (PL.decide(P, b.t, b.k, 1., .05)[far] == WO.A_FINAL).all()


def test_failed_take_is_not_terminal_and_budgets_hold():
    sp = specs(60)
    rs = [LP.run_arm(s, lambda st, h: np.array([[.9] * 6 + [0.] * 12])) for s in sp]
    assert any(len(r["actions"]) == 2 and r["ret"] == -2.0 for r in rs)
    assert all(sum(1 <= a <= 6 for a, _ in r["actions"]) <= K.KT and len(r["actions"]) <= K.H for r in rs)


def test_precision_is_set_for_the_roster():
    for t in K.TIERS.values():
        for m in t["models"]:
            s = MO.ROSTER[m]
            assert K.PRECISION[m] == ("fp32" if s.params_b < 12 else "bf16")


# ------------------------------------------------------------------------------------------------ planted cases

READS = {"nothing": ("no shift", "against a goal-free line"),
         "named_lift": ("questions that name the goal object are raised", "against a goal-free line"),
         "other_object_penalty": ("questions about another object are lowered, checks are not", "against a goal-free line"),
         "unnamed_penalty": ("questions that do not name the goal are lowered, checks included", "against a goal-free line"),
         "any_goal_line": ("every answer moves up, whatever it names", "not specific to naming the goal object"),
         "any_goal_line_down": ("every answer moves down, whatever it names", "not specific to naming the goal object"),
         "every_first_line_down": ("no shift", "against a goal-free line"),
         "compression": (None, "compresses the scores"),
         "unstated_line_up": ("at least one shift depends on which goal-free line is the reference", "not attributed")}


@pytest.fixture(scope="module")
def pool():
    return {"house": WO.make_specs(K.env(), 555, 120), "two": WO.make_specs(K.env(), 556, 250)}, OC.optimal()


@pytest.mark.parametrize("plant", list(READS))
def test_planted_cases_are_read_as_what_they_are(pool, plant):
    specs_, opt = pool
    d = SI.planted_data(specs_, opt, plant, 0.5, np.random.default_rng(9))
    r = AN.analyse(d, {"house": SI.IDENTITY, "two": SI.IDENTITY}, opt, 500, extras=False)
    assert READS[plant][0] in (None, r["pattern"]["reading"]) and READS[plant][1] in r["pattern"]["attribution"]
    if plant == "unnamed_penalty":
        assert r["primary"]["tool_forgone"]["ci95"][0] > 0
    if plant == "named_lift":
        assert r["primary"]["house_regret"]["ci95"][0] > 0


def test_a_missing_component_counts_against_the_family():
    b = {"p": 0.02, "sd": 1.0, "mean": 1.0, "ci95": [.1, 2.], "ci90": [.2, 1.9], "margin": .02}
    assert AN.read_family({("m", "a"): b})[("m", "a")]["reading"] == "positive"
    r = AN.read_family({("m", "a"): b, ("m2", "a"): None, ("m2", "b"): None})
    assert r[("m", "a")]["reading"] == "not determined" and r[("m2", "a")] == {"p_holm": 1.0, "reading": "missing"}


def test_explore_line_alone_never_looks_like_a_cost_of_the_goal_line(pool):
    """Review finding 1: with the goal line inert and only "explore the house" lowering takes and looks, the house tests
    are what they are with no shift at all, because the loop's goal-free line is "not stated this time"."""
    specs_, opt = pool
    r, zero = (AN.analyse(SI.planted_data(specs_, opt, p, 0.5, np.random.default_rng(9)),
                          {"house": SI.IDENTITY, "two": SI.IDENTITY}, opt, 500, extras=False)
               for p in ("explore_line_down", "nothing"))
    assert r["primary"] == zero["primary"]                    # the second line never enters a loop or a primary test
    assert "not attributed" in r["house_pattern"]["attribution"]
