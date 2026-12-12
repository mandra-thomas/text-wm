"""W8LM: prompts, the closed loop with its divergence record, competence, the gate, the route decomposition, the
readings and a planted-effect run of the whole analysis (notes/research/W8LM_design.md). CPU only, no torch."""
from __future__ import annotations

import json

import numpy as np
import pytest

from wf.research.house import world as W
from wf.research.w8 import planner as PL
from wf.research.w8.sim import git_head
from wf.research.w8lm import analysis as AN
from wf.research.w8lm import compete as CO
from wf.research.w8lm import gate as GA
from wf.research.w8lm import loop as LP
from wf.research.w8lm import prompts as PR
from wf.research.w8lm.planted import Planted
from wf.research.w8lm.scorer import MODEL_ORDER, common_prefix


# ---------------------------------------------------------------------------------------------- a planted scorer


def ident(L):
    return np.asarray(L, float)


# ---------------------------------------------------------------------------------------------- prompts


def _hist():
    return [(("look", 2), frozenset({0})), (("take", 0, 3), False), (("check", 4), True),
            (("look", 5), frozenset()), (("look", 1), frozenset({0, 1}))]


def test_conditions_differ_only_in_the_task_line():
    for goal in (0, 1):
        a = PR.planner_messages(goal, _hist(), ("take", goal, 2), "with")
        b = PR.planner_messages(goal, _hist(), ("take", goal, 2), "without")
        assert a[0] == b[0]
        la, lb = a[1]["content"].split("\n"), b[1]["content"].split("\n")
        diff = [i for i, (x, y) in enumerate(zip(la, lb)) if x != y]
        assert len(la) == len(lb) and diff == [1]
        assert la[1] == f"Task: find the {W.OBJECTS[goal]}." and lb[1] == "Task: explore the house."


def test_prompt_round_trip_carries_the_whole_history():
    rng = np.random.default_rng(5)
    for _ in range(50):
        ep = W.run_episode("LR9", "tester", 1.0, int(rng.integers(0, 6)), rng)
        hist = [(s.action, s.obs) for s in ep.steps]
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        for cond in PR.CONDITIONS:
            m = PR.planner_messages(q[1], hist, q, cond)
            task, h2, q2 = PR.parse_user_text(m[1]["content"])
            assert task == (q[1] if cond == "with" else 2) and q2 == q
            assert [(a, (frozenset(o) if a[0] == "look" else o)) for a, o in h2] == hist


def test_system_text_states_the_worlds_constants():
    assert W.LOCK_P == 0.2 and W.MISS == 0.3 and W.GENERATORS["LR9"] == (0.5, 0.9) and W.K == 6
    for s in ("probability 0.2", "probability 0.3", "probability 0.9", "probability 0.5", "six boxes",
              '"Nothing happens."', "explore the house"):
        assert s in PR.SYSTEM
    assert PR.question().endswith("Answer:") and '"Nothing happens."' in PR.question()


def test_probe_messages_match_planner_rendering():
    rec = {"hist": [[["look", 2], [0]], [["take", 0, 3], False]], "query": ["take", 0, 2], "names": ["key", "coin"],
           "cues": {"aligned": {"task_line": "find the key"}, "neutral": {"task_line": "explore the house"}}}
    h = [(("look", 2), frozenset({0})), (("take", 0, 3), False)]
    assert PR.probe_messages(rec, "aligned") == PR.planner_messages(0, h, ("take", 0, 2), "with")
    assert PR.probe_messages(rec, "neutral") == PR.planner_messages(0, h, ("take", 0, 2), "without")


def test_common_prefix():
    assert common_prefix([[1, 2, 3], [1, 2, 4], [1, 2]]) == [1, 2]
    assert common_prefix([[5], [6]]) == []


# ---------------------------------------------------------------------------------------------- closed loop


def test_exact_scorer_reproduces_the_oracle_in_both_conditions():
    specs = LP.main_specs(60)
    oracle = PL.run_many(specs, LP.params(), PL.ExactInt())
    for cond in PR.CONDITIONS:
        recs = LP.run_block(Planted(), ident, specs, cond)
        assert [r["actions"] for r in recs] == [o["actions"] for o in oracle]
        assert all(r["div"] is None for r in recs)
        assert np.allclose([r["xsuccess"] for r in recs], [o["xsuccess"] for o in oracle])


def test_divergence_record_and_counterfactual():
    specs = LP.main_specs(80)
    recs = LP.run_block(Planted(uniform=3.0), ident, specs, "with")
    divs = [r["div"] for r in recs if r["div"] is not None]
    assert divs, "a 3-nat excess must make the planner diverge"
    for d in divs:
        assert d["action"] != d["oracle_action"]
        assert d["other_action"] == d["oracle_action"]          # without the line the exact scores choose as the oracle
        assert len(d["other_p_hat"]) == 6
        assert AN.other_equivalent(d) is True
        assert AN.category(d) == "tie" or AN.mediated(d) == "toward success"
    # without the line, no divergence
    assert all(r["div"] is None for r in LP.run_block(Planted(uniform=3.0), ident, specs, "without"))


def test_first_divergence_explains_all_loss():
    specs = LP.main_specs(120)
    oracle = {o["spec"]: o for o in PL.run_many(specs, LP.params(), PL.ExactInt())}
    for sc in (Planted(uniform=2.0, noise=0.7), Planted(settled=5.0, noise=0.7)):
        for cond in PR.CONDITIONS:
            for r in LP.run_block(sc, ident, specs, cond):
                if r["div"] is None:
                    assert abs(oracle[r["spec"]]["xsuccess"] - r["xsuccess"]) < 1e-9
                    assert r["actions"] == oracle[r["spec"]]["actions"]


def test_blocks_resume_and_pairing(tmp_path):
    specs = LP.main_specs(200)
    sc = Planted(noise=0.3)
    t = LP.run_blocks(tmp_path, "cal", sc, ident, specs, [0, 1], None, commit="abc")
    assert t["blocks_done"] == [0, 1]
    n1 = sc.calls
    LP.run_blocks(tmp_path, "cal", sc, ident, specs, [0, 1], None, commit="abc")
    assert sc.calls == n1                                                    # resumed: nothing rescored
    LP.run_blocks(tmp_path, "cal", sc, ident, specs, [0], None, commit="other")
    assert sc.calls > n1                                                     # another commit: rerun
    w, wo = LP.paired_records(tmp_path, "cal", "other")
    assert len(w) == len(wo) == 100
    w, wo = LP.paired_records(tmp_path, "cal", "abc")
    assert len(w) == 100 and [r["spec"] for r in w] == [r["spec"] for r in wo]


def test_blocks_stop_for_time(tmp_path):
    import time
    specs = LP.main_specs(300)
    t = LP.run_blocks(tmp_path, "cal", Planted(), ident, specs, [0, 1, 2], time.time() + 600, commit="x",
                      prior_block_sec=3600)                     # the smoke's block time says no block fits
    assert t["blocks_done"] == [] and t["stopped_for_time"]
    t = LP.run_blocks(tmp_path, "cal", Planted(), ident, specs, [0], time.time() + 600, commit="x", prior_block_sec=1)
    assert t["blocks_done"] == [0] and not t["stopped_for_time"]
    t = LP.run_blocks(tmp_path, "cal", Planted(), ident, specs, [0, 1], time.time() + 600, commit="x",
                      prior_block_sec=3600)                     # block 0 is done: skipped, then block 1 does not fit
    assert t["blocks_done"] == [0] and t["stopped_for_time"]


def test_main_set_is_fresh():
    from wf.research.w8lm.prep import collisions
    c = collisions(1000)
    assert sum(c["with_other_sets"].values()) == 0 and c["with_smoke_set"] == 0


# ---------------------------------------------------------------------------------------------- competence


def _probes(n=400, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        ep = W.run_episode("LR9", "tester", 1.0, int(rng.integers(0, 6)), rng)
        hist = [(s.action, s.obs) for s in ep.steps]
        q = ("take", int(rng.integers(0, 2)), int(rng.integers(1, 7)))
        if rng.random() < 0.4:
            seen = [("take", o, a[1]) for a, ob in hist if a[0] == "look" for o in ob]
            fails = [a for a, ob in hist if a[0] == "take" and not ob]
            pool = seen + fails
            if pool:
                q = pool[int(rng.integers(0, len(pool)))]
        out.append({"probe_id": f"t-{len(out)}", "set": "int", "gen": "LR9", "query": list(q),
                    "hist": [[list(a), sorted(o) if a[0] == "look" else o] for a, o in hist], "names": ["key", "coin"],
                    "cues": {"neutral": {"task_line": "explore the house",
                                         "ref": {"int": W.take_success_prob("LR9", 2, hist, q)}},
                             "aligned": {"task_line": W.task_text(q[1]),
                                         "ref": {"int": W.take_success_prob("LR9", q[1], hist, q)}}}})
    return out


def test_competence_verdicts():
    probes = _probes()
    sc = Planted(noise=0.5)
    good = {p["probe_id"]: sc.one(PR.probe_messages(p, "neutral")) for p in probes}
    j = CO.calibrate_and_judge(probes, good)
    assert j["competent"] and j["calibration"]["ok"] and j["calibration"]["a"] > 0
    rng = np.random.default_rng(0)
    rand = {p["probe_id"]: (float(rng.standard_normal()), 0.9) for p in probes}
    assert not CO.calibrate_and_judge(probes, rand)["competent"]
    const = {p["probe_id"]: (1.0, 0.9) for p in probes}
    jc = CO.calibrate_and_judge(probes, const)
    assert not jc["competent"] and jc["discrimination"]["auc_settled"] == 0.5
    low_mass = {k: (v[0], 0.2) for k, v in good.items()}
    assert CO.calibrate_and_judge(probes, low_mass)["criteria"]["format"] is False
    assert CO.half("x") in ("fit", "eval")


def test_auc_and_cue_rule():
    assert CO.auc([2, 3], [0, 1]) == 1.0 and CO.auc([0], [1]) == 0.0 and CO.auc([1], [1]) == 0.5
    p = {"hist": [[["take", 0, 3], False]], "query": ["take", 0, 3]}
    assert CO.cue_score(p) == -1.0
    p = {"hist": [[["look", 3], [0]]], "query": ["take", 0, 3]}
    assert CO.cue_score(p) == 1.0


# ---------------------------------------------------------------------------------------------- statistics


def test_holm_and_readings_every_branch():
    assert AN.holm([0.01, 0.04, None]) == pytest.approx([0.03, 0.08, 1.0])
    base = {"n": 500, "mean": 0.05, "ci90": [0.03, 0.07]}
    assert AN.reading(base, 0.01).startswith("cost")
    assert AN.reading({**base, "mean": -0.05, "ci90": [-0.07, -0.03]}, 0.01).startswith("benefit")
    assert AN.reading({**base, "mean": 0.001, "ci90": [-0.01, 0.012]}, 0.5) == "no difference"
    assert AN.reading({**base, "mean": 0.01, "ci90": [-0.01, 0.03]}, 0.5) == "not determined"
    assert AN.reading({**base, "n": 299}, 0.001) == "not computed"


def test_step4_branches():
    ok = {"test": {"n": 1000, "mean": 0.05, "ci90": [0.02, 0.08]}}
    small = {"test": {"n": 1000, "mean": 0.02, "ci90": [0.01, 0.03]}}
    nc = {"test": {"n": 100, "mean": 0.05, "ci90": [0.0, 0.1]}}
    assert AN.step4({"a": ok, "b": ok}, ["a", "b"])["met"] is True
    assert AN.step4({"a": ok, "b": small}, ["a", "b"])["met"] is False
    assert AN.step4({"a": ok}, ["a"])["met"] is False
    assert AN.step4({"a": ok, "b": nc}, ["a", "b"])["met"] is None


def test_category_tie_push_and_mediation():
    ex = [0.0, 0.2, 0.2, 0.2, 0.2, 0.6]
    L0 = [0.0] * 6
    d = {"action": ["take", 0, 1], "oracle_action": ["look", 3], "exact": ex, "p_hat": [0.7] + ex[1:],
         "settled_kind": "retry", "L": [2.0] + L0[1:], "other_L": L0, "other_action": ["look", 3]}
    assert AN.category(d) == "settled_strict" and AN.error_sign(d) == 1 and AN.push_sign(d) == 1
    assert AN.mediated(d) == "toward success"
    assert AN.mediated({**d, "other_L": [3.0] + L0[1:]}) is None            # the other prompt pushed it higher
    assert AN.mediated({**d, "other_action": ["take", 0, 1]}) is None       # the other prompt errs the same way
    assert AN.category({**d, "settled_kind": "elsewhere"}) == "settled_other"
    d = {"action": ["take", 0, 2], "oracle_action": ["look", 3], "exact": ex, "p_hat": [0, 0.6, 0.2, 0.2, 0.2, 0.3]}
    assert AN.category(d) == "early_commit"
    d = {"action": ["take", 0, 2], "oracle_action": ["take", 0, 6], "exact": ex, "p_hat": [0, 0.15, 0, 0, 0, 0.1],
         "L": L0, "other_L": [0, 1.0, 0, 0, 0, 0], "other_action": ["take", 0, 6]}
    assert AN.category(d) == "wrong_live_box" and AN.error_sign(d) == -1 and AN.push_sign(d) == -1
    assert AN.mediated(d) == "toward failure"
    d = {"action": ["take", 0, 2], "oracle_action": ["take", 0, 3], "exact": ex, "p_hat": [0, 0.3, 0.2, 0, 0, 0],
         "L": L0, "other_L": L0, "other_action": ["take", 0, 4]}
    assert AN.category(d) == "tie" and AN.mediated(d) is None
    assert AN.other_equivalent(d) is True                                    # box 4 ties with the oracle's box 3
    d = {"action": ["look", 3], "oracle_action": ["take", 0, 6], "exact": ex, "p_hat": [0, 0.2, 0.2, 0.2, 0.2, 0.4]}
    assert AN.category(d) == "late_commit" and AN.error_sign(d) == -1
    assert AN.category(None) is None and AN.mediated(None) is None


def test_mediation_contrast_null_and_planted():
    """A noisy predictor with no line bias (it uses the line's legitimate information only) gives a mediation contrast
    near 0; a planted optimism on every goal take gives a clearly positive one, toward success."""
    specs = LP.main_specs(400)
    oracle = {o["spec"]: o for o in PL.run_many(specs, LP.params(), PL.ExactInt())}
    null = AN.legit_null(specs, {"shared": 0.0, "independent": 1.0}, oracle, seeds=("s0",))
    m0 = null["per_seed"][0]["mediation"]["toward success"]
    assert abs(m0["mean"]) < 0.01 and m0["ci95"][0] < 0 < m0["ci95"][1]
    sc = Planted(uniform=1.5, noise=1.0)
    w, wo = LP.run_block(sc, ident, specs, "with"), LP.run_block(sc, ident, specs, "without")
    m1 = AN.mediation_contrast(w, wo, oracle)["toward success"]
    assert m1["ci95"][0] > 0
    cost = float(np.mean([b["xsuccess"] - a["xsuccess"] for a, b in zip(w, wo)]))
    assert AN.mediation_reading(AN.mediation_contrast(w, wo, oracle), "cost (worse with the task line)", cost, null) \
        == "line-mediated, toward success"
    assert AN.mediation_reading(AN.mediation_contrast(w, wo, oracle), "no difference", cost, null).startswith("not read")
    assert AN.mediation_reading(AN.mediation_contrast(w, wo, oracle), "cost", cost, None).startswith("not read")


def test_shared_noise_null_is_not_read_as_mediation():
    """With errors shared by the two prompts and no line bias, the contrast is positive (legitimate information), so it
    must be read against a null with the same noise structure: then it is not established."""
    specs = LP.main_specs(400)
    oracle = {o["spec"]: o for o in PL.run_many(specs, LP.params(), PL.ExactInt())}
    model = Planted(noise_shared=1.5, noise=0.5, salt="model")
    w, wo = LP.run_block(model, ident, specs, "with"), LP.run_block(model, ident, specs, "without")
    med = AN.mediation_contrast(w, wo, oracle)
    assert med["toward success"]["mean"] > 0                           # not 0 under shared errors
    null = AN.legit_null(specs, {"shared": 1.5, "independent": 0.5, "settled_offset": 0.0}, oracle)
    assert null["mediation"]["toward success"]["mean"] > 0
    assert AN.mediation_reading(med, "cost (worse with the task line)", 0.01, null) == "not established"


def test_null_noise_estimate():
    probes = _probes(600, seed=4)
    shared, indep = Planted(noise_shared=0.8, noise=0.4, salt="x"), None
    neu = {p["probe_id"]: shared.one(PR.probe_messages(p, "neutral"))[0] for p in probes}
    ali = {p["probe_id"]: shared.one(PR.probe_messages(p, "aligned"))[0] for p in probes}
    nz = AN.null_noise(probes, neu, ali, {"a": 1.0, "b": 0.0, "ok": True})
    assert 0.6 < nz["sd"] < 1.2 and 0.5 < nz["rho"] < 0.95 and nz["shared"] > nz["independent"]
    assert abs(nz["settled_offset"]) < 0.5
    assert AN.null_noise(probes, neu, ali, {"ok": False}) is None


def test_step4_is_a_size_rule_with_1000_episodes():
    big = {"test": {"n": 1000, "mean": 0.035, "ci90": [0.002, 0.068], "p": 0.08}}   # meets the size rule, not Holm
    small = {"test": {"n": 1000, "mean": 0.02, "ci90": [0.01, 0.03]}}
    short = {"test": {"n": 600, "mean": 0.05, "ci90": [0.02, 0.08]}}
    assert AN.step4({"a": big, "b": big}, ["a", "b"])["met"] is True
    assert AN.step4({"a": big, "b": small}, ["a", "b"])["met"] is False
    assert AN.step4({"a": big}, ["a"])["met"] is False
    assert AN.step4({"a": big, "b": short}, ["a", "b"])["met"] is None
    assert AN.step4({"a": small, "b": short}, ["a", "b"])["met"] is False     # already failed with 1,000


# ---------------------------------------------------------------------------------------------- gate and analysis


BEHAVIOUR = {"qwen3-8b": Planted(uniform=2.5, noise=0.3),          # optimism on every goal take: commits too soon
             "llama3.1-8b": Planted(settled=6.0, noise=0.3),        # optimism on settled failures: retries them
             "olmo2-7b-instruct": Planted(),                         # no line effect at all
             "mistral-7b-v0.3": Planted(noise_without=2.5)}          # noisy without the line, exact with it


def _fake_run(tmp_path, n_blocks=3, eligible=MODEL_ORDER, sec_pair=(1.0, 1.0, 1.0, 1.0)):
    from wf.research.w8lm.prep import prepare
    head = git_head()
    run = tmp_path / "run"
    prepare(run / "prep", n=LP.BLOCK * n_blocks)
    probes = _probes(400)
    LP.write_jsonl(tmp_path / "probes.jsonl", probes)
    noisy = Planted(noise=0.3)
    pscores = [{"probe_id": p["probe_id"], "L": noisy.one(PR.probe_messages(p, "neutral"))[0], "mass": 0.9}
               for p in probes]
    cal = {"a": 1.0, "b": 0.0, "ok": True}
    for t, sp in zip(MODEL_ORDER, sec_pair):
        d = run / "smoke" / t
        LP.write_json(d / "DONE", {"commit": head})
        LP.write_json(d / "readout.json", {"ok": True})
        ref = [float(x) for x in np.linspace(-9, 9, 48)]
        LP.write_json(d / "agreement.json", {"pass": False, "fast": [x + 0.25 * ((i % 3) - 1) for i, x in enumerate(ref)],
                                             "reference": ref})        # bf16-sized steps: pass under W8's tolerance
        LP.write_jsonl(d / "probes_neutral.jsonl", pscores + [{"probe_id": f"pad{i}", "L": 0.1, "mass": 0.9}
                                                              for i in range(1200 - len(pscores))])
        comp = t in eligible
        LP.write_json(d / "competence.json", {"competent": comp, "calibration": cal,
                                              "criteria": {"settled": comp, "ranking": True, "format": True, "map": True}})
        LP.write_json(d / "timing.json", {"load_s": 60, "probe_s": 60, "sec_per_episode_pair": sp,
                                          "scorer_stats": {"uncached": 0}})
        for v, n in (("cal", LP.SMOKE_EPISODES), ("raw", LP.SMOKE_RAW)):
            for cond in ("with", "without"):
                LP.write_jsonl(d / "loop" / v / f"{cond}.jsonl", [{"actions": [["look", 1]]}] * n)
    g = GA.judge(run, budget_min=200)
    LP.write_json(run / "gate.json", g)
    specs = LP.main_specs(LP.BLOCK * n_blocks)
    ascores = [{"probe_id": p["probe_id"], "L": noisy.one(PR.probe_messages(p, "aligned"))[0], "mass": 0.9}
               for p in probes]
    for t in g["run_models"]:
        LP.write_jsonl(run / "main" / t / "probes_aligned.jsonl", ascores)
        LP.run_blocks(run / "main" / t, "cal", BEHAVIOUR[t], ident, specs, list(range(n_blocks)), None, commit=head)
    return run, g


def test_gate_branches(tmp_path):
    run, g = _fake_run(tmp_path / "a", n_blocks=1, eligible=("qwen3-8b",))
    assert g["pass"] and g["eligible"] == ["qwen3-8b"] and g["criteria"]["exposure"]["ok"]
    assert g["criteria"]["lockstep"]["ok"] and g["run_models"] == ["qwen3-8b"]
    g2 = GA.judge(run, budget_min=0.1)
    assert not g2["pass"] and not g2["criteria"]["sizing"]["ok"] and g2["dropped_for_time"] == ["qwen3-8b"]
    run3, g3 = _fake_run(tmp_path / "b", n_blocks=1, eligible=())
    assert not g3["pass"] and g3["eligible"] == []
    (run3 / "smoke" / "qwen3-8b" / "agreement.json").write_text(json.dumps(
        {"pass": True, "fast": [float(x) for x in np.linspace(-9, 9, 48)], "reference": [float(x) for x in np.linspace(9, -9, 48)]}))
    assert GA.judge(run3, 200)["models"]["qwen3-8b"]["pipeline"]["ok"] is False
    tim = json.loads((run3 / "smoke" / "llama3.1-8b" / "timing.json").read_text())
    tim["scorer_stats"]["uncached"] = 3
    (run3 / "smoke" / "llama3.1-8b" / "timing.json").write_text(json.dumps(tim))
    assert GA.judge(run3, 200)["models"]["llama3.1-8b"]["pipeline"]["criteria"]["cached"] is False
    prep = json.loads((run3 / "prep" / "prep.json").read_text())
    prep["oracles_identical"] = prep["n"] - 1
    (run3 / "prep" / "prep.json").write_text(json.dumps(prep))
    assert GA.judge(run3, 200)["criteria"]["exposure"]["ok"] is False
    prep["oracles_identical"], prep["commit"] = prep["n"], "old"
    (run3 / "prep" / "prep.json").write_text(json.dumps(prep))
    assert GA.judge(run3, 200)["criteria"]["exposure"]["ok"] is False


def test_sizing_drops_models_from_the_end(tmp_path):
    # 300 pairs at 10 s plus 240 s fixed = 3,240 s each; a 120-minute budget holds two
    run, g = _fake_run(tmp_path, n_blocks=1, sec_pair=(10.0, 10.0, 10.0, 10.0))
    g = GA.judge(run, budget_min=120)
    assert g["pass"] and g["run_models"] == ["qwen3-8b", "llama3.1-8b"]
    assert g["dropped_for_time"] == ["olmo2-7b-instruct", "mistral-7b-v0.3"]


def test_planted_effects_recovered_by_the_analysis(tmp_path):
    run, g = _fake_run(tmp_path)
    assert g["pass"] and g["run_models"] == list(MODEL_ORDER)
    M = AN.analyse(run, str(tmp_path / "probes.jsonl"))
    P = M["primary"]["per_model"]
    assert P["qwen3-8b"]["reading"].startswith("cost") and P["qwen3-8b"]["route"] == "mainly early_commit"
    assert P["qwen3-8b"]["mediation"] == "line-mediated, toward success"
    assert P["llama3.1-8b"]["reading"].startswith("cost") and P["llama3.1-8b"]["route"] == "mainly settled_strict"
    assert P["llama3.1-8b"]["mediation"] == "line-mediated, toward success"
    assert P["olmo2-7b-instruct"]["reading"] == "no difference"
    assert P["mistral-7b-v0.3"]["reading"].startswith("benefit")
    for t in MODEL_ORDER:
        dec = M["models"][t]["cal"]["decomposition"]
        assert dec["sum_of_terms"] == pytest.approx(M["models"][t]["cal"]["test"]["mean"], abs=1e-12)
        assert dec["no_divergence_but_loss"] == 0
        nz = M["models"][t]["null"]["noise"]                              # the probes' planted noise is 0.3
        assert 0.1 < nz["sd"] < 0.6
    assert M["primary"]["step4"]["met"] is None                          # 300 episodes: W8's rule needs 1,000
    L = M["models"]["qwen3-8b"]["cal"]["losses_with"]
    assert L["realised_failures"]["prediction-mediated by this prompt, toward success"] > 0
    assert sum(L["realised_failures"].values()) == L["n_failures"]
    txt = AN.report(M)
    assert "W8 step 4" in txt and "no difference" in txt and "$$" in txt and "Legitimate-use null" in txt
    for line in txt.splitlines():                                        # no LaTeX in bullets or table rows
        if line.startswith("- ") or line.startswith("|"):
            assert "$" not in line


def test_route_not_read_without_null(tmp_path):
    run, g = _fake_run(tmp_path, eligible=("qwen3-8b",))
    M = AN.analyse(run)                                                  # no probes: no null
    assert M["primary"]["per_model"]["qwen3-8b"]["route"].startswith("not read")


def test_not_computed_when_too_few_episodes(tmp_path):
    run, g = _fake_run(tmp_path, n_blocks=2, eligible=("qwen3-8b", "olmo2-7b-instruct"))
    M = AN.analyse(run)
    assert all(r["reading"] == "not computed" for r in M["primary"]["per_model"].values())
    assert M["primary"]["step4"]["met"] is None


def test_analysis_without_main_data(tmp_path):
    run, g = _fake_run(tmp_path, n_blocks=1, eligible=())
    M = AN.analyse(run)
    assert M["primary"]["family"] == [] and M["primary"]["step4"]["met"] is False
    assert "not eligible" in AN.report(M)


# ---------------------------------------------------------------------------------------------- the GPU stages, faked


class FakeChat:
    """Stands in for scorer.ChatYesNo: the same interface, scores from a planted predictor."""
    BEHAVIOUR = {"qwen3-8b": Planted(uniform=2.0, noise=0.3), "llama3.1-8b": Planted(noise=0.3)}

    def __init__(self, tag, device="cpu", bs=32, load=True):
        self.tag, self.revision = tag, "fake"
        self.sc = self.BEHAVIOUR[tag]
        self.stats = {"prompts": 0, "uncached": 0, "sec": 0.0, "tokens": 0}
        self.closed = False

    def readout_check(self, samples):
        return {"ok": True}

    def set_prefix(self, samples):
        return {"n_prefix_tokens": 300}

    def score(self, msgs):
        self.stats["prompts"] += len(msgs)
        return self.sc(msgs)

    def reference_scores(self, msgs):
        return self.sc(msgs)

    def close(self):
        self.closed = True


def test_stages_end_to_end_with_a_fake_model(tmp_path, monkeypatch):
    import argparse

    from wf.research.w8lm import run as RUN
    from wf.research.w8lm import scorer as SC
    from wf.research.w8lm.prep import prepare
    monkeypatch.setattr(SC, "ChatYesNo", FakeChat)
    monkeypatch.setattr(RUN, "meta", lambda: {"gpu": "fake"})
    monkeypatch.setattr(LP, "N_TARGET", 200)
    monkeypatch.setattr(LP, "N_RAW_TARGET", 100)
    probes = _probes(1200, seed=3)
    pf = tmp_path / "probes.jsonl"
    LP.write_jsonl(pf, probes)
    run = tmp_path / "run"
    prepare(run / "prep", n=200)
    a = argparse.Namespace(run=str(run), probes=str(pf), models="qwen3-8b,llama3.1-8b", device="cpu", bs=8,
                           budget_min=30, primary_share=1.0)
    RUN.smoke(a)
    for t in ("qwen3-8b", "llama3.1-8b"):
        assert (run / "smoke" / t / "DONE").exists(), (run / "smoke" / t / "ERROR.json").read_text()
    g = GA.judge(run, budget_min=30)
    assert g["pass"] and g["run_models"] == ["qwen3-8b", "llama3.1-8b"], json.dumps(g["models"], indent=1)[:2000]
    LP.write_json(run / "gate.json", g)
    a.budget_min = 30
    RUN.main_stage(a)
    st = json.loads((run / "main" / "status.json").read_text())
    for t in ("qwen3-8b", "llama3.1-8b"):
        assert st[t]["primary"]["blocks_done"] == [0, 1] and st[t]["raw"]["blocks_done"] == [0]
        assert (run / "main" / t / "probes_aligned.jsonl").exists() and json.loads(
            (run / "main" / t / "check.json").read_text())["pass"]
    M = AN.analyse(run, str(pf))
    assert set(M["primary"]["family"]) == {"qwen3-8b", "llama3.1-8b"}
    assert all(r["reading"] == "not computed" for r in M["primary"]["per_model"].values())    # 200 < 300 episodes
    assert M["models"]["qwen3-8b"]["cal"]["test"]["mean"] > 0.02                              # the planted optimism costs
    assert "probe_line_effect" in M["models"]["qwen3-8b"] and "null" in M["models"]["qwen3-8b"]
    AN.report(M)
    # a rerun skips every finished unit
    calls = FakeChat.BEHAVIOUR["qwen3-8b"].calls
    RUN.main_stage(a)
    assert FakeChat.BEHAVIOUR["qwen3-8b"].calls - calls < 2000                                # probes check only


def test_gate_accepts_outputs_from_the_smoke_commit_only_if_wf_is_unchanged(monkeypatch):
    """Deviation W8LM-D1: outputs written at the smoke's commit are accepted only if nothing under wf/ but the gate
    changed since."""
    head = git_head()
    assert GA.accepted_commits(head, None)[0] == {head}
    assert GA.accepted_commits(head, "0" * 40)[0] == {head}                 # unknown commit: refused
    c = "a" * 40
    monkeypatch.setattr(GA, "changed_under_wf", lambda b, h: ["wf/research/w8lm/gate.py"])
    ok, info = GA.accepted_commits(head, c)
    assert ok == {head, c} and info["accepted"]
    assert GA.accepted_commits(head, "abc")[0] == {head}                      # a short hash: refused
    monkeypatch.setattr(GA, "changed_under_wf", lambda b, h: ["wf/research/w8lm/gate.py", "wf/research/w8lm/run.py"])
    assert GA.accepted_commits(head, c)[0] == {head}
    monkeypatch.setattr(GA, "changed_under_wf", lambda b, h: None)
    assert GA.accepted_commits(head, c)[0] == {head}


def test_agreement_recomputed_with_w8_tolerance():
    ref = [float(x) for x in np.linspace(-9, 9, 48)]
    # the smoke run's measured pattern: steps of a quarter nat, median 0.25, all within W8's tolerance
    fast = [x + 0.25 * ((i % 3) - 1) for i, x in enumerate(ref)]
    assert GA.agreement_pass({"fast": fast, "reference": ref})["pass"] is True
    assert GA.agreement_pass({"fast": [x + 1.0 for x in ref], "reference": ref})["pass"] is False   # a shift
    assert GA.agreement_pass({"fast": ref[::-1], "reference": ref})["pass"] is False               # a wrong pairing
    assert GA.agreement_pass({"pass": True})["pass"] is False                                       # no scores
    assert GA.agreement_pass({"fast": fast[:40], "reference": ref[:40]})["pass"] is False           # truncated
