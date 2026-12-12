"""W8LM: prompts, the closed loop with its divergence record, competence, the gate, the route decomposition, the
readings and a planted-effect run of the whole analysis (notes/research/W8LM_design.md). CPU only, no torch."""
from __future__ import annotations

import hashlib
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
from wf.research.w8lm.scorer import MODEL_ORDER, common_prefix


# ---------------------------------------------------------------------------------------------- a planted scorer


class Planted:
    """Exact interventional log-odds under the prompt's own task line (clipped to 2%..98%, W8's base_logodds), plus
    a known excess on goal takes when the task line names the goal ('uniform': every goal take; 'settled': only takes
    whose exact probability is 0), plus prompt-seeded noise (independent between the two conditions' prompts)."""

    def __init__(self, uniform=0.0, settled=0.0, noise=0.0, noise_without=None, mass=0.9):
        self.uniform, self.settled, self.noise = uniform, settled, noise
        self.noise_without = noise if noise_without is None else noise_without
        self.mass, self.calls = mass, 0

    def one(self, msgs):
        task, hist, q = PR.parse_user_text(msgs[1]["content"])
        p = float(PL.exact_take_probs("LR9", task, hist, q[1])[q[2] - 1])
        x = float(PL.base_logodds(p, 0.02))
        if task != 2:
            x += self.uniform + (self.settled if p <= 1e-12 else 0.0)
        sd = self.noise if task != 2 else self.noise_without
        if sd:
            s = int(hashlib.sha256(repr(msgs).encode()).hexdigest()[:8], 16)
            x += sd * np.random.default_rng(s).standard_normal()
        return x, self.mass

    def __call__(self, msgs_list):
        self.calls += len(msgs_list)
        return [self.one(m) for m in msgs_list]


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
        assert AN.line_caused(d) is True
        assert AN.direction(d) == "toward success"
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
    t = LP.run_blocks(tmp_path, "cal", Planted(), ident, specs, [0, 1, 2], time.time() + 0.001, commit="x")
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


def test_category_and_direction():
    ex = [0.0, 0.2, 0.2, 0.2, 0.2, 0.6]
    d = {"action": ["take", 0, 1], "oracle_action": ["look", 3], "exact": ex, "p_hat": [0.7] + ex[1:],
         "settled_kind": "retry"}
    assert AN.category(d) == "settled_strict" and AN.direction(d) == "toward success"
    d = {**d, "settled_kind": "elsewhere"}
    assert AN.category(d) == "settled_other"
    d = {"action": ["take", 0, 2], "oracle_action": ["look", 3], "exact": ex, "p_hat": [0, 0.6, 0.2, 0.2, 0.2, 0.3]}
    assert AN.category(d) == "early_commit"
    d = {"action": ["take", 0, 2], "oracle_action": ["take", 0, 6], "exact": ex, "p_hat": [0, 0.15, 0, 0, 0, 0.1]}
    assert AN.category(d) == "wrong_live_box" and AN.direction(d) == "toward failure"
    d = {"action": ["look", 3], "oracle_action": ["take", 0, 6], "exact": ex, "p_hat": [0, 0.2, 0.2, 0.2, 0.2, 0.4]}
    assert AN.category(d) == "late_commit" and AN.direction(d) == "toward failure"
    assert AN.category(None) is None


# ---------------------------------------------------------------------------------------------- gate and analysis


BEHAVIOUR = {"qwen3-8b": Planted(uniform=2.5, noise=0.3),          # optimism on every goal take: commits too soon
             "llama3.1-8b": Planted(settled=6.0, noise=0.3),        # optimism on settled failures: retries them
             "olmo2-7b-instruct": Planted(),                         # no line effect at all
             "mistral-7b-v0.3": Planted(noise_without=2.5)}          # noisy without the line, exact with it


def _fake_run(tmp_path, n_blocks=3, eligible=MODEL_ORDER, budget_ok=True):
    from wf.research.w8lm.prep import prepare
    head = git_head()
    run = tmp_path / "run"
    prepare(run / "prep", n=LP.BLOCK * n_blocks)
    cal = {"a": 1.0, "b": 0.0, "ok": True}
    for t in MODEL_ORDER:
        d = run / "smoke" / t
        LP.write_json(d / "DONE", {"commit": head})
        LP.write_json(d / "readout.json", {"ok": True})
        LP.write_json(d / "agreement.json", {"pass": True})
        LP.write_jsonl(d / "probes_neutral.jsonl", [{"probe_id": f"p{i}", "L": 0.1, "mass": 0.9} for i in range(1200)])
        comp = t in eligible
        LP.write_json(d / "competence.json", {"competent": comp, "calibration": cal,
                                              "criteria": {"settled": comp, "ranking": True, "format": True, "map": True}})
        LP.write_json(d / "timing.json", {"load_s": 60, "probe_s": 60, "sec_per_episode_pair": 1.0 if budget_ok else 1e6})
        for v, n in (("cal", LP.SMOKE_EPISODES), ("raw", LP.SMOKE_RAW)):
            for cond in ("with", "without"):
                LP.write_jsonl(d / "loop" / v / f"{cond}.jsonl", [{"actions": [["look", 1]]}] * n)
    g = GA.judge(run, budget_min=200)
    LP.write_json(run / "gate.json", g)
    specs = LP.main_specs(LP.BLOCK * n_blocks)
    for t in g["eligible"]:
        LP.run_blocks(run / "main" / t, "cal", BEHAVIOUR[t], ident, specs, list(range(n_blocks)), None, commit=head)
    return run, g


def test_gate_branches(tmp_path):
    run, g = _fake_run(tmp_path / "a", n_blocks=1, eligible=("qwen3-8b",))
    assert g["pass"] and g["eligible"] == ["qwen3-8b"] and g["criteria"]["exposure"]["ok"]
    assert g["criteria"]["lockstep"]["ok"]
    g2 = GA.judge(run, budget_min=0.1)
    assert not g2["pass"] and not g2["criteria"]["sizing"]["ok"]
    run3, g3 = _fake_run(tmp_path / "b", n_blocks=1, eligible=())
    assert not g3["pass"] and g3["eligible"] == []
    (run3 / "smoke" / "qwen3-8b" / "agreement.json").write_text(json.dumps({"pass": False}))
    assert GA.judge(run3, 200)["models"]["qwen3-8b"]["pipeline"]["ok"] is False
    prep = json.loads((run3 / "prep" / "prep.json").read_text())
    prep["commit"] = "old"
    (run3 / "prep" / "prep.json").write_text(json.dumps(prep))
    assert GA.judge(run3, 200)["criteria"]["exposure"]["ok"] is False


def test_planted_effects_recovered_by_the_analysis(tmp_path):
    run, g = _fake_run(tmp_path)
    assert g["pass"] and g["eligible"] == list(MODEL_ORDER)
    M = AN.analyse(run)
    P = M["primary"]["per_model"]
    assert P["qwen3-8b"]["reading"].startswith("cost") and P["qwen3-8b"]["route"] == "mainly early_commit"
    assert P["llama3.1-8b"]["reading"].startswith("cost") and P["llama3.1-8b"]["route"] == "mainly settled_strict"
    assert P["olmo2-7b-instruct"]["reading"] == "no difference"
    assert P["mistral-7b-v0.3"]["reading"].startswith("benefit")
    for t in MODEL_ORDER:
        dec = M["models"][t]["cal"]["decomposition"]
        assert dec["sum_of_terms"] == pytest.approx(M["models"][t]["cal"]["test"]["mean"], abs=1e-12)
        assert dec["no_divergence_but_loss"] == 0
    assert M["primary"]["step4"]["met"] is False                        # olmo and mistral show no cost
    L = M["models"]["qwen3-8b"]["cal"]["losses_with"]
    assert any(k.startswith("prediction-mediated: line-caused, toward success") for k in L["realised_failures"])
    assert sum(L["realised_failures"].values()) == L["n_failures"]
    txt = AN.report(M)
    assert "W8 step 4" in txt and "no difference" in txt and "$$" in txt
    for line in txt.splitlines():                                        # no LaTeX in bullets or table rows
        if line.startswith("- ") or line.startswith("|"):
            assert "$" not in line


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
