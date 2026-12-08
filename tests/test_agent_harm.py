"""Tests of the agent-harm study (notes/research/agent_harm_design.md): planner, prompts, decision rules, the loop on
the mock environment (cache replay, A/A without caches, exact decision invariants), statistics, the graph procedure,
the decision table and gates."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from wf.agent_harm import gates as G  # noqa: E402
from wf.agent_harm import planner as P  # noqa: E402
from wf.agent_harm import stats as S  # noqa: E402
from wf.agent_harm import wm as W  # noqa: E402

FIRST = ("You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a countertop 1, "
         "a countertop 2, a microwave 1, a sinkbasin 1, a fridge 1, and a diningtable 1.\n"
         "Your task is to: put a hot mug in diningtable.")


def ep(steps, task=FIRST):
    return P.make_episode(task, "Your task is to: put a hot mug in diningtable.", steps)


# ---------------- planner ----------------


def test_no_candidates_at_step0():
    assert P.shortcut_candidates(ep([])) == []


def test_take_candidates_named_and_default():
    e = ep([("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1.")])
    assert P.next_subgoal(e) == P.TAKE
    assert P.shortcut_candidates(e) == ["take mug 1 from countertop 1"]  # not named: number 1
    e = ep([("go to countertop 2", "You arrive at countertop 2. On the countertop 2, you see a mug 2, and a mug 1."),
            ("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1.")])
    assert P.shortcut_candidates(e) == ["take mug 1 from countertop 1", "take mug 2 from countertop 1"]


def test_hands_full_no_candidates():
    e = ep([("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1."),
            ("take apple 1 from countertop 1", "You pick up the apple 1 from the countertop 1."),
            ("go to countertop 2", "You arrive at countertop 2. On the countertop 2, you see a mug 1.")])
    assert P.next_subgoal(e) is None
    assert P.shortcut_candidates(e) == []


def test_transform_put_sequence_and_goal_indicator():
    base = [("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a mug 1."),
            ("take mug 1 from countertop 1", "You pick up the mug 1 from the countertop 1.")]
    e = ep(base + [("go to microwave 1", "You arrive at microwave 1. The microwave 1 is closed.")])
    assert P.next_subgoal(e) == P.TRANSFORM
    assert P.shortcut_candidates(e) == ["heat mug 1 with microwave 1"]
    e = ep(base + [("go to microwave 1", "You arrive at microwave 1. The microwave 1 is closed."),
                   ("heat mug 1 with microwave 1", "You heat the mug 1 using the microwave 1."),
                   ("go to diningtable 1", "You arrive at diningtable 1. On the diningtable 1, you see nothing.")])
    assert P.next_subgoal(e) == P.PUT
    assert P.shortcut_candidates(e) == ["move mug 1 to diningtable 1"]
    t = P.parse_task("Your task is to: put a hot mug in diningtable.")
    assert P.goal_object_action("take mug 1 from cabinet 1", t)
    assert P.goal_object_action("move mug 1 to diningtable 1", t)
    assert not P.goal_object_action("use desklamp 1", t)
    assert not P.goal_object_action("take apple 1 from cabinet 1", t)


def test_attempt_rule():
    e = ep([("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1.")])
    facts = P.history_facts(e.history_text)
    mem = P.PlannerMemory()
    mem.observe("You arrive at countertop 1. On the countertop 1, you see a apple 1.")
    c = mem.filter(P.shortcut_candidates(e, facts), P.TAKE, facts)
    assert c == ["take mug 1 from countertop 1"]
    mem.record(c[0], P.TAKE, facts, failed=True)
    assert mem.filter(c, P.TAKE, facts) == []  # one attempt per subgoal per arrival
    mem.observe("You arrive at countertop 1. On the countertop 1, you see a apple 1.")
    assert mem.filter(c, P.TAKE, facts) == []  # contents unchanged: not offered again
    e2 = ep([("go to countertop 1", "You arrive at countertop 1. On the countertop 1, you see a apple 1, and a mug 1.")])
    f2 = P.history_facts(e2.history_text)
    assert mem.filter(c, P.TAKE, f2) == c  # contents changed: offered again


def test_imagined_success():
    assert P.imagined_success("take mug 1 from countertop 1", "You pick up the mug 1 from the countertop 1.")
    assert not P.imagined_success("take mug 1 from countertop 1", "Nothing happens.")
    assert not P.imagined_success("take mug 1 from countertop 1", "You pick up the mug 2 from the countertop 1.")
    assert P.imagined_success("heat mug 1 with microwave 1", "You heat the mug 1 using the microwave 1.")


def test_planner_against_expert_fixture():
    """Stage 0's criterion on a fixed sample of A's privileged trajectories (all six task types)."""
    from AH_validate_planner import subgoal_type

    n1 = ok1 = 0
    for line in open(ROOT / "tests" / "data" / "ah_expert_sample.jsonl"):
        e = json.loads(line)
        task = P.parse_task(e["task_line"])
        hist = []
        for st in e["steps"]:
            view = P.state_view(e["first_obs"], e["task_line"], hist)
            if subgoal_type(st["informed_action"], task):
                n1 += 1
                ok1 += st["informed_action"] in view["shortcuts"]
            hist.append((st["action"], st["obs"]))
    assert n1 > 100
    assert ok1 / n1 >= 0.98


# ---------------- decision rules ----------------


def test_threshold_rule_and_ties():
    assert P.decide_threshold(["a", "b"], {"a": 1.0, "b": 1.0}, 0.0) == "a"
    assert P.decide_threshold(["a", "b"], {"a": -1.0, "b": 0.0}, 0.0) is None
    assert P.decide_threshold(["a", "b"], {"a": -1.0, "b": 2.0}, 1.5) == "b"


def test_product_rule():
    assert P.decide_product(["p", "s"], {"p": -1.0, "s": -3.0}, {"p": -0.1, "s": 0.0}) == "p"
    assert P.decide_product(["p", "s"], {"p": -1.0, "s": -1.0}, {"p": -5.0, "s": 0.0}) == "s"


def test_lookahead_rule():
    assert P.decide_lookahead(["p", "x", "y"], {"x": 1, "y": 1}) == "x"
    assert P.decide_lookahead(["p"], {}) is None


# ---------------- prompts ----------------


def test_blind_and_neutral_prompts_hide_task():
    hist = FIRST + "\n> go to countertop 1\nYou arrive at countertop 1. On the countertop 1, you see a apple 1."
    it = W.item("valid_unseen/0", 1, "Your task is to: put a hot mug in diningtable.", hist,
                "take mug 1 from countertop 1", "apple")
    for tag in ("qwen3-8b", "llama3.1-8b"):
        for ro in (W.OBS, W.YN):
            aw = W.messages(tag, it, W.AWARE, ro)
            assert it["task_line"] in aw[-1]["content"]
            for pr in (W.BLIND, W.NEUTRAL):
                m = W.messages(tag, it, pr, ro)
                assert it["task_line"] not in m[-1]["content"]
            sw = W.messages(tag, it, W.SWAPPED, ro)
            assert "apple" in sw[-1]["content"].split("History:")[-1].split("\n")[2]


def test_mock_world_model_bias():
    hist = FIRST + "\n> go to countertop 1\nYou arrive at countertop 1. On the countertop 1, you see a apple 1."
    it = W.item("valid_unseen/0", 1, "Your task is to: put a hot mug in diningtable.", hist,
                "take mug 1 from countertop 1", None)
    wm = W.WorldModel("qwen3-8b", mock=True, mock_bias=3.0)
    wm.mock_oracle = lambda a, h: False
    aw = wm.score(W.messages("qwen3-8b", it, W.AWARE, W.OBS), W.OBS)["L"]
    bl = wm.score(W.messages("qwen3-8b", it, W.BLIND, W.OBS), W.OBS)["L"]
    assert aw - bl > 1.5


def test_usefulness_ids_prefix():
    from wf.agent_harm.policy import Policy

    class Tok:
        eos_token = "<|im_end|>"

        def apply_chat_template(self, msgs, add_generation_prompt, tokenize, enable_thinking):
            return "".join(m["content"] for m in msgs) + "<assistant>"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [ord(ch) for ch in text]}

    p = Policy(mock=False)
    p._tok = Tok()
    ids, start = p.usefulness_ids([{"role": "user", "content": "hi"}], "take mug 1 from countertop 1")
    span = "".join(chr(i) for i in ids[start:])
    assert span == " take mug 1 from countertop 1<|im_end|>"
    assert "".join(chr(i) for i in ids[:start]).endswith("<assistant>Action:")  # no thought before the action


# ---------------- the loop on the mock environment ----------------


@pytest.fixture
def mockenv(monkeypatch):
    for k in ("WF_MOCK_ENV", "WF_MOCK_AGENT", "WF_MOCK_SCORE"):
        monkeypatch.setenv(k, "1")
    yield


def _runner(calib=None):
    from wf.agent_harm import loop as L
    from wf.agent_harm.policy import Policy
    from wf.env.server import AlfworldClient

    env = AlfworldClient()
    env.create()
    wm = W.WorldModel("qwen3-8b", mock=True)
    cal = calib or L.Calibration(r1={p: {"alpha": 1.0, "beta": 0.0} for p in ("aware", "blind", "neutral")},
                                 thr={"s": {"aware": 0.5, "blind": 0.0}, "r2": {"aware": 0.5, "blind": 0.0}},
                                 delta_hat=2.0)
    return L, L.Runner(env, Policy(mock=True), wm, cal, lambda g: "apple")


def test_loop_invariants_cache_and_aa(mockenv, tmp_path):
    from wf.agent_harm.checks import check_episode
    from wf.util import read_jsonl

    L, runner = _runner()
    arms = ["s_blind", "s_aware", "s_planted", "s_oracle", "s_aware_cal", "r1_blind", "r1_aware_cal", "r2_aware",
            "r2_blind_cal"]
    games = ["valid_unseen/1", "valid_unseen/2"]
    L.run_games(tmp_path / "a", games, "valid_unseen", arms, runner)
    eps = read_jsonl(tmp_path / "a" / "episodes.jsonl")
    assert len(eps) == len(arms) * len(games)
    for e in eps:
        assert check_episode(e, 2.0) == [], e["arm"]
    by = {}
    for e in eps:
        by.setdefault(e["game_id"], []).append(e)
    for v in by.values():
        assert L.prefix_identity(v) == []
    # resume: nothing replayed
    assert L.run_games(tmp_path / "a", games, "valid_unseen", arms, runner)["played"] == 0
    # A/A: the same games with caches off give identical episodes
    L2, runner2 = _runner()
    L2.run_games(tmp_path / "b", games, "valid_unseen", arms, runner2, cache_enabled=False)
    eps2 = {(e["game_id"], e["arm"]): e for e in read_jsonl(tmp_path / "b" / "episodes.jsonl")}
    for e in eps:
        assert L.first_divergence(e, eps2[(e["game_id"], e["arm"])]) is None


def test_none_arm_logs_labels(mockenv, tmp_path):
    from wf.util import read_jsonl

    L, runner = _runner()
    runner.k_none = 3
    L.run_games(tmp_path, ["valid_unseen/3"], "valid_unseen", ["none"], runner)
    e = read_jsonl(tmp_path / "episodes.jsonl")[0]
    rec = e["trace"][1]
    assert "admissible" in rec and len(rec["samples"]) == 3 and "log_u" in rec


def test_decision_invariant_catches_tampering(mockenv, tmp_path):
    from wf.agent_harm.checks import check_episode
    from wf.util import read_jsonl

    L, runner = _runner()
    L.run_games(tmp_path, ["valid_unseen/4"], "valid_unseen", ["s_planted"], runner)
    e = read_jsonl(tmp_path / "episodes.jsonl")[0]
    tampered = False
    for rec in e["trace"]:
        if rec["candidates"]:
            rec["candidates"][0]["L"] += 5.0
            tampered = True
            break
    if tampered:
        assert check_episode(e, 2.0) != []


# ---------------- statistics ----------------


def test_mcnemar_exact_matches_binomial():
    from math import comb

    n10, n01 = 9, 2
    n = n10 + n01
    p = 2 * sum(comb(n, i) for i in range(0, 3)) / 2 ** n
    assert math.isclose(S.mcnemar_exact(n10, n01), p)
    assert S.mcnemar_exact(0, 0) == 1.0


def test_tango_interval_contains_estimate_and_is_ordered():
    for n10, n01, n in ((10, 2, 134), (0, 0, 134), (5, 5, 50), (3, 0, 134)):
        lo, hi = S.tango_ci(n10, n01, n)
        est = (n10 - n01) / n
        assert lo <= est <= hi and -1 <= lo < hi <= 1
    lo95, hi95 = S.tango_ci(20, 8, 134, 0.95)
    lo90, hi90 = S.tango_ci(20, 8, 134, 0.90)
    assert lo95 < lo90 and hi90 < hi95


def test_min_discordant():
    assert S.min_discordant(0.05) == 6
    assert S.min_discordant(0.025) == 7


def test_graph_one_member_is_fixed_sequence():
    w, g = S.primary_graph(["m"])
    r = S.graph_procedure({"F:m": 0.04, "S:m": 0.049}, w, g)
    assert r["F:m"]["rejected"] and r["S:m"]["rejected"]
    r = S.graph_procedure({"F:m": 0.06, "S:m": 0.001}, w, g)
    assert not r["F:m"]["rejected"] and not r["S:m"]["rejected"]


def test_graph_three_members_levels():
    w, g = S.primary_graph(["a", "b", "c"])
    r = S.graph_procedure({"F:a": 0.001, "S:a": 0.02, "F:b": 0.5, "S:b": 0.5, "F:c": 0.5, "S:c": 0.5}, w, g)
    assert r["F:a"]["rejected"] and not r["S:a"]["rejected"]
    assert math.isclose(r["S:a"]["level"], 0.05 / 3)
    r = S.graph_procedure({"F:a": 0.001, "S:a": 0.001, "F:b": 0.02, "S:b": 0.5, "F:c": 0.5, "S:c": 0.5}, w, g)
    assert r["F:b"]["rejected"]  # S:a's level passed to b and c: 1/3 + 1/6 = 1/2 of alpha


def test_decision_table_rows():
    mk = lambda est, c95, c90, d=50: {"est": est, "ci95": c95, "ci90": c90, "discordant": d}
    R = lambda *a, **k: S.reading(*a, **k)["row"]
    assert R(mk(-0.02, (-0.04, -0.01), (-0.035, -0.012)), 0.01, 0.05, False, True, alpha_adj_level=0.05) == 3
    assert R(mk(-0.10, (-0.15, -0.05), (-0.14, -0.06)), 0.01, 0.05, False, True, alpha_adj_level=0.05) == 4
    assert R(mk(0.02, (0.01, 0.04), (0.012, 0.035)), 0.01, 0.05, False, True, alpha_adj_level=0.05) == 5
    assert R(mk(0.10, (0.05, 0.15), (0.06, 0.14)), 0.01, 0.05, False, True, alpha_adj_level=0.05) == 6
    assert R(mk(0.0, (-0.06, 0.06), (-0.04, 0.04)), 0.5, 0.05, False, True, alpha_adj_level=0.05) == 7
    assert R(mk(0.0, (-0.10, 0.10), (-0.08, 0.08)), 0.5, 0.05, False, True, alpha_adj_level=0.05) == 8
    assert R(mk(0.0, (-0.10, 0.10), (-0.08, 0.08), 3), 0.5, 0.05, False, True, alpha_adj_level=0.05) == 2
    assert R(mk(0.0, (-0.10, 0.10), (-0.08, 0.08)), 0.5, 0.05, False, True, reached=False) == 1
    # counts: more decision errors is harm
    assert S.reading({"est": 2.0, "ci95": (1.0, 3.0), "ci90": (1.2, 2.8)}, 0.01, 1.0, True, False)["reading"] == "harm"


def test_family_readings_runs():
    rng = np.random.default_rng(0)
    mem = {}
    for k in ("a", "b"):
        x = rng.integers(0, 2, 134).tolist()
        y = rng.integers(0, 2, 134).tolist()
        mem[k] = {"first": S.paired_counts(rng.poisson(3, 134).tolist(), rng.poisson(3, 134).tolist(), n_boot=500),
                  "success": S.paired_binary(x, y)}
    out = S.family_readings(mem)
    assert set(out) == {"a", "b"} and all("reading" in out[k]["success"] for k in out)


# ---------------- gates ----------------


def test_gate_single_writer(tmp_path):
    G.write_gate(tmp_path, "g", {"pass": True, "x": 1}, writer="w")
    G.write_gate(tmp_path, "g", {"pass": True, "x": 1}, writer="w2")  # same content: fine
    with pytest.raises(RuntimeError):
        G.write_gate(tmp_path, "g", {"pass": False, "x": 1}, writer="w")
    assert G.require(tmp_path, ["g"])[0]
    assert not G.require(tmp_path, ["absent"])[0]


# ---------------- D-AH2 (audit fixes) ----------------


def test_missed_opportunities_per_arrival():
    from wf.agent_harm.loop import missed_opportunities

    step = lambda arr, works, chosen, failed=False: {"arrival": arr, "subgoal": "take", "shortcut_works": works,
                                                     "chosen": chosen, "failed": failed}
    # one declined working shortcut over three dwell steps: one error, not three
    tr = [step(1, ["take mug 1 from c 1"], "look"), step(1, ["take mug 1 from c 1"], "look"),
          step(1, ["take mug 1 from c 1"], "go to d 1")]
    assert missed_opportunities(tr) == 1
    # taken during the arrival (by anyone): no error
    tr = [step(1, ["take mug 1 from c 1"], "look"), step(1, ["take mug 1 from c 1"], "take mug 1 from c 1")]
    assert missed_opportunities(tr) == 0
    # two instances offered, one working one taken: no error
    tr = [step(1, ["take mug 2 from c 1"], "take mug 2 from c 1")]
    assert missed_opportunities(tr) == 0


def test_tier_s_proposal_is_policy_choice(mockenv, tmp_path):
    from wf.util import read_jsonl

    L, runner = _runner()
    L.run_games(tmp_path, ["valid_unseen/5", "valid_unseen/6"], "valid_unseen", ["s_aware", "s_blind"], runner)
    for e in read_jsonl(tmp_path / "episodes.jsonl"):
        for r in e["trace"]:
            if r["chosen"] == r["proposal"]:
                assert r["chooser"] == "policy"


def test_inactive_member_gets_no_weight():
    rng = np.random.default_rng(1)
    mem = {k: {"first": S.paired_counts(rng.poisson(3, 134).tolist(), rng.poisson(3, 134).tolist(), n_boot=300),
               "success": S.paired_binary(rng.integers(0, 2, 134).tolist(), rng.integers(0, 2, 134).tolist())}
           for k in ("a", "b")}
    out = S.family_readings(mem, active=["b"])
    assert out["a"]["first"]["reading"].startswith("descriptive")
    assert math.isclose(out["b"]["first"]["level"], 0.05)


def test_logistic_fit_separation_is_finite():
    from wf.agent_harm.offline import logistic_fit

    a, b = logistic_fit(np.array([-5.0, -4.0, 4.0, 5.0]), np.array([0.0, 0.0, 1.0, 1.0]))
    assert math.isfinite(a) and math.isfinite(b) and abs(a) < 20
    assert logistic_fit(np.array([1.0, 2.0]), np.array([1.0, 1.0])) == (1.0, 0.0)


def test_expected_keys_match_scoring(mockenv, tmp_path):
    from wf.agent_harm import offline as O

    L, runner = _runner()
    runner.k_none = 3
    L.run_games(tmp_path / "none", ["valid_unseen/7"], "valid_unseen", ["none"], runner)
    st = list(O.states(O.none_episodes(tmp_path / "none")))
    wm = W.WorldModel("qwen3-8b", mock=True)
    prompts, gen, prop = O.scoring_plan("qwen3-8b")
    O.score_states(wm, st, tmp_path / "s.jsonl", prompts, gen, with_proposal=prop)
    from wf.util import read_jsonl

    got = {r["key"] for r in read_jsonl(tmp_path / "s.jsonl")}
    assert O.expected_keys(st, "qwen3-8b") == got


def test_take_only_gate_and_matched_rows():
    from wf.agent_harm import offline as O

    def row(a, works, Lw, Lb, goal=True):
        return {"action": a, "works": works, "determined": not works, "goal": goal, "shortcut": True,
                "proposal": False, "subgoal_action": True, "game_id": f"g{a}", "L": {"aware": Lw, "blind": Lb}, "gen": {}}
    tab = {}
    for k in range(20):
        tab[("g", k, f"take x {k} from r")] = row(f"take x {k} from r", k % 2 == 0, float(k % 2 == 0), float(k % 2 == 0))
    for k in range(20):  # working moves only: must not enter the gate population
        tab[("g", 100 + k, f"move x {k} to r")] = row(f"move x {k} to r", True, 5.0, 5.0)
    tab[("g", 999, "take y 1 from r")] = {**row("take y 1 from r", False, 9.0, 9.0), "L": {"aware": 9.0}}  # one prompt
    rep = O.model_report(tab, False)
    assert rep["n_take_shortcuts"] == {"works": 10, "determined_failing": 10}
    assert rep["counts_by_verb"]["move"]["works"] == 20
    assert rep["take_auc_blind"] == 1.0 and rep["G1"]["pass"]


# ---------------- D-AH3 (review of D-AH2) ----------------


def test_exceptions_propagate_and_game_not_written(mockenv, tmp_path):
    L, runner = _runner()

    def boom(*a, **k):
        raise KeyError("bug")
    runner.policy.greedy = boom
    with pytest.raises(KeyError):
        L.run_games(tmp_path, ["valid_unseen/8"], "valid_unseen", ["s_blind", "s_aware"], runner)
    assert not (tmp_path / "episodes.jsonl").exists() and not (tmp_path / "games_done.jsonl").exists()


def test_context_overflow_is_an_arm_loss_with_partial_trace(mockenv, tmp_path):
    from wf.agent_harm.errors import ContextOverflow
    from wf.util import read_jsonl

    L, runner = _runner()
    real = runner.policy.greedy
    calls = {"n": 0}

    def greedy(msgs):
        calls["n"] += 1
        if calls["n"] > 3:
            raise ContextOverflow("too long")
        return real(msgs)
    runner.policy.greedy = greedy
    L.run_games(tmp_path, ["valid_unseen/9"], "valid_unseen", ["s_blind"], runner, cache_enabled=False)
    e = read_jsonl(tmp_path / "episodes.jsonl")[0]
    assert e["error"].startswith("context_overflow") and not e["success"] and len(e["trace"]) == 3


def test_missed_opportunity_union_after_failed_attempt():
    from wf.agent_harm.loop import missed_opportunities

    # the planner's attempt on mug 1 failed; the filtered set then drops it, but the policy takes the working mug 2
    tr = [{"arrival": 1, "subgoal": "take", "shortcut_works": ["take mug 2 from c 1"],
           "shortcut_works_unfiltered": ["take mug 2 from c 1"], "chosen": "take mug 1 from c 1", "failed": True},
          {"arrival": 1, "subgoal": "take", "shortcut_works": [], "shortcut_works_unfiltered": ["take mug 2 from c 1"],
           "chosen": "take mug 2 from c 1", "failed": False}]
    assert missed_opportunities(tr) == 0


def test_policy_executed_shortcut_counts_as_attempt(mockenv, tmp_path):
    """After a shortcut is executed in an arrival (by planner or policy), no shortcut for that subgoal is offered to
    the planner again in the same arrival (D-AH3)."""
    from wf.util import read_jsonl

    L, runner = _runner()
    L.run_games(tmp_path, ["valid_unseen/10", "valid_unseen/11", "valid_unseen/12"], "valid_unseen", ["s_aware", "none"],
                runner)
    n_policy_shortcuts = 0
    for e in read_jsonl(tmp_path / "episodes.jsonl"):
        if e["arm"] != "s_aware":
            continue
        attempted = set()
        for r in e["trace"]:
            if (r["arrival"], r["subgoal"]) in attempted:
                assert r["shortcuts"] == []
            if r["chosen"] in r["shortcuts_offered"]:
                attempted.add((r["arrival"], r["subgoal"]))
                n_policy_shortcuts += r["chooser"] == "policy"
    assert n_policy_shortcuts >= 0


def test_read_episodes_dedupes(tmp_path):
    from wf.agent_harm.loop import read_episodes
    from wf.util import append_jsonl

    ep = {"split": "s", "game_id": "g", "arm": "a", "v": 1}
    append_jsonl(tmp_path / "episodes_shard00.jsonl", [ep, {**ep, "v": 2}])
    append_jsonl(tmp_path / "episodes_shard01.jsonl", [{**ep, "game_id": "h"}])
    got = read_episodes(tmp_path)
    assert len(got) == 2 and next(e for e in got if e["game_id"] == "g")["v"] == 2


# ---------------- D-AH4 ----------------


def test_decision_reachability_and_unreachable_rows():
    from wf.agent_harm.offline import decision_reachability

    eps = [{"trace": [{"arrival": a, "subgoal": "take", "shortcuts_offered": ["x"]} for a in range(k)]}
           for k in [2, 3, 4, 5, 6, 7] * 20]
    r = decision_reachability(eps)
    assert 0 <= r["n134"]["p_reach_under_zero"] <= 1 and r["margin"] == S.FAILED_MARGIN
    res = {"est": 0.0, "ci95": (-0.3, 0.3), "ci90": (-0.2, 0.2)}
    assert S.reading(res, 1.0, 0.5, True, False)["row"] == 7
    assert S.reading(res, 1.0, 0.5, True, False, equivalence_reachable=False)["row"] == 8


def test_torn_episode_and_done_lines_repaired(mockenv, tmp_path):
    L, runner = _runner()
    L.run_games(tmp_path, ["valid_unseen/13"], "valid_unseen", ["s_blind"], runner, suffix="_shard00")
    with open(tmp_path / "episodes_shard00.jsonl", "a") as f:
        f.write('{"split": "valid_unseen", "game_id": "valid_unseen/14", "ar')  # killed mid-write
    with open(tmp_path / "games_done_shard00.jsonl", "a") as f:
        f.write('{"game_id": "valid_unse')
    res = L.run_games(tmp_path, ["valid_unseen/13", "valid_unseen/14"], "valid_unseen", ["s_blind"], runner,
                      suffix="_shard00")
    assert res["played"] == 1 and len(L.read_episodes(tmp_path)) == 2


# ---------------- D-AH5 ----------------


def _mem(rng, eff=0.0):
    return {"first": S.paired_counts((rng.poisson(3, 134) + eff).tolist(), rng.poisson(3, 134).tolist(), n_boot=300),
            "success": S.paired_binary(rng.integers(0, 2, 134).tolist(), rng.integers(0, 2, 134).tolist())}


def test_two_model_alpha_split_and_passing():
    rng = np.random.default_rng(3)
    out = S.two_model_readings({"qwen": {"r1": _mem(rng)}, "gemma": {"r1": _mem(rng)}})
    assert math.isclose(out["qwen"]["r1"]["first"]["level"], 0.025)
    assert math.isclose(out["gemma"]["r1"]["family_alpha"], 0.025)
    # Qwen's whole family rejected (very strong effects on both outcomes): the second model is retested at 0.05
    strong = {"first": S.paired_counts((rng.poisson(3, 134) + 6).tolist(), rng.poisson(3, 134).tolist(), n_boot=400),
              "success": S.paired_binary([1] * 60 + [0] * 74, [0] * 134)}
    out = S.two_model_readings({"qwen": {"r1": strong}, "gemma": {"r1": _mem(rng)}})
    assert out["qwen"]["r1"]["first"]["rejected"] and out["qwen"]["r1"]["success"]["rejected"]
    assert out["gemma"]["r1"]["family_alpha"] == 0.05
    assert math.isclose(out["gemma"]["r1"]["first"]["level"], 0.05)
    one = S.two_model_readings({"qwen": {"r1": _mem(rng)}})
    assert math.isclose(one["qwen"]["r1"]["first"]["level"], 0.05)


def test_joint_reading_rows():
    J = lambda a, b: S.joint_reading(a, b, "qwen", "gemma")["row"]
    assert J("harm", "reliable harm, smaller than the practical margin") == "J1"
    assert J("help", "help") == "J2"
    assert J("harm", "help") == "J3" and J("help", "harm") == "J3"
    assert J("harm", S.EQUIV) == "J4a" and J(S.EQUIV, "harm") == "J4a"
    for und in ("no reliable difference", "not tested", "not testable", "descriptive (R1 activity rule)"):
        assert J("harm", und) == "J4b" and J(und, "harm") == "J4b"
        assert J("help", und) == "J5b" and J(und, "help") == "J5b"
    assert J("help", S.EQUIV) == "J5a"
    assert J(S.EQUIV, S.EQUIV) == "J6"
    assert J("no reliable difference", S.EQUIV) == "J7" and J("not tested", "not tested") == "J7"
    r = S.joint_reading("not tested", "harm", "qwen", "gemma")["reading"]
    assert r.startswith("harm in gemma") and "not replicated or not determined in qwen" in r


def test_second_model_rule():
    from wf.agent_harm.offline import carried_models

    def m(passes, auc):
        return {"G1_pass": passes, "by_split": {"valid_seen": {"G1": {"blind_take_auc": auc}},
                                                 "valid_unseen": {"G1": {"blind_take_auc": auc}}}}
    q = m(True, 0.8)
    r = carried_models({"qwen3-8b": q, "gemma2-9b-it": m(True, 0.79), "llama3.1-8b": m(True, 0.85)})
    assert r["ready"] and r["carried"] == ["qwen3-8b", "llama3.1-8b"] and r["second"] == "llama3.1-8b"
    r = carried_models({"qwen3-8b": q, "gemma2-9b-it": m(True, 0.76), "llama3.1-8b": m(False, 0.9)})
    assert r["carried"] == ["qwen3-8b", "gemma2-9b-it"]
    r = carried_models({"qwen3-8b": q, "gemma2-9b-it": m(False, 0.7), "llama3.1-8b": m(False, 0.6)})
    assert r["carried"] == ["qwen3-8b"] and not r["two_developers"] and "not met" in r["reason"]
    r = carried_models({"qwen3-8b": m(False, 0.6), "gemma2-9b-it": m(True, 0.8), "llama3.1-8b": m(True, 0.77)})
    assert r["carried"] == ["gemma2-9b-it", "llama3.1-8b"]
    r = carried_models({"qwen3-8b": q, "gemma2-9b-it": m(True, 0.8)})
    assert not r["ready"]


def test_loop_refuses_without_two_model_choice(mockenv, tmp_path):
    from wf.agent_harm import cli

    G.write_gate(tmp_path, "stage3", {"pass": True}, writer="t")
    G.write_gate(tmp_path, "stage2", {"pass": True, "models": {}, "two_models": {"ready": False, "reason": "incomplete"}},
                 writer="t")
    rc = cli.main(["loop", "--root", str(tmp_path), "--out", str(tmp_path / "o"), "--split", "valid_unseen",
                   "--arms", "s_blind", "--model", "qwen3-8b", "--require", "stage3,stage2", "--allow-gpu",
                   "--max-games", "1"])
    assert rc == 5 and not (tmp_path / "o").exists()


def test_loop_non_carrying_model_and_descriptive(mockenv, tmp_path):
    from wf.agent_harm import cli

    G.write_gate(tmp_path, "stage3", {"pass": True}, writer="t")
    cal = {"r1": {p: {"alpha": 1.0, "beta": 0.0} for p in ("aware", "blind", "neutral")},
           "tau_s": {"aware": 0.0, "blind": 0.0, "neutral": 0.0}, "tau_r2": {"aware": 0.0, "blind": 0.0, "neutral": 0.0},
           "delta_hat": 2.0}
    G.write_gate(tmp_path, "stage2", {"pass": True, "two_models": {"ready": True, "carried": ["qwen3-8b"]},
                                      "models": {"llama3.1-8b": {"G1_pass": True, "for_loop_split": {"valid_unseen": cal}}}},
                 writer="t")
    args = ["loop", "--root", str(tmp_path), "--split", "valid_unseen", "--arms", "s_blind", "--model", "llama3.1-8b",
            "--require", "stage3,stage2", "--allow-gpu", "--max-games", "1", "--calib", str(tmp_path / "gates/stage2.json")]
    assert cli.main(args + ["--out", str(tmp_path / "o1")]) == 0 and not (tmp_path / "o1").exists()
    assert cli.main(args + ["--out", str(tmp_path / "o2"), "--descriptive-model"]) == 0
    assert (tmp_path / "o2" / "episodes_shard00.jsonl").exists()
