"""TJF agent pilot (Appendix A): variant wrappers on the mock environment, per-episode checkpoint, readout and the
blind rule A.3 on known answers."""
from __future__ import annotations

import json

import pytest

from wf.research.tjf import agent as AG
from wf.research.tjf import params as PR
from wf.research.tjf import score as S


@pytest.fixture(autouse=True)
def _mock(monkeypatch):
    monkeypatch.setenv("WF_MOCK_ENV", "1")
    monkeypatch.setenv("WF_MOCK_AGENT", "1")
    S.reset_stop()
    yield
    S.reset_stop()


class Scripted:
    """Answers 'look' until step `at`, then 'finish' (or a given action); records every system message it saw."""

    def __init__(self, at=2, act="finish"):
        self.at, self.act, self.n, self.systems = at, act, 0, []

    def complete(self, messages, max_tokens=256):
        self.systems.append(messages[0]["content"])
        self.n += 1
        return f"Thought: x\nAction: {self.act if self.n > self.at else 'look'}"


def _env():
    from wf.env.server import AlfworldClient

    return AlfworldClient()


def test_finish_ends_episode_under_f_only():
    from wf.scoring.prompts import REACT_SYSTEM

    ag = Scripted(at=2, act="  FINISH ")
    r = AG.play_one(_env(), ag, "train/3", "F", "qwen3-8b")
    assert r["ended_by"] == "finish" and r["n_steps"] == 3 and r["finish_step"] == 3 and not r["success"]
    assert r["steps"][-1] == ["FINISH", AG.FINISH_OBS] and r["steps"][0][0] == "look"
    assert set(ag.systems) == {REACT_SYSTEM + " " + PR.FINISH_SENTENCE}
    assert r["in_admissible"][-1] is True
    ag = Scripted(at=2, act="finish")
    r = AG.play_one(_env(), ag, "train/3", "P", "qwen3-8b")
    assert r["ended_by"] == "cap" and r["n_steps"] == PR.AGENT_STEP_CAP and r["finish_step"] is None
    assert r["steps"][2][0] == "finish" and r["steps"][2][1] != AG.FINISH_OBS     # reached the environment
    assert set(ag.systems) == {REACT_SYSTEM}


def test_mock_agent_wins_and_ended_by_won():
    from wf.agent.react import AgentClient

    rs = [AG.play_one(_env(), AgentClient(), f"train/{g}", "P", "qwen3-8b") for g in range(6)]
    assert any(r["success"] for r in rs)
    assert all(r["ended_by"] == ("won" if r["success"] else "cap") for r in rs)


def test_variant_f_refuses_unexpected_system_message():
    va = AG.VariantAgent(Scripted(), "F")
    with pytest.raises(RuntimeError):
        va.complete([{"role": "system", "content": "other"}, {"role": "user", "content": "x"}])


def _cmp(rows):
    return [{k: v for k, v in r.items() if k not in ("wall_seconds",)} for r in rows]


def test_checkpoint_restart_and_resume_reproduce(tmp_path):
    from wf.agent.react import AgentClient

    games = [f"train/{g}" for g in range(3)]
    rc = AG.play(tmp_path / "a", "qwen3-8b", games, ["P", "F"], _env(), AgentClient())
    assert rc == 0
    full = AG.read_episodes(tmp_path / "a" / "qwen3-8b" / "episodes.jsonl")
    assert [r["key"] for r in full] == [f"{v}|{g}" for g in games for v in ("P", "F")]
    rc = AG.play(tmp_path / "b", "qwen3-8b", games, ["P", "F"], _env(), AgentClient(), max_new_games=4)
    assert rc == AG.EXIT_RESTART
    p = tmp_path / "b" / "qwen3-8b" / "episodes.jsonl"
    p.write_text(p.read_text() + '{"key": "torn')                                 # a kill mid-write
    assert len(AG.read_episodes(p)) == 4 and p.read_text().endswith("\n")
    assert AG.play(tmp_path / "b", "qwen3-8b", games, ["P", "F"], _env(), AgentClient()) == 0
    assert _cmp(AG.read_episodes(p)) == _cmp(full)
    meta = json.loads((tmp_path / "b" / "qwen3-8b" / "run_meta.json").read_text())
    assert [j["saved_before"] for j in meta["jobs"]] == [0, 4]
    with pytest.raises(SystemExit):                                               # another game list: refused
        AG.play(tmp_path / "b", "qwen3-8b", games[:2], ["P", "F"], _env(), AgentClient())


def test_stop_and_harness_error(tmp_path):
    from wf.agent.react import AgentClient

    S.request_stop()
    assert AG.play(tmp_path, "qwen3-8b", ["train/0"], ["P"], _env(), AgentClient()) == AG.EXIT_STOPPED
    S.reset_stop()

    class Broken:
        def complete(self, *a, **k):
            raise ConnectionError("server gone")

    assert AG.play(tmp_path, "llama3.1-8b", ["train/0"], ["P"], _env(), Broken()) == AG.EXIT_HARNESS
    e = (tmp_path / "llama3.1-8b" / "errors.jsonl").read_text().splitlines()
    assert len(e) == 1 and "server gone" in e[0]
    assert not (tmp_path / "llama3.1-8b" / "episodes.jsonl").exists()


def _ep(success, ended, n, task="t", fmt=0, inad=0, steps=None, fin=None):
    steps = steps or [[f"a{i}", "o"] for i in range(n)]
    return {"success": success, "ended_by": ended, "n_steps": n, "finish_step": fin, "task_line": task,
            "steps": steps, "format_error": [i < fmt for i in range(n)], "in_admissible": [i >= inad for i in range(n)],
            "wall_seconds": 2.0, "usage": {"calls": n, "prompt_tokens": 10 * n, "completion_tokens": n}}


def test_readout_known_answers():
    eps = [_ep(True, "won", 5, "pick", fmt=1), _ep(True, "won", 9, "heat"), _ep(False, "cap", 30, "pick", inad=3),
           _ep(False, "finish", 4, "pick", fin=4), _ep(False, "cap", 30, "heat", steps=[["look", "o"]] * 30)]
    r = AG.readout_one(eps, 2, kind_fn=lambda t: t, sat_fn=lambda st, t: len(st) in (5, 30))
    assert r["success"]["k"] == 2 and r["success"]["n"] == 5
    assert r["success_by_kind"]["pick"]["k"] == 1 and r["success_by_kind"]["pick"]["n"] == 3
    assert r["success_length_by_kind"]["heat"]["median"] == 9
    assert r["cap_share_of_failures"]["k"] == 2 and r["cap_share_of_failures"]["n"] == 3
    assert r["finish_share_of_failures"]["k"] == 1 and r["finish_median_step"] == 4
    assert r["loop_share"]["k"] == 1
    assert r["parser_agreement_successes"]["k"] == 1                              # 5 yes, 9 no
    assert r["settled_share_failures"]["k"] == 1                                  # only the 4-step one is not sat
    assert r["inadmissible_share_steps"] == {**r["inadmissible_share_steps"], "k": 3, "n": 78}
    assert r["format_error_share_steps"]["k"] == 1 and r["harness_errors"] == 2
    assert AG.max_run(["a", "b", "b", "b", "a"]) == 3 and AG.max_run([]) == 0


def _rates(**kw):
    return {a: v for a, v in kw.items()}


def test_blind_rule_cases():
    q, l, m, g, q5 = "qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "gemma4-31b-it", "qwen3.5-9b"
    # both n < 2: only the two Qwen models (one developer) are in band
    r = AG.blind_rule({q: {"P": (50, 150), "F": (50, 150)}, q5: {"P": (40, 150), "F": (40, 150)},
                       l: {"P": (2, 150), "F": (1, 150)}}, {q: (50, 100), q5: (50, 110)})
    assert r["n_developers"] == {"P": 1, "F": 1} and r["stage_b"] == "not assessable (agents)" and r["variant"] is None
    base = {q: {"P": (60, 150), "F": (45, 150)}, l: {"P": (40, 150), "F": (35, 150)}, m: {"P": (5, 150), "F": (3, 150)}}
    fin = {q: (11, 105), l: (12, 115)}
    r = AG.blind_rule(base, fin)                                                 # F chosen: cost exactly 10 points
    assert r["variant"] == "F" and r["conditions"] == {**r["conditions"], "a": True, "b": True, "c": True}
    assert r["admitted"] == [q, l] and r["stage_b"] == "proceeds" and r["finish_stratum"] == "assessed"
    b2 = {**base, q: {"P": (61, 150), "F": (45, 150)}}                            # (b) fails: 10.67 points
    r = AG.blind_rule(b2, fin)
    assert r["variant"] == "P" and not r["conditions"]["b"] and r["finish_stratum"] == "not assessable (exposure)"
    r = AG.blind_rule(base, {q: (11, 105), l: (11, 115)})                         # (c) fails: 9.6% < 10%
    assert r["variant"] == "P" and not r["conditions"]["c"] and r["conditions"]["finish_exposed_agents"] == [q]
    a3 = {**base, g: {"P": (50, 150), "F": (3, 150)}}                             # (a) fails: n_P = 3 > n_F = 2
    r = AG.blind_rule(a3, fin)
    assert r["variant"] == "P" and not r["conditions"]["a"] and r["admitted"] == [q, l, g]


def test_rule_inputs_and_ag_confirm():
    rd = {"agents": {"qwen3-8b": {"P": {"success": {"k": 3, "n": 10}},
                                  "F": {"success": {"k": 2, "n": 10}, "finish_share_of_failures": {"k": 1, "n": 8}}}}}
    assert AG.rule_inputs(rd) == ({"qwen3-8b": {"P": (3, 10), "F": (2, 10)}}, {"qwen3-8b": (1, 8)})
    r = AG.ag_confirm(["qwen3-8b", "qwen3.5-9b", "llama3.1-8b"], {"qwen3-8b": (5, 50), "qwen3.5-9b": (30, 50),
                                                                 "llama3.1-8b": (46, 50)})
    assert r["admitted"] == ["qwen3-8b", "qwen3.5-9b"] and r["stage_b"] == "not assessable (agents)"
