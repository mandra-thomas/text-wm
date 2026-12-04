"""Workstream D (wf/d_exposure.py, notes/research/D_exposure_design.md): the agent prompt without the admissible list
differs from Stage 1b's only by that list; the frozen default is unchanged; pools, the exposure gate and gated
scoring; a mock pipeline end to end with resume."""
from __future__ import annotations

import itertools
import json
import math

import pytest

from tests.test_decisionsim_agent import _always_swap, _cand, _lab, _rows, mock_runs  # noqa: F401  (fixture)
from wf import d_exposure as D
from wf import decisionsim_agent as A
from wf.scoring.prompts import agent_react_messages
from wf.util import read_jsonl

# ---------------- the prompt ----------------


def _capture(monkeypatch):
    seen = []
    orig = A.AgentSampler.sample

    def rec(self, messages, n, params, max_tokens, seed):
        seen.append((messages, params))
        return orig(self, messages, n, params, max_tokens, seed)

    monkeypatch.setattr(A.AgentSampler, "sample", rec)
    return seen


def _sample_cfg(run_id, **kw):
    return {"run_id": run_id, "episodes_source": "rq3_mock", "split": "train", "n_shards": 1, "shard": 0,
            "n_samples": 6, "samplings": {"primary": dict(A.SAMPLINGS[A.PRIMARY_LIST])}, "k_max": 7, **kw}


def test_prompt_without_list_differs_only_by_the_list(mock_runs, monkeypatch):
    root, eps, _ = mock_runs
    seen = _capture(monkeypatch)
    assert A.run_decisionsim_agent_sample(_sample_cfg("with_list")) == 0
    with_list = [m for m, _ in seen]
    seen.clear()
    assert D.run_d_sample(_sample_cfg("no_list", admissible_in_prompt=False)) == 0
    no_list = [m for m, _ in seen]
    assert len(with_list) == len(no_list) > 0
    states = _rows(root, "with_list")
    n_checked = 0
    for a, b in zip(with_list, no_list):
        assert a[:-1] == b[:-1]  # system text and few-shot example identical
        assert "Admissible actions" not in b[-1]["content"] and "Admissible actions:\n- " in a[-1]["content"]
        head, _, tail = a[-1]["content"].partition("\nAdmissible actions:\n- ")
        listed, _, rest = tail.partition("\nRespond with Thought and Action.")
        assert rest == "" and b[-1]["content"] == head + "\nRespond with Thought and Action."
        assert listed.split("\n- ")  # the removed block is exactly the admissible list
        n_checked += 1
    assert n_checked == len(with_list)
    # the removed list is the state's admissible list, and the prompt is the builder's with admissible=None
    s0 = states[0]
    assert with_list[0][-1]["content"].count("\n- ") >= len(s0["admissible"]) - 1
    obs = with_list[0][-1]["content"].split("Observation: ", 1)[1].split("\nAdmissible actions:")[0]
    assert no_list[0] == agent_react_messages(observation=obs, history=[], admissible=None)
    # everything else of the saved states is identical (same states, same history, same archived rank 1)
    a_states, b_states = _rows(root, "with_list"), _rows(root, "no_list")
    keys = ("game_id", "state_idx", "task_line", "prefix_actions", "greedy", "recorded_obs", "admissible", "history_text")
    assert [{k: s[k] for k in keys} for s in a_states] == [{k: s[k] for k in keys} for s in b_states]
    assert all(x["prompt_sha"] != y["prompt_sha"] for x, y in zip(a_states, b_states))


def test_default_is_the_frozen_stage1b_prompt(mock_runs, monkeypatch):
    seen = _capture(monkeypatch)
    assert A.run_decisionsim_agent_sample(_sample_cfg("default")) == 0
    assert all("Admissible actions:\n- " in m[-1]["content"] for m, _ in seen)
    seen.clear()
    assert A.run_decisionsim_agent_sample(_sample_cfg("explicit_true", admissible_in_prompt=True)) == 0
    assert all("Admissible actions:\n- " in m[-1]["content"] for m, _ in seen)


def test_d_sample_refuses_a_prompt_with_the_list(mock_runs):
    with pytest.raises(SystemExit):
        D.run_d_sample(_sample_cfg("bad"))
    with pytest.raises(SystemExit):
        D.run_d_sample(_sample_cfg("bad2", admissible_in_prompt=True))


def test_d_configs_drop_the_list_and_keep_every_sample():
    from wf.runs import load_config

    for name in ("d_exposure_sample", "d_exposure_sample_smoke"):
        cfg = load_config(name)
        assert cfg["admissible_in_prompt"] is False
        assert cfg["k_max"] > cfg["n_samples"]  # no distinct action is cut
        assert cfg["samplings"] == {"primary": A.SAMPLINGS[A.PRIMARY_LIST]}
        assert cfg["max_tokens"] == A.MAX_TOKENS and cfg["seed"] == A.SEED
    for tag, fmt in (("llama3.1-8b", "chat"), ("qwen3-8b", "plain")):
        for name in (f"d_exposure_score_{tag}", f"d_exposure_score_smoke_{tag}"):
            cfg = load_config(name)
            assert cfg["format"] == fmt and cfg["model"] == tag and set(cfg["arms"]) == set(D.D_ARMS)
    g = load_config("d_exposure_gate")
    assert (g["gate_min_share"], g["gate_min_games"], g["gate_min_usable"]) == (D.GATE_MIN_SHARE, D.GATE_MIN_GAMES,
                                                                                 D.GATE_MIN_USABLE)


# ---------------- pools and the gate ----------------


def test_pool_keeps_sampled_runnable_candidates_with_counts():
    c1 = _cand(1, False, count=0)  # the archived greedy action, never sampled
    c2 = _cand(2, True, goal=True, count=5)
    c3 = _cand(3, False, count=3)
    c4 = _cand(4, True, count=2, err="boom")
    lab = _lab([c1, c2, c3, c4])
    p = D.pool(lab)
    assert [c["action"] for c in p] == ["act 2", "act 3"] and [c["count"] for c in p] == [5, 3]
    assert D.exposed(p) and D.vulnerable(p[0])
    assert [c["action"] for c in D.pooled_candidates(lab)] == ["act 2", "act 3"]
    assert not D.exposed([c for c in p if c["failed"]]) and not D.exposed([c for c in p if not c["failed"]])


def _brute_exposed(p, m):
    reps = [c for c in p for _ in range(c["count"])]
    hits = tot = 0
    for idx in itertools.combinations(range(len(reps)), min(m, len(reps))):
        drawn = [reps[i] for i in idx]
        tot += 1
        hits += any(D.vulnerable(c) for c in drawn) and any(not c["failed"] for c in drawn)
    return hits / tot


@pytest.mark.parametrize("m", [1, 2, 3, 5, 9])
def test_subsample_exposure_is_exact(m):
    p = [{**_cand(1, True, goal=True), "count": 2}, {**_cand(2, False), "count": 3}, {**_cand(3, True), "count": 2}]
    assert math.isclose(D.p_exposed_subsample(p, m), _brute_exposed(p, m), abs_tol=1e-12)


def test_gate_decision_boundaries():
    def ro(share, games, usable=1.0):
        return {"usable_share": usable, "n_states_usable": 100,
                A.PRIMARY_LIST: {"exposed": {"share": share, "ci": [0, 1], "n": 10, "n_games": games}}}

    cfg = {}
    assert D.gate_decision(ro(0.10, 15), cfg)["pass"]
    assert not D.gate_decision(ro(0.0999, 40), cfg)["pass"]
    assert not D.gate_decision(ro(0.5, 14), cfg)["pass"]
    assert not D.gate_decision(ro(0.5, 40, usable=0.94), cfg)["pass"]
    assert not D.gate_decision(ro(float("nan"), 40), cfg)["pass"]


# ---------------- mock pipeline ----------------


def _d_pipeline(root, monkeypatch, gate_share=0.0):
    _always_swap(monkeypatch)
    for i in (0, 1):
        assert D.run_d_sample({**_sample_cfg("d_sample", admissible_in_prompt=False), "n_shards": 2, "shard": i}) == 0
    for i in (0, 1):
        assert D.run_d_label({"run_id": "d_label", "sample_source": "d_sample", "n_shards": 2, "shard": i}) == 0
    assert D.run_d_gate({"run_id": "d_gate", "label_source": "d_label", "gate_min_share": gate_share,
                         "gate_min_games": 0, "gate_min_usable": 0.95}) == 0


def _score_cfg(tag, **kw):
    return {"run_id": f"d_score_{tag}", "model": tag, "format": "chat" if tag == "llama3.1-8b" else "plain",
            "label_source": "d_label", "gate_source": "d_gate", "arms": list(D.D_ARMS), "n_shards": 1, "shard": 0, **kw}


def test_mock_pipeline_scores_every_pooled_candidate_under_every_arm(mock_runs, monkeypatch):
    root, eps, _ = mock_runs
    _d_pipeline(root, monkeypatch)
    gate = json.loads((root / "d_gate" / "gate.json").read_text())
    assert gate["pass"] is True and gate["synthetic"] is True and gate["label_files"]
    for tag in ("llama3.1-8b", "qwen3-8b"):
        assert D.run_d_score(_score_cfg(tag)) == 0
        d = root / f"d_score_{tag}" / "shard_00_of_01"
        recs = read_jsonl(d / "scores.jsonl")
        labs = _rows(root, "d_label", "labels.jsonl")
        want = {(s["game_id"], s["state_idx"]): s for s in labs if A.usable(s) and D.pooled_candidates(s)}
        assert {(r["game_id"], r["state_idx"]) for r in recs} == set(want)
        for r in recs:
            s = want[(r["game_id"], r["state_idx"])]
            keys = {c["key"] for c in D.pooled_candidates(s)}
            arms = D.arms_at(s, D.D_ARMS)
            assert {(x["key"], x["arm"]) for x in r["scores"]} == {(k, a) for k in keys for a in arms}
            assert len(r["scores"]) == len(keys) * len(arms)
        meta = json.loads((d / "run_meta.json").read_text())
        assert meta["synthetic"] and meta["inputs"] and "packages_sha256" in meta and meta["format"] in D.FORMATS
        # a resumed job adds nothing and keeps every saved state once
        assert D.run_d_score({**_score_cfg(tag), "resume": True}) == 0
        assert len(read_jsonl(d / "scores.jsonl")) == len(recs)
        scores, problems = D.load_scores(f"d_score_{tag}")
        assert not problems and set(scores) == set(want)


def test_scoring_does_no_work_without_a_passing_gate(mock_runs, monkeypatch):
    root, eps, _ = mock_runs
    _d_pipeline(root, monkeypatch, gate_share=1.01)  # an impossible threshold: the gate fails
    gate = json.loads((root / "d_gate" / "gate.json").read_text())
    assert gate["pass"] is False
    assert D.run_d_score(_score_cfg("llama3.1-8b")) == 0
    d = root / "d_score_llama3.1-8b" / "shard_00_of_01"
    assert not (d / "scores.jsonl").exists() and "no work" in (d / "STATUS.md").read_text()
    (root / "d_gate" / "gate.json").unlink()  # absent gate: same
    assert D.run_d_score(_score_cfg("llama3.1-8b")) == 0
    assert not (d / "scores.jsonl").exists()


def test_scoring_refuses_labels_changed_after_the_gate(mock_runs, monkeypatch):
    root, eps, _ = mock_runs
    _d_pipeline(root, monkeypatch)
    f = sorted((root / "d_label").glob("shard_*/labels.jsonl"))[0]
    f.write_text(f.read_text() + f.read_text().splitlines()[0] + "\n")
    assert D.run_d_score(_score_cfg("llama3.1-8b")) == 0
    d = root / "d_score_llama3.1-8b" / "shard_00_of_01"
    assert not (d / "scores.jsonl").exists() and "labels changed" in (d / "STATUS.md").read_text()


def test_gate_with_unfinished_labels_writes_a_failing_gate(mock_runs, monkeypatch):
    root, eps, _ = mock_runs
    _always_swap(monkeypatch)
    for i in (0, 1):
        assert D.run_d_sample({**_sample_cfg("d_sample", admissible_in_prompt=False), "n_shards": 2, "shard": i}) == 0
    assert D.run_d_label({"run_id": "d_label", "sample_source": "d_sample", "n_shards": 2, "shard": 0}) == 0
    assert D.run_d_gate({"run_id": "d_gate", "label_source": "d_label"}) == 0
    gate = json.loads((root / "d_gate" / "gate.json").read_text())
    assert gate["pass"] is False and gate["reason"] == "labelling incomplete"
