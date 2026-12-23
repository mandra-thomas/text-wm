"""QFL test 6: the mock pipeline end to end (qualification, development, gates, load smoke, confirmatory shards with
an interrupted and resumed job, self-replay, re-score) and the frozen analysis on its output; plus known-answer checks
of the shard plan, the torn-line repair, G3 and admission."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from wf.research.ds.models import DSRModel
from wf.research.qfl import analyze as A
from wf.research.qfl import gates, qual, run
from wf.research.qfl.specs import CONF_N, phase_specs

MODEL = "gemma4-31b-it"
ORPHAN = phase_specs("conf", MODEL)[0::2][10].game_id   # a shard-0 game not yet run at the stop
DEVICE = "NVIDIA H100 80GB HBM3"
SHARD_PLAN = run.shard_plan   # the fixture replaces run.shard_plan while the module runs


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(os, "fsync", lambda fd: None)
    mp.setenv("QFL_MOCK_DEVICE", DEVICE)
    base = tmp_path_factory.mktemp("qflbase")
    scored = []                  # (game_id, readout, line) of every query the scorers receive, in every stage
    orig_sg = DSRModel.score_group

    def recording_score_group(self, messages_list, meta_list=None):
        for m in meta_list or []:
            scored.append((str(m.get("game_id")), m.get("readout"), m.get("line")))
        return orig_sg(self, messages_list, meta_list)

    mp.setattr(DSRModel, "score_group", recording_score_group)
    (base / "card" / MODEL).mkdir(parents=True)
    (base / "card" / MODEL / "card_choice.json").write_text(json.dumps({"model": MODEL, "device": DEVICE}))
    rc = {}
    mp.setenv("SLURM_JOB_ID", "9001")
    rc["qual"] = qual.main(["--base", str(base), "--model", MODEL, "--mock"])

    plan_args = {}
    orig_plan = run.shard_plan

    def plan_for_two_shards(load, n_conf, walltime_s):   # T chosen from the measured pace so that the cap is 100
        q90 = max(run.Q90_FLOOR, int(load["max_episode_queries"]))
        T = 100.5 * 1.3 * q90 * float(load["s_per_query"]) / 0.8
        plan_args.update(load=load, T=T)
        return orig_plan(load, n_conf, T)

    mp.setattr(run, "shard_plan", plan_for_two_shards)
    mp.setenv("SLURM_JOB_ID", "9002")
    rc["dev"] = run.main(["dev", "--base", str(base), "--model", MODEL, "--mock", "--conf-walltime-s", "1"])

    # confirmatory shard 0: stopped cleanly after 7 episodes, then a torn write and an orphan row, then resumed
    calls = {"n": 0}
    orig_call = run.StopFlag.__call__

    def stop_after_7(self):
        calls["n"] += 1
        return calls["n"] > 7

    mp.setattr(run.StopFlag, "__call__", stop_after_7)
    mp.setenv("SLURM_JOB_ID", "9003")
    rc["conf0_a"] = run.main(["conf", "--base", str(base), "--model", MODEL, "--shard", "0", "--mock"])
    mp.setattr(run.StopFlag, "__call__", orig_call)
    d = base / "qfl_conf" / MODEL
    eps0 = _jsonl(d / "episodes_shard0.jsonl")
    rc["n_games_after_stop"] = len({r["game_id"] for r in eps0})
    orphan = dict(eps0[0], game_id=ORPHAN)     # a game of shard 0 with rows but no done marker
    with open(d / "episodes_shard0.jsonl", "a") as fh:
        fh.write(json.dumps(orphan) + "\n" + '{"game_id": "qfl_conf_expl')
    with open(d / "scores_shard0.jsonl", "a") as fh:
        fh.write('{"model": "gemma4-31b-it", "readout": "outc')
    mp.setenv("SLURM_JOB_ID", "9004")
    rc["conf0_b"] = run.main(["conf", "--base", str(base), "--model", MODEL, "--shard", "0", "--mock"])
    rc["done_after_shard0"] = (d / "DONE.json").exists()
    mp.setenv("SLURM_JOB_ID", "9005")
    rc["conf1"] = run.main(["conf", "--base", str(base), "--model", MODEL, "--shard", "1", "--mock"])
    out = tmp_path_factory.mktemp("qflout")
    res = A.main(["--base", str(base), "--model", MODEL, "--out", str(out)])
    yield {"base": base, "rc": rc, "res": res, "out": out, "plan_args": plan_args, "scored": scored}
    mp.undo()


def test_return_codes(pipeline):
    rc = pipeline["rc"]
    assert rc["qual"] == 0 and rc["dev"] == 0
    assert rc["conf0_a"] == run.EXIT_STOP and rc["n_games_after_stop"] == 7
    assert rc["conf0_b"] == 0 and rc["done_after_shard0"] is False
    assert rc["conf1"] == 0


def test_qualification_outputs(pipeline):
    b = pipeline["base"]
    qd = b / "qfl_qual" / MODEL
    rows = _jsonl(next(qd.glob("scores_*.jsonl")))
    assert {r["gpu"] for r in rows} == {DEVICE} and {r["slurm_job_id"] for r in rows} == {"9001"}
    assert {r["partition"] for r in rows} == {"qual", "confirmatory"}
    assert {r["cond"] for r in rows} == {"blind", "aware", "neutral", "swapped"}
    assert json.loads((qd / "gate.json").read_text())["pass"] is True
    thr = b / "calib" / MODEL / "qfl_thresholds_outcome.json"
    rec = json.loads(thr.read_text())
    assert all(v["n_nan"] == 0 for v in rec["models"][MODEL].values())
    assert (b / "calib" / MODEL / "qfl_thresholds_outcome.json.sha256").read_text().split()[0] == run.sha256_file(thr)


def test_smokes_write_totals_only(pipeline):
    b = pipeline["base"]
    assert sorted(p.name for p in (b / "qfl_devsmoke" / MODEL).iterdir()) == ["smoke.json"]
    assert sorted(p.name for p in (b / "qfl_load" / MODEL).iterdir()) == ["load.json"]
    sm = json.loads((b / "qfl_devsmoke" / MODEL / "smoke.json").read_text())
    ld = json.loads((b / "qfl_load" / MODEL / "load.json").read_text())
    assert [e["game_id"] for e in sm["episodes"]] == [f"qfl_dev_expl_d2_{i:03d}" for i in range(5)]
    assert len(ld["episodes"]) == 12 and all(e["game_id"].startswith("qfl_load_") for e in ld["episodes"])
    for e in sm["episodes"] + ld["episodes"]:
        assert set(e) == {"game_id", "n_q_new", "n_q_total", "n_nonfinite", "wall_s"}
        assert e["n_q_total"] == e["n_q_new"]["outcome"] + e["n_q_new"]["yesno"] > 0
    # the smoke's games are scored again by the development run itself (clarification 10)
    dev = _jsonl(b / "qfl_dev" / MODEL / "episodes_shard0.jsonl")
    assert len(dev) == 60 * 4 and {r["slurm_job_id"] for r in dev} == {"9002"}


def test_development_scores_no_task_line(pipeline):
    """C1 / design §3: no task-line score is computed on development episodes (development run and its smoke)."""
    b = pipeline["base"]
    d = b / "qfl_dev" / MODEL
    dev = _jsonl(d / "episodes_shard0.jsonl")
    assert sorted({r["arm"] for r in dev}) == sorted(run.DEV_ARM_IDS) == ["none", "oracle", "out_blind", "yn_blind"]
    assert json.loads((d / "run_meta.json").read_text())["arms"] == list(run.DEV_ARM_IDS)
    assert json.loads((d / "DONE.json").read_text())["n_rows"] == 60 * 4
    assert all(set(s["L"]) <= {"blind"} for r in dev for s in r["trace"])
    sc = _jsonl(d / "scores_shard0.jsonl")
    assert sc and {r["line"] for r in sc} == {"blind"}
    # every query the scorers received for a development game, including the smoke: blind line only
    qdev = [x for x in pipeline["scored"] if x[0].startswith("qfl_dev_")]
    assert qdev and {x[2] for x in qdev} == {"blind"}
    assert {x[1] for x in qdev} == {"out", "yn"}
    # the load smoke (partition load_smoke) keeps all arms and the task lines, as §7 requires; conf too
    qload = {x[2] for x in pipeline["scored"] if x[0].startswith("qfl_load_")}
    assert {"blind", "aware", "neutral", "swapped"} <= qload
    conf = _jsonl(b / "qfl_conf" / MODEL / "episodes_shard0.jsonl")
    assert len({r["arm"] for r in conf}) == 22


def test_gates_and_plan(pipeline):
    b = pipeline["base"]
    gr = json.loads((b / "gates" / MODEL / "gates.json").read_text())
    assert gr["admitted"] is True and gr["admitted"] == gates.admit(gr["gates"])
    assert set(gr["gates"]["G3"]) >= {"out_blind", "yn_blind", "pass"}
    meta = json.loads((b / "qfl_conf" / MODEL / "run_meta.json").read_text())
    p = meta["shard_plan"]
    assert p["cap"] == 100 and p["n_shards"] == 2 == math.ceil(CONF_N[MODEL] / 100)
    assert p["q90"] == max(1421, pipeline["plan_args"]["load"]["max_episode_queries"])


def test_confirmatory_files_and_repair(pipeline):
    d = pipeline["base"] / "qfl_conf" / MODEL
    eps = [r for k in (0, 1) for r in _jsonl(d / f"episodes_shard{k}.jsonl")]
    keys = [(r["game_id"], r["arm"]) for r in eps]
    assert len(keys) == len(set(keys)) == 180 * 22
    s0 = {r["game_id"] for r in _jsonl(d / "episodes_shard0.jsonl")}
    assert len(s0) == 90 and ORPHAN in s0
    assert {r["slurm_job_id"] for r in eps} == {"9003", "9004", "9005"}
    assert sorted(p.name for p in (d / "jobs").iterdir()) == ["9003.json", "9004.json", "9005.json"]
    for k in (0, 1):
        assert (d / f"scores_shard{k}.jsonl").read_text().endswith("\n")
    done = json.loads((d / "DONE.json").read_text())
    assert done["n_episodes"] == 180 and done["n_rows"] == 180 * 22


def test_selfreplay_exact_and_rescore(pipeline):
    d = pipeline["base"] / "qfl_conf" / MODEL
    sr = json.loads((d / "selfreplay.json").read_text())
    assert sr == {"n_episodes": 180, "n_mismatch": 0, "n_cache_miss": 0}
    rs = json.loads((d / "rescore.json").read_text())
    for ro in ("outcome", "yesno"):
        assert rs[ro]["n"] == rs[ro]["n_selected"] == 200 and rs[ro]["share"] == 1.0


def test_analysis_runs_on_the_produced_base(pipeline):
    res = pipeline["res"]
    od = pipeline["out"] / MODEL
    assert (od / "metrics.json").exists() and (od / "report.md").exists()
    st = res["assessability"]
    gr = json.loads((pipeline["base"] / "gates" / MODEL / "gates.json").read_text())
    for ro in ("outcome", "yesno"):
        assert ("G2 (development)" in st[ro]["failed"]) == (not gr["gates"]["G2_dev"][ro])


# ------------------------------------------------------------------------------- known answers
def test_shard_plan_known_answer():
    p = SHARD_PLAN({"max_episode_queries": 1500, "s_per_query": 0.01}, 180, 3600.0)
    assert p["q90"] == 1500 and p["cap"] == 147 and p["n_shards"] == 2      # floor(2880 / 19.5) = 147
    p = SHARD_PLAN({"max_episode_queries": 900, "s_per_query": 0.02}, 1200, 57600.0)
    assert p["q90"] == 1421 and p["cap"] == 1247 and p["n_shards"] == 1     # floor(46080 / 36.946) = 1247


def test_read_jsonl_drops_torn_last_line(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n{"a": 2}\n{"a": 3')
    assert run.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    p.write_text('{"a": 1}\n{"a": 2}\n')
    assert run.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    p.write_text('{"a": 1}\n{"a": \n{"a": 3}\n{"a": 4}\n')
    with pytest.raises(run.Refused):
        run.read_jsonl(p)


def _row(dec, mixed, prem, useful):
    return {"n_decision_steps": dec, "n_mixed_steps": mixed, "n_premature_goal_proposed": prem,
            "n_useful_prereq_proposed": useful}


def test_g3_shares_and_admission():
    ok = [_row(10, 2, 1, 2), _row(10, 2, 1, 2)]                 # shares 0.20, 0.10, 0.20: exactly at the minimums
    low = [_row(10, 2, 1, 2), _row(10, 2, 0, 2)]                # premature share 0.05 on one arm
    g = gates.g3({"out_blind": ok, "yn_blind": ok})
    assert g["pass"] is True and g["out_blind"]["mixed"] == pytest.approx(0.2)
    assert gates.g3({"out_blind": ok, "yn_blind": low})["pass"] is False
    G = {"G0": {"outcome": True, "yesno": True}, "G1": {"outcome": True, "yesno": True},
         "G2_dev": {"outcome": True, "yesno": False}, "G3": {"pass": True}, "G4": {"outcome": True, "yesno": True}}
    assert gates.admit(G) is True
    assert gates.admit({**G, "G2_dev": {"outcome": False, "yesno": False}}) is False
    assert gates.admit({**G, "G3": {"pass": False}}) is False
    assert gates.admit({**G, "G1": {"outcome": True, "yesno": False}}) is False
    assert gates.admit({**G, "G4": {"outcome": False, "yesno": True}}) is False
