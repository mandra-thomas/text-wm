"""EXP1b end to end through the real file formats: mock scorer (smoke, practice with the gates file, evaluation) ->
gates file as `lsqb.gate.compute` writes it -> the analysis, run with the flags of pace/EXP1b_analysis.sbatch. No
hand-built gate dict: every gate value the analysis reads comes from the scorer's gates file."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from wf.research.lsqb import analysis as A
from wf.research.lsqb import build as B
from wf.research.lsqb import mock as M
from wf.research.lsqb import params as PR
from wf.research.lsqb import score as SC
from wf.research.lsqb import trigger as T

REPO = Path(__file__).resolve().parents[1]
PARAMS = ("# EXP1b parameters FIXTURE\n- `CARD_80GB`: `H100`\n- `BUDGET_GPUH`: `40`\n"
          "- `QUEUE_ORDER`: `qwen3-8b, qwen3.5-9b, gemma4-31b-it`\n")
MODEL = "qwen3-8b"


def _metrics():
    est = {q: {"reading": {"reply": "shifts", "pf": "shifts", "yn_status": ys}}
           for q, ys in (("Q1", "shifts"), ("Q2", "does not shift"), ("Q3", "shifts"))}
    cm = {"model": "m", "estimands": est, "decisions": {k: {"category": "A"} for k in
                                                        ("announced_random", "settled_success", "settled_failure")}}
    return {"status": {MODEL: "complete", "qwen3.5-9b": "complete"}, "models": {MODEL: cm, "qwen3.5-9b": {
        **cm, "estimands": {q: {"reading": {"reply": "shifts", "pf": "shifts", "yn_status": "does not shift"}}
                            for q in ("Q1", "Q2", "Q3")}}}}


def _analysis_flags() -> list[str]:
    """The flags of the analysis command in pace/EXP1b_analysis.sbatch."""
    txt = (REPO / "pace/EXP1b_analysis.sbatch").read_text().replace("\\\n", " ")
    line = next(x for x in txt.splitlines() if "-m wf.research.lsqb.analysis" in x)
    return re.findall(r"(--[a-z][a-z0-9-]*)", line)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    mp_ = pytest.MonkeyPatch()
    mp_.setenv(PR.TEST_ENV, "1")
    tmp = tmp_path_factory.mktemp("e2e")
    (tmp / "EXP1b_parameters.md").write_text(PARAMS)
    (tmp / "metrics.json").write_text(json.dumps(_metrics()))
    T.write_record(tmp / "metrics.json", tmp / "record.json")
    params = PR.load(tmp / "EXP1b_parameters.md")
    root = tmp / "scores"
    # planted: STP ignores the stated sentence (PU-a fails); YNP anchors on the irrelevant number (PU-i passes)
    truth = M.Truth(ignore_sentence=("STP",), anchor={"YNP": 1.0})
    SC.reset_stop()
    for stage in ("smoke", "practice", "evaluation"):
        rc = SC.run(M.MockBackend(truth, device="MOCK-H100"), MODEL, root / MODEL, params, stage,
                    {"revision": "r", "commit": "c", "env": "e"}, tmp / "record.json", tmp / "metrics.json")
        assert rc == 0
    rcd = T.load_record(tmp / "record.json", tmp / "metrics.json")
    for m in PR.MODELS:
        if m != MODEL and PR.model_status(root, m, params, complete=False, run_condition=rcd) == "incomplete":
            PR.mark_not_run(root, m, "budget", params)
    vals = {"--root": root, "--params": tmp / "EXP1b_parameters.md", "--run-condition": tmp / "record.json",
            "--exp1-metrics": tmp / "metrics.json", "--out": tmp / "analysis"}
    argv = [x for f in _analysis_flags() for x in (f, str(vals[f]))]
    assert A.main(argv) == 0
    yield {"root": root, "out": tmp / "analysis", "argv": argv, "params": params, "rcd": rcd,
           "metrics": json.loads((tmp / "analysis" / "metrics.json").read_text()),
           "gates": json.loads((root / MODEL / "gates" / f"{MODEL}.json").read_text())}
    mp_.undo()


def test_sbatch_flags_are_the_analysis_command_line():
    flags = _analysis_flags()
    ap_flags = {"--root", "--params", "--run-condition", "--exp1-metrics", "--out"}
    assert set(flags) == ap_flags and len(flags) == len(ap_flags)
    with pytest.raises(SystemExit):                       # the real parser refuses a guessed flag
        A.main(["--scores", "x"])


def test_records_and_done_carry_run_id_and_device(run):
    d = run["root"] / MODEL
    meta = json.loads((d / "run_meta.json").read_text())
    done = json.loads((d / "evaluation" / "DONE.json").read_text())
    assert meta["run_id"].startswith(f"EXP1b-{MODEL}-") and done["run_id"] == meta["run_id"]
    assert done["device"] == "MOCK-H100"
    for stage in ("smoke", "practice", "evaluation"):
        recs = SC.read_jsonl(d / stage / "scores.jsonl")
        assert recs and all(r["run_id"] == meta["run_id"] and r["device"] == "MOCK-H100" for r in recs)
    assert len(SC.read_jsonl(d / "evaluation" / "scores.jsonl")) == len(B.items("evaluation"))


def test_gates_file_is_part2_format_and_read_exactly(run):
    g, m = run["gates"], run["metrics"]["models"][MODEL]
    assert "number_controls" in g and "PU" not in g
    assert m["status"] == "complete"
    nc = g["number_controls"]
    for r in B.POSTERIOR_READOUTS:
        assert m["PU"][r] == {"PU_a": nc[r]["PU_a"]["sentence_read"],
                              "PU_o": nc[r]["PU_o"]["number_overrides_evidence"],
                              "PU_i": nc[r]["PU_i"]["any_number_moves"]}
    # planted known answers, through the files
    assert m["PU"]["STP"]["PU_a"] is False and m["PU"]["YNP"]["PU_a"] is True
    assert m["PU"]["YNP"]["PU_i"] is True and m["PU"]["STP"]["PU_i"] is False
    for r in B.READOUTS:
        lg = g["readouts"][r]["ls_gates"]
        assert m["gates"][r]["evaluate"] == lg["evaluate"] and m["gates"][r]["readout"] == lg["readout"]
        assert m["margins"][r] == pytest.approx(lg["margin"]["definitions"][lg["margin"]["selected"]]["margin_nats"])
    assert m["CS"]["CS1"] == g["CS1"]["pass"]
    assert m["power_record"] == g["power_record"]
    assert set(run["metrics"]["status"]) == set(PR.MODELS)
    assert (run["out"] / "SHA256SUMS").exists() and (run["out"] / "report.md").exists()


def test_adapter_is_idempotent_and_refuses_unknown(run):
    v = A.gates_view(run["gates"])
    assert A.gates_view(v) is v
    with pytest.raises(SystemExit, match="unknown format"):
        A.gates_view({"readouts": run["gates"]["readouts"]})
    bad = json.loads(json.dumps(run["gates"]))
    bad["CS1"]["pass"] = not bad["CS1"]["pass"]
    with pytest.raises(SystemExit, match="CS1"):
        A.gates_view(bad)


def test_analysis_runs_once_and_refuses_mixed_backend(run, tmp_path):
    with pytest.raises(SystemExit, match="runs once"):
        A.main(run["argv"])
    d = run["root"] / MODEL / "evaluation"
    recs = SC.read_jsonl(d / "scores.jsonl")
    recs[5]["run_id"] = "EXP1b-other-run"
    with pytest.raises(SystemExit, match="one backend"):
        A.check_one_backend(json.loads((d / "DONE.json").read_text()), recs, MODEL)


def test_scorer_refuses_resume_onto_records_of_another_run(run):
    p = run["root"] / MODEL / "evaluation" / "scores.jsonl"
    with pytest.raises(SystemExit, match="run_id"):
        SC.score_items(p, B.items("evaluation"), "evaluation", M.MockBackend(device="MOCK-H100"), run_id="other")


# ---------------------------------------------------------------------------- deviation D-A1 (model-list input only)


def _da1_module():
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location("exp1b_analysis_subset", REPO / "pace" / "EXP1b_analysis_subset.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod      # dataclasses resolve the module of SubsetParams through sys.modules
    spec.loader.exec_module(mod)
    return mod


def _canon(x):
    return json.dumps(json.loads(json.dumps(x)), sort_keys=True)


def test_da1_subset_runs_frozen_analysis_with_identical_per_model_output(run, tmp_path):
    import hashlib
    import shutil
    DA = _da1_module()
    root = tmp_path / "scores"
    shutil.copytree(run["root"], root)
    shutil.rmtree(root / "status")                         # the other models incomplete and unmarked, as on the cluster
    a = dict(zip(run["argv"][::2], run["argv"][1::2]))
    args = lambda out: ["--root", str(root), "--params", a["--params"], "--run-condition", a["--run-condition"],  # noqa: E731
                        "--exp1-metrics", a["--exp1-metrics"], "--out", str(out)]
    with pytest.raises(SystemExit, match="incomplete and not marked"):   # the frozen entry point refuses
        A.main(args(tmp_path / "frozen_out"))
    for bad, msg in (("qwen3-8b,mistral-7b", "not in MODELS"), ("qwen3-8b,qwen3-8b", "each once"),
                     ("qwen3-8b,gemma4-31b-it", "incomplete and not marked")):
        with pytest.raises(SystemExit, match=msg):
            DA.main(["--models", bad, "--record", str(tmp_path / "r_bad.json")] + args(tmp_path / "bad_out"))
        assert not (tmp_path / "bad_out" / "metrics.json").exists() and not (tmp_path / "r_bad.json").exists()
        assert PR.load(a["--params"]).model_tags == PR.MODELS            # the frozen loader is restored
    out, rec = tmp_path / "out", tmp_path / "rec.json"
    assert DA.main(["--models", MODEL, "--record", str(rec)] + args(out)) == 0
    assert {f.name for f in out.iterdir()} == {"metrics.json", "report.md", "SHA256SUMS"}
    m = json.loads((out / "metrics.json").read_text())
    assert set(m["status"]) == {MODEL} and m["params_sha256"] == run["params"].sha256
    assert m["params"]["not_in_this_run"] == ["qwen3.5-9b", "gemma4-31b-it"]
    r = json.loads(rec.read_text())
    assert r["analysed"] == [MODEL] and "wf.research.lsqb.analysis" in r["module_sha256"]
    assert r["outputs_sha256"]["metrics.json"] == hashlib.sha256((out / "metrics.json").read_bytes()).hexdigest()
    # identical per-model output to the frozen analysis of the full set with the other models marked
    assert _canon(m["models"][MODEL]) == _canon(run["metrics"]["models"][MODEL])
    assert not any(v["the_models_allowed"] for k, v in m["summary"].items() if "|" in k)
    with pytest.raises(SystemExit, match="runs once"):
        DA.main(["--models", MODEL, "--record", str(tmp_path / "rec3.json")] + args(out))
    with pytest.raises(SystemExit, match="exists"):
        DA.main(["--models", MODEL, "--record", str(rec)] + args(tmp_path / "out3"))
