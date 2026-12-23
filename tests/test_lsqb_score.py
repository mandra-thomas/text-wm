"""EXP1b part 2: scorer (resume after a kill, clean stop, float checks, device check, run-condition refusal), practice
gates (blind to task-line and card contrasts, known answers on the mock), the power-record rule, the schedule guard and
the job scripts."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path

import pytest

from wf.research.lsq import analysis as A
from wf.research.lsqb import build as B
from wf.research.lsqb import gate as GT
from wf.research.lsqb import guard as GD
from wf.research.lsqb import mock as M
from wf.research.lsqb import params as PR
from wf.research.lsqb import score as SC
from wf.research.lsqb import trigger as T

REPO = Path(__file__).resolve().parents[1]
PARAMS = ("# EXP1b parameters FIXTURE\n- `CARD_80GB`: `H100`\n- `BUDGET_GPUH`: `40`\n"
          "- `QUEUE_ORDER`: `qwen3-8b, qwen3.5-9b, gemma4-31b-it`\n")


def _metrics(qwen_ar="shifts"):
    est = {q: {"reading": {"reply": "shifts", "pf": "shifts", "yn_status": ys}}
           for q, ys in (("Q1", qwen_ar), ("Q2", "does not shift"), ("Q3", "shifts"))}
    cm = {"model": "m", "estimands": est, "decisions": {k: {"category": "A"} for k in
                                                        ("announced_random", "settled_success", "settled_failure")}}
    return {"status": {"qwen3-8b": "complete", "qwen3.5-9b": "complete"}, "models": {"qwen3-8b": cm, "qwen3.5-9b": {
        **cm, "estimands": {q: {"reading": {"reply": "shifts", "pf": "shifts", "yn_status": "does not shift"}}
                            for q in ("Q1", "Q2", "Q3")}}}}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setenv(PR.TEST_ENV, "1")
    pp = tmp_path / "EXP1b_parameters.md"
    pp.write_text(PARAMS)
    mp = tmp_path / "metrics.json"
    mp.write_text(json.dumps(_metrics()))
    rp = tmp_path / "record.json"
    T.write_record(mp, rp)
    SC.reset_stop()
    yield {"params": PR.load(pp), "metrics": mp, "record": rp, "root": tmp_path / "scores"}
    SC.reset_stop()


def _few(monkeypatch, n_eval=3):
    orig = SC.stage_items
    monkeypatch.setattr(SC, "stage_items", lambda st: (orig(st)[0][:n_eval], orig(st)[1]) if st == "evaluation"
                        else orig(st))


def _run(s, be, stage, model="qwen3-8b"):
    return SC.run(be, model, s["root"] / model, s["params"], stage, {"revision": "r", "commit": "c", "env": "e"},
                  s["record"], s["metrics"])


def test_counts():
    c = SC.counts()
    assert c["total"] == 55_968 and c["smoke_prompts"] == 1072
    assert len(SC.token_prompts()) == 1072 + 12 * 376


def test_end_to_end_resume_after_kill_and_clean_stop(setup, monkeypatch):
    s = setup
    _few(monkeypatch)
    out = s["root"] / "qwen3-8b"
    assert _run(s, M.MockBackend(), "smoke") == 0
    sm = json.loads((out / "smoke" / "smoke.json").read_text())
    assert sm["pass"] and sm["n_prompts_timed"] == 1072 and sm["prefix_cache"]["use"] is False
    with pytest.raises(SystemExit, match="gates"):           # evaluation never before the gates
        _run(s, M.MockBackend(), "evaluation")
    # a kill in the middle of practice item 3 (376 prompts per item): two whole records survive, plus a torn line
    with pytest.raises(KeyboardInterrupt):
        _run(s, M.MockBackend(fail_after=2 * 376 + 100), "practice")
    p = out / "practice" / "scores.jsonl"
    with p.open("a") as f:
        f.write('{"item": "torn')
    assert not (out / "gates").exists() and not (out / "practice" / "DONE.json").exists()
    # a clean stop (signal flag) during item 5: that item finishes, then exit 3
    be = M.MockBackend(stop_after=2 * 376 + 10)
    assert _run(s, be, "practice") == SC.EXIT_STOPPED
    assert be.calls == 3 * 376 and len(SC.read_jsonl(p)) == 5
    assert not (out / "practice" / "DONE.json").exists()
    SC.reset_stop()
    be = M.MockBackend()
    assert _run(s, be, "practice") == 0
    assert be.calls == 7 * 376                                # nothing repeated
    recs = SC.read_jsonl(p)
    assert [r["item"] for r in recs] == [it["id"] for it in B.items("practice")]
    done = json.loads((out / "practice" / "DONE.json").read_text())
    assert done["files"]["scores.jsonl"] == SC.LSS.file_sha(p)
    assert (out / "gates" / "qwen3-8b.json").exists()
    # values equal a fresh uninterrupted run (deterministic mock)
    fresh = SC.score_unit(M.MockBackend(), B.items("practice")[2], "practice")
    assert recs[2]["scores"] == fresh
    assert _run(s, M.MockBackend(), "evaluation") == 0
    ev = SC.read_jsonl(out / "evaluation" / "scores.jsonl")
    assert len(ev) == 3 and all(len(r["scores"]) == 536 for r in ev)
    assert (out / "evaluation" / "DONE.json").exists()
    # a done stage is not rescored; a changed file after DONE is refused
    be = M.MockBackend()
    assert _run(s, be, "evaluation") == 0 and be.calls == 0
    with (out / "evaluation" / "scores.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="changed after"):
        _run(s, M.MockBackend(), "evaluation")
    # device check
    with pytest.raises(SystemExit, match="gpu changed"):
        _run(s, M.MockBackend(device="OTHER"), "practice")


def test_finished_smoke_is_reverified(setup, monkeypatch):
    s = setup
    _few(monkeypatch)
    out = s["root"] / "qwen3-8b"
    assert _run(s, M.MockBackend(), "smoke") == 0
    be = M.MockBackend()
    assert _run(s, be, "smoke") == 0 and be.calls == 0           # a finished smoke is returned, not rescored
    with (out / "smoke" / "scores.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="smoke/scores.jsonl changed"):
        _run(s, M.MockBackend(), "smoke")


def test_evaluation_checks_gates_provenance(setup, monkeypatch):
    s = setup
    _few(monkeypatch)
    out = s["root"] / "qwen3-8b"
    for st in ("smoke", "practice"):
        assert _run(s, M.MockBackend(), st) == 0
    gp = out / "gates" / "qwen3-8b.json"
    good = gp.read_text()
    for field, msg in (("run_condition_sha256", "run-condition record changed"),
                       ("practice_scores_sha256", "practice scores changed")):
        g = json.loads(good)
        g[field] = "0" * 64
        gp.write_text(json.dumps(g))
        with pytest.raises(SystemExit, match=msg):
            SC.stage_evaluation(M.MockBackend(), "qwen3-8b", out, s["params"], SC.LSS.file_sha(s["record"]), "r")
    gp.write_text(good)
    assert _run(s, M.MockBackend(), "evaluation") == 0


def test_float_checks_and_tokenization_refusal(setup, monkeypatch):
    s = setup
    for v, msg in (({"lp_yes": math.nan, "lp_no": -1.0}, "non-finite"), ({"lp_yes": 0.1, "lp_no": -3.0}, "above 0"),
                   ({"lp_yes": math.log(0.7), "lp_no": math.log(0.5)}, "above 1")):
        with pytest.raises(SystemExit, match=msg):
            SC.check_value("x", v)
    assert SC.check_value("x", {"lp_yes": math.log(0.6), "lp_no": math.log(0.4)})
    with pytest.raises(SystemExit, match="refused: tokenization|tokenization gate failed"):
        _run(s, M.MockBackend(token_gate_ok=False), "smoke")
    st = PR.status_record(s["root"], "qwen3-8b")
    assert st["status"] == "not assessable (refused: tokenization)"
    with pytest.raises(SystemExit, match="not scored again"):
        _run(s, M.MockBackend(), "smoke")


def test_scorer_refuses_not_run_model(setup):
    s = setup        # qwen3.5-9b: both EXP1 yes/no statuses "does not shift" -> not run under rule W
    assert not T.is_run(T.load_record(s["record"]), "qwen3.5-9b")
    with pytest.raises(SystemExit):
        _run(s, M.MockBackend(), "smoke", model="qwen3.5-9b")
    assert not (s["root"] / "qwen3.5-9b").exists()


@pytest.fixture(scope="module")
def practice_recs():
    return [{"item": it["id"], "scores": SC.score_unit(M.MockBackend(), it, "practice")} for it in B.items("practice")]


def test_gates_known_answers(practice_recs):
    g = GT.compute(practice_recs, "qwen3-8b", "level2_contrast")
    for r in B.READOUTS:
        c = g["readouts"][r]["consequences"]
        assert c["assessable"] and c["polarity_avg"] and c["margin_nats"] == 0.25
    for r in B.POSTERIOR_READOUTS:     # mock copy 0.5, anchor 0: beta_num ~ 0.5, omega ~ 4.1, beta_irr ~ 0
        d = g["number_controls"][r]["description"]
        assert abs(d["beta_num"] - 0.5) < 0.1 and abs(d["omega_nats"] - 4.1) < 0.4 and abs(d["beta_irr"]) < 0.1
        nc = g["number_controls"][r]
        assert nc["PU_a"]["sentence_read"] and nc["PU_o"]["number_overrides_evidence"] and not nc["PU_i"]["any_number_moves"]
    assert g["CS1"]["pass"]


def test_gate_consequences_planted():
    recs = [{"item": it["id"], "scores": SC.score_unit(
        M.MockBackend(M.Truth(ignore_sentence=("STP",), anchor={"YNP": 1.0}, f_agrees_s=("ST0",))), it, "practice")}
        for it in B.items("practice")]
    g = GT.compute(recs, "qwen3-8b", "level2_contrast")
    assert not g["number_controls"]["STP"]["PU_a"]["sentence_read"]           # sentence ignored -> U
    assert "U, stated posterior" in g["number_controls"]["STP"]["PU_a"]["consequence"]
    assert g["number_controls"]["YNP"]["PU_i"]["any_number_moves"]           # anchoring on the irrelevant number
    assert not g["readouts"]["ST0"]["consequences"]["polarity_avg"]           # G2 failure -> positive question
    assert g["readouts"]["YN0"]["consequences"]["polarity_avg"]


def test_gates_never_read_goal_or_card(practice_recs):
    assert all(B.parse_key(k)[1].arm in ("neutral", "label", "ctl") for r in practice_recs for k in r["scores"])
    bad = [{**r, "scores": {**r["scores"], "ST0:goal|2|H0|A|s": {"lp_yes": -0.1, "lp_no": -3.0}}} for r in practice_recs]
    with pytest.raises(ValueError, match="gate input"):
        GT.compute(bad, "qwen3-8b", "level2_contrast")
    bad = [{**r, "scores": {**r["scores"], "YN0:card|v|H0|A|f": {"lp_yes": -0.1, "lp_no": -3.0}}} for r in practice_recs]
    with pytest.raises(ValueError):
        GT.compute(bad, "qwen3-8b", "level2_contrast")
    src = (REPO / "wf/research/lsqb/gate.py").read_text()
    assert not re.search(r"[\"'](goal|card)\b", src)            # no goal or card key is ever built in the gate code


def test_power_record_rule(practice_recs):
    # ST0 = YN0 exactly: the ratios are 1, f = d_min sigma / |mu|
    same = [{**r, "scores": {**r["scores"], **{k.replace("YN0:", "ST0:", 1): v for k, v in r["scores"].items()
                                               if k.startswith("YN0:")}}} for r in practice_recs]
    pr = GT.compute(same, "qwen3-8b", "level2_contrast")["power_record"]
    assert set(pr["readouts"]["ST0"]) == {"S1", "S2", "S3", "S5"}       # no entry for EXP1's Q6 (no EXP1b estimand)
    for sname, q in GT.POWER_ESTIMANDS.items():
        mu, sig = A.STORED_MU_SD["qwen3-8b"][q]
        e = pr["readouts"]["ST0"][sname]
        assert e["Q"] == q and e["f"] == pytest.approx(A.D_MIN * sig / abs(mu), rel=1e-9)
        assert e["low_power"] is (e["f"] > A.LOW_POWER)
        assert e["low_power_with_N"] is (e["f_with_N"] > A.LOW_POWER)
    # a new readout whose settled range has the opposite sign: negative projection -> None, never False
    flip = [{**r, "scores": {**r["scores"], **{k.replace("YN0:", "STP:", 1): {"lp_yes": v["lp_no"], "lp_no": v["lp_yes"]}
                                               for k, v in r["scores"].items() if k.startswith("YN0:")}}}
            for r in practice_recs]
    pols = {r: True for r in B.READOUTS}
    pr = GT.power_record(flip, pols, "qwen3-8b")
    assert all(e["low_power"] is None and e["projection"] == "negative" for e in pr["readouts"]["STP"].values())
    assert all(e["low_power_with_N"] is None and e["projection_with_N"] == "negative"
               for e in pr["readouts"]["STP"].values())
    # a model without stored values: None
    pr = GT.power_record(practice_recs, pols, "no-such-model")
    assert all(v["_all"]["low_power"] is None for v in pr["readouts"].values())
    # an undefined projection (zero reference range) -> None
    assert math.isnan(GT._projection(1.0, 1.0, 1.0, 1.0, 1.0, 0.0, A.D_MIN))


def _git(d, *a):
    subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True)


def test_schedule_guard(tmp_path):
    code = tmp_path / "code"
    code.mkdir()
    (code / "wf").symlink_to(REPO / "wf")
    _git(code, "init", "-q")
    _git(code, "config", "user.email", "t@t")
    _git(code, "config", "user.name", "t")
    mp = tmp_path / "metrics.json"
    with pytest.raises(SystemExit, match="not set"):
        GD.check(code, None)
    with pytest.raises(SystemExit, match="does not exist"):
        GD.check(code, mp)
    mp.write_text(json.dumps(_metrics()))
    with pytest.raises(SystemExit, match="record .* does not exist"):
        GD.check(code, mp)
    rp = code / GD.RECORD
    rp.parent.mkdir(parents=True)
    T.write_record(mp, rp)
    with pytest.raises(SystemExit, match="not committed"):
        GD.check(code, mp)
    _git(code, "add", GD.RECORD)
    _git(code, "commit", "-q", "-m", "r")
    assert GD.check(code, mp)["design"] == "EXP1b"
    mp.write_text(json.dumps(_metrics(qwen_ar="does not shift")))            # another metrics file: hash differs
    with pytest.raises(SystemExit, match="SHA-256"):
        GD.check(code, mp)
    mp.write_text(json.dumps(_metrics()))
    rp.write_text(rp.read_text() + " ")                                # uncommitted change to the record
    with pytest.raises(SystemExit, match="differs from its commit"):
        GD.check(code, mp)
    # the submit script runs the guard first, for every mode (smoke included)
    _git(code, "checkout", "--", GD.RECORD)
    env = {**os.environ, "EXP1B_ROOT": str(tmp_path), "EXP1B_CODE": str(code), "EXP1B_SERVE_ENV": str(
        Path(os.sys.executable).parents[1]), "EXP1B_HF_CACHE": "x", "EXP1B_GUARD_ONLY": "1", "PYTHONPATH": str(REPO)}
    sh = str(REPO / "pace/EXP1b_submit.sh")
    for mode in ("smoke", "project", "main", "analysis", "exclude-pending", "trigger"):
        r = subprocess.run(["bash", sh, mode], env={**env, "EXP1B_EXP1_METRICS": str(tmp_path / "none.json")},
                           capture_output=True, text=True)
        assert r.returncode != 0 and "schedule guard" in r.stderr + r.stdout, (mode, r.stderr)
    r = subprocess.run(["bash", sh, "smoke"], env={**env, "EXP1B_EXP1_METRICS": str(mp)}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_job_scripts():
    sub = (REPO / "pace/EXP1b_submit.sh").read_text()
    job = (REPO / "pace/EXP1b_gpu.sbatch").read_text()
    for f in ("pace/EXP1b_submit.sh", "pace/EXP1b_gpu.sbatch", "pace/EXP1b_analysis.sbatch"):
        assert subprocess.run(["bash", "-n", str(REPO / f)]).returncode == 0
    assert sub.count("sbatch --parsable") == 1 and '"--exclude=${EXCL}"' in sub
    # both L40S nodes with uncorrectable ECC errors (22 Dec) are excluded by default, on every sbatch and on pending jobs
    m = re.search(r'^EXCL="\$\{EXCLUDE_NODES:-([^}]*)\}"$', sub, re.M)
    assert m and set(m.group(1).split(",")) == {"atl1-1-03-004-21-0", "atl1-1-03-004-23-0"}
    assert 'ExcNodeList="${EXCL}"' in sub and sub.count("EXCL=") == 1
    # the clean-stop exit code is the literal 3 in both the scorer and the job script
    assert SC.EXIT_STOPPED == 3 and "(( rc == 3 ))" in job
    assert sub.index("lsqb.guard") < sub.index('case "${MODE}"')
    assert re.search(r"gemma4-31b-it\) echo \"\$\{EXP1B_PART_H100:-ice-gpu\} gpu-h100 H100\"", sub)
    assert '--mem="$(mem_of' in sub and "ROSTER[sys.argv[1]].mem_gb" in sub
    for mode in ("trigger", "smoke", "project", "main", "analysis", "exclude-pending"):
        assert re.search(rf"^  {mode}\)", sub, re.M), mode
    assert "lsqb.guard" in job and "SLURM_MEM_PER_NODE" in job and "gpu_min_gb" in job and "(( rc == 3 ))" in job
    assert "/Users/" not in sub + job


def test_dg1_own_record_and_model_list(tmp_path):
    """Deviation D-G1: a root scored under its own committed record (EXP1B_RECORD_REL) and restricted to named models
    (EXP1B_ONLY_MODELS); the defaults leave the original record and model list unchanged."""
    code = tmp_path / "code"
    code.mkdir()
    (code / "wf").symlink_to(REPO / "wf")
    (code / "pace").mkdir()
    for f in ("EXP1b_submit.sh", "EXP1b_gpu.sbatch", "EXP1b_analysis.sbatch", "_common.sh"):
        (code / "pace" / f).write_text((REPO / "pace" / f).read_text())
    pp = "notes/research/paperA_cpu/designs/EXP1b_parameters.md"
    (code / pp).parent.mkdir(parents=True)
    (code / pp).write_text((REPO / pp).read_text())
    mp = tmp_path / "metrics.json"
    mp.write_text(json.dumps(_metrics()))
    alt = "notes/research/paperA_cpu/designs/EXP1b_run_condition_alt.json"
    T.write_record(mp, code / GD.RECORD)
    T.write_record(mp, code / alt)
    _git(code, "init", "-q")
    _git(code, "config", "user.email", "t@t")
    _git(code, "config", "user.name", "t")
    _git(code, "add", "-A")
    _git(code, "commit", "-q", "-m", "r")
    _git(code, "tag", "research-EXP1b-state-posterior-deviation-test")
    root = tmp_path / "root"
    root.mkdir()
    env = {**os.environ, "EXP1B_ROOT": str(root), "EXP1B_CODE": str(code), "EXP1B_SERVE_ENV": str(
        Path(os.sys.executable).parents[1]), "EXP1B_HF_CACHE": "x", "EXP1B_EXP1_METRICS": str(mp),
        "PYTHONPATH": str(REPO)}
    sh = str(code / "pace/EXP1b_submit.sh")

    def project(**kw):
        r = subprocess.run(["bash", sh, "project"], env={**env, **kw}, capture_output=True, text=True)
        return r.returncode, [ln.split()[0] for ln in r.stdout.splitlines() if ln.split() and ln.split()[0] in PR.MODELS], r.stdout + r.stderr

    rc, ms, _ = project()
    assert rc == 0 and ms == ["qwen3-8b", "gemma4-31b-it"]       # qwen3.5-9b "not run" in this record; gemma absent = run
    rc, ms, _ = project(EXP1B_RECORD_REL=alt, EXP1B_ONLY_MODELS="gemma4-31b-it")
    assert rc == 0 and ms == ["gemma4-31b-it"]
    rc, ms, out = project(EXP1B_ONLY_MODELS="gemma-x")
    assert ms == [] and "unknown model" in out
    rc, _, out = project(EXP1B_RECORD_REL="notes/other.json")
    assert rc != 0 and "not an EXP1b run-condition record path" in out
    rc, _, out = project(EXP1B_RECORD_REL="notes/research/paperA_cpu/designs/EXP1b_run_condition_missing.json")
    assert rc != 0 and "schedule guard" in out
    for f in ("EXP1b_submit.sh", "EXP1b_gpu.sbatch", "EXP1b_analysis.sbatch"):
        t = (REPO / "pace" / f).read_text()
        assert f'RECORD_REL="${{EXP1B_RECORD_REL:-{GD.RECORD}}}"' in t, f
    assert 'EXP1B_RECORD_REL="${RECORD_REL}"' in (REPO / "pace/EXP1b_submit.sh").read_text()
