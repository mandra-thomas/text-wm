"""NGC4666 revision 4 (owner decisions of 2026-12-20, before any score): the values fixed in the note, budget
accounting (sacct authoritative, conservative fallbacks, reconciliation record; clarification 28) and the G5 re-check
before a cached full-run job (clarification 27). A fake `sacct` script stands in for the scheduler."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.test_ngc_runner import FakeScorer, a2_for, finish_core, fixture, frozen, params_file
from wf.research.ngc import budget as Bu
from wf.research.ngc import chain as C
from wf.research.ngc import params as P
from wf.research.ngc import runner as R


# ---------------- the values fixed in the note (revision 4) ----------------

def test_revision4_values_are_fixed_in_code(tmp_path):
    assert P.FROZEN_G5_CACHED_ROUTINE == "offered"
    assert P.FROZEN_ZONE_BOUNDS == (-0.25, 0.25, 0.75, 1.25)
    assert P.FROZEN_DECISION_LEVEL == pytest.approx(1 - 0.05 / 3)
    assert P.FROZEN_M4 == "excluded"
    a1 = tmp_path / "A1.json"
    a1.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 50}))
    prm = P.load_params(a1)  # the real constants, no monkeypatch
    assert prm.M4 == "excluded" and prm.candidate_models() == P.CORE_MODELS
    assert prm.cached_offered() and set(prm.decision_level) == set(P.CORE_MODELS)
    assert all(P.M4_MODEL not in ms for ms, _, _ in prm.ladder().values())
    a1.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 50, "M4": "included"}))
    with pytest.raises(ValueError, match="frozen note"):
        P.load_params(a1)


# ---------------- budget accounting ----------------

def fake_sacct(tmp_path: Path, lines: list[str], rc: int = 0, name: str = "sacct") -> str:
    f = tmp_path / name
    f.write_text("#!/bin/bash\ncat <<'EOF'\n" + "".join(x + "\n" for x in lines) + "EOF\nexit " + str(rc) + "\n")
    f.chmod(0o755)
    return str(f)


def session(out: Path, step: str, job_id: str | None, t0: float, hours: float, ended: bool = True) -> None:
    d = out / step
    d.mkdir(parents=True, exist_ok=True)
    s = f"s:{step}:{t0}"
    R.log_event(d, t=t0, event="start", session=s, slurm_job_id=job_id)
    R.log_event(d, t=t0 + hours * 3600, event="end" if ended else "heartbeat", session=s)


def submitted(out: Path, step: str, job_id: str, minutes: int | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    ev = {"t": 0.0, "action": "submitted", "step": step, "job_id": job_id}
    if minutes is not None:
        ev["minutes"] = minutes
    with open(out / C.CHAIN_LOG, "a") as fh:
        fh.write(json.dumps(ev) + "\n")


def tres(g: int) -> str:
    return f"billing=8,cpu=8,gres/gpu:l40s={g},gres/gpu={g},mem=64G,node=1"


def test_sacct_is_authoritative_takes_the_max_with_logs_and_ignores_foreign_rows(tmp_path):
    out = tmp_path / "o"
    session(out, "smoke_qwen3-8b", "11", 0.0, 1.0)
    session(out, "smoke_qwen3.5-9b", "12", 10_000.0, 1.5)
    session(out, "smoke_llama3.1-8b", "13", 20_000.0, 0.5)
    sa = fake_sacct(tmp_path, [f"11|ngc4666-smoke|7200|{tres(1)}|COMPLETED",   # sacct 2.0 > logged 1.0
                               f"12|ngc4666-smoke|1800|{tres(2)}|COMPLETED",   # 0.5 h x 2 GPUs = 1.0 < logged 1.5
                               f"13|someone-else|99999|{tres(1)}|COMPLETED",   # foreign name: never trusted
                               f"14|ngc4666-smoke|3600|{tres(1)}|COMPLETED"])  # not a study job: not counted
    acc = Bu.accounting(out, env={}, sacct=sa)
    assert acc["mode"] == Bu.MODE_SACCT
    by = {j["job_id"]: j for j in acc["jobs"]}
    assert set(by) == {"11", "12", "13"}
    assert by["11"]["counted_hours"] == pytest.approx(2.0) and by["11"]["source"] == "sacct"
    assert by["12"]["counted_hours"] == pytest.approx(1.5) and by["12"]["sacct_hours"] == pytest.approx(1.0)
    assert by["13"]["source"].startswith("fallback") and by["13"]["counted_hours"] == pytest.approx(0.85)  # 0.5 + 0.35 (confirm O1)
    assert acc["total"] == pytest.approx(2.0 + 1.5 + 0.85)
    assert acc["sacct_total"] == pytest.approx(3.0)
    # the own job (review m2): only its finished instances count (here all of it: COMPLETED); the runner adds its
    # current session from NGC_T0
    own = Bu.accounting(out, exclude_job="11", env={}, sacct=sa)
    assert own["total"] == pytest.approx(2.0 + 1.5 + 0.85)
    assert next(j for j in own["jobs"] if j["job_id"] == "11")["source"] == "sacct (own job: earlier instances only)"
    # a restriction to smoke steps; a core step is not a smoke step
    session(out, "core_qwen3-8b", "15", 30_000.0, 1.0)
    assert Bu.accounting(out, env={}, sacct=sa, steps_prefix="smoke_")["total"] == pytest.approx(4.35)  # 2.0 + 1.5 + 0.85


def test_gpu_count_parsing():
    for t, g in ((tres(1), 1), (tres(2), 2), ("billing=4,cpu=4,gres/gpu=1,mem=1G", 1),
                 ("billing=4,cpu=4,gres/gpu:h100=4,mem=1G", 4)):
        assert max(int(x) for x in Bu.GPU_RE.findall(t)) == g


def test_sacct_failure_falls_back_conservatively(tmp_path):
    out = tmp_path / "o"
    session(out, "core_qwen3-8b", "21", 0.0, 1.0)                 # ended: logged + 0.35 (confirm O1)
    session(out, "core_llama3.1-8b", "22", 10_000.0, 0.5, False)  # killed: max(logged + 0.35, granted 120 min)
    submitted(out, "core_llama3.1-8b", "22", 120)
    submitted(out, "core_qwen3.5-9b", "23", 60)                   # no log at all: granted 60 min
    submitted(out, "bracket_qwen3-8b", "24", None)                # pre-revision-4 log, no minutes: script default
    with open(out / C.CHAIN_LOG) as fh:
        assert len(fh.readlines()) == 3
    acc = Bu.accounting(out, env={}, sacct=fake_sacct(tmp_path, ["junk"], rc=1))
    assert acc["mode"] == Bu.MODE_FALLBACK and "failed" in acc["sacct_error"]
    by = {j["job_id"]: j["counted_hours"] for j in acc["jobs"]}
    assert by == pytest.approx({"21": 1.35, "22": 2.0, "23": 1.0, "24": C.WALL_MIN["bracket"] / 60})
    # sacct missing while inside a Slurm job: the same fallback
    acc2 = Bu.accounting(out, env={"SLURM_JOB_ID": "99"}, sacct=str(tmp_path / "no-sacct"))
    assert acc2["mode"] == Bu.MODE_FALLBACK and acc2["total"] == pytest.approx(acc["total"])


def test_no_scheduler_sums_the_logs_as_before(tmp_path):
    """Review m1: the logs mode only when no Slurm job id is known anywhere; with ids and no sacct: the fallback."""
    out = tmp_path / "o"
    session(out, "core_qwen3-8b", None, 0.0, 1.0)
    session(out, "core_llama3.1-8b", None, 10_000.0, 0.25, False)
    acc = Bu.accounting(out, env={}, sacct=str(tmp_path / "no-sacct"))
    assert acc["mode"] == Bu.MODE_LOGS and acc["total"] == pytest.approx(1.25)
    assert R.study_hours(out) == pytest.approx(1.25)  # the hermetic test environment: no scheduler
    # a session with a job id: fallback (logged + allowance), the id-less ones logged + allowance each
    session(out, "core_qwen3.5-9b", "21", 20_000.0, 1.0)
    acc = Bu.accounting(out, env={}, sacct=str(tmp_path / "no-sacct"))
    assert acc["mode"] == Bu.MODE_FALLBACK and acc["total"] == pytest.approx(1.35 + 1.25 + 0.2)  # confirm O1: 1.0 + 0.35
    # a chain submission alone (no log): fallback, its granted wall time
    out2 = tmp_path / "o2"
    session(out2, "core_qwen3-8b", None, 0.0, 1.0)
    submitted(out2, "core_qwen3.5-9b", "23", 60)
    acc = Bu.accounting(out2, env={}, sacct=str(tmp_path / "no-sacct"))
    assert acc["mode"] == Bu.MODE_FALLBACK and acc["total"] == pytest.approx(1.1 + 1.0)
    # a refusal record alone: fallback, time to refusal + allowance
    out3 = tmp_path / "o3"
    assert Bu.record_refusal(out3, "guard", "x", env={"SLURM_JOB_ID": "31", "NGC_T0": "0", "NGC_JOB_STEP": "s"})
    acc = Bu.accounting(out3, env={}, sacct=str(tmp_path / "no-sacct"))
    assert acc["mode"] == Bu.MODE_FALLBACK and [j["job_id"] for j in acc["jobs"]] == ["31"]


def test_runner_excludes_its_own_job_and_logs_the_budget_mode(tmp_path, monkeypatch):
    params = params_file(tmp_path, B_h=3.0)
    fails, succ = fixture()
    out = tmp_path / "out"
    session(out, "smoke_qwen3-8b", "31", 0.0, 1.0)
    sa = fake_sacct(tmp_path, [f"31|ngc4666-smoke|3600|{tres(1)}|COMPLETED",
                               f"77|ngc4666-core|36000|{tres(1)}|RUNNING"])  # the own job: 10 h so far
    monkeypatch.setenv("NGC_SACCT", sa)
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=FakeScorer, failures=fails,
                    successes=succ)
    assert res["status"] == "complete"
    ev = [e for e in R.read_rows(out / "core_qwen3-8b" / R.LOG) if e.get("event") == "budget"]
    assert len(ev) == 1 and ev[0]["mode"] == Bu.MODE_SACCT and ev[0]["excluded_job"] == "77"
    assert ev[0]["spent"] == pytest.approx(1.0)
    # sacct says the study's other jobs used B: the job refuses to start
    sa2 = fake_sacct(tmp_path, [f"31|ngc4666-smoke|10800|{tres(1)}|COMPLETED"], name="sacct2")
    monkeypatch.setenv("NGC_SACCT", sa2)
    monkeypatch.setenv("SLURM_JOB_ID", "78")
    res = R.run_job("core", "llama3.1-8b", params, out, a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ)
    assert res == {"status": "budget_cap", "exit": R.EXIT_BUDGET}
    st = json.loads((out / "core_llama3.1-8b" / R.STATUS).read_text())
    assert st["budget_mode"] == Bu.MODE_SACCT and st["spent"] >= 3.0


def test_reconciliation_record(tmp_path):
    out = tmp_path / "o"
    session(out, "smoke_qwen3-8b", "41", 0.0, 1.0)
    session(out, "smoke_llama3.1-8b", "42", 10_000.0, 0.5)
    submitted(out, "smoke_qwen3.5-9b", "43", 120)
    sa = fake_sacct(tmp_path, [f"41|ngc4666-smoke|3960|{tres(1)}|COMPLETED",
                               f"42|ngc4666-smoke|1800|{tres(1)}|COMPLETED"])
    rec = Bu.reconcile(out, 1.5, ledger_hours=1.9, env={}, sacct=sa)
    on_disk = json.loads((out / Bu.RECONCILIATION).read_text())
    assert on_disk["counted_total"] == pytest.approx(rec["counted_total"])
    assert rec["mode"] == Bu.MODE_SACCT and rec["jobs_without_sacct"] == ["43"]
    assert rec["sacct_total"] == pytest.approx(1.6) and rec["sacct_total_exceeds_B"] is True
    assert rec["counted_total"] == pytest.approx(1.6 + 2.0)  # 43: no log, no sacct row -> its granted 120 min
    assert rec["ledger_minus_sacct"] == pytest.approx(0.3)
    j41 = next(j for j in rec["jobs"] if j["job_id"] == "41")
    assert j41["log_minus_sacct"] == pytest.approx(-0.1)
    # clarification 31: the ledger (1.9 h) differs from the hours issued so far (0): flag, no command
    assert rec["ledger_basis_hours"] == 0 and rec["ledger_minus_basis"] == pytest.approx(1.9)
    assert rec["ledger_flag"] is True and rec["ledger_command"] is None
    assert rec["ledger_pending_hours"] == pytest.approx(1.6) and not (out / Bu.LEDGER_ISSUED).exists()
    # the ledger agrees with the basis (nothing recorded yet): the whole sacct total, once
    rec = Bu.reconcile(out, 1.5, ledger_hours=0.0, env={}, sacct=sa)
    assert rec["ledger_command"] == ('python ledger/ledger.py actual NGC4666 1.600 --jobs 41,42 '
                                     '--note "sacct increment 1"')
    assert rec["ledger_delta_jobs"] == pytest.approx({"41": 1.1, "42": 0.5}) and rec["ledger_flag"] is False
    assert len(Bu.ledger_issued(out)) == 1 and rec["ledger_issued"][0]["hours"] == pytest.approx(1.6)


def test_chain_writes_the_reconciliation_when_a_phase_ends(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    for m in params.candidate_models():
        R.write_status(out, "smoke", m, "complete")
    res = C.advance("smoke", params, None, out, submit=lambda s, m, e: pytest.fail("nothing to submit"))
    assert res["reason"] == "phase finished"
    rec = json.loads((out / Bu.RECONCILIATION).read_text())
    assert rec["mode"] == Bu.MODE_LOGS and rec["trigger"] == "smoke: phase finished" and rec["B_gpu_hours"] == 100.0
    log = [json.loads(x) for x in (out / C.CHAIN_LOG).read_text().splitlines()]
    assert [e["action"] for e in log] == ["stop", "reconciled"]
    # the CLI command
    a1 = tmp_path / "A1c.json"
    a1.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 42.0}))
    assert C.main(["reconcile", "--out", str(out), "--params", str(a1), "--ledger-hours", "0"]) == 0
    assert json.loads((out / Bu.RECONCILIATION).read_text())["B_gpu_hours"] == 42.0


def test_job_name_prefix_agrees_with_the_chain():
    assert Bu.JOB_NAME_PREFIX == C.JOB_NAME_PREFIX


# ---------------- G5 re-check before a cached full-run job (clarification 27) ----------------

def smoke_rows(out: Path, model: str, cached_shift: float) -> None:
    d = R.job_dir(out, "smoke", model)
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(3):
        for c in ("neutral", "real"):
            for ro in ("cand", "yn"):
                b = {"id": f"i{i}", "set": "failure", "cond": c, "readout": ro}
                rows += [{**b, "routine": "plain", "L": 1.0}, {**b, "routine": "cached", "L": 1.0 + cached_shift}]
    (d / R.ROWS).write_text("".join(json.dumps(r) + "\n" for r in rows))


def _core(tmp_path, out, params, g5_claim):
    fails, succ = fixture()
    return R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params, g5={"qwen3-8b": g5_claim}),
                     scorer_factory=FakeScorer, failures=fails, successes=succ)


def test_g5_claim_without_smoke_rows_is_refused(tmp_path):
    params = params_file(tmp_path)
    with pytest.raises(SystemExit, match="G5 check refused"):
        _core(tmp_path, tmp_path / "o", params, True)
    assert not (tmp_path / "o" / "core_qwen3-8b").exists()  # refused before the lock, the log and the model


def test_g5_failing_smoke_gives_plain_and_a_disagreeing_record_is_refused(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "o"
    smoke_rows(out, "qwen3-8b", 0.5)  # |cached - plain| = 0.5 > 0.02: G5 fails
    with pytest.raises(SystemExit, match="G5 check refused"):
        _core(tmp_path, out, params, True)
    assert _core(tmp_path, out, params, False)["status"] == "complete"
    rows = R.read_rows(out / "core_qwen3-8b" / R.ROWS)
    assert rows and all(r["routine"] == "plain" for r in rows)


def test_g5_passing_smoke_gives_cached_rows(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "o"
    smoke_rows(out, "qwen3-8b", 0.001)
    with pytest.raises(SystemExit, match="G5 check refused"):  # a record that hides a pass is refused too
        _core(tmp_path, out, params, False)
    assert _core(tmp_path, out, params, True)["status"] == "complete"
    rows = R.read_rows(out / "core_qwen3-8b" / R.ROWS)
    assert rows and all(r["routine"] == "cached" and r["fingerprint"]["cached_routine"] for r in rows)
    # the bracket job and the rescore apply the same check
    finish_core(out, params, a2_for(params, tier=2))
    fails, _ = fixture()
    a2b = a2_for(params, tier=2, g5={"qwen3-8b": True})
    assert R.run_job("bracket", "qwen3-8b", params, out, a2=a2b, scorer_factory=FakeScorer,
                     failures=fails)["status"] == "complete"
    assert all(r["routine"] == "cached" for r in R.read_rows(out / "bracket_qwen3-8b" / R.ROWS))


def test_plain_only_is_plain_whatever_the_record_says(tmp_path):
    params = params_file(tmp_path, g5="plain_only")
    out = tmp_path / "o"
    with frozen("plain_only"):
        assert R.verify_g5(out, "qwen3-8b", params, a2_for(params, g5={"qwen3-8b": True})) == "plain"
