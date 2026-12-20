"""NGC4666 pre-freeze review fixes (2026-12-20; clarifications 30 and 31, revised 28): sacct retries and the
non-terminal "budget check pending" status (Major 1), refusal records, the "not run (access)" marker, the incremental
ledger record (Major 2), and the review's surviving mutations (B8, B9, B11, B13-B15, C1-C4, R4, R5, R7, R8)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tests.test_ngc_budget import fake_sacct, session, smoke_rows, submitted, tres
from tests.test_ngc_chain import a2_rec, sim, states
from tests.test_ngc_runner import Clock, FakeScorer, a2_for, finish_core, fixture, params_file
from wf.research.ngc import budget as Bu
from wf.research.ngc import chain as C
from wf.research.ngc import runner as R

NOSACCT = "/nonexistent/sacct"


def counting_sacct(tmp_path: Path, lines: list[str], fail_first: int, name: str = "sacct_c") -> str:
    """A fake sacct that fails its first `fail_first` calls, then prints `lines`."""
    cnt = tmp_path / (name + ".count")
    f = tmp_path / name
    f.write_text("#!/bin/bash\n"
                 f"n=$(cat '{cnt}' 2>/dev/null || echo 0); n=$((n+1)); echo $n > '{cnt}'\n"
                 f"if [[ $n -le {fail_first} ]]; then echo 'slurmdbd down' >&2; exit 1; fi\n"
                 "cat <<'EOF'\n" + "".join(x + "\n" for x in lines) + "EOF\n")
    f.chmod(0o755)
    return str(f)


def refusals(out: Path) -> list[dict]:
    return R.read_rows(Path(out) / Bu.REFUSALS)


def slurm_env(monkeypatch, jid: str, step: str = "core_qwen3-8b", t0: float | None = None) -> None:
    monkeypatch.setenv("SLURM_JOB_ID", jid)
    monkeypatch.setenv("NGC_JOB_STEP", step)
    monkeypatch.setenv("NGC_T0", str(time.time() if t0 is None else t0))


# ---------------- sacct parsing and per-job counting (B8, B9, B13, B14, B15) ----------------

def test_b8_instances_are_summed_and_own_job_counts_finished_instances_only(tmp_path):
    out = tmp_path / "o"
    session(out, "core_qwen3-8b", "51", 0.0, 0.1)
    sa = fake_sacct(tmp_path, [f"51|ngc4666-core|1800|{tres(1)}|REQUEUED",
                               f"51|ngc4666-core|3600|{tres(1)}|RUNNING"])
    acc = Bu.accounting(out, env={}, sacct=sa)
    j = acc["jobs"][0]
    assert j["sacct"]["instances"] == 2 and j["sacct_hours"] == pytest.approx(1.5)
    own = Bu.accounting(out, exclude_job="51", env={}, sacct=sa)["jobs"][0]
    assert own["sacct_hours"] == pytest.approx(0.5) and own["counted_hours"] == pytest.approx(0.5)


def test_b9_no_gpu_in_tres_counts_one_gpu(tmp_path):
    out = tmp_path / "o"
    session(out, "core_qwen3-8b", "52", 0.0, 0.1)
    sa = fake_sacct(tmp_path, ["52|ngc4666-core|3600|billing=4,cpu=4,mem=1G,node=1|COMPLETED"])
    assert Bu.accounting(out, env={}, sacct=sa)["jobs"][0]["sacct_hours"] == pytest.approx(1.0)


def test_sacct_argv_has_all_instances_and_a_start_date(tmp_path):
    log = tmp_path / "argv.txt"
    f = tmp_path / "sacct_argv"
    f.write_text(f"#!/bin/bash\necho \"$@\" > '{log}'\n")
    f.chmod(0o755)
    Bu.query_sacct(["1", "2"], str(f))
    argv = log.read_text().split()
    assert "-D" in argv and argv[argv.index("-S") + 1] == Bu.SACCT_START == "2026-12-01"
    assert argv[argv.index("-j") + 1] == "1,2"


def test_b13_session_ending_in_stop_is_logged_plus_allowance(tmp_path):
    out = tmp_path / "o"
    d = out / "core_qwen3-8b"
    d.mkdir(parents=True)
    R.log_event(d, t=0.0, event="start", session="s", slurm_job_id="53")
    R.log_event(d, t=1800.0, event="stop", session="s", reason="budget")
    submitted(out, "core_qwen3-8b", "53", 600)
    j = Bu.accounting(out, env={}, sacct=fake_sacct(tmp_path, ["x"], rc=1))["jobs"][0]
    assert j["source"] == "fallback: logged + allowance" and j["counted_hours"] == pytest.approx(0.85)  # 0.5 + 0.35 (confirm O1)


def test_b14_last_record_a_row_is_measured_to_the_row(tmp_path):
    out = tmp_path / "o"
    d = out / "core_qwen3-8b"
    d.mkdir(parents=True)
    R.log_event(d, t=0.0, event="start", session="s", slurm_job_id="54")
    R.log_event(d, t=100.0, event="heartbeat", session="s")
    (d / R.ROWS).write_text(json.dumps({"session": "s", "t_done": 1800.0}) + "\n")
    ss = Bu.sessions(d)
    assert ss[0]["hours"] == pytest.approx(0.5) == R.session_hours(d)[0]
    assert ss[0]["ended"] is False


def test_b15_sessions_without_job_id_get_the_allowance_in_both_modes(tmp_path):
    out = tmp_path / "o"
    session(out, "core_qwen3-8b", None, 0.0, 1.0)
    session(out, "core_llama3.1-8b", "55", 10_000.0, 0.5)
    sa = fake_sacct(tmp_path, [f"55|ngc4666-core|1800|{tres(1)}|COMPLETED"])
    acc = Bu.accounting(out, env={}, sacct=sa)
    assert acc["mode"] == Bu.MODE_SACCT and acc["no_job_id_hours"] == pytest.approx(1.1)
    assert acc["total"] == pytest.approx(0.5 + 1.1)
    fb = Bu.accounting(out, env={}, sacct=fake_sacct(tmp_path, ["x"], rc=1, name="bad"))
    assert fb["mode"] == Bu.MODE_FALLBACK and fb["total"] == pytest.approx(0.5 + 0.35 + 1.1)  # confirm O1


def test_b11_r7_r8_smoke_summary_counts_exactly_the_smoke_jobs(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    out = tmp_path / "o"
    session(out, "smoke_qwen3-8b", "71", 0.0, 0.2)
    session(out, "smoke_llama3.1-8b", "72", 10_000.0, 0.2)
    session(out, "core_qwen3-8b", "73", 20_000.0, 0.2)
    submitted(out, "core_llama3.1-8b", "74", 600)
    sa = fake_sacct(tmp_path, [f"71|ngc4666-smoke|1800|{tres(1)}|COMPLETED",
                               f"72|ngc4666-smoke|3600|{tres(1)}|COMPLETED",
                               f"73|ngc4666-core|7200|{tres(1)}|COMPLETED",
                               f"74|ngc4666-core|9000|{tres(1)}|COMPLETED"])
    monkeypatch.setenv("NGC_SACCT", sa)
    for m in params.candidate_models():  # confirm F1: the summary reads only finished smoke steps
        R.write_status(out, "smoke", m, "complete")
    s = R.smoke_summary(out, params)
    assert s["smoke_budget_mode"] == Bu.MODE_SACCT and s["smoke_gpu_hours"] == pytest.approx(1.5)


# ---------------- Major 1: retries, budget check pending, refusal records ----------------

def test_sacct_retry_succeeds_on_the_second_attempt(tmp_path):
    out = tmp_path / "o"
    session(out, "core_qwen3-8b", "61", 0.0, 0.1)
    sa = counting_sacct(tmp_path, [f"61|ngc4666-core|3600|{tres(1)}|COMPLETED"], fail_first=1)
    acc = Bu.accounting(out, env={}, sacct=sa)
    assert acc["mode"] == Bu.MODE_SACCT and acc["sacct_attempts"] == 2 and acc["total"] == pytest.approx(1.0)
    sa3 = counting_sacct(tmp_path, [f"61|ngc4666-core|3600|{tres(1)}|COMPLETED"], fail_first=3, name="s3")
    acc3 = Bu.accounting(out, env={}, sacct=sa3)
    assert acc3["mode"] == Bu.MODE_FALLBACK and acc3["sacct_attempts"] == 3
    assert "after 3 attempts" in acc3["sacct_error"]
    assert Bu.accounting(out, env={}, sacct=NOSACCT)["sacct_attempts"] == 0  # a missing binary is not retried


def test_refused_job_is_charged_its_time_to_refusal_in_the_fallback(tmp_path):
    out = tmp_path / "o"
    t0 = time.time() - 720  # refused 12 minutes after its start
    assert not Bu.record_refusal(out, "guard", "x", env={})  # outside Slurm: nothing written
    Bu.record_refusal(out, "guard", "tag guard refused", env={"SLURM_JOB_ID": "81", "NGC_T0": str(t0),
                                                              "NGC_JOB_STEP": "core_qwen3-8b"})
    submitted(out, "core_qwen3-8b", "81", 600)
    j = Bu.accounting(out, env={}, sacct=NOSACCT)["jobs"][0]
    assert j["source"] == "fallback: refused before scoring, time to refusal + allowance"
    assert j["counted_hours"] == pytest.approx(0.2 + 0.35, abs=0.01)  # confirm O1
    # without the start time: the granted wall time, as before
    Bu.record_refusal(out, "guard", "x", env={"SLURM_JOB_ID": "82", "NGC_JOB_STEP": "core_llama3.1-8b"})
    submitted(out, "core_llama3.1-8b", "82", 600)
    by = {j["job_id"]: j for j in Bu.accounting(out, env={}, sacct=NOSACCT)["jobs"]}
    assert by["82"]["counted_hours"] == pytest.approx(10.0) and by["82"]["source"].endswith("granted wall time")
    # sacct mode: the sacct row wins
    sa = fake_sacct(tmp_path, [f"81|ngc4666-core|36|{tres(1)}|FAILED", f"82|ngc4666-core|36|{tres(1)}|FAILED"])
    assert Bu.accounting(out, env={}, sacct=sa)["total"] == pytest.approx(0.02)


def test_r4_r5_disagreeing_g5_record_refused_for_bracket_and_rescore_with_refusal_record(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    fails, succ = fixture()
    out = tmp_path / "o"
    smoke_rows(out, "qwen3-8b", 0.5)  # G5 fails
    slurm_env(monkeypatch, "91", "bracket_qwen3-8b")
    a2b = a2_for(params, tier=2, g5={"qwen3-8b": True})
    finish_core(out, params, a2b)
    with pytest.raises(SystemExit, match="G5 check refused"):
        R.run_job("bracket", "qwen3-8b", params, out, a2=a2b, scorer_factory=FakeScorer, failures=fails)
    assert not (out / "bracket_qwen3-8b").exists()
    rf = refusals(out)
    assert [(r["job_id"], r["stage"], r["step"]) for r in rf] == [("91", "verify_g5", "bracket_qwen3-8b")]
    # the rescore of a core job
    out2 = tmp_path / "o2"
    smoke_rows(out2, "qwen3-8b", 0.5)
    a2c = a2_for(params, tier=1, g5={"qwen3-8b": True})
    finish_core(out2, params, a2c)
    R.rescore_record(out2, "qwen3-8b").write_text(json.dumps({"deviation": "D-test"}))
    slurm_env(monkeypatch, "92", "core_qwen3-8b_r1")
    with pytest.raises(SystemExit, match="G5 check refused"):
        R.run_job("core", "qwen3-8b", params, out2, a2=a2c, scorer_factory=FakeScorer, failures=fails,
                  successes=succ, rescore=True)
    assert not (out2 / "core_qwen3-8b_r1").exists()
    assert [(r["job_id"], r["stage"]) for r in refusals(out2)] == [("92", "verify_g5")]


def test_check_and_lock_refusals_write_records_only_inside_slurm(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    fails, succ = fixture()
    out = tmp_path / "o"
    with pytest.raises(SystemExit):  # bracket before the core jobs: refused, outside Slurm: no record
        R.run_job("bracket", "qwen3-8b", params, out, a2=a2_for(params, tier=2), scorer_factory=FakeScorer,
                  failures=fails)
    assert refusals(out) == []
    slurm_env(monkeypatch, "93", "bracket_qwen3-8b")
    with pytest.raises(SystemExit):
        R.run_job("bracket", "qwen3-8b", params, out, a2=a2_for(params, tier=2), scorer_factory=FakeScorer,
                  failures=fails)
    assert [(r["job_id"], r["stage"]) for r in refusals(out)] == [("93", "check_job_allowed")]
    (out / R.LOCK).write_text(json.dumps({"session": "x", "t_heartbeat": time.time()}))
    slurm_env(monkeypatch, "94", "core_qwen3-8b")
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ)
    assert res["exit"] == R.EXIT_LOCK and refusals(out)[-1]["stage"] == "lock"


def test_start_cap_on_fallback_counts_is_pending_not_exhaustion(tmp_path, monkeypatch):
    params = params_file(tmp_path, B_h=3.0)
    fails, succ = fixture()
    out = tmp_path / "o"
    submitted(out, "core_qwen3.5-9b", "95", 600)  # no log, no sacct: its granted 10 h in the fallback
    slurm_env(monkeypatch, "96")
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ)
    assert res == {"status": R.BUDGET_UNVERIFIED, "exit": R.EXIT_BUDGET_UNVERIFIED}
    st = json.loads((out / "core_qwen3-8b" / R.STATUS).read_text())
    assert st["status"] == "budget_unverified" and st["label"] == R.BUDGET_UNVERIFIED_LABEL
    assert st["where"] == "start" and st["budget_mode"] == Bu.MODE_FALLBACK and st["sacct_attempts"] == 0
    assert R.BUDGET_UNVERIFIED not in R.TERMINAL
    assert refusals(out)[-1]["stage"] == "budget_unverified" and refusals(out)[-1]["job_id"] == "96"
    assert not (out / "core_qwen3-8b" / R.ROWS).exists()
    # sacct answers: the other job used 1 h; the same step resumes and completes
    monkeypatch.setenv("NGC_SACCT", fake_sacct(tmp_path, [f"95|ngc4666-core|3600|{tres(1)}|COMPLETED",
                                                          f"96|ngc4666-core|5|{tres(1)}|COMPLETED"]))
    slurm_env(monkeypatch, "97")
    assert R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=FakeScorer,
                     failures=fails, successes=succ)["status"] == "complete"


def test_start_cap_in_sacct_mode_is_terminal_with_a_refusal_record(tmp_path, monkeypatch):
    """The accepted deviation: a job that ends at start on budget_cap also writes a refusal record."""
    params = params_file(tmp_path, B_h=3.0)
    fails, succ = fixture()
    out = tmp_path / "o"
    session(out, "smoke_qwen3-8b", "31", 0.0, 1.0)
    monkeypatch.setenv("NGC_SACCT", fake_sacct(tmp_path, [f"31|ngc4666-smoke|10800|{tres(1)}|COMPLETED"]))
    slurm_env(monkeypatch, "98")
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=FakeScorer,
                    failures=fails, successes=succ)
    assert res == {"status": "budget_cap", "exit": R.EXIT_BUDGET}
    assert refusals(out)[-1]["stage"] == "budget_start"


def test_in_loop_cap_on_fallback_rechecks_and_stays_pending(tmp_path, monkeypatch):
    params = params_file(tmp_path, B_h=0.01)  # 36 s
    fails, succ = fixture()
    out = tmp_path / "o"
    clock = Clock(step=10.0)
    slurm_env(monkeypatch, "101")  # no sacct: fallback; the own job has nothing earlier (0)
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=lambda: FakeScorer(clock=clock),
                    failures=fails, successes=succ, clock=clock)
    assert res == {"status": R.BUDGET_UNVERIFIED, "exit": R.EXIT_BUDGET_UNVERIFIED}
    d = out / "core_qwen3-8b"
    st = json.loads((d / R.STATUS).read_text())
    assert st["status"] == "budget_unverified" and st["where"] == "in_loop"
    ev = R.read_rows(d / R.LOG)
    assert [e for e in ev if e.get("event") == "budget" and e.get("recheck")][0]["mode"] == Bu.MODE_FALLBACK
    assert [e["reason"] for e in ev if e.get("event") == "stop"] == ["budget_unverified"]
    assert refusals(out) == []  # the session is logged: no refusal record
    assert 0 < len(R.read_rows(d / R.ROWS))


def test_in_loop_recheck_with_sacct_answering_gives_a_terminal_cap(tmp_path, monkeypatch):
    params = params_file(tmp_path, B_h=0.01)
    fails, succ = fixture()
    out = tmp_path / "o"
    clock = Clock(step=10.0)
    # the first accounting fails all 3 attempts (fallback), the re-check is answered: own job still running
    monkeypatch.setenv("NGC_SACCT", counting_sacct(tmp_path, [f"102|ngc4666-core|20|{tres(1)}|RUNNING"],
                                                   fail_first=3))
    submitted(out, "core_qwen3-8b", "102", 600)  # the chain's submission makes the own id known
    slurm_env(monkeypatch, "102")
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params), scorer_factory=lambda: FakeScorer(clock=clock),
                    failures=fails, successes=succ, clock=clock)
    assert res == {"status": "budget_cap", "exit": R.EXIT_BUDGET}
    d = out / "core_qwen3-8b"
    st = json.loads((d / R.STATUS).read_text())
    assert st["status"] == "budget_cap" and st["budget_mode"] == Bu.MODE_SACCT
    ev = R.read_rows(d / R.LOG)
    rech = [e for e in ev if e.get("event") == "budget" and e.get("recheck")]
    assert len(rech) == 1 and rech[0]["mode"] == Bu.MODE_SACCT and rech[0]["spent"] == pytest.approx(0.0)
    assert [e["reason"] for e in ev if e.get("event") == "stop"] == ["budget"]


def test_chain_exit7_stops_without_markers_and_start_resumes(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    a2 = a2_rec(params, 3)
    R.write_status(out, "core", "qwen3.5-9b", "complete")
    R.write_status(out, "core", "qwen3-8b", R.BUDGET_UNVERIFIED)
    res = C.advance("full", params, a2, out, None, R.EXIT_BUDGET_UNVERIFIED,
                    submit=lambda s, m, e: pytest.fail("nothing is submitted"))
    assert res["action"] == "stop" and res["reason"] == C.UNVERIFIED_STOP and "marked" not in res
    st = states(out, "full", params, a2)
    assert st["core_qwen3-8b"] == "budget_unverified"
    assert all(v == "missing" for k, v in st.items() if k not in ("core_qwen3.5-9b", "core_qwen3-8b"))
    assert (out / Bu.RECONCILIATION).exists()
    # `chain start` resubmits the pending step (its runner re-checks the budget with sacct)
    got = []
    r = C.advance("full", params, a2, out, submit=lambda s, m, e: got.append(s.name) or "")
    assert r["action"] == "submit" and got == ["core_qwen3-8b"]
    # once a confirmed cap stops the chain, the pending step becomes budget_cap (partial rows), the rest not run
    (out / "core_qwen3-8b" / R.ROWS).write_text(json.dumps({"id": "i0", "cond": "real"}) + "\n")
    marked = C.mark_not_run(out, C.steps("full", params, a2), "budget cap B reached")
    st = states(out, "full", params, a2)
    assert "core_qwen3.5-9b" not in marked and st["core_qwen3-8b"] == "budget_cap"
    prev = json.loads((out / "core_qwen3-8b" / R.STATUS).read_text())
    assert prev["previous"] == "budget_unverified" and prev["label"] == "stopped at the cap (confirmed)"
    assert all(v == "not_run_budget" for k, v in st.items() if k not in ("core_qwen3.5-9b", "core_qwen3-8b"))


def test_chain_remaining_below_need_on_fallback_counts_marks_nothing(tmp_path, monkeypatch):
    params = params_file(tmp_path, B_h=5.0)
    out = tmp_path / "out"
    a2 = a2_rec(params, 3)
    R.write_status(out, "core", "qwen3.5-9b", "complete")
    submitted(out, "core_qwen3.5-9b", "111", 300)  # no sacct: its granted 5 h count
    res = C.advance("full", params, a2, out, submit=lambda s, m, e: pytest.fail("nothing is submitted"))
    assert res["reason"] == C.UNVERIFIED_STOP and res["budget_mode"] == Bu.MODE_FALLBACK and "marked" not in res
    assert set(v for k, v in states(out, "full", params, a2).items() if k != "core_qwen3.5-9b") == {"missing"}
    # sacct answers and confirms: the steps are marked "not run (budget)"
    monkeypatch.setenv("NGC_SACCT", fake_sacct(tmp_path, [f"111|ngc4666-core|18000|{tres(1)}|COMPLETED"]))
    res = C.advance("full", params, a2, out, submit=lambda s, m, e: pytest.fail("nothing is submitted"))
    assert res["marked"] and "load time plus one scoring unit" in res["reason"]


# ---------------- C1-C4: reconciliation at both budget stops, submitted minutes ----------------

def test_c1_c2_reconciliation_written_at_both_budget_stops(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    a2 = a2_rec(params, 3)
    sim("full", params, a2, out, plan={"core_qwen3-8b": [R.EXIT_BUDGET]})
    rec = json.loads((out / Bu.RECONCILIATION).read_text())
    assert rec["trigger"] == "full: budget cap B reached"
    out2 = tmp_path / "out2"
    p_lo = params_file(tmp_path, B_h=0.1, name="lo.json")
    seen, res = sim("full", p_lo, a2, out2)
    rec2 = json.loads((out2 / Bu.RECONCILIATION).read_text())
    assert seen == [] and rec2["trigger"].startswith("full: remaining budget") and rec2["B_gpu_hours"] == 0.1


def test_c4_failing_reconciliation_leaves_the_stop_and_markers_unchanged(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    a2 = a2_rec(params, 3)
    _, ok = sim("full", params, a2, tmp_path / "a", plan={"core_qwen3-8b": [R.EXIT_BUDGET]})

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(Bu, "reconcile", boom)
    _, bad = sim("full", params, a2, tmp_path / "b", plan={"core_qwen3-8b": [R.EXIT_BUDGET]})
    assert bad[-1] == ok[-1]
    assert states(tmp_path / "b", "full", params, a2) == states(tmp_path / "a", "full", params, a2)
    log = [json.loads(x) for x in (tmp_path / "b" / C.CHAIN_LOG).read_text().splitlines()]
    assert log[-1]["action"] == "reconcile_failed" and "disk full" in log[-1]["error"]


def test_c3_submitted_event_carries_the_minutes(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    seen, _ = sim("smoke", params, None, out)
    log = [json.loads(x) for x in (out / C.CHAIN_LOG).read_text().splitlines()]
    sub = [e for e in log if e["action"] == "submitted"]
    assert len(sub) == len(seen) and all(e["minutes"] == C.WALL_MIN["smoke"] for e in sub)


# ---------------- "not run (access)" (clarification 30) ----------------

def test_mark_not_run_access(tmp_path):
    params = params_file(tmp_path)
    a1 = tmp_path / "A1.json"
    out = tmp_path / "out"
    R.write_status(out, "smoke", "qwen3.5-9b", "complete")
    R.write_status(out, "smoke", "qwen3-8b", R.BUDGET_UNVERIFIED)
    base = ["mark-not-run", "--phase", "smoke", "--out", str(out), "--params", str(a1)]
    with pytest.raises(SystemExit):
        C.main(base + ["--detail", json.dumps({"limit": "x", "date": "2026-12-17"})])  # --reason missing
    for bad in ("not json", json.dumps(["limit"]), json.dumps({"limit": "ICE authorization"}),
                json.dumps({"date": "2026-12-17", "limit": ""})):
        with pytest.raises(SystemExit, match="detail"):
            C.main(base + ["--reason", "access", "--detail", bad])
    with pytest.raises(SystemExit):  # --model only with the rescore phase
        C.main(base + ["--model", "qwen3-8b", "--reason", "access", "--detail", '{"limit": "a", "date": "b"}'])
    detail = {"limit": "post-course ICE authorization", "date": "2026-12-17"}
    (out / R.LOCK).write_text(json.dumps({"session": "x", "t_heartbeat": time.time()}))
    with pytest.raises(SystemExit, match="lock"):
        C.main(base + ["--reason", "access", "--detail", json.dumps(detail)])
    assert C.state(out, C.Step("smoke", "qwen3-8b")) == R.BUDGET_UNVERIFIED
    (out / R.LOCK).unlink()
    assert C.main(base + ["--reason", "access", "--detail", json.dumps(detail)]) == 0
    st = states(out, "smoke", params, None)
    assert st == {"smoke_qwen3.5-9b": "complete", "smoke_qwen3-8b": "not_run_access",
                  "smoke_llama3.1-8b": "not_run_access"}
    s = json.loads((out / "smoke_qwen3-8b" / R.STATUS).read_text())
    assert s["label"] == "not run (access)" and s["detail"] == detail and s["previous"] == R.BUDGET_UNVERIFIED
    assert "not_run_access" in R.TERMINAL
    log = [json.loads(x) for x in (out / C.CHAIN_LOG).read_text().splitlines()]
    assert log[-1]["action"] == "mark_not_run" and log[-1]["marked"] == ["smoke_qwen3-8b", "smoke_llama3.1-8b"]
    # terminal statuses are never overwritten; the chain treats the phase as finished
    assert C.main(base + ["--reason", "access", "--detail", json.dumps(detail)]) == 0
    assert json.loads((out / C.CHAIN_LOG).read_text().splitlines()[-1])["marked"] == []
    res = C.advance("smoke", params, None, out, submit=lambda s, m, e: pytest.fail("nothing to submit"))
    assert res["reason"] == "phase finished"


# ---------------- Major 2: the incremental ledger record (clarification 31) ----------------

def test_ledger_increments_are_issued_once(tmp_path):
    out = tmp_path / "o"
    session(out, "smoke_qwen3-8b", "121", 0.0, 0.5)
    session(out, "smoke_llama3.1-8b", "122", 10_000.0, 0.5)
    sa1 = fake_sacct(tmp_path, [f"121|ngc4666-smoke|3600|{tres(1)}|COMPLETED",
                                f"122|ngc4666-smoke|1800|{tres(1)}|RUNNING"], name="sa1")
    # the chain's automatic record never issues a command
    params = params_file(tmp_path)
    C._auto_reconcile(out, params, "test")
    rec = json.loads((out / Bu.RECONCILIATION).read_text())
    assert rec["ledger_command"] is None and rec["ledger_pending_hours"] is None  # ids known, no sacct: fallback
    assert rec["mode"] == Bu.MODE_FALLBACK and not (out / Bu.LEDGER_ISSUED).exists()
    a = Bu.reconcile(out, 50.0, env={}, sacct=sa1)  # without --ledger-hours: pending only
    assert a["ledger_command"] is None and a["ledger_pending_hours"] == pytest.approx(1.5)
    # first manual reconciliation: the whole sacct total
    r1 = Bu.reconcile(out, 50.0, ledger_hours=0.0, env={}, sacct=sa1)
    assert r1["ledger_command"] == ('python ledger/ledger.py actual NGC4666 1.500 --jobs 121,122 '
                                    '--note "sacct increment 1"')
    # the same call again before the ledger was updated: ledger below basis -> flag, no new command
    r1b = Bu.reconcile(out, 50.0, ledger_hours=0.0, env={}, sacct=sa1)
    assert r1b["ledger_flag"] is True and r1b["ledger_command"] is None and len(Bu.ledger_issued(out)) == 1
    # job 122 ran on and a new job 123 came; the ledger now holds the 1.5 h: only the increment
    session(out, "core_qwen3-8b", "123", 20_000.0, 0.5)
    sa2 = fake_sacct(tmp_path, [f"121|ngc4666-smoke|3600|{tres(1)}|COMPLETED",
                                f"122|ngc4666-smoke|3600|{tres(1)}|COMPLETED",
                                f"123|ngc4666-core|7200|{tres(1)}|COMPLETED"], name="sa2")
    r2 = Bu.reconcile(out, 50.0, ledger_hours=1.5, env={}, sacct=sa2)
    assert r2["ledger_basis_hours"] == pytest.approx(1.5) and r2["ledger_flag"] is False
    assert r2["ledger_delta_jobs"] == pytest.approx({"122": 0.5, "123": 2.0})
    assert r2["ledger_command"] == ('python ledger/ledger.py actual NGC4666 2.500 --jobs 122,123 '
                                    '--note "sacct increment 2"')
    # recorded: nothing new
    r3 = Bu.reconcile(out, 50.0, ledger_hours=4.0, env={}, sacct=sa2)
    assert r3["ledger_command"] is None and r3["ledger_pending_hours"] == pytest.approx(0.0)
    assert r3["ledger_reason"] == "nothing new since the last issued command"
    # a hand-recorded line (ledger above basis): flag, no command
    r4 = Bu.reconcile(out, 50.0, ledger_hours=4.5, env={}, sacct=sa2)
    assert r4["ledger_flag"] is True and r4["ledger_command"] is None
    # sacct unavailable: no command
    r5 = Bu.reconcile(out, 50.0, ledger_hours=4.0, env={}, sacct=NOSACCT)
    assert r5["ledger_command"] is None and r5["ledger_reason"].startswith("sacct unavailable")
    assert [i["hours"] for i in Bu.ledger_issued(out)] == pytest.approx([1.5, 2.5])


# ---------------- survivors of the post-fix mutation run (R10, R12) ----------------

def test_r10_rescore_projection_on_fallback_counts_is_pending_then_resumes(tmp_path, monkeypatch):
    """A rescore whose remaining budget looks below its projection only on fallback counts is pending (exit 7), not
    "not run (budget)"; once sacct answers it runs."""
    fails, succ = fixture()
    a2 = a2_for(params_file(tmp_path, name="A1_probe.json"), tier=1)
    need = R.projection_hours("core", "qwen3-8b", params_file(tmp_path, name="A1_probe2.json"), a2)
    params = params_file(tmp_path, B_h=round(need + 0.5, 3))
    out = tmp_path / "o"
    finish_core(out, params, a2)
    R.rescore_record(out, "qwen3-8b").write_text(json.dumps({"deviation": "D-test"}))
    submitted(out, "core_llama3.1-8b", "95", 60)  # no log, no sacct: its granted 1 h in the fallback
    slurm_env(monkeypatch, "93", "core_qwen3-8b_r1")
    kw = dict(a2=a2, scorer_factory=FakeScorer, failures=fails, successes=succ, rescore=True)
    res = R.run_job("core", "qwen3-8b", params, out, **kw)
    assert res == {"status": R.BUDGET_UNVERIFIED, "exit": R.EXIT_BUDGET_UNVERIFIED}
    st = json.loads((out / "core_qwen3-8b_r1" / R.STATUS).read_text())
    assert st["status"] == "budget_unverified" and st["where"] == "rescore_projection"
    assert st["projection"] == pytest.approx(need)
    assert refusals(out)[-1]["stage"] == "budget_unverified" and refusals(out)[-1]["job_id"] == "93"
    assert not (out / "core_qwen3-8b_r1" / R.ROWS).exists()
    # sacct answers: job 95 used 36 s, so the remaining budget covers the projection and the rescore runs
    monkeypatch.setenv("NGC_SACCT", fake_sacct(tmp_path, [f"95|ngc4666-core|36|{tres(1)}|COMPLETED",
                                                          f"93|ngc4666-core|5|{tres(1)}|COMPLETED"]))
    slurm_env(monkeypatch, "94", "core_qwen3-8b_r1")
    assert R.run_job("core", "qwen3-8b", params, out, **kw)["status"] == "complete"


def test_r12_in_loop_recheck_uses_the_sacct_spent(tmp_path, monkeypatch):
    """Fallback counts put the study near B (another job charged its granted 50 min); in the loop the re-check is
    answered by sacct (that job used 36 s), and the job must go on with the sacct figure, not stop at the cap."""
    params = params_file(tmp_path, B_h=1.0)
    fails, succ = fixture()
    out = tmp_path / "o"
    clock = Clock(step=60.0)
    monkeypatch.setenv("NGC_SACCT", counting_sacct(tmp_path, [f"103|ngc4666-core|36|{tres(1)}|COMPLETED",
                                                              f"104|ngc4666-core|20|{tres(1)}|RUNNING"],
                                                   fail_first=3))
    submitted(out, "core_qwen3.5-9b", "103", 50)
    submitted(out, "core_qwen3-8b", "104", 600)
    slurm_env(monkeypatch, "104")
    res = R.run_job("core", "qwen3-8b", params, out, a2=a2_for(params, pace=50.0),
                    scorer_factory=lambda: FakeScorer(clock=clock), failures=fails, successes=succ, clock=clock)
    d = out / "core_qwen3-8b"
    ev = R.read_rows(d / R.LOG)
    first = [e for e in ev if e.get("event") == "budget" and not e.get("recheck")]
    assert first[0]["mode"] == Bu.MODE_FALLBACK and first[0]["spent"] == pytest.approx(50 / 60)
    rech = [e for e in ev if e.get("event") == "budget" and e.get("recheck")]
    assert len(rech) == 1 and rech[0]["mode"] == Bu.MODE_SACCT and rech[0]["spent"] == pytest.approx(0.01)
    assert res["status"] == "complete", res
    assert not [e for e in ev if e.get("event") == "stop"]


# ---------------- pre-freeze confirm (2026-12-20): F1 smoke summary, O1 fallback tail, O2 label ----------------

def _smoke_with(tmp_path, monkeypatch, statuses: dict[str, str]):
    """Smoke dirs with a few rows for every candidate model; `statuses` overrides "complete" (None = no status)."""
    monkeypatch.setenv("NGC_SACCT", NOSACCT)
    tmp_path.mkdir(parents=True, exist_ok=True)
    params = params_file(tmp_path)
    out = tmp_path / "o"
    for m in params.candidate_models():
        smoke_rows(out, m, 0.0)
        f = R.job_dir(out, "smoke", m) / R.ROWS
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        f.write_text("".join(json.dumps({**r, "mass": 0.8 if r["readout"] == "yn" else None, "unit": r["id"],
                                             "t_done": 1000.0 + 21.0 * int(r["id"][1:]), "item_sequences": 42,
                                             "item_seconds": 21.0}) + "\n" for r in rows))
        st = statuses.get(m, "complete")
        if st is not None:
            R.write_status(out, "smoke", m, st)
    return params, out


def test_f1_smoke_summary_refuses_a_pending_budget_check(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    m = params.candidate_models()[1]
    params, out = _smoke_with(tmp_path, monkeypatch, {m: R.BUDGET_UNVERIFIED})
    with pytest.raises(SystemExit, match=r"not finished .*budget_unverified.*not a G0 failure"):
        R.smoke_summary(out, params)


def test_f1_smoke_summary_refuses_an_unmarked_smoke_step(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    for st in (None, "time_stop", "overrun_stop"):  # chain stopped on fallback counts with no marker, or mid-run
        params, out = _smoke_with(tmp_path / str(st), monkeypatch, {params.candidate_models()[2]: st})
        with pytest.raises(SystemExit, match="not finished"):
            R.smoke_summary(out, params)


@pytest.mark.parametrize("stop", ["budget_cap", "not_run_budget", "not_run_access"])
def test_f1_budget_and_access_stops_are_not_g0_failures(tmp_path, monkeypatch, stop):
    params = params_file(tmp_path)
    m = params.candidate_models()[0]
    params, out = _smoke_with(tmp_path, monkeypatch, {m: stop})
    s = R.smoke_summary(out, params)
    assert s["g0_pass"] is None and s["tier"] is None and s["g0_failed_models"] == []
    assert list(s["smoke_stops"]) == [m] and "not a G0 failure" in s["smoke_stops"][m]
    assert ("access" in s["smoke_stops"][m]) == (stop == "not_run_access")
    # an A2 carrying it is refused with the stop's reason, never as a G0 failure
    from wf.research.ngc.params import load_smoke_record
    p = tmp_path / "A2.json"
    p.write_text(json.dumps({**s, "smoke_budget_mode": "sacct"}))
    with pytest.raises(SystemExit, match="G0 not assessed.*not a G0 failure") as e:
        load_smoke_record(p, params)
    assert "failed G0" not in str(e.value)


def test_f1_a_real_g0_failure_stays_a_failure_and_all_complete_passes(tmp_path, monkeypatch):
    params = params_file(tmp_path)
    ms = params.candidate_models()
    params, out = _smoke_with(tmp_path / "a", monkeypatch, {ms[0]: "g0_failed", ms[1]: "not_run_budget"})
    s = R.smoke_summary(out, params)
    assert s["g0_pass"] is False and s["g0_failed_models"] == [ms[0]] and s["tier"] is None
    from wf.research.ngc.params import load_smoke_record
    p = tmp_path / "A2.json"
    p.write_text(json.dumps({**s, "smoke_budget_mode": "sacct"}))
    with pytest.raises(SystemExit, match="the smoke failed G0"):
        load_smoke_record(p, params)
    params, out = _smoke_with(tmp_path / "b", monkeypatch, {})
    s = R.smoke_summary(out, params)
    assert s["g0_pass"] is True and s["smoke_stops"] == {} and s["g0_failed_models"] == []


def test_o1_fallback_allowance_covers_the_sacct_timeout_tail(tmp_path):
    # 2 calls x (3 x 120 s + 30 s + 60 s) = 900 s = 0.25 h, on top of the 0.1 h
    assert Bu.SACCT_TAIL_H == pytest.approx(0.25) and Bu.FALLBACK_ALLOWANCE_H == pytest.approx(0.35)
    out = tmp_path / "o"
    session(out, "core_qwen3-8b", "91", 0.0, 1.0)
    session(out, "core_llama3.1-8b", None, 10_000.0, 0.5)  # no job id: 0.1 h as before
    sa = fake_sacct(tmp_path, [f"91|ngc4666-core|3600|{tres(1)}|COMPLETED"])
    assert Bu.accounting(out, env={}, sacct=sa)["total"] == pytest.approx(1.0 + 0.6)  # sacct mode unchanged
    fb = Bu.accounting(out, env={}, sacct=NOSACCT)
    assert fb["mode"] == Bu.MODE_FALLBACK and fb["total"] == pytest.approx(1.35 + 0.6)


def test_o2_pending_step_without_rows_is_marked_not_run_budget(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    a2 = a2_rec(params, 3)
    ss = C.steps("full", params, a2)
    R.write_status(out, ss[0].job, ss[0].model, R.BUDGET_UNVERIFIED, ss[0].rescore)  # no rows
    R.write_status(out, ss[1].job, ss[1].model, R.BUDGET_UNVERIFIED, ss[1].rescore)
    (R.job_dir(out, ss[1].job, ss[1].model, ss[1].rescore) / R.ROWS).write_text('{"id": "i0"}\n')
    C.mark_not_run(out, ss, "budget cap B reached")
    st = states(out, "full", params, a2)
    assert st[ss[0].name] == "not_run_budget" and st[ss[1].name] == "budget_cap"
