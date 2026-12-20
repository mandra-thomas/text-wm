"""NGC4666 job chain (design EXP2 section 7; review M1, M2): one job at a time in the design's queue order, a clean
stop before the wall time resubmits the same step, a budget stop writes "not run (budget)" markers, other stops end
the chain, no step is submitted while the study lock is live, and a step is submitted only if the remaining budget
covers its load time plus one scoring unit at the smoke pace (main-session decision, 2026-12-20).

The first tests drive `chain.advance` in process with a fake `submit` that simulates each job. The last test runs the
real job body (pace/_ngc4666.sh) and the real chain hook (pace/ngc4666_chain_submit.sh) in a scratch copy of the
checkout, with a fake `sbatch` on PATH and a fake runner, so the shell wiring (NGC_T0, --rescore, NGC_TIME_MIN, the
hook after the runner) is exercised end to end."""
from __future__ import annotations

import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.test_ngc_runner import params_file
from wf.research.ngc import chain as C
from wf.research.ngc import runner as R
from wf.research.ngc.params import CORE_MODELS, LOAD_HOURS_PER_JOB, SmokeRecord, choose_tier

REPO = Path(__file__).resolve().parents[1]
STATUS_OF = {0: "complete", R.EXIT_TIME: "time_stop", R.EXIT_BUDGET: "budget_cap", R.EXIT_G0: "g0_failed",
             R.EXIT_OVERRUN: "overrun_stop"}
_T = itertools.count(1)


def a2_rec(params, tier, pace=0.5):
    return SmokeRecord(tier, {m: pace for m in params.candidate_models()}, {}, 1.0, True, "test")


def fake_job(out, s: C.Step, rc: int, hours: float) -> None:
    """What a job leaves behind: a session of `hours` in its log and the status its exit code means."""
    d = R.job_dir(out, s.job, s.model, s.rescore)
    d.mkdir(parents=True, exist_ok=True)
    t0 = 1_000_000.0 + 100_000.0 * next(_T)
    sess = f"fake:{t0}"
    R.log_event(d, t=t0, event="start", session=sess)
    R.log_event(d, t=t0 + hours * 3600, event="end", session=sess)
    if rc in STATUS_OF:
        R.write_status(out, s.job, s.model, STATUS_OF[rc], s.rescore)


def sim(phase, params, a2, out, plan=None, model=None, hours=0.01):
    """Start the chain and run every submitted job in turn. plan: {step name: [exit code per attempt]} (default 0).
    Returns (submitted [(step, minutes, env)], every advance() result)."""
    plan = {k: list(v) for k, v in (plan or {}).items()}
    queue: list = []
    seen: list = []

    def submit(s, minutes, env):
        # an in-process simulation without a scheduler: no Slurm job id (with ids and no sacct the budget would be
        # counted in the fallback mode; review m1)
        queue.append((s, minutes, env))
        return ""

    results = [C.advance(phase, params, a2, out, model, None, submit)]
    while queue:
        s, minutes, env = queue.pop(0)
        seen.append((s.name, minutes, env))
        rc = plan[s.name].pop(0) if plan.get(s.name) else 0
        fake_job(out, s, rc, hours)
        results.append(C.advance(phase, params, a2, out, model, rc, submit))
        assert len(seen) < 50
    return seen, results


def states(out, phase, params, a2, model=None):
    return {s.name: C.state(out, s) for s in C.steps(phase, params, a2, model)}


def test_wall_minutes_equal_the_sbatch_time():
    for job, script in C.SCRIPT.items():
        m = re.search(r"^#SBATCH --time=(\d+):(\d\d):(\d\d)$", (REPO / script).read_text(), re.M)
        assert m, script
        assert C.WALL_MIN[job] == int(m[1]) * 60 + int(m[2]), job


def test_smoke_order_and_time_stop_resubmits_same_step(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    seen, res = sim("smoke", params, None, out, plan={"smoke_qwen3-8b": [R.EXIT_TIME, R.EXIT_TIME, 0]})
    assert [s for s, _, _ in seen] == ["smoke_qwen3.5-9b", "smoke_qwen3-8b", "smoke_qwen3-8b", "smoke_qwen3-8b",
                                       "smoke_llama3.1-8b"]  # revision 4: Ministral-3-8B excluded (never smoked)
    assert res[-1]["reason"] == "phase finished"
    assert all(v == "complete" for v in states(out, "smoke", params, None).values())
    env = seen[0][2]
    assert env["NGC_MODEL"] == "qwen3.5-9b" and env["NGC_CHAIN_PHASE"] == "smoke" and env["NGC_RESCORE"] == ""
    assert seen[0][1] == C.WALL_MIN["smoke"] and env["NGC_TIME_MIN"] == str(C.WALL_MIN["smoke"])


def test_full_order_core_then_bracket(tmp_path):
    params = params_file(tmp_path)
    seen, res = sim("full", params, a2_rec(params, 3), tmp_path / "out")
    assert [s for s, _, _ in seen] == [f"core_{m}" for m in CORE_MODELS] + [f"bracket_{m}" for m in CORE_MODELS]
    assert [m for _, m, _ in seen] == [C.WALL_MIN["core"]] * 3 + [C.WALL_MIN["bracket"]] * 3
    seen1, _ = sim("full", params, a2_rec(params, 1), tmp_path / "out1")
    assert [s for s, _, _ in seen1] == [f"core_{m}" for m in CORE_MODELS]


def test_budget_exit_marks_every_remaining_step_and_stops(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    a2 = a2_rec(params, 3)
    seen, res = sim("full", params, a2, out, plan={"core_qwen3-8b": [R.EXIT_BUDGET]})
    assert [s for s, _, _ in seen] == ["core_qwen3.5-9b", "core_qwen3-8b"]
    st = states(out, "full", params, a2)
    assert st["core_qwen3.5-9b"] == "complete" and st["core_qwen3-8b"] == "budget_cap"
    rest = [k for k in st if k not in ("core_qwen3.5-9b", "core_qwen3-8b")]
    assert rest and all(st[k] == "not_run_budget" for k in rest)
    lab = json.loads((out / "bracket_llama3.1-8b" / R.STATUS).read_text())
    assert lab["label"] == "not run (budget)"
    again, res2 = sim("full", params, a2, out)  # a manual restart submits nothing
    assert again == [] and res2[0]["action"] == "stop"


@pytest.mark.parametrize("rc", [R.EXIT_G0, R.EXIT_OVERRUN, R.EXIT_LOCK, 1, 137])
def test_other_exits_stop_without_retry(tmp_path, rc):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    a2 = a2_rec(params, 1)
    seen, res = sim("full", params, a2, out, plan={"core_qwen3.5-9b": [rc]})
    assert [s for s, _, _ in seen] == ["core_qwen3.5-9b"] and res[-1]["action"] == "stop"
    log = [json.loads(x) for x in (out / C.CHAIN_LOG).read_text().splitlines()]
    assert log[-1]["action"] == "stop" and log[-1]["exit"] == rc
    if rc == R.EXIT_OVERRUN:  # after inspecting the logs, `chain start` resubmits the same step
        seen2, _ = sim("full", params, a2, out)
        assert [s for s, _, _ in seen2] == [f"core_{m}" for m in CORE_MODELS]
    if rc == R.EXIT_G0:  # a G0 failure ends the whole run, also on a manual restart
        seen2, res2 = sim("full", params, a2, out)
        assert seen2 == [] and "G0" in res2[0]["reason"]


def test_live_lock_refuses_and_stale_lock_does_not(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / R.LOCK).write_text(json.dumps({"session": "x", "t_heartbeat": time.time() - 60}))
    seen, res = sim("smoke", params, None, out)
    assert seen == [] and res[0]["reason"].startswith("another NGC4666 job holds the lock")
    (out / R.LOCK).write_text(json.dumps({"session": "x", "t_heartbeat": time.time() - R.LOCK_STALE_S - 60}))
    seen, _ = sim("smoke", params, None, out)
    assert [s for s, _, _ in seen] == [f"smoke_{m}" for m in CORE_MODELS]  # revision 4: three core models, no M4


def test_minimum_budget_rule_known_values(tmp_path):
    """Core unit at 0.5 s per sequence: 11 conditions x 3 sequences x 0.5 s = 16.5 s, so a core step must have
    0.25 + 16.5/3600 = 0.2545833 GPU-h usable; with the clean-stop margin min(600 s, 10%) the wall time is
    0.2545833 / 0.9 = 0.2828704 h = 16.97 min, rounded up to 17 min = 0.2833333 GPU-h. A bracket unit (3 x 3 x 0.5 =
    4.5 s): 0.25125 / 0.9 h = 16.75 min -> 17 min. A smoke step: 0.25 / 0.9 h = 16.67 min -> 17 min."""
    params = params_file(tmp_path)
    a2 = a2_rec(params, 3)
    assert C.min_step_hours(C.Step("core", "qwen3-8b"), a2) == pytest.approx(17 / 60, abs=1e-12)
    assert C.min_step_hours(C.Step("bracket", "qwen3-8b"), a2) == pytest.approx(17 / 60, abs=1e-12)
    assert C.min_step_hours(C.Step("smoke", "qwen3-8b"), None) == pytest.approx(17 / 60, abs=1e-12)
    need = 17 / 60
    # just below: no job; this step and every later one "not run (budget)"
    p_lo = params_file(tmp_path, B_h=need - 1e-4, name="lo.json")
    seen, res = sim("full", p_lo, a2, tmp_path / "lo")
    assert seen == [] and res[0]["need_hours"] == pytest.approx(need)
    st = states(tmp_path / "lo", "full", p_lo, a2)
    assert set(st.values()) == {"not_run_budget"}
    # just above: the first core job is submitted, with all the remaining budget as its wall time
    p_hi = params_file(tmp_path, B_h=need + 1e-4, name="hi.json")
    submitted = []
    r = C.advance("full", p_hi, a2, tmp_path / "hi", submit=lambda s, m, e: submitted.append((s.name, m)) or "1")
    assert r["action"] == "submit" and submitted == [("core_qwen3.5-9b", 17)]  # floor(60 x 0.283433)
    # mid-queue: the earlier steps keep their status, the step and the later ones are marked, nothing is submitted
    out = tmp_path / "mid"
    p_mid = params_file(tmp_path, B_h=0.3, name="mid.json")
    seen, res = sim("full", p_mid, a2, out, hours=0.05)  # each job uses 0.05 h: after 1 job 0.25 h are left
    assert [s for s, _, _ in seen] == ["core_qwen3.5-9b"]
    st = states(out, "full", p_mid, a2)
    assert st["core_qwen3.5-9b"] == "complete"
    assert all(v == "not_run_budget" for k, v in st.items() if k != "core_qwen3.5-9b")
    assert "load time plus one scoring unit" in res[-1]["reason"]
    # smoke phase: below the load time nothing is submitted
    p_sm = params_file(tmp_path, B_h=0.2, name="sm.json")
    seen, _ = sim("smoke", p_sm, None, tmp_path / "sm")
    assert seen == [] and set(states(tmp_path / "sm", "smoke", p_sm, None).values()) == {"not_run_budget"}


def test_rescore_phase_dirs_and_refusals(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    a2 = a2_rec(params, 3)
    sim("full", params, a2, out, plan={"core_qwen3-8b": [R.EXIT_TIME]})  # the chain resubmits the stopped step
    assert set(states(out, "full", params, a2).values()) == {"complete"}
    with pytest.raises(SystemExit, match="deviation"):
        C.start_rescore(params, a2, out, "qwen3-8b", "")
    C.start_rescore(params, a2, out, "qwen3-8b", "D-NGC-1")
    rec = json.loads(R.rescore_record(out, "qwen3-8b").read_text())
    assert rec["deviation"] == "D-NGC-1" and rec["model"] == "qwen3-8b"
    with pytest.raises(SystemExit, match="r2"):
        C.start_rescore(params, a2, out, "qwen3-8b", "D-NGC-2")
    seen, res = sim("rescore", params, a2, out, model="qwen3-8b")
    assert [s for s, _, _ in seen] == ["core_qwen3-8b_r1", "bracket_qwen3-8b_r1"]
    assert all(env["NGC_RESCORE"] == "1" and env["NGC_CHAIN_MODEL"] == "qwen3-8b" for _, _, env in seen)
    with pytest.raises(SystemExit, match="r2"):
        C.start_rescore(params, a2, out, "qwen3-8b", "D-NGC-1")
    with pytest.raises(SystemExit, match="tier"):
        C.steps("rescore", params, a2_rec(params, 1), "ministral3-8b-it")


def test_rescore_refused_while_main_steps_open(tmp_path):
    params = params_file(tmp_path)
    out = tmp_path / "out"
    a2 = a2_rec(params, 3)
    sim("full", params, a2, out, plan={"core_llama3.1-8b": [R.EXIT_OVERRUN]})
    with pytest.raises(SystemExit, match="not finished"):
        C.start_rescore(params, a2, out, "qwen3-8b", "D-NGC-1")
    assert not R.is_rescored(out, "qwen3-8b")


def test_sbatch_submit_drops_slurm_and_t0(tmp_path, monkeypatch):
    rec = tmp_path / "rec.json"
    fake = tmp_path / "sbatch"
    fake.write_text(f"#!/bin/bash\n{sys.executable} -c 'import json,os,sys; json.dump({{\"argv\": sys.argv[1:], "
                    f"\"env\": dict(os.environ)}}, open(\"{rec}\", \"w\"))' \"$@\"\necho 4242\n")
    fake.chmod(0o755)
    monkeypatch.setenv("NGC_T0", "1")
    monkeypatch.setenv("SLURM_JOB_ID", "99")
    jid = C.sbatch_submit(C.Step("core", "qwen3-8b"), 37, {"NGC_TIME_MIN": "37"}, repo=REPO, sbatch=str(fake))
    d = json.loads(rec.read_text())
    assert jid == "4242"
    assert d["argv"] == ["--parsable", "--time=37", "--export=ALL", "pace/NGC4666_core.sbatch"]
    assert "NGC_T0" not in d["env"] and "SLURM_JOB_ID" not in d["env"] and d["env"]["NGC_TIME_MIN"] == "37"


# ---------------- shell level: the real job body and chain hook, fake sbatch and fake runner ----------------

FAKE_RUNNER = r'''
import json, os, sys, time
from pathlib import Path
from wf.research.ngc import runner as R
a = sys.argv[1:]
job, model, out = a[a.index("--job") + 1], a[a.index("--model") + 1], Path(a[a.index("--out") + 1])
rescore = "--rescore" in a
name = f"{job}_{model}{'_r1' if rescore else ''}"
plan_p = Path(os.environ["FAKE_PLAN"])
plan = json.loads(plan_p.read_text())
rc = plan.get(name, [0]).pop(0) if plan.get(name) else 0
plan_p.write_text(json.dumps(plan))
with open(os.environ["FAKE_RECORD"], "a") as fh:
    fh.write(json.dumps({"step": name, "argv": a, "rc": rc, "NGC_T0": os.environ.get("NGC_T0"),
                         "NGC_TIME_MIN": os.environ.get("NGC_TIME_MIN"), "job_id": os.environ.get("SLURM_JOB_ID")})
             + "\n")
d = R.job_dir(out, job, model, rescore)
d.mkdir(parents=True, exist_ok=True)
t0 = float(os.environ["NGC_T0"])
sess = f"fake:{name}:{time.time()}"
R.log_event(d, t=t0, event="start", session=sess, slurm_job_id=os.environ.get("SLURM_JOB_ID"))
R.log_event(d, t=t0 + 36.0, event="end", session=sess)
st = {0: "complete", 5: "time_stop", 3: "budget_cap", 2: "g0_failed", 4: "overrun_stop"}.get(rc)
if st:
    R.write_status(out, job, model, st, rescore)
sys.exit(rc)
'''


def _scratch_checkout(tmp_path: Path) -> Path:
    """A copy of wf/ and pace/ with the section 12 constants set to the draft values and stubs for the cluster-only
    parts (serve environment, tag guard), committed in a fresh git repo so `git rev-parse HEAD` works."""
    co = tmp_path / "co"
    shutil.copytree(REPO / "wf", co / "wf", ignore=shutil.ignore_patterns("__pycache__", "textcraft"))
    shutil.copytree(REPO / "pace", co / "pace")
    p = co / "wf" / "research" / "ngc" / "params.py"
    s = p.read_text()
    for k, v in (("FROZEN_G5_CACHED_ROUTINE: str | None", '"offered"'),
                 ("FROZEN_ZONE_BOUNDS: tuple[float, float, float, float] | None", "(-0.25, 0.25, 0.75, 1.25)"),
                 ("FROZEN_DECISION_LEVEL: float | None", "1 - 0.05 / 3"), ("FROZEN_M4: str | None", '"excluded"')):
        s, n = re.subn(rf"^{re.escape(k)} = .*$", f"{k} = {v}", s, flags=re.M)  # the revision 4 values
        assert n == 1, k
    p.write_text(s)
    bin_ = co / "fakebin"
    bin_.mkdir()
    (co / "fake_runner.py").write_text(FAKE_RUNNER)
    py = bin_ / "python"  # `python -` = the version check; `-m ...runner` = the fake runner; else the real python
    py.write_text(f'#!/bin/bash\nif [[ "$1" == "-" ]]; then cat >/dev/null; exit 0; fi\n'
                  f'if [[ "$1" == "-m" && "$2" == "wf.research.ngc.runner" ]]; then shift 2; '
                  f'exec {sys.executable} "$SLURM_SUBMIT_DIR/fake_runner.py" "$@"; fi\nexec {sys.executable} "$@"\n')
    sa = bin_ / "sacct"  # revision 4: every job ran 36 s on one GPU (the fake runner's session length)
    sa.write_text("#!/bin/bash\nids=\"\"\nwhile [[ $# -gt 0 ]]; do [[ \"$1\" == -j ]] && ids=\"$2\"; shift; done\n"
                  "IFS=, read -ra a <<< \"$ids\"\nfor i in \"${a[@]}\"; do "
                  "echo \"$i|ngc4666-job|36|billing=4,cpu=4,gres/gpu:l40s=1,gres/gpu=1,mem=64G,node=1|COMPLETED\"; "
                  "done\necho \"$ids\" >> \"$FAKE_SACCT_LOG\"\n")
    sa.chmod(0o755)
    sq = bin_ / "squeue"  # an empty queue: `chain start` checks it (review C1)
    sq.write_text("#!/bin/bash\nexit 0\n")
    sq.chmod(0o755)
    sb = bin_ / "sbatch"  # records the submission, runs the job synchronously, prints the job id
    sb.write_text('#!/bin/bash\nn=$(( $(wc -l < "$FAKE_SBATCH_LOG" 2>/dev/null || echo 0) + 1 ))\n'
                  'printf \'%s\\t%s\\t%s\\n\' "$n" "$*" "${NGC_MODEL}" >> "$FAKE_SBATCH_LOG"\n'
                  'script="${@: -1}"\n'
                  'SLURM_SUBMIT_DIR="$(pwd)" SLURM_JOB_ID="$n" bash "$script" >> "$FAKE_JOB_OUT" 2>&1\n'
                  'echo "$n"\n')
    (co / "pace" / "_common.sh").write_text("activate_serve() { :; }\n")
    (co / "pace" / "_ngc4666_guard.sh").write_text("ngc_guard() { return 0; }\n")
    for f in (py, sb):
        f.chmod(0o755)
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"], ["git", "commit", "-qm", "scratch"]):
        subprocess.run(cmd, cwd=co, check=True, env=env)
    return co


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_shell_chain_end_to_end_with_fake_sbatch(tmp_path):
    co = _scratch_checkout(tmp_path)
    out = tmp_path / "NGC_OUT"
    a1 = co / "A1.json"
    a1.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 100.0}))
    rec, plan = tmp_path / "record.jsonl", tmp_path / "plan.json"
    plan.write_text(json.dumps({"smoke_qwen3-8b": [5, 0], "core_llama3.1-8b": [5, 0]}))
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env.update(PATH=f"{co / 'fakebin'}:{env['PATH']}", NGC_PARAMS=str(a1), NGC_OUT=str(out), NGC_RUNS_DIR="x",
               NGC_HF_CACHE="x", NGC_TAG="x", SERVE_ENV="x", NGC_T0="1", FAKE_PLAN=str(plan),
               FAKE_RECORD=str(rec), FAKE_SBATCH_LOG=str(tmp_path / "sbatch.log"),
               FAKE_JOB_OUT=str(tmp_path / "jobs.out"), PYTHONPATH=str(co), NGC_SACCT=str(co / "fakebin" / "sacct"),
               FAKE_SACCT_LOG=str(tmp_path / "sacct.log"))
    env.pop("NGC_A2", None)

    def chain(*args):
        r = subprocess.run([sys.executable, "-m", "wf.research.ngc.chain", *args], cwd=co, env=env,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr + (tmp_path / "jobs.out").read_text()
        return r

    def records():
        return [json.loads(x) for x in rec.read_text().splitlines()]

    chain("start", "--phase", "smoke")
    rs = records()
    assert [r["step"] for r in rs] == ["smoke_qwen3.5-9b", "smoke_qwen3-8b", "smoke_qwen3-8b", "smoke_llama3.1-8b"]
    # revision 4: the budget is sacct-accounted, and the phase end wrote the reconciliation record
    recon = json.loads((out / "budget_reconciliation.json").read_text())
    assert recon["mode"] == "sacct" and recon["jobs_without_sacct"] == []
    assert len(recon["jobs"]) == 4 and recon["sacct_total"] == pytest.approx(4 * 36 / 3600)
    # clarification 31: the chain's automatic record never issues a ledger command; it shows the pending increment
    assert recon["ledger_command"] is None and recon["ledger_pending_hours"] == pytest.approx(0.040)
    assert all(r["NGC_T0"] not in (None, "1") and abs(float(r["NGC_T0"]) - time.time()) < 600 for r in rs)
    assert all(r["NGC_TIME_MIN"] == str(C.WALL_MIN["smoke"]) for r in rs)
    assert all("--rescore" not in r["argv"] and "--a2" not in r["argv"] for r in rs)
    sb = (tmp_path / "sbatch.log").read_text().splitlines()
    assert all("--time=120 --export=ALL pace/NGC4666_smoke.sbatch" in x for x in sb)
    jobs_out = (tmp_path / "jobs.out").read_text()
    assert "clean stop before the wall time" in jobs_out and "WARNING" not in jobs_out

    # full phase: A2 with the tier the rule picks at these paces, then the one rescore of one model
    from wf.research.ngc.params import load_params
    import wf.research.ngc.params as P
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P, "FROZEN_G5_CACHED_ROUTINE", "offered")
        mp.setattr(P, "FROZEN_ZONE_BOUNDS", (-0.25, 0.25, 0.75, 1.25))
        mp.setattr(P, "FROZEN_DECISION_LEVEL", 1 - 0.05 / 3)
        mp.setattr(P, "FROZEN_M4", "excluded")
        params = load_params(a1)
    pace = {m: 0.5 for m in CORE_MODELS}
    tier = choose_tier(params, pace, 0.1)["tier"]
    a2 = co / "A2.json"
    a2.write_text(json.dumps({"study": "NGC4666", "tier": tier, "pace_s": pace, "g5_pass": {m: False for m in CORE_MODELS},
                              "smoke_gpu_hours": 0.1, "smoke_budget_mode": "sacct",
                              "g0_pass": True}))
    env["NGC_A2"] = str(a2)
    rec.write_text("")
    chain("start", "--phase", "full")
    models, _, conds = params.ladder()[tier]
    want = [f"core_{m}" for m in models]
    want.insert(want.index("core_llama3.1-8b"), "core_llama3.1-8b")
    if conds == "bracket":
        want += [f"bracket_{m}" for m in models]
    rs = records()
    assert [r["step"] for r in rs] == want
    assert all("--a2" in r["argv"] and "--rescore" not in r["argv"] for r in rs)
    rec.write_text("")
    chain("start", "--phase", "rescore", "--model", "qwen3-8b", "--deviation", "D-NGC-test")
    rs = records()
    assert [r["step"] for r in rs] == ["core_qwen3-8b_r1"] + (["bracket_qwen3-8b_r1"] if conds == "bracket" else [])
    assert all("--rescore" in r["argv"] for r in rs)
    log = [json.loads(x) for x in (out / C.CHAIN_LOG).read_text().splitlines()]
    # (the fake sbatch runs each job before it returns, so the outer "submitted" lines come after the inner stop)
    assert [e["reason"] for e in log if e["action"] == "stop"] == ["phase finished"] * 3


def test_wall_hours_for_margin_branches_and_minimality():
    """Known values on both branches of the margin: below 1.5 h usable the margin is 10% (1.0 h -> 1/0.9 h = 66.67
    min -> 67 min); above it is 600 s (2.0 h -> 2 h 10 min = 130 min, not 2/0.9 h = 133.3 min); at 1.5 h both give
    100 min. Property: a job granted floor(60 x need) minutes reaches the runner's deadline no earlier than its
    usable time, and one minute less would not (need is the least whole-minute wall time)."""
    assert C.wall_hours_for(1.0) == pytest.approx(67 / 60, abs=1e-12)
    assert C.wall_hours_for(2.0) == pytest.approx(130 / 60, abs=1e-12)
    assert C.wall_hours_for(1.5) == pytest.approx(100 / 60, abs=1e-12)
    for u in [0.01, 0.25, 0.2545833, 0.9, 1.49, 1.5, 1.51, 3.3, 11.7]:
        need = C.wall_hours_for(u)
        minutes = int(math.floor(60 * need + 1e-9))
        t0, dl = R.deadline_from_env({"NGC_T0": "1000", "NGC_TIME_MIN": str(minutes)})
        assert dl - t0 >= u * 3600 - 1e-6, u
        t0, dl = R.deadline_from_env({"NGC_T0": "1000", "NGC_TIME_MIN": str(minutes - 1)})
        assert dl - t0 < u * 3600, u


# ---------------- review C1: `chain start` refuses while an NGC4666 job is queued ----------------

def _fake_squeue(tmp_path, stdout: str, rc: int = 0) -> str:
    f = tmp_path / "squeue"
    f.write_text("#!/bin/bash\ncat <<'EOF'\n" + stdout + "EOF\nexit " + str(rc) + "\n")
    f.chmod(0o755)
    return str(f)


def test_job_names_match_the_queue_filter():
    for job in C.SCRIPT:
        text = (REPO / C.SCRIPT[job]).read_text()
        assert f"#SBATCH --job-name={C.JOB_NAME_PREFIX}{job}\n" in text


def test_queued_study_jobs_parses_squeue(tmp_path):
    sq = _fake_squeue(tmp_path, "123|ngc4666-core|PENDING\n77|other-job|RUNNING\n124|ngc4666-smoke|RUNNING\n")
    jobs = C.queued_study_jobs(sq, env={"USER": "u"})
    assert [j["job_id"] for j in jobs] == ["123", "124"] and jobs[0]["state"] == "PENDING"
    assert [j["job_id"] for j in C.queued_study_jobs(sq, env={"USER": "u", "SLURM_JOB_ID": "124"})] == ["123"]
    assert C.queued_study_jobs(_fake_squeue(tmp_path, ""), env={}) == []
    with pytest.raises(RuntimeError, match="failed"):
        C.queued_study_jobs(_fake_squeue(tmp_path, "", rc=1), env={})
    with pytest.raises(RuntimeError, match="cannot run"):
        C.queued_study_jobs(str(tmp_path / "no-such-squeue"), env={})


def test_chain_start_refuses_while_a_job_is_pending(tmp_path, monkeypatch):
    from tests.test_ngc_runner import frozen

    a1 = tmp_path / "A1.json"
    a1.write_text(json.dumps({"study": "NGC4666", "B_gpu_hours": 100.0}))
    out = tmp_path / "out"
    submitted = []
    monkeypatch.setattr(C, "sbatch_submit", lambda s, m, e: submitted.append(s.name) or "1")
    argv = ["start", "--phase", "smoke", "--params", str(a1), "--out", str(out)]
    with frozen():
        monkeypatch.setattr(C, "SQUEUE", _fake_squeue(tmp_path, "555|ngc4666-smoke|PENDING\n"))
        with pytest.raises(SystemExit, match="pending or running"):
            C.main(argv)
        monkeypatch.setattr(C, "SQUEUE", str(tmp_path / "no-such-squeue"))
        with pytest.raises(SystemExit, match="cannot be read"):
            C.main(argv)
        assert submitted == []
        log = [json.loads(x) for x in (out / C.CHAIN_LOG).read_text().splitlines()]
        assert [e["action"] for e in log] == ["start_refused", "start_refused"]
        monkeypatch.setattr(C, "SQUEUE", _fake_squeue(tmp_path, "9|unrelated|RUNNING\n"))
        assert C.main(argv) == 0
        assert submitted == ["smoke_qwen3.5-9b"]


def test_scripts_name_both_l40s_partitions():
    """Review m8: the L40S nodes in both ICE GPU partitions (as EXP1 and EXP3)."""
    for job in C.SCRIPT:
        text = (REPO / C.SCRIPT[job]).read_text()
        assert "#SBATCH --partition=coc-gpu,ice-gpu\n" in text and "#SBATCH --constraint=gpu-l40s\n" in text


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_job_body_records_refusals_and_names_exit_7(tmp_path):
    """Clarification 30: every pre-runner exit 2 of the job body writes a refusal record first (inside Slurm only),
    and exit 7 (budget check pending) has its own message."""
    text = (REPO / "pace" / "_ngc4666.sh").read_text()
    lines = text.splitlines()
    exits = [i for i, x in enumerate(lines) if "exit 2" in x and not x.lstrip().startswith("#")]
    assert len(exits) == 4
    assert all("ngc_record_refusal" in lines[i] or "ngc_record_refusal" in lines[i - 1] for i in exits)
    assert '  7) echo "=== NGC4666 ${NGC_JOB} ${MODEL}: BUDGET CHECK PENDING' in text
    fn = text[text.index("ngc_record_refusal() {"):]
    fn = fn[:fn.index("\n}\n") + 3]
    (tmp_path / "f.sh").write_text(fn)
    out = tmp_path / "out"
    base = {"PATH": os.environ["PATH"], "NGC_OUT": str(out), "NGC_T0": "100", "NGC_JOB_STEP": "core_qwen3-8b"}
    subprocess.run(["bash", "-c", f"source {tmp_path / 'f.sh'}; ngc_record_refusal guard 'tag guard refused'"],
                   env=base, check=True)
    assert not (out / "job_refusals.jsonl").exists()  # outside Slurm: nothing
    subprocess.run(["bash", "-c", f"source {tmp_path / 'f.sh'}; ngc_record_refusal guard 'tag guard refused'"],
                   env={**base, "SLURM_JOB_ID": "123"}, check=True)
    from wf.research.ngc import budget as Bu

    r = Bu._refusals(out)["123"]
    assert (r["stage"], r["reason"], r["step"], r["t0"]) == ("guard", "tag guard refused", "core_qwen3-8b", 100)
    acc = Bu.accounting(out, env={}, sacct="/nonexistent/sacct")
    assert acc["jobs"][0]["source"] == "fallback: refused before scoring, time to refusal + allowance"
