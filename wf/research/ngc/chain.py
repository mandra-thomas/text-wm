"""NGC4666 job chain (design EXP2 section 7; review M1): one job at a time, in the design's queue order.

Phases and their steps (one step = one job directory under the output root):
  smoke            smoke_<m> for every candidate model, in order (Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B[, Ministral-3-8B])
  full             core_<m> for the tier's models in that order, then (bracket tiers) bracket_<m> in the same order
  rescore MODEL    core_<m>_r1 and (bracket tiers) bracket_<m>_r1 (the one G2 rescore; review M2)

The chain is stateless: the next step is the first step whose status is not terminal (complete, budget_cap,
not_run_budget, not_run_access, g0_failed). Each job calls `pace/ngc4666_chain_submit.sh after <exit>` at its end:
  0 complete      -> submit the next step
  5 time_stop     -> submit the same step again (it resumes from its checkpoint)
  3 budget cap    -> write status not_run_budget ("not run (budget)") into every remaining step; stop
  7 budget check pending (sacct unavailable; clarification 30) -> stop, NO step marked; `chain start` resumes once
                     sacct answers (the step's runner re-checks the budget with sacct; a confirmed cap is terminal)
  2 G0 failed     -> stop (the whole run)
  4 overrun stop  -> stop; inspect the logs without reading scores, then `chain start` resubmits the step
  other           -> stop; no automatic retry (inspect, then `chain start`)
The next job's wall time is min(the script's default, floor(60 x (B - study GPU-hours))) minutes, also passed as
NGC_TIME_MIN so the runner stops cleanly before it. A step is submitted only if the remaining budget covers its
projected load time plus one scoring unit (one item under all the job's conditions) at the model's smoke pace,
plus the runner's clean-stop margin min(600 s, 10% of the wall time), in whole minutes (`min_step_hours`; a smoke step,
whose pace is not known yet, needs the load time plus the margin); otherwise that step and every later
step of the phase get not_run_budget markers and nothing is submitted (main-session decision, 2026-12-20); if that
remaining budget is a fallback count (sacct unavailable), the chain stops without markers instead, as for exit 7
(clarification 30). A step whose status was budget_unverified is marked budget_cap (it holds partial rows). No step is
submitted while another job holds the study lock (exit 6). `chain start` (every phase) refuses while Slurm lists any
NGC4666 job of the user (job name ngc4666-*, any state: pending, running, completing ...), or when `squeue` cannot be
read: a second chain could otherwise start a second job for the study (review C1). The hook (`after`) does not query the
queue: it runs inside the job that the chain submitted, and only `start` can create a second chain.

  python -m wf.research.ngc.chain start --phase smoke|full [--out ...]
  python -m wf.research.ngc.chain start --phase rescore --model qwen3-8b --deviation <tag or note anchor>
  python -m wf.research.ngc.chain after --exit <rc>          (from the job; phase and model from NGC_CHAIN_*)
  python -m wf.research.ngc.chain status --phase full
  python -m wf.research.ngc.chain reconcile [--ledger-hours H]   (budget reconciliation record; report only)
  python -m wf.research.ngc.chain mark-not-run --phase full --reason access --detail '{"limit": ..., "date": ...}'
      (status "not run (access)" for every non-terminal step of the phase; clarification 30; --model only with
       --phase rescore; refused while a job holds the lock; never overwrites a terminal status)

Budget (revision 4; clarification 28): the study's GPU-hours are scheduler-accounted (wf.research.ngc.budget: sacct
elapsed x allocated GPUs, conservative fallbacks where sacct has no row). When a phase finishes or stops for budget,
the chain writes <out>/budget_reconciliation.json (counted, sacct and logged hours per job, and the ledger increment
not yet issued); it is a report, never issues a ledger command (only `chain reconcile --ledger-hours` does;
clarification 31) and never changes a stop decision.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .params import (BRACKET, CORE, LOAD_HOURS_PER_JOB, SEQ_PER_ITEM_CONDITION, STUDY, Params, SmokeRecord,
                     load_params, load_smoke_record)
from .runner import (BUDGET_UNVERIFIED, EXIT_BUDGET, EXIT_BUDGET_UNVERIFIED, EXIT_G0, EXIT_LOCK, EXIT_OVERRUN, EXIT_TIME, STOP_MARGIN_FRACTION,
                     STOP_MARGIN_MAX_S, TERMINAL, ROWS, is_rescored, job_dir, read_rows, lock_holder, projection_hours, rescore_record,
                     step_state, study_hours, write_status)

REPO = Path(__file__).resolve().parents[3]
SCRIPT = {"smoke": "pace/NGC4666_smoke.sbatch", "core": "pace/NGC4666_core.sbatch",
          "bracket": "pace/NGC4666_bracket.sbatch"}
WALL_MIN = {"smoke": 120, "core": 720, "bracket": 480}  # the scripts' #SBATCH --time (checked by a test)
PHASES = ("smoke", "full", "rescore")
ACCESS_REASONS = ("access",)
UNVERIFIED_STOP = "budget check unavailable (sacct): no step marked; `chain start` resumes once sacct answers"
CHAIN_LOG = "chain_log.jsonl"
SQUEUE = "squeue"
JOB_NAME_PREFIX = "ngc4666-"  # the scripts' #SBATCH --job-name (checked by a test)


@dataclass(frozen=True)
class Step:
    job: str
    model: str
    rescore: bool = False

    @property
    def name(self) -> str:
        return f"{self.job}_{self.model}{'_r1' if self.rescore else ''}"


def steps(phase: str, params: Params, a2: SmokeRecord | None, model: str | None = None) -> list[Step]:
    if phase == "smoke":
        return [Step("smoke", m) for m in params.candidate_models()]
    if a2 is None:
        raise SystemExit(f"phase {phase} needs addendum A2")
    models, _, conds = params.ladder()[a2.tier]
    jobs = ("core", "bracket") if conds == "bracket" else ("core",)
    if phase == "full":
        return [Step(j, m) for j in jobs for m in models]
    if phase == "rescore":
        if model not in models:
            raise SystemExit(f"rescore needs a model of tier {a2.tier}: {models}")
        return [Step(j, model, True) for j in jobs]
    raise ValueError(phase)


def wall_hours_for(usable_hours: float) -> float:
    """The least wall time (whole minutes, in hours) whose usable part, the wall time minus the runner's clean-stop
    margin min(600 s, 10% of the wall time) (`runner.deadline_from_env`), is at least `usable_hours`. Usable time
    W - min(a, f W) = max((1 - f) W, W - a) is increasing in W, so the least W is min(u / (1 - f), u + a); it is
    rounded up to whole minutes because the chain grants floor(60 x remaining) minutes."""
    u = float(usable_hours)
    w = min(u / (1.0 - STOP_MARGIN_FRACTION), u + STOP_MARGIN_MAX_S / 3600)
    return math.ceil(60 * w - 1e-9) / 60


def min_step_hours(s: Step, a2: SmokeRecord | None) -> float:
    """The least budget a step needs before it is submitted, so that a job granted exactly that much can score at least
    one unit before its clean stop: the projected load time plus one scoring unit (one failure item under all the
    job's conditions) at the model's smoke pace, plus the runner's clean-stop margin (`wall_hours_for`). A smoke step
    has no pace yet: the load time plus the margin (main-session decisions, 2026-12-20)."""
    if s.job == "smoke":
        return wall_hours_for(LOAD_HOURS_PER_JOB)
    conds = CORE if s.job == "core" else BRACKET
    return wall_hours_for(LOAD_HOURS_PER_JOB + len(conds) * SEQ_PER_ITEM_CONDITION * a2.pace_s[s.model] / 3600)


def state(out_root: Path, s: Step) -> str:
    return step_state(out_root, s.job, s.model, s.rescore)


def _log(out_root: Path, **ev: Any) -> None:
    Path(out_root).mkdir(parents=True, exist_ok=True)
    with open(Path(out_root) / CHAIN_LOG, "a") as fh:
        fh.write(json.dumps({"t": time.time(), **ev}, sort_keys=True) + "\n")


def mark_not_run(out_root: Path, ss: list[Step], reason: str) -> list[str]:
    """Budget exhaustion (sacct-confirmed, or logs mode): every non-terminal step becomes not_run_budget, except a
    step left budget_unverified by a stop on fallback counts: if it holds rows it becomes budget_cap ("stopped at the
    cap"; clarification 30); if it holds none (e.g. a rescore stopped at its projection) it was not run: not_run_budget
    (pre-freeze confirm O2)."""
    marked = []
    for s in ss:
        prev = state(out_root, s)
        if prev in TERMINAL:
            continue
        if prev == BUDGET_UNVERIFIED and read_rows(job_dir(out_root, s.job, s.model, s.rescore) / ROWS):
            write_status(out_root, s.job, s.model, "budget_cap", s.rescore, label="stopped at the cap (confirmed)",
                         reason=reason, previous=prev)
        else:
            write_status(out_root, s.job, s.model, "not_run_budget", s.rescore, label="not run (budget)",
                         reason=reason, previous=prev)
        marked.append(s.name)
    return marked


def parse_access_detail(detail: str | None) -> dict:
    """The required detail of a "not run (access)" marker: a JSON object naming the limit and its date (as EXP1
    clarification 23)."""
    try:
        d = json.loads(detail or "")
    except ValueError as e:
        raise SystemExit(f"--detail must be a JSON object naming the limit and its date: {e}") from e
    if not isinstance(d, dict):
        raise SystemExit("--detail must be a JSON object naming the limit and its date")
    miss = [k for k in ("limit", "date") if d.get(k) in (None, "")]
    if miss:
        raise SystemExit(f"--detail lacks {miss}: name the access limit and its date")
    return d


def mark_not_run_access(out_root: Path, phase: str, ss: list[Step], detail: dict, now: float | None = None,
                        model: str | None = None) -> list[str]:
    """Operator marker "not run (access)" (clarification 30): every non-terminal step of `ss` (budget_unverified
    included) becomes not_run_access. Refused while a job holds the study lock; a terminal status is never
    overwritten. Partial rows of a marked step are kept and never read (gates: not assessable)."""
    out_root = Path(out_root)
    held = lock_holder(out_root, time.time() if now is None else now)
    if held:
        _log(out_root, phase=phase, model=model, action="mark_not_run_refused", reason="lock held", lock=held)
        raise SystemExit(f"mark-not-run refused: a job holds the study lock ({held})")
    marked = []
    for s in ss:
        prev = state(out_root, s)
        if prev in TERMINAL:
            continue
        write_status(out_root, s.job, s.model, "not_run_access", s.rescore, label="not run (access)",
                     reason="access", detail=detail, previous=prev)
        marked.append(s.name)
    _log(out_root, phase=phase, model=model, action="mark_not_run", reason="access", detail=detail, marked=marked)
    return marked


def sbatch_submit(s: Step, minutes: int, env_extra: dict[str, str], repo: Path = REPO,
                  sbatch: str = "sbatch") -> str:
    """Submit one step with variables passed through the environment (never --export=ALL,VAR="a,b")."""
    # NGC_T0 is the submitting job's start time: the new job sets its own (pace/_ngc4666.sh)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "SBATCH_")) and k != "NGC_T0"}
    env.update(env_extra)
    r = subprocess.run([sbatch, "--parsable", f"--time={minutes}", "--export=ALL", SCRIPT[s.job]], cwd=repo,
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"sbatch failed ({r.returncode}): {r.stderr.strip()}")
    return r.stdout.strip().split(";")[0]


def advance(phase: str, params: Params, a2: SmokeRecord | None, out_root: Path, model: str | None = None,
            exit_code: int | None = None, submit: Callable[[Step, int, dict], str] | None = None,
            now: Callable[[], float] = time.time) -> dict:
    """Decide and (if any) submit the next step. `exit_code` None = a manual start."""
    out_root = Path(out_root)
    ss = steps(phase, params, a2, model)
    submit = submit or (lambda s, mins, env: sbatch_submit(s, mins, env))

    def stop(reason: str, reconcile_: bool = False, **kw: Any) -> dict:
        _log(out_root, phase=phase, model=model, exit=exit_code, action="stop", reason=reason, **kw)
        if reconcile_:
            _auto_reconcile(out_root, params, f"{phase}: {reason}")
        return {"action": "stop", "reason": reason, **kw}

    if exit_code is not None and exit_code not in (0, EXIT_TIME):
        if exit_code == EXIT_BUDGET:
            return stop("budget cap B reached", True, marked=mark_not_run(out_root, ss, "budget cap B reached"))
        if exit_code == EXIT_BUDGET_UNVERIFIED:
            return stop(UNVERIFIED_STOP, True)
        if exit_code == EXIT_G0:
            return stop("G0 failed: the whole run stops")
        if exit_code == EXIT_OVERRUN:
            return stop("overrun stop: inspect the logs (no scores), then `chain start` resubmits the step")
        if exit_code == EXIT_LOCK:
            return stop("another NGC4666 job held the lock")
        return stop(f"unexpected exit {exit_code}: no automatic retry; inspect, then `chain start`")
    states = {s.name: state(out_root, s) for s in ss}
    if any(v == "g0_failed" for v in states.values()):
        return stop("a step failed G0: the whole run stops", states=states)
    if any(v == "budget_cap" for v in states.values()):
        return stop("budget cap B reached", True, marked=mark_not_run(out_root, ss, "budget cap B reached"))
    held = lock_holder(out_root, now())
    if held:
        return stop("another NGC4666 job holds the lock", lock=held)
    nxt = next((s for s in ss if states[s.name] not in TERMINAL), None)
    if nxt is None:
        return stop("phase finished", True, states=states)
    from .budget import MODE_FALLBACK, accounting

    acc = accounting(out_root)
    remaining = params.B_gpu_hours - acc["total"]
    need = min_step_hours(nxt, a2)
    if remaining < need and acc["mode"] == MODE_FALLBACK:  # clarification 30: not exhaustion until sacct confirms
        return stop(UNVERIFIED_STOP, True, step=nxt.name, remaining_hours=remaining, need_hours=need,
                    budget_mode=acc["mode"], sacct_error=acc["sacct_error"])
    if remaining < need:
        what = ("load time (no pace before its smoke)" if nxt.job == "smoke" else "load time plus one scoring unit") \
            + " plus the clean-stop margin"
        why = f"remaining budget {remaining:.4f} GPU-h does not cover {nxt.name}'s {what} ({need:.4f} GPU-h)"
        return stop(why, True, step=nxt.name, remaining_hours=remaining, need_hours=need,
                    marked=mark_not_run(out_root, ss[ss.index(nxt):], why))
    minutes = min(WALL_MIN[nxt.job], int(math.floor(60 * remaining)))
    env = {"NGC_MODEL": nxt.model, "NGC_JOB_STEP": nxt.name, "NGC_TIME_MIN": str(minutes),
           "NGC_CHAIN_PHASE": phase, "NGC_CHAIN_MODEL": model or "", "NGC_RESCORE": "1" if nxt.rescore else ""}
    _log(out_root, phase=phase, model=model, exit=exit_code, action="submit", step=nxt.name, minutes=minutes,
         previous_state=states[nxt.name], remaining_hours=remaining)
    job_id = submit(nxt, minutes, env)
    _log(out_root, phase=phase, action="submitted", step=nxt.name, job_id=job_id, minutes=minutes)
    return {"action": "submit", "step": nxt.name, "minutes": minutes, "job_id": job_id}


def _auto_reconcile(out_root: Path, params: Params, trigger: str) -> None:
    """Write the budget reconciliation record (report only: a failure here is logged and never changes the stop)."""
    from .budget import reconcile

    try:
        rec = reconcile(out_root, params.B_gpu_hours, trigger=trigger)
        _log(out_root, action="reconciled", mode=rec["mode"], counted_total=rec["counted_total"],
             sacct_total=rec["sacct_total"], jobs_without_sacct=rec["jobs_without_sacct"],
             ledger_basis_hours=rec["ledger_basis_hours"], ledger_pending_hours=rec["ledger_pending_hours"],
             ledger_reason=rec["ledger_reason"])
    except Exception as e:  # noqa: BLE001 (report only)
        _log(out_root, action="reconcile_failed", error=repr(e))


def queued_study_jobs(squeue: str | None = None, env: dict | None = None) -> list[dict]:
    """The user's Slurm jobs whose name starts with ngc4666- (any state), except the calling job itself. Raises
    RuntimeError if squeue cannot be run or fails: then nobody can tell whether a job is pending (review C1)."""
    env = os.environ if env is None else env
    user = env.get("USER") or env.get("LOGNAME")
    cmd = [squeue or SQUEUE, "-h", "-o", "%i|%j|%T"] + (["-u", user] if user else [])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"cannot run {cmd[0]}: {e}") from e
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}): {r.stderr.strip()}")
    own = env.get("SLURM_JOB_ID")
    jobs = []
    for line in r.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 3:
            continue
        jid, name, st = parts[0], parts[1], parts[2]
        if name.startswith(JOB_NAME_PREFIX) and jid != own:
            jobs.append({"job_id": jid, "name": name, "state": st})
    return jobs


def check_queue_clear(out_root: Path, phase: str, squeue: str | None = None) -> None:
    """`chain start` refuses while any NGC4666 job is pending or running, or when the queue cannot be read."""
    try:
        jobs = queued_study_jobs(squeue)
    except RuntimeError as e:
        _log(out_root, phase=phase, action="start_refused", reason=f"queue not readable: {e}")
        raise SystemExit(f"chain start refused: the Slurm queue cannot be read ({e}); a pending NGC4666 job cannot be "
                         "ruled out") from e
    if jobs:
        _log(out_root, phase=phase, action="start_refused", reason="NGC4666 job in the queue", jobs=jobs)
        raise SystemExit(f"chain start refused: NGC4666 jobs are pending or running: {jobs}. Wait for them to end "
                         "(each one's hook continues the chain), or cancel them first")


def start_rescore(params: Params, a2: SmokeRecord, out_root: Path, model: str, deviation: str) -> None:
    """Write (or check) the rescore record: one rescore per model, only after every main step is terminal."""
    out_root = Path(out_root)
    main = steps("full", params, a2)
    open_ = [s.name for s in main if state(out_root, s) not in TERMINAL]
    if open_:
        raise SystemExit(f"rescore refused while main steps are not finished: {open_}")
    rec = rescore_record(out_root, model)
    if is_rescored(out_root, model):
        cur = json.loads(rec.read_text())
        if cur.get("deviation") != deviation:
            raise SystemExit(f"{model} was already rescored under {cur.get('deviation')!r}; a second rescore (r2) is "
                             "not allowed (design section 6)")
        if all(state(out_root, s) in TERMINAL for s in steps("rescore", params, a2, model)):
            raise SystemExit(f"the rescore of {model} is finished; a second rescore (r2) is not allowed")
        return
    if not deviation:
        raise SystemExit("a rescore needs the logged deviation's reference (--deviation)")
    need = projection_hours("core", model, params, a2) + (
        projection_hours("bracket", model, params, a2) if params.ladder()[a2.tier][2] == "bracket" else 0.0)
    rec.write_text(json.dumps({"study": STUDY, "model": model, "deviation": deviation, "t": time.time(),
                               "projection_hours": need, "spent_before": study_hours(out_root)}, indent=1,
                              sort_keys=True))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("start", "after", "status", "reconcile", "mark-not-run"))
    ap.add_argument("--phase", choices=PHASES, default=os.environ.get("NGC_CHAIN_PHASE") or None)
    ap.add_argument("--model", default=os.environ.get("NGC_CHAIN_MODEL") or None)
    ap.add_argument("--deviation", default=None)
    ap.add_argument("--exit", type=int, dest="exit_code")
    ap.add_argument("--params", default=os.environ.get("NGC_PARAMS"))
    ap.add_argument("--a2", default=os.environ.get("NGC_A2"))
    ap.add_argument("--out", default=os.environ.get("NGC_OUT"))
    ap.add_argument("--ledger-hours", type=float, default=None, help="reconcile: hours the ledger records for NGC4666")
    ap.add_argument("--reason", choices=ACCESS_REASONS, default=None, help="mark-not-run: only 'access'")
    ap.add_argument("--detail", default=None, help="mark-not-run: JSON object with 'limit' and 'date'")
    a = ap.parse_args(argv)
    if a.command == "reconcile":
        if not a.out:
            ap.error("reconcile needs --out (or NGC_OUT)")
        from .budget import reconcile

        p = load_params(a.params) if a.params else None
        print(json.dumps(reconcile(a.out, p.B_gpu_hours if p else None, a.ledger_hours), indent=1, sort_keys=True,
                         default=str))
        return 0
    if not a.phase or not a.out:
        ap.error("--phase and --out (or NGC_CHAIN_PHASE and NGC_OUT) are required")
    params = load_params(a.params)
    a2 = load_smoke_record(a.a2, params) if a.phase != "smoke" else None
    out = Path(a.out)
    if a.command == "mark-not-run":
        if a.reason != "access":
            ap.error("mark-not-run needs --reason access (budget markers are written by the chain only)")
        if a.model and a.phase != "rescore":
            ap.error("mark-not-run: --model only with --phase rescore (every non-terminal step of the phase is marked)")
        detail = parse_access_detail(a.detail)
        marked = mark_not_run_access(out, a.phase, steps(a.phase, params, a2, a.model), detail, model=a.model)
        print(json.dumps({"action": "mark_not_run", "reason": "access", "marked": marked}, sort_keys=True))
        return 0
    if a.command == "status":
        print(json.dumps({s.name: state(out, s) for s in steps(a.phase, params, a2, a.model)}, indent=1))
        return 0
    if a.command == "start":
        check_queue_clear(out, a.phase)
    if a.command == "start" and a.phase == "rescore":
        if not a.model:
            ap.error("rescore needs --model")
        start_rescore(params, a2, out, a.model, a.deviation or "")
    if a.command == "after" and a.exit_code is None:
        ap.error("after needs --exit")
    res = advance(a.phase, params, a2, out, a.model, a.exit_code if a.command == "after" else None)
    print(json.dumps(res, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
