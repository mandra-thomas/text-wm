"""NGC4666 budget accounting (design EXP2 section 7; revision 4, owner decision of 2026-12-20; clarifications 28, 30
and 31).

B is a cap on scheduler-accounted GPU use: for every Slurm job of the study, the elapsed time Slurm records times the
GPUs allocated to it (`sacct ... ElapsedRaw, AllocTRES`). That is also the basis of the archive's GPU ledger (actual
hours from sacct). The job logs under the output root (runner.session_hours) remain a lower bound and a fallback.

Which jobs belong to the study: every Slurm job id in a runner "start" event (job logs under the output root), every
job id in a chain "submitted" event (chain_log.jsonl) and every job id in a refusal record (`job_refusals.jsonl`: a job
that ended before scoring, written by the runner or the job script; clarification 30). Rows whose JobName does not
start with "ngc4666-" are ignored (no foreign job is ever charged to the study, and no foreign id is trusted).

sacct is queried with `-D` (every instance of a requeued job; the instances' elapsed times are summed) and
`-S SACCT_START` (no dependence on the site's default time window). A failed query is retried after
SACCT_RETRY_DELAYS_S (a missing binary is not retried).

Per job, the counted hours are
  * sacct row found:  max(ElapsedRaw x GPUs / 3600, the job's logged hours)          source "sacct"
  * no sacct row (sacct failed, missing or foreign row), conservative fallback:
      logged session(s), every one ending in an end or stop event:  logged + FALLBACK_ALLOWANCE_H   (0.35 h: the Slurm
                                                                    prolog before NGC_T0 and the chain hook after the
                                                                    runner, 0.1 h, plus the hook's sacct timeout tail
                                                                    SACCT_TAIL_H, 0.25 h; pre-freeze confirm O1)
      logged, but a session without an end or stop event (killed, crashed): max(logged + allowance, granted wall time)
      no log, but a refusal record with the job's start time:  time from start to refusal + allowance
      no log at all (died before the runner logged, or never reached it):    the granted wall time (Slurm's kill limit;
                                                                              the ledger's reservation convention)
  * sessions without a job id (run outside Slurm while a scheduler is present): logged + UNLOGGED_ALLOWANCE_H (0.1 h).
  * the calling job's own id (`exclude_job`, the runner counts its current session from NGC_T0): only its earlier
    instances (sacct instances that have finished) and its earlier logged sessions; nothing earlier counts 0.
Mode "logs (no scheduler)": no sacct binary, no SLURM_JOB_ID and no Slurm job id anywhere under the output root (a
laptop copy without Slurm jobs, the test suite): the total is the sum of the logged session hours, as before revision
4. With any job id known and sacct unavailable, the mode is the fallback (review m1).

The reconciliation record (`reconcile`, also written by the chain when a phase ends or stops for budget) compares the
counted, sacct and logged hours per job. It is a report: it never changes a stop decision. The ledger command is an
increment (clarification 31): `ledger.py actual` adds its hours, so the record keeps an append-only list of the
commands it issued (`budget_ledger_issued.jsonl`) and prints a command only for the sacct hours not yet issued, only
when called with the ledger's current NGC4666 hours, and only if those agree with the hours already issued.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

UNLOGGED_ALLOWANCE_H = 0.1
SACCT_FIELDS = "JobID,JobName,ElapsedRaw,AllocTRES,State"
SACCT_TIMEOUT_S = 120
SACCT_RETRY_DELAYS_S: tuple[float, ...] = (30.0, 60.0)  # Major 1: 3 attempts before the fallback
# pre-freeze confirm O1: when sacct times out, the chain hook after the runner (advance, then the automatic
# reconciliation) makes up to two accounting calls, each up to 3 x SACCT_TIMEOUT_S plus the retry waits (0.25 h in
# all). A Slurm job charged on fallback counts after its last logged event is charged that tail on top of the 0.1 h.
SACCT_TAIL_H = 2 * ((len(SACCT_RETRY_DELAYS_S) + 1) * SACCT_TIMEOUT_S + sum(SACCT_RETRY_DELAYS_S)) / 3600
FALLBACK_ALLOWANCE_H = UNLOGGED_ALLOWANCE_H + SACCT_TAIL_H
SACCT_START = "2026-12-01"  # review m3: sacct -S (before any job of the study)
# sacct states of an instance that is still going (or not started): its elapsed time is not an earlier instance's
UNFINISHED_STATES = ("RUNNING", "COMPLETING", "PENDING", "CONFIGURING", "SUSPENDED")
GPU_RE = re.compile(r"gres/gpu(?::[^=,]+)?=(\d+)")
JOB_NAME_PREFIX = "ngc4666-"  # = chain.JOB_NAME_PREFIX (the scripts' #SBATCH --job-name; checked by a test)
RECONCILIATION = "budget_reconciliation.json"
LEDGER_ISSUED = "budget_ledger_issued.jsonl"
REFUSALS = "job_refusals.jsonl"
LEDGER_DIFF_FLAG_H = 0.05
MODE_SACCT, MODE_FALLBACK, MODE_LOGS = "sacct", "fallback (sacct unavailable)", "logs (no scheduler)"
_END_EVENTS = ("end", "stop")


def _read(path: Path) -> list[dict]:
    from .runner import read_rows

    return read_rows(path)


def _job_dirs(root: Path, steps_prefix: str | None) -> list[Path]:
    from .runner import LOG

    if not root.exists():
        return []
    return sorted(d for d in root.glob("*_*") if (d / LOG).exists() and d.is_dir()
                  and (steps_prefix is None or d.name.startswith(steps_prefix)))


def sessions(d: Path) -> list[dict]:
    """The sessions of one job directory: Slurm job id, logged hours (runner.session_hours' rule, per session) and
    whether the session ended in an end or stop event."""
    from .runner import LOG, ROWS

    events = _read(d / LOG)
    last: dict[str, float] = defaultdict(float)
    ended: dict[str, bool] = defaultdict(bool)
    for r in _read(d / ROWS):
        last[r["session"]] = max(last[r["session"]], r["t_done"])
    for e in events:
        s = e.get("session")
        if s is not None:
            last[s] = max(last[s], e["t"])
            if e.get("event") in _END_EVENTS:
                ended[s] = True
    out = []
    for e in events:
        if e.get("event") == "start":
            s = e["session"]
            jid = e.get("slurm_job_id")
            out.append({"step": d.name, "session": s, "job_id": str(jid) if jid not in (None, "") else None,
                        "hours": max(0.0, last.get(s, e["t"]) - e["t"]) / 3600, "ended": ended[s]})
    return out


def _granted(root: Path) -> dict[str, dict]:
    """Job id -> {step, minutes} from the chain log ("submitted" events; minutes from the event or, in logs written
    before revision 4, from the preceding "submit" event of the same step)."""
    from .chain import CHAIN_LOG

    last_submit: dict[str, int] = {}
    out: dict[str, dict] = {}
    for e in _read(root / CHAIN_LOG):
        if e.get("action") == "submit":
            last_submit[e.get("step")] = e.get("minutes")
        elif e.get("action") == "submitted" and e.get("job_id") not in (None, ""):
            m = e.get("minutes", last_submit.get(e.get("step")))
            out[str(e["job_id"])] = {"step": e.get("step"), "minutes": m}
    return out


def record_refusal(out_root: str | Path, stage: str, reason: str, env: dict | None = None) -> bool:
    """Append a refusal record (a job that ends before scoring: guard, check, G5, lock or budget refusal) to
    `<out>/job_refusals.jsonl`, so the fallback can charge it its time to refusal instead of its granted wall time
    (clarification 30). Written only inside a Slurm job (SLURM_JOB_ID set). Never raises."""
    env = os.environ if env is None else env
    jid = env.get("SLURM_JOB_ID")
    if not jid:
        return False
    t0 = env.get("NGC_T0")
    try:
        t0v = float(t0) if t0 not in (None, "") else None
    except ValueError:
        t0v = None
    rec = {"t": time.time(), "job_id": str(jid), "t0": t0v, "step": env.get("NGC_JOB_STEP") or None,
           "stage": stage, "reason": str(reason)[:500]}
    try:
        root = Path(out_root)
        root.mkdir(parents=True, exist_ok=True)
        with open(root / REFUSALS, "a") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return True
    except OSError:
        return False


def _refusals(root: Path) -> dict[str, dict]:
    """Job id -> its latest refusal record."""
    out: dict[str, dict] = {}
    for r in _read(root / REFUSALS):
        jid = r.get("job_id")
        if jid in (None, ""):
            continue
        jid = str(jid)
        if jid not in out or float(r.get("t") or 0.0) >= float(out[jid].get("t") or 0.0):
            out[jid] = r
    return out


def _wall_default(step: str | None) -> int | None:
    from .chain import WALL_MIN

    job = (step or "").split("_")[0]
    return WALL_MIN.get(job)


def sacct_command(sacct: str | None = None, env: dict | None = None) -> str:
    env = os.environ if env is None else env
    return sacct or env.get("NGC_SACCT") or "sacct"


def query_sacct(ids: list[str], cmd: str) -> dict[str, dict]:
    """One sacct call for the allocations of `ids`, every instance (-D) since SACCT_START. Returns job id -> {name,
    elapsed_s (summed over instances), finished_elapsed_s (instances no longer running), gpus (largest), state (of the
    last instance), instances}; raises RuntimeError if sacct cannot be run or fails."""
    if not ids:
        return {}
    argv = [cmd, "-n", "-P", "-X", "-D", "-S", SACCT_START, "-j", ",".join(ids), "-o", SACCT_FIELDS]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=SACCT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"cannot run {cmd}: {e}") from e
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed ({r.returncode}): {r.stderr.strip()}")
    inst: dict[str, list[dict]] = defaultdict(list)
    for line in r.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 5:
            continue
        jid, name, el, tres, st = parts[:5]
        try:
            elapsed = int(el)
        except ValueError:
            continue
        g = [int(x) for x in GPU_RE.findall(tres)]
        gpus = max(g) if g else (1 if elapsed > 0 else 0)
        inst[jid].append({"name": name, "elapsed_s": elapsed, "gpus": gpus, "state": st, "alloc_tres": tres})
    out: dict[str, dict] = {}
    for jid, xs in inst.items():
        foreign = [x["name"] for x in xs if not x["name"].startswith(JOB_NAME_PREFIX)]
        out[jid] = {"name": foreign[0] if foreign else xs[0]["name"],
                    "elapsed_s": sum(x["elapsed_s"] for x in xs),
                    "finished_elapsed_s": sum(x["elapsed_s"] for x in xs
                                              if x["state"].split()[0] not in UNFINISHED_STATES),
                    "gpus": max(x["gpus"] for x in xs), "state": xs[-1]["state"],
                    "alloc_tres": xs[-1]["alloc_tres"], "instances": len(xs)}
    return out


def query_sacct_retry(ids: list[str], cmd: str) -> tuple[dict[str, dict], int]:
    """query_sacct with retries after SACCT_RETRY_DELAYS_S (Major 1). Returns (rows, attempts); raises the last
    RuntimeError with the number of attempts in its message."""
    delays = tuple(SACCT_RETRY_DELAYS_S)
    for attempt in range(1, len(delays) + 2):
        try:
            return query_sacct(ids, cmd), attempt
        except RuntimeError as e:
            if attempt > len(delays):
                raise RuntimeError(f"{e} (after {attempt} attempts)") from e
            time.sleep(delays[attempt - 1])
    raise AssertionError("unreachable")


def accounting(out_root: str | Path, exclude_job: str | None = None, env: dict | None = None,
               sacct: str | None = None, steps_prefix: str | None = None,
               exclude_session: str | None = None) -> dict[str, Any]:
    """The study's GPU-hours under the output root (see the module docstring). `exclude_job`: the calling job's own
    Slurm id (the runner counts its current session from NGC_T0, never twice; only the job's earlier instances and
    sessions count here). `exclude_session`: a session left out (the runner's current one, when it re-checks the
    budget after its start event is logged). `steps_prefix`: restrict to job directories (and chain submissions and
    refusal records) whose step name starts with it (e.g. "smoke_")."""
    env = os.environ if env is None else env
    root = Path(out_root)
    excl = str(exclude_job) if exclude_job not in (None, "") else None
    sess = [s for d in _job_dirs(root, steps_prefix) for s in sessions(d)
            if exclude_session is None or s["session"] != exclude_session]
    keep = (lambda v: steps_prefix is None or (v.get("step") or "").startswith(steps_prefix))
    granted = {k: v for k, v in _granted(root).items() if keep(v)}
    refused = {k: v for k, v in _refusals(root).items() if keep(v)}
    cmd = sacct_command(sacct, env)
    have_sacct = shutil.which(cmd) is not None
    by_job: dict[str, list[dict]] = defaultdict(list)
    no_id = []
    for s in sess:
        (by_job[s["job_id"]] if s["job_id"] else no_id).append(s)
    known = set(by_job) | set(granted) | set(refused)
    if not have_sacct and not env.get("SLURM_JOB_ID") and not known:
        logged = sum(s["hours"] for s in sess)
        return {"mode": MODE_LOGS, "total": logged, "logged_total": logged, "sacct_total": None, "jobs": [],
                "no_job_id_hours": logged, "no_job_id_sessions": len(no_id), "excluded_job": excl,
                "sacct_error": None, "sacct_attempts": 0}
    ids = sorted(known, key=lambda x: (len(x), x))
    err = None
    attempts = 0
    rows: dict[str, dict] = {}
    if have_sacct:
        try:
            rows, attempts = query_sacct_retry(ids, cmd)
        except RuntimeError as e:
            err = str(e)
            attempts = len(SACCT_RETRY_DELAYS_S) + 1
    else:
        err = f"{cmd} not found"
    mode = MODE_SACCT if err is None else MODE_FALLBACK
    jobs = []
    for jid in ids:
        own = jid == excl
        ss = by_job.get(jid, [])
        logged = sum(s["hours"] for s in ss)
        g = granted.get(jid, {})
        ref = refused.get(jid)
        step = g.get("step") or (ss[0]["step"] if ss else None) or (ref or {}).get("step")
        minutes = g.get("minutes")
        if minutes is None:
            minutes = _wall_default(step)
        wall_h = minutes / 60 if minutes is not None else None
        row = rows.get(jid)
        if row is not None and not row["name"].startswith(JOB_NAME_PREFIX):
            row = None  # a foreign job under this id: never charged, never trusted
        rec = {"job_id": jid, "step": step, "logged_hours": logged, "sessions": len(ss),
               "all_sessions_ended": all(s["ended"] for s in ss) if ss else None, "granted_minutes": minutes,
               "sacct": row, "own_job": own, "refusal": ref}
        if row is not None:
            el = row["finished_elapsed_s"] if own else row["elapsed_s"]
            sh = el * row["gpus"] / 3600
            rec.update(sacct_hours=sh, counted_hours=max(sh, logged), log_minus_sacct=logged - sh,
                       source="sacct (own job: earlier instances only)" if own else "sacct")
        elif ss and rec["all_sessions_ended"]:
            rec.update(sacct_hours=None, counted_hours=logged + FALLBACK_ALLOWANCE_H,
                       source="fallback: logged + allowance")
        elif ss:
            c = max(logged + FALLBACK_ALLOWANCE_H, wall_h or 0.0)
            rec.update(sacct_hours=None, counted_hours=c, source="fallback: unfinished session, granted wall time")
        elif ref is not None and ref.get("t0") is not None and ref.get("t") is not None:
            c = max(0.0, float(ref["t"]) - float(ref["t0"])) / 3600 + FALLBACK_ALLOWANCE_H
            rec.update(sacct_hours=None, counted_hours=c,
                       source="fallback: refused before scoring, time to refusal + allowance")
        elif own:
            rec.update(sacct_hours=None, counted_hours=0.0, source="fallback: own job, nothing earlier")
        else:
            rec.update(sacct_hours=None, counted_hours=wall_h if wall_h is not None else FALLBACK_ALLOWANCE_H,
                       source="fallback: no log, granted wall time")
        jobs.append(rec)
    no_id_h = sum(s["hours"] + UNLOGGED_ALLOWANCE_H for s in no_id)
    total = sum(j["counted_hours"] for j in jobs) + no_id_h
    sacct_total = sum(j["sacct_hours"] for j in jobs if j["sacct_hours"] is not None)
    return {"mode": mode, "total": total, "logged_total": sum(s["hours"] for s in sess),
            "sacct_total": sacct_total if mode == MODE_SACCT else None, "jobs": jobs, "no_job_id_hours": no_id_h,
            "no_job_id_sessions": len(no_id), "excluded_job": excl, "sacct_error": err, "sacct_attempts": attempts}


def ledger_issued(out_root: str | Path) -> list[dict]:
    """The ledger commands issued so far (append-only `<out>/budget_ledger_issued.jsonl`)."""
    return _read(Path(out_root) / LEDGER_ISSUED)


def reconcile(out_root: str | Path, B: float | None, ledger_hours: float | None = None, env: dict | None = None,
              sacct: str | None = None, trigger: str = "manual") -> dict[str, Any]:
    """Write `<out>/budget_reconciliation.json`: per job the logged, sacct and counted hours and their source; totals;
    the jobs without a sacct row; whether the sacct total exceeds B; and the ledger increment (clarification 31).

    The basis is the sum of the hours of the ledger commands issued so far (`budget_ledger_issued.jsonl`, per job the
    sum of the job's deltas). A command `ledger.py actual NGC4666 <delta>` for the sacct hours not yet issued is
    printed, and appended to that file, only when `ledger_hours` (the ledger's current NGC4666 actual hours) is
    given, the mode is sacct, the ledger agrees with the basis within LEDGER_DIFF_FLAG_H, and the delta is at least
    0.001 h. Otherwise `ledger_command` is None and `ledger_pending_hours`/`ledger_reason` say why. An issued command
    that was not run shows as ledger below basis (flag, no new command); a hand-recorded line shows as ledger above
    basis (flag, no new command): no hour is recorded twice. Report only: it never changes a stop decision."""
    acc = accounting(out_root, env=env, sacct=sacct)
    root = Path(out_root)
    issued = ledger_issued(root)
    basis_total = round(sum(float(i["hours"]) for i in issued), 3)
    basis_job: dict[str, float] = defaultdict(float)
    for i in issued:
        for j, h in (i.get("jobs") or {}).items():
            basis_job[str(j)] += float(h)
    delta_jobs: dict[str, float] = {}
    delta_total = None
    if acc["sacct_total"] is not None:
        for j in acc["jobs"]:
            d = (j["sacct_hours"] or 0.0) - basis_job.get(j["job_id"], 0.0)
            if d > 1e-6:
                delta_jobs[j["job_id"]] = round(d, 6)
        delta_total = round(acc["sacct_total"] - basis_total, 3)
    rec: dict[str, Any] = {
        "study": "NGC4666", "t": time.time(), "trigger": trigger, "mode": acc["mode"], "B_gpu_hours": B,
        "counted_total": acc["total"], "sacct_total": acc["sacct_total"], "logged_total": acc["logged_total"],
        "no_job_id_hours": acc["no_job_id_hours"], "sacct_error": acc["sacct_error"],
        "sacct_attempts": acc["sacct_attempts"],
        "jobs_without_sacct": [j["job_id"] for j in acc["jobs"] if not j["source"].startswith("sacct")],
        "jobs": acc["jobs"],
        "counted_total_exceeds_B": (acc["total"] > B) if B is not None else None,
        "sacct_total_exceeds_B": (acc["sacct_total"] > B) if (B is not None and acc["sacct_total"] is not None)
        else None,
        "ledger_recorded_hours": ledger_hours,
        "ledger_basis_hours": basis_total,
        "ledger_minus_basis": (ledger_hours - basis_total) if ledger_hours is not None else None,
        "ledger_minus_sacct": (ledger_hours - acc["sacct_total"])
        if (ledger_hours is not None and acc["sacct_total"] is not None) else None,
        "ledger_delta_hours": delta_total, "ledger_delta_jobs": delta_jobs,
    }
    rec["ledger_flag"] = (abs(rec["ledger_minus_basis"]) > LEDGER_DIFF_FLAG_H
                          if rec["ledger_minus_basis"] is not None else None)
    cmd = None
    if ledger_hours is None:
        why = "no --ledger-hours given: no command (the chain's automatic records never issue one)"
    elif acc["mode"] != MODE_SACCT:
        why = "sacct unavailable: no command until sacct answers"
    elif rec["ledger_flag"]:
        why = ("the ledger's NGC4666 hours differ from the hours already issued (ledger_basis_hours) by more than "
               f"{LEDGER_DIFF_FLAG_H} h: run any issued command not yet recorded (ledger_issued), or resolve by "
               "hand; no new command")
    elif delta_total < 0.001:
        why = "nothing new since the last issued command"
    else:
        n = len(issued) + 1
        ids = sorted(delta_jobs, key=lambda x: (len(x), x))
        cmd = (f"python ledger/ledger.py actual NGC4666 {delta_total:.3f} --jobs {','.join(ids)} "
               f"--note \"sacct increment {n}\"")
        why = f"increment {n}: run this command once"
        root.mkdir(parents=True, exist_ok=True)
        with open(root / LEDGER_ISSUED, "a") as fh:
            fh.write(json.dumps({"t": rec["t"], "hours": delta_total, "jobs": delta_jobs, "command": cmd,
                                 "ledger_hours_before": ledger_hours, "basis_before": basis_total},
                                sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    rec["ledger_command"] = cmd
    rec["ledger_reason"] = why
    rec["ledger_pending_hours"] = None if cmd is not None else delta_total
    rec["ledger_issued"] = ledger_issued(root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (RECONCILIATION + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    os.replace(tmp, root / RECONCILIATION)
    return rec
