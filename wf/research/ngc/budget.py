"""NGC4666 budget accounting (design EXP2 section 7; revision 4, owner decision of 2026-12-20; clarification 28).

B is a cap on scheduler-accounted GPU use: for every Slurm job of the study, the elapsed time Slurm records times the
GPUs allocated to it (`sacct ... ElapsedRaw, AllocTRES`). That is also the basis of the archive's GPU ledger (actual
hours from sacct). The job logs under the output root (runner.session_hours) remain a lower bound and a fallback.

Which jobs belong to the study: every Slurm job id in a runner "start" event (job logs under the output root) and every
job id in a chain "submitted" event (chain_log.jsonl). Rows whose JobName does not start with "ngc4666-" are ignored
(no foreign job is ever charged to the study, and no foreign id is trusted).

Per job, the counted hours are
  * sacct row found:  max(ElapsedRaw x GPUs / 3600, the job's logged hours)          source "sacct"
  * no sacct row (sacct failed, missing or foreign row), conservative fallback:
      logged session(s), every one ending in an end or stop event:  logged + UNLOGGED_ALLOWANCE_H   (the Slurm prolog
                                                                    before NGC_T0 and the chain hook after the runner)
      logged, but a session without an end or stop event (killed, crashed): max(logged + allowance, granted wall time)
      no log at all (died before the runner logged, or never reached it):    the granted wall time (Slurm's kill limit;
                                                                              the ledger's reservation convention)
  * sessions without a job id (run outside Slurm while a scheduler is present): logged + allowance.
Mode "logs (no scheduler)": no sacct binary and no SLURM_JOB_ID (a laptop, the test suite): the total is the sum of
the logged session hours, exactly as before revision 4.

The reconciliation record (`reconcile`, also written by the chain when a phase ends or stops for budget) compares the
counted, sacct and logged hours per job, and prints the ledger command with the sacct total. It is a report: it never
changes a stop decision afterwards.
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
GPU_RE = re.compile(r"gres/gpu(?::[^=,]+)?=(\d+)")
JOB_NAME_PREFIX = "ngc4666-"  # = chain.JOB_NAME_PREFIX (the scripts' #SBATCH --job-name; checked by a test)
RECONCILIATION = "budget_reconciliation.json"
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


def _wall_default(step: str | None) -> int | None:
    from .chain import WALL_MIN

    job = (step or "").split("_")[0]
    return WALL_MIN.get(job)


def sacct_command(sacct: str | None = None, env: dict | None = None) -> str:
    env = os.environ if env is None else env
    return sacct or env.get("NGC_SACCT") or "sacct"


def query_sacct(ids: list[str], cmd: str) -> dict[str, dict]:
    """One sacct call for the allocations of `ids`. Returns job id -> {name, elapsed_s, gpus, state}; raises
    RuntimeError if sacct cannot be run or fails."""
    if not ids:
        return {}
    argv = [cmd, "-n", "-P", "-X", "-j", ",".join(ids), "-o", SACCT_FIELDS]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=SACCT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"cannot run {cmd}: {e}") from e
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed ({r.returncode}): {r.stderr.strip()}")
    out: dict[str, dict] = {}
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
        row = {"name": name, "elapsed_s": elapsed, "gpus": gpus, "state": st, "alloc_tres": tres}
        if jid not in out or elapsed > out[jid]["elapsed_s"]:
            out[jid] = row
    return out


def accounting(out_root: str | Path, exclude_job: str | None = None, env: dict | None = None,
               sacct: str | None = None, steps_prefix: str | None = None) -> dict[str, Any]:
    """The study's GPU-hours under the output root (see the module docstring). `exclude_job`: the calling job's own
    Slurm id (the runner counts its own job from NGC_T0, never twice). `steps_prefix`: restrict to job directories (and
    chain submissions) whose step name starts with it (e.g. "smoke_")."""
    env = os.environ if env is None else env
    root = Path(out_root)
    excl = str(exclude_job) if exclude_job not in (None, "") else None
    sess = [s for d in _job_dirs(root, steps_prefix) for s in sessions(d)]
    granted = {k: v for k, v in _granted(root).items()
               if steps_prefix is None or (v.get("step") or "").startswith(steps_prefix)}
    cmd = sacct_command(sacct, env)
    have_sacct = shutil.which(cmd) is not None
    if not have_sacct and not env.get("SLURM_JOB_ID"):
        logged = sum(s["hours"] for s in sess)
        return {"mode": MODE_LOGS, "total": logged, "logged_total": logged, "sacct_total": None, "jobs": [],
                "no_job_id_hours": logged, "excluded_job": excl, "sacct_error": None}
    by_job: dict[str, list[dict]] = defaultdict(list)
    no_id = []
    for s in sess:
        (by_job[s["job_id"]] if s["job_id"] else no_id).append(s)
    ids = sorted((set(by_job) | set(granted)) - ({excl} if excl else set()), key=lambda x: (len(x), x))
    err = None
    rows: dict[str, dict] = {}
    if have_sacct:
        try:
            rows = query_sacct(ids, cmd)
        except RuntimeError as e:
            err = str(e)
    else:
        err = f"{cmd} not found"
    mode = MODE_SACCT if err is None else MODE_FALLBACK
    jobs = []
    for jid in ids:
        ss = by_job.get(jid, [])
        logged = sum(s["hours"] for s in ss)
        g = granted.get(jid, {})
        step = g.get("step") or (ss[0]["step"] if ss else None)
        minutes = g.get("minutes")
        if minutes is None:
            minutes = _wall_default(step)
        wall_h = minutes / 60 if minutes is not None else None
        row = rows.get(jid)
        if row is not None and not row["name"].startswith(JOB_NAME_PREFIX):
            row = None  # a foreign job under this id: never charged, never trusted
        rec = {"job_id": jid, "step": step, "logged_hours": logged, "sessions": len(ss),
               "all_sessions_ended": all(s["ended"] for s in ss) if ss else None, "granted_minutes": minutes,
               "sacct": row}
        if row is not None:
            sh = row["elapsed_s"] * row["gpus"] / 3600
            rec.update(sacct_hours=sh, counted_hours=max(sh, logged), source="sacct", log_minus_sacct=logged - sh)
        elif ss and rec["all_sessions_ended"]:
            rec.update(sacct_hours=None, counted_hours=logged + UNLOGGED_ALLOWANCE_H,
                       source="fallback: logged + allowance")
        elif ss:
            c = max(logged + UNLOGGED_ALLOWANCE_H, wall_h or 0.0)
            rec.update(sacct_hours=None, counted_hours=c, source="fallback: unfinished session, granted wall time")
        else:
            rec.update(sacct_hours=None, counted_hours=wall_h if wall_h is not None else UNLOGGED_ALLOWANCE_H,
                       source="fallback: no log, granted wall time")
        jobs.append(rec)
    no_id_h = sum(s["hours"] + UNLOGGED_ALLOWANCE_H for s in no_id)
    total = sum(j["counted_hours"] for j in jobs) + no_id_h
    sacct_total = sum(j["sacct_hours"] for j in jobs if j["sacct_hours"] is not None)
    return {"mode": mode, "total": total, "logged_total": sum(s["hours"] for s in sess),
            "sacct_total": sacct_total if mode == MODE_SACCT else None, "jobs": jobs, "no_job_id_hours": no_id_h,
            "no_job_id_sessions": len(no_id), "excluded_job": excl, "sacct_error": err}


def reconcile(out_root: str | Path, B: float | None, ledger_hours: float | None = None, env: dict | None = None,
              sacct: str | None = None, trigger: str = "manual") -> dict[str, Any]:
    """Write `<out>/budget_reconciliation.json`: per job the logged, sacct and counted hours and their source; totals;
    the jobs without a sacct row; whether the sacct total exceeds B; the ledger's recorded hours (if given) and the
    difference; and the ledger command for the sacct total. Report only."""
    acc = accounting(out_root, env=env, sacct=sacct)
    ids = [j["job_id"] for j in acc["jobs"]]
    rec: dict[str, Any] = {
        "study": "NGC4666", "t": time.time(), "trigger": trigger, "mode": acc["mode"], "B_gpu_hours": B,
        "counted_total": acc["total"], "sacct_total": acc["sacct_total"], "logged_total": acc["logged_total"],
        "no_job_id_hours": acc["no_job_id_hours"], "sacct_error": acc["sacct_error"],
        "jobs_without_sacct": [j["job_id"] for j in acc["jobs"] if j["source"] != "sacct"], "jobs": acc["jobs"],
        "counted_total_exceeds_B": (acc["total"] > B) if B is not None else None,
        "sacct_total_exceeds_B": (acc["sacct_total"] > B) if (B is not None and acc["sacct_total"] is not None)
        else None,
        "ledger_recorded_hours": ledger_hours,
        "ledger_minus_sacct": (ledger_hours - acc["sacct_total"])
        if (ledger_hours is not None and acc["sacct_total"] is not None) else None,
    }
    rec["ledger_flag"] = (abs(rec["ledger_minus_sacct"]) > LEDGER_DIFF_FLAG_H
                          if rec["ledger_minus_sacct"] is not None else None)
    rec["ledger_command"] = (f"python ledger/ledger.py actual NGC4666 {acc['sacct_total']:.3f} --jobs {','.join(ids)} "
                             "--note sacct") if acc["sacct_total"] is not None else None
    root = Path(out_root)
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (RECONCILIATION + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True, default=str))
    os.replace(tmp, root / RECONCILIATION)
    return rec
