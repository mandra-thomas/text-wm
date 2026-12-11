"""SI2: submit the stage-2 workers once the stage-1 gate has passed (run by a CPU job; SI2 design, section 8).

    python scripts/research/SI2_release.py R

The ICE cap of 50 submitted jobs may be full, so every submission is retried every 5 minutes. Never submits twice: a
marker file per worker, and, before each attempt, a look for a job of that name in squeue (which also catches a
submission that succeeded although sbatch reported an error). If the queue cannot be read, nothing is submitted.
Stops, with exit code 1 and a FAILED file, when the retries run out or the last allowed submission time has passed.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

LAST_SUBMIT = dt.datetime(2026, 12, 15, 12, 0, tzinfo=ZoneInfo("America/New_York"))
TRIES, WAIT = 60, 300
LIMIT = "4:20:00"
MAX_HOURS = 5.2          # gives up, loudly, before the job's own 6-hour limit


def worker_cmd(root: Path, part: int) -> list:
    return ["sbatch", "--parsable", "--export=ALL", "-A", "coc", "-q", "coc-ice", "-p", "ice-gpu", "--gres=gpu:1",
            "--constraint=gpu-l40s|gpu-a100|gpu-h100|gpu-h200", "--nice=300", "--deadline=2026-12-16T16:20:00",
            "-t", LIMIT, "-J", f"SI2-B{part}", "-o", f"{root}/logs/B{part}_%j.out", "pace/research/SI2_job.sbatch"]


def clean_env(root: Path, part: int) -> dict:
    """This job's environment without Slurm's own variables, which would otherwise leak into the new job."""
    e = {k: v for k, v in os.environ.items() if k == "SLURM_CONF" or not k.startswith(("SLURM_", "SBATCH_"))}
    return {**e, "STAGE": "blocks", "PART": str(part), "R": str(root)}


def sh(cmd, **kw):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)
    except Exception as e:  # noqa: BLE001
        return subprocess.CompletedProcess(cmd, 99, "", repr(e))


def write(p: Path, d: dict) -> None:
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(d))
    t.replace(p)


def submit_one(root: Path, part: int, log, run=sh) -> bool:
    marker = root / "gates" / f"submitted_B{part}.json"
    if marker.exists():
        return True
    name = f"SI2-B{part}"
    q = run(["squeue", "-h", "-u", os.environ.get("USER", "gmat3"), "-n", name, "-o", "%i"])
    if q.returncode != 0:
        log(f"{name}: queue not readable ({q.stderr.strip()[:200]}); not submitting")
        return False
    if q.stdout.strip():
        write(marker, {"job": q.stdout.split()[0], "how": "found in the queue"})
        log(f"{name}: already in the queue as {q.stdout.split()[0]}")
        return True
    r = run(worker_cmd(root, part), env=clean_env(root, part))
    jid = r.stdout.strip().split(";")[0]
    if r.returncode == 0 and jid.isdigit():
        write(marker, {"job": jid, "how": "sbatch", "time": time.strftime("%FT%T")})
        log(f"{name}: submitted as {jid}")
        return True
    log(f"{name}: sbatch failed rc={r.returncode} {r.stdout.strip()[:100]} {r.stderr.strip()[:200]}")
    return False


def release(root: Path, run=sh, sleep=time.sleep, now=None, tries=TRIES) -> int:
    now = now or (lambda: dt.datetime.now(dt.timezone.utc))
    logf = root / "logs" / "release.log"

    def log(msg):
        print(msg, flush=True)
        with open(logf, "a") as f:
            f.write(f"{time.strftime('%FT%T')} {msg}\n")
    gate = root / "gates" / "stage1_gate.json"
    t0 = time.monotonic()
    if not gate.exists() or json.load(open(gate)).get("pass") is not True:
        log("stage-1 gate missing or not passed: nothing submitted")
        return 2
    for i in range(tries):
        if now() > LAST_SUBMIT or time.monotonic() - t0 > MAX_HOURS * 3600:
            log("past the last allowed submission time, or out of time")
            break
        if all([submit_one(root, p, log, run) for p in (0, 1)]):
            return 0
        sleep(WAIT)
    (root / "gates" / "RELEASE_FAILED").write_text(time.strftime("%FT%T"))
    log("RELEASE FAILED: a stage-2 worker was not submitted")
    return 1


if __name__ == "__main__":
    sys.exit(release(Path(sys.argv[1])))
