#!/usr/bin/env python3
"""MXK launcher: starts the one GPU job only when it can delay no other job of the account (MXK_design.md, section 9).
Every 10 minutes it reads job states and markers (never a score) and writes MXK/STATUS.txt. First line:
  ALL DONE      scored (or stopped by the stage 2 gate) and analysed
  IN PROGRESS   queued, running, or waiting for the no-delay rule
  NOT RUN       final: not run, or not run to the end, with the reason
Rule: no GPU job of the account is pending, or (time left of running GPU jobs + limits of all pending ones, held ones included
+ own limit) is at most 1,920 GPU-minutes. `decide` and the environment stripping are the caretaker's. Limits are never shortened.
While the GPU job is pending the rule is checked on every pass: the job is held when it no longer holds and released when it does again
(only a hold set here is released: MXK/held_by_launcher has the job id). The job checks once more before it loads anything (--check-start)
and leaves with exit code 75 if the rule does not hold; that is no run and no resume, at most 6 times. Only jobs named PAS-MXK-* are
ever submitted, held or released; nothing is cancelled. At most 45 jobs of the account are listed after a submission (limit 50).
  MXK_launch.py            loop;  --once  one pass;  --dry  submit, hold and release nothing;  --check-start  exit 0 or 75"""
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import time
import traceback

X = os.environ.get("MXK_BASE", "/storage/ice1/2/1/gmat3/research/MXK")
CODE = os.environ.get("MXK_CODE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEADLINE = dt.datetime(2026, 12, 16, 21, 0)
MARGIN = dt.timedelta(minutes=6)
CAP_MIN, MAIN, ANALYSE, PROVISIONAL, LAUNCH = 1920, "PAS-MXK-main", "PAS-MXK-analyse", "PAS-MXK-provisional", "PAS-MXK-launch"
WAIT, WAIT_CAP, SLOTS = "75:0", 6, 45                   # exit code of a deferred start; how often; jobs listed at most
GLITCH = {"TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}
DRY = "--dry" in sys.argv


def now():
    return dt.datetime.now()


def log(s):
    print(f"{now():%F %T} {s}", flush=True)


def sh(cmd, timeout=300):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "SBATCH", "TMPDIR"))}
    return subprocess.run(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)


def minutes(s):
    """Slurm time ([D-]HH:MM:SS or MM:SS) in minutes; anything else counts as more than the cap (never as 0)."""
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", s.strip())
    if not m:
        return float("inf")
    d, h, mi, se = (int(x or 0) for x in m.groups())
    return d * 1440 + h * 60 + mi + se / 60


def jobs():
    """([(name, state, GPUs, time left, limit, job id, reason)], history name -> [(id, state, exit code)]), or None if Slurm did not answer."""
    u = os.environ.get("USER") or "gmat3"
    q = sh(["squeue", "-h", "-r", "-u", u, "-O", "Name:100|,State:30|,TimeLeft:30|,TimeLimit:30|,tres-alloc:300|,JobID:30|,Reason:100|"])
    a = sh(["sacct", "-X", "-n", "-P", "-u", u, "-S", "2026-12-15", "-o", "JobID,JobName%60,State,ExitCode"])
    if q.returncode or a.returncode:
        return None
    act = []
    for r in q.stdout.splitlines():
        p = [x.strip() for x in r.split("|")]
        if len(p) < 7:
            log(f"unreadable squeue line: {r[:200]}")
            return None
        g = re.search(r"gres/gpu=(\d+)", p[4])
        act.append((p[0], p[1], int(g.group(1)) if g else 0, minutes(p[2]), minutes(p[3]), p[5], p[6]))
    hist = {}
    for r in a.stdout.splitlines():
        p = r.split("|")
        if len(p) == 4 and p[0].isdigit():
            hist.setdefault(p[1], []).append((int(p[0]), p[2].split()[0], p[3]))
    for v in hist.values():
        v.sort()
    return act, hist


def no_delay(act, own):
    """(allowed, explanation). Every job that is not pending counts with its time left, every pending one with its limit."""
    pend = [j for j in act if j[2] and j[1] == "PENDING"]
    if not pend:
        return True, "no GPU job of the account is pending"
    total = sum(j[2] * (j[4] if j[1] == "PENDING" else j[3]) for j in act if j[2]) + own
    s = f"{len(pend)} GPU jobs pending; running, pending and own minutes {total:.0f} of {CAP_MIN}"
    return total <= CAP_MIN, s


def decide(runs, cap):
    """The caretaker's rule: 'submit' or a reason to leave an inactive, unfinished stage to a person."""
    ran = [r for r in runs if not r[1].startswith("CANCELLED") and r[2] != WAIT]
    if sum(r[2] == WAIT for r in runs) >= WAIT_CAP:
        return f"deferred {WAIT_CAP} times at its start"
    if runs and runs[-1][1].startswith("CANCELLED"):
        return "its last job was cancelled by hand"
    if runs and runs[-1][1] == "DEADLINE":
        return "its last job reached the deadline"
    if len(ran) > cap:
        return f"already resumed {cap} times"
    bad = [r for r in ran if not (r[1] in GLITCH or r[2] == "3:0")]
    if len(bad) > 1:
        return f"failed twice ({bad[-1][1]} {bad[-1][2]}); read the log"
    return "submit"


def control(verb, job):
    """Hold or release our own pending GPU job. The marker is written before a hold and removed after a release, so a job held here can
    always be released; a job held by a person is left alone."""
    log(f"{'WOULD ' if DRY else ''}scontrol {verb} {job}")
    if DRY:
        return None
    if verb == "hold":
        with open(f"{X}/held_by_launcher", "w") as f:
            f.write(job)
    r = sh(["scontrol", verb, job])
    log(f"   rc={r.returncode} {r.stdout.strip()[-300:]}")
    if r.returncode == 0 and verb == "release":
        os.remove(f"{X}/held_by_launcher")
    return None if r.returncode == 0 else f"scontrol {verb} {job} failed: {' '.join(r.stdout.split())[-200:]} (tried again every 10 minutes)"


def check_start():
    """In the GPU job, before anything is loaded: 0 if it still delays no other job, else 75. No answer from Slurm counts as no."""
    for k in range(3):
        try:
            j = jobs()
        except Exception as e:                                  # squeue hanging is no answer either
            log(f"check at start: {type(e).__name__}")
            j = None
        if j is not None:
            ok, s = no_delay([x for x in j[0] if x[0] != MAIN], float(os.environ["MXK_LIMIT_S"]) / 60)
            log(f"check at start: {'ok' if ok else 'deferred'} ({s})")
            return 0 if ok else 75
        time.sleep(20 if k < 2 else 0)
    log("check at start: Slurm did not answer; deferred")
    return 75


def submit(*args):
    log(f"{'WOULD SUBMIT' if DRY else 'submit'} {' '.join(args)}")
    if DRY:
        return None
    r = sh(["bash", f"{CODE}/pace/research/MXK_submit.sh", *args])
    log(f"   rc={r.returncode} {r.stdout.strip()[-600:]}")
    return None if r.returncode == 0 else "the submit helper refused: " + " ".join(r.stdout.split())[-200:] + " (tried again every 10 minutes)"


def step(act, hist, models, done, analysed, own, covered=(), ours=None):
    """(first line, other lines, command or None), a submission only if enough submit slots stay free."""
    h, L, c = _step(act, hist, models, done, analysed, own, covered, ours)
    if c and c[0] not in ("hold", "release") and len(act) >= SLOTS:
        return f"IN PROGRESS: waiting for a free submit slot ({len(act)} jobs listed; wanted: {' '.join(c)})", L, None
    return h, L, c


def _step(act, hist, models, done, analysed, own, covered, ours):
    """From the states alone. `analysed`: None, "full" or "final" (the one final analysis); `covered`: models in a provisional analysis;
    `ours`: id of the job this launcher holds."""
    names, t = {j[0]: j[1] for j in act}, now()
    left = [m for m in models if m not in done]
    L = [f"{m}: {'finished' if m in done else 'not finished'}" for m in models]
    runs, late = hist.get(MAIN, []), t + dt.timedelta(minutes=own) + MARGIN > DEADLINE
    if analysed == "full" or (analysed and not left):
        return "ALL DONE", L, None
    if names.get(MAIN) == "PENDING":
        job, reason = next((j[5], j[6]) for j in act if j[0] == MAIN)
        ok, s = no_delay([j for j in act if j[0] != MAIN], own)
        if "held" in reason.lower():
            if job != ours:
                return f"IN PROGRESS: {MAIN} is held by hand", L + [f"NEEDS ATTENTION  {MAIN} {job} was not held by the launcher and is left alone"], None
            return f"IN PROGRESS: {MAIN} is {'released' if ok else 'held: it could delay another job'} ({s})", L, ("release", job) if ok else None
        return f"IN PROGRESS: {MAIN} is pending{'' if ok else ', now held: it could delay another job'} ({s})", L, None if ok else ("hold", job)
    if MAIN in names:
        return f"IN PROGRESS: {MAIN} is {names[MAIN].lower()}", L, None
    for a in (ANALYSE, PROVISIONAL):
        if a in names:
            return f"IN PROGRESS: {a} is {names[a].lower()}", L, None

    def why():
        if any(not r[1].startswith("CANCELLED") and r[1] != "DEADLINE" and r[2] != WAIT for r in runs):
            return f"NOT RUN to the end: {len(done)} of {len(models)} models finished; last job {runs[-1][1]} {runs[-1][2]}"
        n = sum(r[2] == WAIT for r in runs)
        if n:
            return f"NOT RUN: the GPU job started {n} times and left each time because it could have delayed another job"
        return ("NOT RUN: the GPU job was submitted but did not run before the deadline" if runs else
                "NOT RUN: the no-delay rule did not hold before the last sensible start")
    if analysed == "final":
        return why() + "; the finished models are analysed", L, None
    an, no_an_time = decide(hist.get(ANALYSE, []), 1), t + dt.timedelta(minutes=30) + MARGIN > DEADLINE

    def analysis(head, *args):
        if an == "submit" and not no_an_time:
            return f"IN PROGRESS: {head}", L, args
        bad = f"NEEDS ATTENTION  the analysis was not made ({an if an != 'submit' else 'no time left'}); it can be run on any computer from the copied scores"
        return (why() if left else f"IN PROGRESS: scoring finished, {'no ' if no_an_time else ''}analysis pending"), L + [bad], None
    if not left:
        return analysis("all models finished, analysis to be submitted", "analyse")
    d = decide(runs, 1)
    if late or d.startswith(("already resumed", "failed twice", "its last job reached", "deferred")):
        note = [] if d == "submit" else [f"NEEDS ATTENTION  {MAIN}: {d}"]
        L.extend(note)
        return analysis("no further scoring possible, analysis of the finished models to be submitted", "analyse", "final") if done else (why(), L, None)
    # finished models that no analysis shows yet (the job died before its own): read them now, provisionally, unless scoring can go on
    prov = ("provisional",) if set(done) - set(covered) and decide(hist.get(PROVISIONAL, []), 1) == "submit" and not no_an_time else None
    if d != "submit":
        return f"IN PROGRESS: stopped, {d}", L + [f"NEEDS ATTENTION  {MAIN}: {d}"], prov
    ok, s = no_delay(act, own)
    if not ok and prov:
        return f"IN PROGRESS: waiting ({s}); provisional analysis of the finished models to be submitted", L, prov
    return (f"IN PROGRESS: {'submitting' if ok else 'waiting, the no-delay rule does not hold'} ({s})", L, ("main",) if ok else None)


def write_status(head, lines):
    with open(f"{X}/STATUS.tmp", "w") as f:
        f.write(f"{head}  (checked {now():%F %T} ICE time; last job end {DEADLINE:%d %b %H:%M})\n" + "\n".join(lines) + "\n")
    os.replace(f"{X}/STATUS.tmp", f"{X}/STATUS.txt")


def tick():
    """One pass; True when nothing is left to do."""
    j = jobs()
    if j is None:
        log("Slurm did not answer; nothing done this time")
        return False
    with open(f"{CODE}/notes/research/MXK_eligibility.json") as f:
        models = json.load(f)["run_order"]
    done = [m for m in models if os.path.exists(f"{X}/runs/scores/{m}/DONE.json")]
    an, covered, ours = None, set(), None
    if os.path.exists(f"{X}/runs/analysis_final/SHA256SUMS"):      # the folder appears by a rename, complete
        with open(f"{X}/runs/analysis_final/metrics.json") as f:
            an = "full" if json.load(f)["complete"] else "final"
    for p in glob.glob(f"{X}/runs/provisional_*/metrics.json"):
        with open(p) as f:
            covered |= {m for m, r in json.load(f)["models"].items() if r["status"] != "unfinished"}
    if os.path.exists(f"{X}/held_by_launcher"):
        with open(f"{X}/held_by_launcher") as f:
            ours = f.read().strip()
    r = sh(["bash", f"{CODE}/pace/research/MXK_submit.sh", "limit"])      # 1:30:00, less for a resume
    own = minutes((r.stdout.split() or [""])[-1])
    if own == float("inf"):      # both runs used, or the helper failed: `step` then submits no GPU job
        log(f"limit: {r.stdout.strip()[-300:]}")
        own = 90
        if len([x for x in j[1].get(MAIN, []) if not x[1].startswith("CANCELLED") and x[2] != WAIT]) < 2:
            raise RuntimeError("the submit helper gave no limit: " + r.stdout.strip()[-200:])
    head, lines, cmd = step(*j, models, done, an, own, covered, ours)
    if cmd:
        bad = control(*cmd) if cmd[0] in ("hold", "release") else submit(*cmd)
        if bad:
            lines = lines + [f"NEEDS ATTENTION  {bad}"]
    log(head)
    write_status(head, lines)
    return head.startswith(("ALL DONE", "NOT RUN"))


def successor():
    """In the last hour of a launcher: queue the next one (it waits for this one to end), if a slot is free. Tried on every pass."""
    j = jobs()
    if j is None or now() > DEADLINE - dt.timedelta(minutes=30) or sum(x[0] == LAUNCH for x in j[0]) > 1:
        return
    if len(j[0]) >= SLOTS:
        log(f"no slot for a successor ({len(j[0])} jobs listed)")
        return
    log(f"{'WOULD QUEUE' if DRY else 'queue'} the successor")
    if not DRY:
        r = sh(["sbatch", "--parsable", "--export=ALL", f"{CODE}/pace/research/MXK_launch.sbatch"])
        log(f"   rc={r.returncode} {r.stdout.strip()[-300:]}")


def main():
    if "--check-start" in sys.argv:
        sys.exit(check_start())
    os.makedirs(X, exist_ok=True)
    end = time.time() + 17.7 * 3600
    while time.time() < end:
        try:
            if tick() or "--once" in sys.argv:
                return
            if time.time() > end - 3600:
                successor()
        except Exception as e:      # noqa: BLE001 - reported, tried again
            traceback.print_exc()
            write_status("IN PROGRESS: launcher error", [f"NEEDS ATTENTION  launcher error: {type(e).__name__} {e}"])
            if "--once" in sys.argv:
                return
        if now() > DEADLINE + dt.timedelta(minutes=15):
            write_status("NOT RUN to the end: the deadline passed", ["NEEDS ATTENTION  see the launcher log"])
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
