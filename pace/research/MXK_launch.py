#!/usr/bin/env python3
"""MXK launcher: starts the one GPU job only when it can delay no other job of the account (MXK_design.md, section 9).
Every 10 minutes it reads job states and markers (never a score) and writes MXK/STATUS.txt. First line:
  ALL DONE      scored (or stopped by the stage 2 gate) and analysed
  IN PROGRESS   queued, running, or waiting for the no-delay rule
  NOT RUN       final: not run, or not run to the end, with the reason
Rule: no GPU job of the account is pending, or (time left of running GPU jobs + limits of all pending ones, held ones included
+ own limit) is at most 1,920 GPU-minutes. `decide` and the environment stripping are the caretaker's. Limits are never shortened.
  MXK_launch.py            loop;  --once  one pass;  --dry  submit nothing"""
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
CAP_MIN, MAIN, ANALYSE = 1920, "PAS-MXK-main", "PAS-MXK-analyse"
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
    """([(name, state, GPUs, time left, limit)], history name -> [(id, state, exit code)]), or None if Slurm did not answer."""
    u = os.environ.get("USER") or "gmat3"
    q = sh(["squeue", "-h", "-r", "-u", u, "-O", "Name:100|,State:30|,TimeLeft:30|,TimeLimit:30|,tres-alloc:300|"])
    a = sh(["sacct", "-X", "-n", "-P", "-u", u, "-S", "2026-12-15", "-o", "JobID,JobName%60,State,ExitCode"])
    if q.returncode or a.returncode:
        return None
    act = []
    for r in q.stdout.splitlines():
        p = [x.strip() for x in r.split("|")]
        if len(p) < 5:
            log(f"unreadable squeue line: {r[:200]}")
            return None
        g = re.search(r"gres/gpu=(\d+)", p[4])
        act.append((p[0], p[1], int(g.group(1)) if g else 0, minutes(p[2]), minutes(p[3])))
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
    ran = [r for r in runs if not r[1].startswith("CANCELLED")]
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


def submit(*args):
    log(f"{'WOULD SUBMIT' if DRY else 'submit'} {' '.join(args)}")
    if DRY:
        return None
    r = sh(["bash", f"{CODE}/pace/research/MXK_submit.sh", *args])
    log(f"   rc={r.returncode} {r.stdout.strip()[-600:]}")
    return None if r.returncode == 0 else "the submit helper refused: " + " ".join(r.stdout.split())[-200:] + " (tried again every 10 minutes)"


def step(act, hist, models, done, analysed, own):
    """(first line, other lines, command or None) from the states alone. `analysed`: None, "full" or "final"."""
    names, t = {j[0]: j[1] for j in act}, now()
    left = [m for m in models if m not in done]
    L = [f"{m}: {'finished' if m in done else 'not finished'}" for m in models]
    runs, late = hist.get(MAIN, []), t + dt.timedelta(minutes=own) + MARGIN > DEADLINE
    if analysed == "full" or (analysed and not left):
        return "ALL DONE", L, None
    if MAIN in names:
        return f"IN PROGRESS: {MAIN} is {names[MAIN].lower()}", L, None
    if ANALYSE in names:
        return f"IN PROGRESS: {ANALYSE} is {names[ANALYSE].lower()}", L, None

    def why():
        if runs and any(not r[1].startswith("CANCELLED") and r[1] != "DEADLINE" for r in runs):
            return f"NOT RUN to the end: {len(done)} of {len(models)} models finished; last job {runs[-1][1]} {runs[-1][2]}"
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
    if late or d.startswith(("already resumed", "failed twice", "its last job reached")):
        note = [] if d == "submit" else [f"NEEDS ATTENTION  {MAIN}: {d}"]
        L.extend(note)
        return analysis("no further scoring possible, analysis of the finished models to be submitted", "analyse", "final") if done else (why(), L, None)
    if d != "submit":
        return f"IN PROGRESS: stopped, {d}", L + [f"NEEDS ATTENTION  {MAIN}: {d}"], None
    ok, s = no_delay(act, own)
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
    an = None
    for p in glob.glob(f"{X}/runs/analysis_*/SHA256SUMS"):      # written last
        with open(os.path.join(os.path.dirname(p), "metrics.json")) as f:
            an = "full" if not json.load(f)["final"] or an == "full" else "final"
    if an == "full" and len(done) < len(models):
        an = None                                               # made by hand before the end
    r = sh(["bash", f"{CODE}/pace/research/MXK_submit.sh", "limit"])      # 1:30:00, less for a resume
    own = minutes((r.stdout.split() or [""])[-1])
    if own == float("inf"):      # both runs used, or the helper failed: `step` then submits no GPU job
        log(f"limit: {r.stdout.strip()[-300:]}")
        own = 90
        if len([x for x in j[1].get(MAIN, []) if not x[1].startswith("CANCELLED")]) < 2:
            raise RuntimeError("the submit helper gave no limit: " + r.stdout.strip()[-200:])
    head, lines, cmd = step(*j, models, done, an, own)
    if cmd:
        bad = submit(*cmd)
        if bad:
            lines = lines + [f"NEEDS ATTENTION  {bad}"]
    log(head)
    write_status(head, lines)
    return head.startswith(("ALL DONE", "NOT RUN"))


def main():
    os.makedirs(X, exist_ok=True)
    end = time.time() + 17.7 * 3600
    while time.time() < end:
        try:
            if tick() or "--once" in sys.argv:
                return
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
