"""NGC4666 scoring jobs (design EXP2, sections 4, 6 and 7): smoke, core and bracket.

One job scores one model. Items are scored game by game; every item's rows are appended and flushed in one write
(per-item checkpoint), and a resumed job skips completed items. Every row carries the environment fingerprint, the
item hash and the SHA-256 of the scored messages. G0's prompt checks (task-line-only differences, balanced order,
forbidden strings, candidate and answer tokens) run over every item of the job before the first score; any problem
stops the job before scoring.

Budget (section 7; revision 4): the job refuses to start, and stops between items, once the study's GPU-hours reach B.
The study's hours are scheduler-accounted (sacct elapsed x allocated GPUs, the ledger's basis) for every other job of
the study, with conservative fallbacks where sacct has no row, plus this job's own time since NGC_T0
(wf.research.ngc.budget; clarification 28). Without a scheduler (no sacct, no SLURM_JOB_ID, no Slurm job id under the
output root) the job logs are summed. A stop decision taken while sacct is unavailable (conservative fallback counts) is
not terminal: the job writes status "budget_unverified" ("budget check pending (sacct unavailable)", exit 7) and the
chain stops without markers until sacct answers (clarification 30). A job that ends before scoring (refused by a
check, by G5, by the lock or by the budget) appends a refusal record (budget.record_refusal) inside Slurm, so the
fallback charges it its time to refusal. A core or bracket job that runs over 1.5 times its projection is stopped
once (status "overrun_stop"); after the log inspection the same command resumes it (no second overrun stop; B stays
a hard cap; implementation clarification 21).

Order and concurrency (review M1): the jobs are submitted one at a time by wf.research.ngc.chain. A job holds the
lock `active.json` in the output root while it runs, so two jobs of the study never score at once (exit 6 if another
holds it). A background thread refreshes the lock's heartbeat every minute from acquisition to release, model loading
and G0 included, and the job refreshes it again before every scoring unit; a lock whose heartbeat is older than 30
minutes belongs to a dead job and is taken over. Before every scoring unit (and before G0) the job checks that the lock
is still its own; if it is not (another job took it over), it stops at once without writing a status (log event
"stop", reason "lock_lost"; exit 6), so at most one job scores at any time (review C1). With NGC_T0 and NGC_TIME_MIN set by the job script, the
job stops cleanly before its wall time (status "time_stop", exit 5) and the chain resubmits it.

Rescore (design section 6, G2 end point; review M2): `--rescore` writes `<job>_<model>_r1/`, once per model.

  python -m wf.research.ngc.runner --job smoke --model qwen3-8b --params A1.json --out <root>
  python -m wf.research.ngc.runner --job core --model qwen3-8b --params A1.json --a2 A2.json --out <root>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from . import builder as B
from .params import (ALL_CONDITIONS, BRACKET, CORE, JOB_OVERRUN_FACTOR, LOAD_HOURS_PER_JOB, MODELS, READOUTS,
                     SMOKE_G5_ITEMS, SMOKE_ITEMS, SMOKE_SUCCESSES, STUDY, SUCCESS_CONDITION, Params, SmokeRecord,
                     load_params, load_smoke_record, n_items, sequences)

JOBS = ("smoke", "core", "bracket")
ROWS = "scores.jsonl"
LOG = "job_log.jsonl"
STATUS = "status.json"
EXIT_G0, EXIT_BUDGET, EXIT_OVERRUN, EXIT_TIME, EXIT_LOCK = 2, 3, 4, 5, 6
EXIT_BUDGET_UNVERIFIED = 7  # a budget stop decided on fallback counts only (sacct unavailable): not terminal
BUDGET_UNVERIFIED = "budget_unverified"
BUDGET_UNVERIFIED_LABEL = "budget check pending (sacct unavailable)"
# clean-stop margin before the wall time: min(STOP_MARGIN_MAX_S, STOP_MARGIN_FRACTION x wall time)
STOP_MARGIN_MAX_S, STOP_MARGIN_FRACTION = 600.0, 0.1
# A step is terminal when nothing more will be scored in it: complete, stopped at the cap, not run for want of budget
# ("not run (budget)"), not run for want of cluster access ("not run (access)", marked by the operator; clarification
# 30), or G0 failed (the whole run stops). "budget_unverified" is NOT terminal (clarification 30).
TERMINAL = ("complete", "budget_cap", "not_run_budget", "not_run_access", "g0_failed")
# smoke_summary: terminal smoke statuses that are neither complete nor a G0 failure (confirm F1)
SMOKE_STOP_REASONS = {"budget_cap": "smoke stopped at the budget cap (sacct-confirmed): not a G0 failure",
                      "not_run_budget": "smoke not run (budget, sacct-confirmed): not a G0 failure",
                      "not_run_access": "smoke not run (access, clarification 30): not a G0 failure"}
LOCK = "active.json"
LOCK_STALE_S = 30 * 60
HEARTBEAT_S = 5 * 60
LOCK_THREAD_S = 60.0  # background heartbeat interval (review C1)
RESCORE_SUFFIX = "_r1"


# ---------------- small helpers ----------------

def messages_sha256(msgs: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(msgs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def item_hash(t: dict) -> str:
    from wf.runs import _item_hash

    return _item_hash(t)


def _h(prefix: str, tid: str) -> str:
    return hashlib.sha256(f"{prefix}|{tid}".encode()).hexdigest()


def job_dir(out_root: Path, job: str, model: str, rescore: bool = False) -> Path:
    return Path(out_root) / f"{job}_{model}{RESCORE_SUFFIX if rescore else ''}"


def rescore_record(out_root: Path, model: str) -> Path:
    return Path(out_root) / f"rescore_{model}.json"


def is_rescored(out_root: Path, model: str) -> bool:
    return rescore_record(out_root, model).exists()


def step_state(out_root: Path, job: str, model: str, rescore: bool = False) -> str:
    p = job_dir(Path(out_root), job, model, rescore) / STATUS
    return json.loads(p.read_text())["status"] if p.exists() else "missing"


def write_status(out_root: Path, job: str, model: str, status: str, rescore: bool = False, **kw: Any) -> None:
    d = job_dir(Path(out_root), job, model, rescore)
    d.mkdir(parents=True, exist_ok=True)
    _status(d, status, **kw)


# ---------------- the study lock (review M1) ----------------

def acquire_lock(out_root: Path, info: dict, now: float) -> str | None:
    """Create the lock (O_EXCL). A lock whose heartbeat is older than LOCK_STALE_S is taken over (a killed job).
    Returns None on success, otherwise the reason for refusing."""
    p = Path(out_root) / LOCK
    for _ in range(2):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                cur = json.loads(p.read_text())
            except (OSError, ValueError):
                cur = {"t_heartbeat": 0.0}
            if now - float(cur.get("t_heartbeat", 0.0)) <= LOCK_STALE_S:
                return f"another NGC4666 job holds {p}: {cur}"
            info = {**info, "took_over_stale_lock": cur}
            p.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w") as fh:
            json.dump({**info, "t_heartbeat": now}, fh, sort_keys=True)
        return None
    return f"could not take the lock {p}"


_HB_MUTEX = threading.Lock()  # the background thread and the scoring loop refresh the same file


def heartbeat_lock(out_root: Path, session: str, now: float) -> bool:
    """Refresh the lock's heartbeat if this session holds it. Returns whether it does (review C1): False when the lock
    is missing, unreadable after three tries, or held by another session (taken over), and then it writes nothing."""
    p = Path(out_root) / LOCK
    with _HB_MUTEX:
        cur = None
        for i in range(3):
            try:
                cur = json.loads(p.read_text())
                break
            except FileNotFoundError:
                return False
            except (OSError, ValueError):  # a half-written file (another job creating its lock) or a file-system hiccup
                time.sleep(0.2 * (i + 1))
        if cur is None or cur.get("session") != session:
            return False
        tmp = p.with_name(f".{LOCK}.{socket.gethostname()}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps({**cur, "t_heartbeat": now}, sort_keys=True))
        os.replace(tmp, p)
        return True


class LockKeeper:
    """Refreshes the lock every LOCK_THREAD_S seconds in a daemon thread while the job holds it, so a slow model load or
    a long G0 never lets the heartbeat age past LOCK_STALE_S (review C1). It stops refreshing, and sets `lost`, as soon
    as the lock is no longer this session's."""

    def __init__(self, out_root: Path, session: str, clock: Callable[[], float], interval: float | None = None):
        self.out_root, self.session, self.clock = Path(out_root), session, clock
        self.interval = LOCK_THREAD_S if interval is None else interval
        self.lost = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="ngc4666-lock-heartbeat", daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                if not heartbeat_lock(self.out_root, self.session, self.clock()):
                    self.lost.set()
                    return
            except OSError:
                pass  # transient; the scoring loop checks ownership itself before every unit

    def owns(self) -> bool:
        """Refresh now and report ownership (the check before every scoring unit)."""
        if self.lost.is_set():
            return False
        if not heartbeat_lock(self.out_root, self.session, self.clock()):
            self.lost.set()
        return not self.lost.is_set()

    def __enter__(self) -> "LockKeeper":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=10)


def release_lock(out_root: Path, session: str) -> None:
    p = Path(out_root) / LOCK
    try:
        if json.loads(p.read_text()).get("session") == session:
            p.unlink()
    except (OSError, ValueError):
        pass


def lock_holder(out_root: Path, now: float) -> dict | None:
    """The live lock's content, or None (no lock or a stale one)."""
    p = Path(out_root) / LOCK
    try:
        cur = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return cur if now - float(cur.get("t_heartbeat", 0.0)) <= LOCK_STALE_S else None


def game_order(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda t: (t["game_id"], t["id"]))


# ---------------- smoke selection (implementation clarification 6) ----------------

def smoke_cell(t: dict) -> str:
    return f"{'step0' if B.step0(t) else 'later'}|{B.verb(t)}"


def allocate(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of `total` over the cells, at least 1 per non-empty cell."""
    n = sum(counts.values())
    cells = sorted(c for c in counts if counts[c] > 0)
    if total < len(cells) or total > n:
        raise ValueError(f"cannot allocate {total} over {len(cells)} non-empty cells of {n} items")
    quota = {c: total * counts[c] / n for c in cells}
    out = {c: max(1, math.floor(quota[c])) for c in cells}
    frac = {c: quota[c] - math.floor(quota[c]) for c in cells}
    while sum(out.values()) < total:  # largest fractional part first, ties by cell name
        c = max((c for c in cells if out[c] < counts[c]), key=lambda c: (frac[c] - (out[c] - math.floor(quota[c])),
                                                                         c))
        out[c] += 1
    while sum(out.values()) > total:  # forced minimum of 1 overshot: take from the cells most above their quota
        c = max((c for c in cells if out[c] > 1), key=lambda c: (out[c] - quota[c], c))
        out[c] -= 1
    return out


def smoke_selection(sample: list[dict], successes: list[dict]) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    for t in sample:
        by[smoke_cell(t)].append(t)
    alloc = allocate({c: len(v) for c, v in by.items()}, SMOKE_ITEMS)
    items = []
    for c in sorted(alloc):
        items += sorted(by[c], key=lambda t: _h("NGC4666-smoke", t["id"]))[: alloc[c]]
    succ = sorted(successes, key=lambda t: _h("NGC4666-smoke-succ", t["id"]))[:SMOKE_SUCCESSES]
    g5 = sorted(items, key=lambda t: _h("NGC4666-g5", t["id"]))[:SMOKE_G5_ITEMS]
    return {"items": game_order(items), "successes": game_order(succ), "g5": game_order(g5), "allocation": alloc}


# ---------------- what a job scores ----------------

def job_units(job: str, failures: list[dict], successes: list[dict], cached_g5: bool) -> list[dict]:
    """[{item, set, conds, routine}] in scoring order (game by game)."""
    if job == "core":
        return ([{"t": t, "set": "failure", "conds": CORE, "routine": None} for t in game_order(failures)]
                + [{"t": t, "set": "success", "conds": (SUCCESS_CONDITION,), "routine": None}
                   for t in game_order(successes)])
    if job == "bracket":
        return [{"t": t, "set": "failure", "conds": BRACKET, "routine": None} for t in game_order(failures)]
    if job == "smoke":
        sel = smoke_selection(failures, successes)
        units = ([{"t": t, "set": "failure", "conds": ALL_CONDITIONS, "routine": "plain"} for t in sel["items"]]
                 + [{"t": t, "set": "success", "conds": (SUCCESS_CONDITION,), "routine": "plain"}
                    for t in sel["successes"]])
        if cached_g5:
            units += [{"t": t, "set": "failure", "conds": ALL_CONDITIONS, "routine": "cached"} for t in sel["g5"]]
        return units
    raise ValueError(job)


def unit_key(u: dict) -> str:
    return f"{u['t']['id']}|{u['set']}|{u['routine'] or '-'}"


def unit_prompts(u: dict) -> dict:
    t = u["t"]
    if u["set"] == "success":
        return {(SUCCESS_CONDITION, r): B.success_messages(t, r) for r in READOUTS}
    return B.item_prompts(t, u["conds"], B.control_object(t))


def g0_job_problems(units: list[dict], scorer: Any) -> list[str]:
    """G0 prompt checks over every item of the job, before any score (section 6)."""
    probs: list[str] = []
    try:
        scorer.answer_ids()
    except ValueError as e:
        probs.append(str(e))
    seen = set()
    for u in units:
        t = u["t"]
        try:
            scorer.candidate_ids(t["candidates"]["o_plus"], t["candidates"]["o_minus"])
        except ValueError as e:
            probs.append(f"{t['id']}: {e}")
        if (t["id"], u["set"]) in seen:
            continue
        seen.add((t["id"], u["set"]))
        prompts = unit_prompts(u)
        if u["set"] == "failure":
            probs += B.g0_prompt_problems(t, prompts, scorer.spec.forbidden_in_prompt)
        for (c, r), m in prompts.items():  # rendered text: forbidden strings must not come from the template either
            if scorer.spec.forbidden_in_prompt:
                text = scorer.render_text(m)
                probs += [f"{t['id']}: rendered {c}/{r} contains {s!r}" for s in scorer.spec.forbidden_in_prompt
                          if s in text]
    return probs


# ---------------- checkpoint and budget ----------------

def read_rows(path: Path) -> list[dict]:
    """Rows of a scores file; a torn final line (a write cut by the wall time) is ignored."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def completed_units(path: Path) -> set[str]:
    """A unit is complete when all its rows were written (one write per unit, `unit_rows` on every row)."""
    n: dict[str, int] = defaultdict(int)
    want: dict[str, int] = {}
    for r in read_rows(path):
        n[r["unit"]] += 1
        want[r["unit"]] = r["unit_rows"]
    return {k for k, v in n.items() if v == want[k]}


def compact(path: Path) -> None:
    """Rewrite the scores file keeping only complete units (drops a torn tail before appending)."""
    if not path.exists():
        return
    done = completed_units(path)
    keep = [r for r in read_rows(path) if r["unit"] in done]
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in keep))
    os.replace(tmp, path)


def log_event(d: Path, t: float | None = None, **ev: Any) -> None:
    with open(d / LOG, "a") as fh:
        fh.write(json.dumps({"t": time.time() if t is None else t, **ev}, sort_keys=True) + "\n")


def session_hours(d: Path) -> tuple[float, list[dict]]:
    """GPU-hours of one job directory: each session from its start event (the job script's start time, NGC_T0) to
    its last event (loaded, heartbeat, end, stop) or row, whichever is later (review m1)."""
    events = read_rows(d / LOG)
    last: dict[str, float] = defaultdict(float)
    for r in read_rows(d / ROWS):
        last[r["session"]] = max(last[r["session"]], r["t_done"])
    for e in events:
        if e.get("session") is not None:
            last[e["session"]] = max(last[e["session"]], e["t"])
    h = 0.0
    for e in events:
        if e.get("event") == "start":
            h += max(0.0, last.get(e["session"], e["t"]) - e["t"]) / 3600
    return h, events


def study_hours(out_root: Path, exclude_job: str | None = None) -> float:
    """The study's GPU-hours so far (wf.research.ngc.budget.accounting: sacct authoritative, conservative fallbacks;
    the job logs alone when no scheduler is present). `exclude_job`: the calling job's own Slurm id."""
    from .budget import accounting

    return accounting(out_root, exclude_job=exclude_job)["total"]


def verify_g5(out_root: Path, model: str, params: Params, a2: SmokeRecord) -> str:
    """Section 12 item 2 as decided (revision 4; clarification 27): the routine of a core or bracket job (rescore
    included). Plain unless the cached routine is offered AND this model's smoke passed G5. Before any cached full-run
    job, G5 is recomputed from the smoke rows on disk (`<out>/smoke_<model>/scores.jsonl`); the job is refused if the
    smoke record's g5_pass disagrees with the recomputation (either way), so the record alone never grants caching."""
    if not params.cached_offered():
        return "plain"
    from .gates import g5_cached

    rows = read_rows(job_dir(Path(out_root), "smoke", model) / ROWS)
    g5 = g5_cached(rows) if rows else {"pass": False, "reason": "no smoke rows on disk"}
    claimed = a2.g5_pass.get(model, False) is True
    if claimed != bool(g5["pass"]):
        raise SystemExit(f"G5 check refused the job: the smoke record says g5_pass={claimed} for {model}, the smoke "
                         f"rows under {out_root} give pass={g5['pass']} ({g5.get('reason', 'recomputed')})")
    return a2.routine(model, params)


def deadline_from_env(env: dict | None = None) -> tuple[float | None, float | None]:
    """(t0, deadline) from the job script: NGC_T0 (epoch seconds at job start) and NGC_TIME_MIN (the job's wall
    time); the deadline leaves min(600 s, 10% of the wall time) to stop cleanly."""
    env = os.environ if env is None else env
    t0 = float(env["NGC_T0"]) if env.get("NGC_T0") else None
    if t0 is None or not env.get("NGC_TIME_MIN"):
        return t0, None
    wall = float(env["NGC_TIME_MIN"]) * 60
    return t0, t0 + wall - min(STOP_MARGIN_MAX_S, STOP_MARGIN_FRACTION * wall)


# ---------------- the job ----------------

def resolve_items(job: str, params: Params, a2: SmokeRecord | None, failures: list[dict] | None,
                  successes: list[dict] | None) -> tuple[list[dict], list[dict], str]:
    if failures is not None:
        return failures, successes or [], "injected"
    primary, succ = B.load_population()
    ids = set(B.frozen_ids())
    sample = [t for t in primary if t["id"] in ids]
    if len(sample) != len(ids):
        raise SystemExit(f"population lacks {len(ids) - len(sample)} frozen items")
    if job == "smoke":
        return sample, succ, "frozen_sample"
    items = params.ladder()[a2.tier][1]
    return (sample if items == "sample" else primary), succ, ("frozen_sample" if items == "sample" else "all")


def check_job_allowed(job: str, model: str, params: Params, a2: SmokeRecord | None, out_root: Path | None = None,
                      rescore: bool = False) -> None:
    if job == "smoke":
        if rescore:
            raise SystemExit("a smoke job is never rescored")
        if model not in params.candidate_models():
            raise SystemExit(f"{model} is not a candidate model under M4={params.M4}")
        return
    if a2 is None:
        raise SystemExit("core and bracket jobs need addendum A2")
    models, _, conds = params.ladder()[a2.tier]
    if model not in models:
        raise SystemExit(f"{model} is not in tier {a2.tier}")
    if job == "bracket" and conds != "bracket":
        raise SystemExit(f"tier {a2.tier} has no bracket conditions")
    if out_root is None:
        return
    main_steps = [("core", m) for m in models] + ([("bracket", m) for m in models] if conds == "bracket" else [])
    if job == "bracket" and not rescore:  # review m3: no bracket job before every core job is terminal
        open_ = [m for m in models if step_state(out_root, "core", m) not in TERMINAL]
        if open_:
            raise SystemExit(f"bracket job refused: core jobs not finished for {open_} (section 7 order)")
    if rescore:
        open_ = [f"{j}_{m}" for j, m in main_steps if step_state(out_root, j, m) not in TERMINAL]
        if open_:
            raise SystemExit(f"rescore refused while main steps are not finished: {open_}")
        if not is_rescored(out_root, model):
            raise SystemExit(f"rescore of {model} needs its record {rescore_record(out_root, model).name} "
                             "(written by the chain's rescore phase with the deviation reference)")
        if job == "bracket" and step_state(out_root, "core", model, True) not in TERMINAL:
            raise SystemExit(f"rescore bracket job refused: core_{model}{RESCORE_SUFFIX} is not finished")


def projection_hours(job: str, model: str, params: Params, a2: SmokeRecord) -> float:
    items = params.ladder()[a2.tier][1]
    return sequences(job, items) * a2.pace_s[model] / 3600 + LOAD_HOURS_PER_JOB


def run_job(job: str, model: str, params: Params, out_root: str | Path, a2: SmokeRecord | None = None,
            scorer_factory: Callable[[], Any] | None = None, failures: list[dict] | None = None,
            successes: list[dict] | None = None, clock: Callable[[], float] = time.time,
            t0: float | None = None, deadline: float | None = None, rescore: bool = False) -> dict:
    """One session of one job. `t0`: the job script's start time (NGC_T0; counted from there); `deadline`: stop
    cleanly (time_stop) before the wall time; `rescore`: score into `<job>_<model>_r1/`."""
    if job not in JOBS:
        raise ValueError(job)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    from .budget import record_refusal

    try:
        check_job_allowed(job, model, params, a2, out_root, rescore)
    except SystemExit as e:
        record_refusal(out_root, "check_job_allowed", str(e))
        raise
    try:
        routine = "plain" if job == "smoke" else verify_g5(out_root, model, params, a2)  # before the lock and model
    except SystemExit as e:
        record_refusal(out_root, "verify_g5", str(e))
        raise
    session = f"{socket.gethostname()}:{os.getpid()}:{clock():.3f}"
    why = acquire_lock(out_root, {"session": session, "job": job, "model": model, "rescore": rescore,
                                  "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname()},
                       clock())
    if why:
        print(f"refused: {why}", file=sys.stderr)
        record_refusal(out_root, "lock", why)
        return {"status": "lock_refused", "exit": EXIT_LOCK}
    try:
        with LockKeeper(out_root, session, clock) as keeper:
            return _run_locked(job, model, params, out_root, a2, scorer_factory, failures, successes, clock, t0,
                               deadline, rescore, session, keeper, routine)
    finally:
        release_lock(out_root, session)


def _lock_lost(d: Path, clock: Callable[[], float], session: str) -> dict:
    """Another job took the lock over: stop before the next unit. No status is written (the step may be the other
    job's now); the job log records the stop, and its hours still count against B."""
    log_event(d, t=clock(), event="stop", session=session, reason="lock_lost")
    print("stopped: the study lock was taken over by another NGC4666 job", file=sys.stderr)
    return {"status": "lock_lost", "exit": EXIT_LOCK}


def _run_locked(job, model, params, out_root, a2, scorer_factory, failures, successes, clock, t0, deadline, rescore,
                session, keeper, routine) -> dict:
    from .budget import MODE_FALLBACK, accounting, record_refusal

    d = job_dir(out_root, job, model, rescore)
    d.mkdir(parents=True, exist_ok=True)
    own = os.environ.get("SLURM_JOB_ID")
    acc = accounting(out_root, exclude_job=own)  # own job: its current session counted from NGC_T0 below
    spent = acc["total"]
    if spent >= params.B_gpu_hours:
        if acc["mode"] == MODE_FALLBACK:  # clarification 30: not budget exhaustion until sacct confirms it
            return _unverified(d, out_root, "start", spent, acc)
        _status(d, "budget_cap", spent=spent, budget_mode=acc["mode"])
        record_refusal(out_root, "budget_start", f"budget_cap: spent {spent:.4f} >= B")
        return {"status": "budget_cap", "exit": EXIT_BUDGET}
    if rescore and job == "core" and not (d / LOG).exists():
        # review M2: a rescore starts only if the remaining budget covers the model's whole rescore projection
        need = projection_hours("core", model, params, a2) + (
            projection_hours("bracket", model, params, a2) if params.ladder()[a2.tier][2] == "bracket" else 0.0)
        if params.B_gpu_hours - spent < need:
            if acc["mode"] == MODE_FALLBACK:
                return _unverified(d, out_root, "rescore_projection", spent, acc, projection=need)
            _status(d, "not_run_budget", spent=spent, projection=need,
                    reason="remaining budget below the rescore projection (section 7): model not assessable")
            record_refusal(out_root, "budget_rescore", f"not_run_budget: remaining below projection {need:.4f}")
            return {"status": "not_run_budget", "exit": EXIT_BUDGET}
    prior_job_h = session_hours(d)[0]
    t_start = clock() if t0 is None else float(t0)
    log_event(d, t=t_start, event="start", session=session, host=socket.gethostname(),
              slurm_job_id=os.environ.get("SLURM_JOB_ID"), job=job, model=model, rescore=rescore,
              t_runner=clock(), deadline=deadline)
    log_event(d, t=clock(), event="budget", session=session, mode=acc["mode"], spent=spent,
              sacct_error=acc["sacct_error"], excluded_job=acc["excluded_job"])

    fails, succ, source = resolve_items(job, params, a2, failures, successes)
    units = job_units(job, fails, succ, cached_g5=(job == "smoke" and params.cached_offered()))
    if job != "smoke":
        for u in units:
            u["routine"] = routine
    scorer = scorer_factory() if scorer_factory else _load_scorer(model)
    log_event(d, t=clock(), event="loaded", session=session)
    if job == "smoke" and any(u["routine"] == "cached" for u in units):
        # deviation D1: a model whose key-value cache cannot be cut back (hybrid linear-attention layers) cannot run
        # the cached routine; its G5 items are not scored cached, so G5 has no cached rows, fails, and the model uses
        # plain passes (section 6 G5). Models whose cache can be cut back keep exactly the frozen smoke units.
        why = getattr(scorer, "cached_routine_problem", lambda: None)()
        if why:
            units = [u for u in units if u["routine"] != "cached"]
            log_event(d, t=clock(), event="cached_routine_unavailable", session=session, reason=why)
    if not keeper.owns():
        return _lock_lost(d, clock, session)
    probs = g0_job_problems(units, scorer)
    if probs:
        (d / "g0_problems.json").write_text(json.dumps(probs[:1000], indent=1))
        log_event(d, t=clock(), event="stop", session=session, reason="G0")
        _status(d, "g0_failed", n_problems=len(probs))
        return {"status": "g0_failed", "exit": EXIT_G0, "problems": probs}

    rows_path = d / ROWS
    compact(rows_path)
    done = completed_units(rows_path)
    proj = projection_hours(job, model, params, a2) if a2 else None
    overrun_used = any(e.get("event") == "stop" and e.get("reason") == "overrun" for e in read_rows(d / LOG))
    meta_extra = {"study": STUDY, "job": job, "model": model, "item_source": source, "session": session}
    n_new = 0
    last_hb = clock()
    for u in units:
        k = unit_key(u)
        if k in done:
            continue
        now = clock()
        if not keeper.owns():  # review C1: never score a unit without holding the lock
            return _lock_lost(d, clock, session)
        if now - last_hb >= HEARTBEAT_S:
            log_event(d, t=now, event="heartbeat", session=session)
            last_hb = now
        if deadline is not None and now >= deadline:
            log_event(d, t=now, event="stop", session=session, reason="time")
            _status(d, "time_stop", new_units=n_new)
            return {"status": "time_stop", "exit": EXIT_TIME}
        elapsed = (clock() - t_start) / 3600
        job_h = prior_job_h + elapsed
        if spent + elapsed >= params.B_gpu_hours and acc["mode"] == MODE_FALLBACK:
            # clarification 30: re-check with sacct (retried) before any stop decided on fallback counts
            acc = accounting(out_root, exclude_job=own, exclude_session=session)
            log_event(d, t=clock(), event="budget", session=session, mode=acc["mode"], spent=acc["total"],
                      sacct_error=acc["sacct_error"], excluded_job=acc["excluded_job"], recheck=True)
            if acc["mode"] == MODE_FALLBACK:
                log_event(d, t=clock(), event="stop", session=session, reason=BUDGET_UNVERIFIED)
                return _unverified(d, out_root, "in_loop", acc["total"] + elapsed, acc, logged=True)
            spent = acc["total"]
        if spent + elapsed >= params.B_gpu_hours:
            log_event(d, t=clock(), event="stop", session=session, reason="budget")
            _status(d, "budget_cap", spent=spent + elapsed, budget_mode=acc["mode"])
            return {"status": "budget_cap", "exit": EXIT_BUDGET}
        if proj is not None and not overrun_used and job_h > JOB_OVERRUN_FACTOR * proj:
            log_event(d, t=clock(), event="stop", session=session, reason="overrun", hours=job_h, projection=proj)
            _status(d, "overrun_stop", hours=job_h, projection=proj)
            return {"status": "overrun_stop", "exit": EXIT_OVERRUN}
        t = u["t"]
        prompts = unit_prompts(u)
        scores = scorer.score_item(prompts, t["candidates"]["o_plus"], t["candidates"]["o_minus"], u["routine"])
        fp = scorer.fingerprint(u["routine"])
        t_done = clock()
        ih = item_hash(t)
        rows = []
        for (c, r), sc in sorted(scores.items()):
            rows.append({**meta_extra, "id": t["id"], "game_id": t["game_id"], "item_hash": ih, "set": u["set"],
                         "cond": c, "readout": r, "unit": k, "unit_rows": len(scores),
                         "prompt_sha256": messages_sha256(prompts[(c, r)]), "fingerprint": fp, "t_done": t_done,
                         **sc})
        with open(rows_path, "a") as fh:
            fh.write("".join(json.dumps(x, sort_keys=True) + "\n" for x in rows))
            fh.flush()
            os.fsync(fh.fileno())
        n_new += 1
    log_event(d, t=clock(), event="end", session=session)
    _status(d, "complete", units=len(units), new_units=n_new)
    return {"status": "complete", "exit": 0, "units": len(units), "new_units": n_new}


def _unverified(d: Path, out_root: Path, where: str, spent: float, acc: dict, logged: bool = False,
                **kw: Any) -> dict:
    """Clarification 30: the budget check reached B on fallback counts only (sacct unavailable after its retries).
    Non-terminal status; nothing more is scored; the chain stops without markers and `chain start` resumes once sacct
    answers (then a confirmed cap is terminal)."""
    from .budget import record_refusal

    _status(d, BUDGET_UNVERIFIED, label=BUDGET_UNVERIFIED_LABEL, where=where, spent=spent, budget_mode=acc["mode"],
            sacct_error=acc["sacct_error"], sacct_attempts=acc.get("sacct_attempts"), **kw)
    if not logged:  # no session of this job is logged: a refusal record bounds its fallback charge
        record_refusal(out_root, "budget_unverified", f"{where}: spent {spent:.4f} >= B on fallback counts")
    print(f"stopped: {BUDGET_UNVERIFIED_LABEL}: {acc['sacct_error']}", file=sys.stderr)
    return {"status": BUDGET_UNVERIFIED, "exit": EXIT_BUDGET_UNVERIFIED}


def _status(d: Path, status: str, **kw: Any) -> None:
    (d / STATUS).write_text(json.dumps({"status": status, "t": time.time(), **kw}, indent=1, sort_keys=True))


def _load_scorer(model: str):
    from .scorer import NGCScorer

    return NGCScorer(MODELS[model], dtype="bfloat16")


# ---------------- smoke summary (addendum A2 draft; prints no contrast) ----------------

def pace(rows: list[dict], routine: str) -> dict | None:
    """Mean pace (s per sequence): last minus first unit's write time over the sequences of all units after the
    first (implementation clarification 7); the median per-unit pace is reported beside it."""
    units: dict[str, dict] = {}
    for r in rows:
        if r["routine"] == routine:
            units[r["unit"]] = {"t": r["t_done"], "seq": r["item_sequences"], "sec": r["item_seconds"]}
    us = sorted(units.values(), key=lambda u: u["t"])
    if len(us) < 2:
        return None
    seq = sum(u["seq"] for u in us[1:])
    per = sorted(u["sec"] / u["seq"] for u in us[1:])
    mid = len(per) // 2
    med = per[mid] if len(per) % 2 else (per[mid - 1] + per[mid]) / 2
    return {"mean_s": (us[-1]["t"] - us[0]["t"]) / seq, "median_unit_s": med, "units": len(us), "sequences": seq}


def smoke_summary(out_root: str | Path, params: Params) -> dict:
    """Everything addendum A2 may contain: G0, median yes/no mass per condition, pace per model, G5, the tier and
    its projected cost. No contrast between conditions is computed."""
    from .gates import g5_cached
    from .params import G4

    from .budget import accounting

    out: dict[str, Any] = {"study": STUDY, "models": {}, "pace_s": {}, "g5_pass": {}}
    # pre-freeze confirm F1: G0 is read only from finished smoke steps. A step that is not terminal (budget check
    # pending, or no marker yet) is refused: a pending check is not a gate failure (clarification 30).
    sts = {m: step_state(out_root, "smoke", m) for m in params.candidate_models()}
    pending = {m: s for m, s in sts.items() if s not in TERMINAL}
    if pending:
        raise SystemExit(f"smoke summary refused: smoke step(s) not finished {pending} (a budget check pending or no "
                         "status yet is not a G0 failure); resolve them first (runbook section 2, exit 7)")
    stops = {m: SMOKE_STOP_REASONS[s] for m, s in sts.items() if s in SMOKE_STOP_REASONS}
    g0_failed = sorted(m for m, s in sts.items() if s == "g0_failed")
    acc = accounting(out_root, steps_prefix="smoke_")  # revision 4: sacct-accounted smoke hours where available
    for m in params.candidate_models():
        d = job_dir(Path(out_root), "smoke", m)
        st = json.loads((d / STATUS).read_text())
        rows = read_rows(d / ROWS)
        mass: dict[str, list[float]] = defaultdict(list)
        for r in rows:
            if r["readout"] == "yn" and r["set"] == "failure" and r["routine"] == "plain":
                mass[r["cond"]].append(r["mass"])
        med = {c: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
               for c, v in sorted(mass.items())}
        # review m2: the smoke "checks the readout masses" (section 7): conditions whose median yes/no mass would
        # fail G4's thresholds are flagged here for the owner. Report only: G4 at the analysis decides.
        ref = med.get("swapped")
        flags = {c: [w for w, bad in (("median below %.2f" % G4["mass_median_min"], x < G4["mass_median_min"]),
                                      ("more than %.2f from the swapped-task median" % G4["mass_drift_max"],
                                       ref is None or abs(x - ref) > G4["mass_drift_max"])) if bad]
                 for c, x in med.items()}
        flags = {c: v for c, v in flags.items() if v}
        g5 = g5_cached(rows) if params.cached_offered() else None
        use_cached = bool(g5 and g5["pass"])
        p = pace(rows, "cached" if use_cached else "plain")
        out["models"][m] = {"status": st["status"], "median_yn_mass": med, "yn_mass_flags_G4_thresholds": flags,
                            "g5": g5,
                            "pace_plain": pace(rows, "plain"), "pace_cached": pace(rows, "cached"),
                            "full_run_routine": "cached" if use_cached else "plain"}
        if p:
            out["pace_s"][m] = p["mean_s"]
        out["g5_pass"][m] = use_cached
    # True: every smoke complete. False: a smoke failed G0 (the run stops, whatever else happened). None: no G0
    # failure, but a smoke step was stopped for budget or access, so G0 was not assessed for it (not a G0 failure).
    out["g0_pass"] = False if g0_failed else (None if stops else True)
    out["g0_failed_models"] = g0_failed
    out["smoke_stops"] = stops
    g0 = out["g0_pass"] is True
    hours = acc["total"]
    out["smoke_gpu_hours"] = hours
    out["smoke_budget_mode"] = acc["mode"]
    if g0 and len(out["pace_s"]) == len(params.candidate_models()):
        from .params import choose_tier

        ch = choose_tier(params, out["pace_s"], hours)
        out["tier"] = ch["tier"]
        out["tier_costs"] = ch["costs"]
    else:
        out["tier"] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", choices=JOBS + ("smoke-summary",), required=True)
    ap.add_argument("--model", choices=sorted(MODELS))
    ap.add_argument("--params", default=os.environ.get("NGC_PARAMS"))
    ap.add_argument("--a2", default=os.environ.get("NGC_A2"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--rescore", action="store_true", help="score into <job>_<model>_r1/ (G2 rescore, once)")
    a = ap.parse_args(argv)
    params = load_params(a.params)
    if a.job == "smoke-summary":
        print(json.dumps(smoke_summary(a.out, params), indent=1, sort_keys=True))
        return 0
    if not a.model:
        ap.error("--model is required")
    a2 = load_smoke_record(a.a2, params) if a.job != "smoke" else None
    t0, deadline = deadline_from_env()
    res = run_job(a.job, a.model, params, a.out, a2=a2, t0=t0, deadline=deadline, rescore=a.rescore)
    print(json.dumps({k: v for k, v in res.items() if k != "problems"}, sort_keys=True))
    return int(res["exit"])


if __name__ == "__main__":
    sys.exit(main())
