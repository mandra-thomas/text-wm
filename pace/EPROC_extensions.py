"""Conditional EPROC development operations. Scientific modules are frozen."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import pwd
import re
import signal
import subprocess
import sys
import tempfile
import time

from pace import EPROC_control as ctrl
from wf.evidence_processing import analysis, report, run
from wf.evidence_processing.stimuli import PANEL_COUNTS, canonical_hash, families

BASE = "699661396fa07de8f20fdad78dc37e49e33f17de"
PANELS = ("c", "explicit", "d_check", "d")
MODES = ("benchmark", "baseline", "precision", "analysis")
INFRA = {"TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL"}
MAX_TRIES = 3
SITE_MINUTES = 960
MAX_HOURS = len(run.MODEL_TAGS) * len(PANELS) * 3 * MAX_TRIES * SITE_MINUTES // 60


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output(args, **kwargs):
    return subprocess.check_output(args, text=True, timeout=120, **kwargs).strip()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def config(path):
    c = ctrl.load(path)
    for key in ("code", "root", "work", "serve", "analysis_serve", "cache"):
        p = Path(c[key])
        require(p.is_absolute() and p.is_dir() and not p.is_symlink(), "invalid directory " + key)
        c[key] = p
    code = c["code"]
    require(path.is_absolute() and code == c["work"] / "code" and c["root"] != c["work"] and
            Path(__file__).resolve() == code / "pace/EPROC_extensions.py", "invalid deployment")
    hours = c["reservation_gpu_hours"]
    require(type(hours) in (float, int) and math.isfinite(hours) and hours >= MAX_HOURS,
            "missing coordinator reservation")
    require(re.fullmatch(r"[a-f0-9]{40}", c["commit"]) and
            re.fullmatch(r"research-EPROC-[A-Za-z0-9_.-]+", c["tag"]), "invalid deployment pin")

    def git(*args):
        return output(["git", "-C", str(code), *args])

    require(git("rev-parse", "HEAD") == git("rev-parse", c["tag"] + "^{commit}") == c["commit"],
            "unreviewed execution revision")
    require(not git("status", "--porcelain", "--untracked-files=no") and
            not os.path.lexists(code / "pace/pace.env"), "checkout or environment override changed")
    package = "wf/evidence_processing"
    require(not git("diff", "--name-only", BASE, "HEAD", "--", package,
                    "wf/research/ds/models.py", "wf/research/natcons", "pace/_common.sh",
                    "pace/EPROC_control.py", "notes/research/evidence_processing_2026-12-23/DESIGN.md"),
            "frozen pilot dependencies differ")
    tracked = set(git("ls-tree", "-r", "--name-only", BASE, "--", package).splitlines())
    present = {str(p.relative_to(code)) for p in (code / package).rglob("*")
               if p.is_file() and "__pycache__" not in p.parts}
    require(present == tracked, "unexpected experiment package files")
    extras = git("ls-files", "--others", "--", "wf", "pace").splitlines()
    require(not any(x.endswith((".py", ".so", ".pth")) for x in extras), "untracked import override")
    for key in ("serve", "analysis_serve"):
        require(os.access(c[key] / "bin/python", os.X_OK), "missing Python environment")
    c["path"] = path
    c["digest"] = ctrl.digest(ctrl.read(path))
    ctrl.publish(c["work"] / "deployment.json", {"commit": c["commit"], "config_sha256": c["digest"]})
    return c


def performance(inputs, ops):
    """Use measured invocation overhead including outer scoring and paired validation."""
    data = {}
    for mode, names in ctrl.MODES.items():
        passes = [inputs[k]["done"] for k in names]
        cards = {p["gpu"] for p in passes}
        require(len(cards) == 1, "base GPU changed within mode")
        calls = [r for r in ops[mode]["invocations"] if r["command"] in names]
        require([r["command"] for r in calls] == list(names) and all(r["returncode"] == 0 for r in calls),
                "invalid measured invocations")
        prep = max(max(0, ctrl._seconds(r["seconds"]) - p["load_seconds"] -
                       sum(v["seconds"] for v in p["timings"][p["n_skipped"]:]))
                   for r, p in zip(calls, passes, strict=True))
        data[mode] = {"gpu": cards.pop(), "outer_overhead_seconds": prep,
                      "weight_seconds": ctrl._seconds(ops[mode]["weight_seconds"], zero=True),
                      "load_seconds": max(ctrl._seconds(p["load_seconds"]) for p in passes),
                      "max_family_seconds": max(ctrl._seconds(t["seconds"]) for p in passes for t in p["timings"]),
                      "operation_sha256": canonical_hash(ops[mode])}
    return data


def project(perf, stage, benchmark=None):
    ratio = PANEL_COUNTS[stage] / PANEL_COUNTS["ab"]
    b, q = perf["baseline"], perf["precision"]
    base = b["max_family_seconds"] * ratio
    b_overhead = b["outer_overhead_seconds"] * max(1., ratio)
    q_overhead = q["outer_overhead_seconds"] * max(1., ratio)
    if benchmark is None:
        raw = {"benchmark": b["weight_seconds"] + b["load_seconds"] + base + b_overhead}
    else:
        require(benchmark["gpu"] == b["gpu"], "benchmark hardware changed")
        family = max(base, ctrl._seconds(benchmark["family_seconds"]) +
                     ctrl._seconds(benchmark["checkpoint_seconds"], zero=True))
        overhead = max(b_overhead, benchmark["invocation_seconds"] - benchmark["load_seconds"]
                       - benchmark["family_seconds"])
        setup = max(0., benchmark["total_seconds"] - benchmark["invocation_seconds"]
                    - benchmark["weight_seconds"])
        raw = {"baseline": setup + max(b["weight_seconds"], benchmark["weight_seconds"]) +
               2 * max(b["load_seconds"], benchmark["load_seconds"]) + 50 * family + 2 * overhead,
               "precision": setup + q["weight_seconds"] + q["load_seconds"] + max(q_overhead, overhead) +
               2 * q["max_family_seconds"] * ratio * (family / base)}
    plan = {mode: {"raw_seconds": t, "minutes": max(15, math.ceil((1.3 * ctrl._seconds(t) + 600) / 60))}
            for mode, t in raw.items()}
    return {"stage": stage, "measured_base": perf, "benchmark": benchmark, "requests": plan,
            "within_site_limit": all(x["minutes"] <= SITE_MINUTES for x in plan.values())}


def readiness(root, model, stage):
    """Validate a published result before using its gate in another decision."""
    done_file = root / "operations" / model / stage / "DONE.json"
    if not os.path.lexists(done_file):
        return None
    done = ctrl.load(done_file)
    inputs, ops = ctrl.receipts(root, model, stage)
    folder = root / "analysis" / model / stage
    raw, gate, seal = ctrl.sealed_report(folder, model, stage, inputs)
    require(report._verified_seal(folder, stage) == seal and
            ctrl.read(root / "scores" / model / stage / "gates.json") == raw, "gate or report changed")
    require(set(inputs) == set(run.PASSES) and gate["model"] == model and gate["stage"] == stage
            and type(gate["pass"]) is bool, "incomplete or mismatched result")
    for name in ("repeat", "precision"):
        require(gate[name + "_status"] in ("pass", "fail") and
                (not gate["pass"] or gate[name + "_status"] == "pass"), "missing measured admission")
    expected = {"model": model, "stage": stage, "report_sha256": seal, "gate_sha256": ctrl.digest(raw),
                "technical_gate_pass": gate["pass"], "status": "qualified" if gate["pass"] else "failed_gate"}
    if stage == "smoke" and gate["pass"]:
        plan = ctrl.schedule(inputs, ops)
        require(ctrl.load(done_file.parent / "SCHEDULE.json") == plan, "smoke timing changed")
        if not plan["within_limit"]:
            expected["status"] = "pending_scheduler_limit"
        require(ctrl.load(done_file.parent / "launchgate.json") ==
                {"pass": plan["within_limit"], **expected}, "smoke launch gate drift")
    require(done == expected, "completion does not match sealed report")
    row = {"gate": gate, "done": done}
    if stage == "dev":
        metrics = ctrl.load(folder / "metrics.json")
        s = metrics["saturated"]["50"]
        flags = analysis.triggers(s, gate["pass"])
        require(flags == metrics["trigger_details"] and
                gate["triggers"] == {"c": flags["prior_candidate"],
                                     "d_check": flags["copy_check_candidate_after_prior_decision"]} and
                all(type(v) is bool for v in gate["triggers"].values()), "development trigger drift")
        row["trigger_audit"] = {
            "flags": flags, "margin": analysis.MARGIN,
            "zero_gap_absolute": s["L:0"]["AB"]["combined"]["absolute"],
            "interaction_by_report": {str(k): {key: s[f"D:{k}"]["AB"]["combined"][key]
                                               for key in ("mean", "absolute")} for k in analysis.REPORTS},
            "neutral_strong_absolute_error": {str(k): s[f"D:{k}"]["N"]["combined"]["absolute_error"]
                                               for k in (-2, 2)}}
        row["performance"] = performance(inputs, ops)
    return row


def route(model, observed):
    """Earliest authorized panel, with separate terminal and pending reasons."""
    for stage in ("smoke", "dev"):
        if stage not in observed:
            return "waiting", stage, None
        if not observed[stage]["gate"]["pass"]:
            return "complete", stage + " failed admission", None
        if observed[stage]["done"]["status"] != "qualified":
            return "hold", stage + " schedule requires review", None
    flags = observed["dev"]["gate"]["triggers"]
    if flags["c"] and "c" not in observed:
        return "ready", "c", None
    if flags["c"] and observed["c"]["gate"]["pass"] and "explicit" not in observed:
        return "ready", "explicit", None
    prior = {s: observed[s]["done"]["gate_sha256"] for s in ("c", "explicit") if s in observed}
    require((flags["c"] and "c" in prior and
             ("explicit" in prior) == observed["c"]["gate"]["pass"]) or
            (not flags["c"] and not prior), "prior history contradicts trigger")
    if not prior:
        disposition, reason = "skipped", "Development did not trigger the assigned-prior panel."
    elif all(observed[s]["gate"]["pass"] for s in prior):
        disposition, reason = "ran", "Both prior presentations completed and passed."
    else:
        disposition, reason = "failed", "Failed admission for " + ", ".join(
            s for s in prior if not observed[s]["gate"]["pass"]) + "."
    record = {"model": model, "trigger": flags["c"], "disposition": disposition,
              "reason": reason, "gate_sha256": prior}
    if not flags["d_check"]:
        return "complete", "development did not trigger source comprehension", record
    if "d_check" not in observed:
        return "ready", "d_check", record
    if not observed["d_check"]["gate"]["pass"]:
        return "complete", "source comprehension failed admission", record
    if "d" not in observed:
        return "ready", "d", record
    return "complete", "sequence " + observed["d"]["done"]["status"], record


def decision_path(root, model, stage):
    return root / "decisions" / f"{model}_{stage}.json"


def admission(root, work, model):
    observed = {}
    while True:
        status, stage, prior = route(model, observed)
        if status in ("complete", "hold"):
            break
        result = readiness(root, model, stage)
        if result is None:
            break
        if stage in PANELS:
            require(ctrl.load(root / "scores" / model / stage / "primary/identity.json")["decision"]
                    == ctrl.load(decision_path(root, model, stage)), "completed panel authorization drift")
        observed[stage] = result
        ctrl.publish(work / model / (stage + "_assessment.json"), result)
    for other in set(PANELS) - observed.keys() - ({stage} if status == "ready" else set()):
        candidates = (root / "scores" / model / other, root / "operations" / model / other,
                      root / "analysis" / model / other, decision_path(root, model, other),
                      *(ctrl.op_path(root, model, other, m) for m in ctrl.MODES))
        require(not any(os.path.lexists(p) for p in candidates), "orphaned or out-of-order panel " + other)
    if prior is not None:
        ctrl.publish(work / model / "prior_disposition.json", prior)
    if status == "complete":
        ctrl.publish(work / model / "FINAL.json", {"model": model, "reason": stage,
                     "assessed": {s: v["done"] for s, v in observed.items()},
                     "excluded": [s for s in PANELS if s not in observed], "prior_disposition": prior})
    if status != "ready":
        return status, stage, None
    decision = {"model": model, "authorized": True, "stages": [stage],
                "gate_sha256": {s: observed[s]["done"]["gate_sha256"] for s in run.PREREQS[stage]},
                "report_sha256": {s: v["done"]["report_sha256"] for s, v in observed.items()}}
    if prior is not None:
        decision["prior_stage_decision"] = prior
    path = decision_path(root, model, stage)
    run._validate_decision(root / "scores", model, stage, decision, verify_units=True)
    ctrl.publish(path, decision)
    run._decision(root / "scores", model, stage, path)
    return status, stage, observed["dev"]["performance"]


def bench_path(root, model, stage):
    return root / "operations" / model / stage / "benchmark.json"


def first_checkpoint(root, model, stage):
    return root / "scores" / model / stage / "primary/families" / (families("dev")[0]["family_id"] + ".json")


def benchmark_record(root, model, stage, job, fetch, initial, total=None):
    """Recover only a complete, audited first unit from the planned clean stop."""
    first = first_checkpoint(root, model, stage)
    folder = first.parent.parent
    if initial:
        require(not os.path.lexists(folder / "done.json") and list(first.parent.glob("*.json")) == [first],
                "benchmark not restricted to first family")
    groups, summary = run.manifest(stage)
    settings = run._static(model, stage, "primary")
    identity = ctrl.load(folder / "identity.json")
    run._verify_identity(identity, settings, summary)
    require(identity["decision"] == ctrl.load(decision_path(root, model, stage)), "benchmark decision changed")
    run._compare_approved_path(root / "scores", model, stage, "primary", identity)
    unit = ctrl.load(first)
    run._check_unit(unit, groups[0], canonical_hash(identity))
    run.validate_projection_dtypes(unit["runtime"]["activation_dtypes"], "bfloat16")
    require(unit["runtime"]["logits_dtype"] in ("torch.bfloat16", "torch.float32"), "invalid logits dtype")
    attempts = []
    for path in (folder / "attempts").glob("*.json"):
        attempt = ctrl.load(path)
        if (attempt["status"], attempt["n_scored"], attempt["n_skipped"]) == ("clean_stop", 1, 0):
            attempts.append((path, attempt))
    require(len(attempts) == 1, "missing or ambiguous benchmark attempt")
    path, attempt = attempts[0]
    require(all(attempt[k] == v for k, v in settings.items()), "attempt identity mismatch")
    duration = ctrl._seconds(attempt["wall_seconds"])
    require(duration >= ctrl._seconds(attempt["load_seconds"]) + ctrl._seconds(unit["seconds"]),
            "benchmark timing conflict")
    mark = root / "operations/attempts" / f"{model}_{stage}_benchmark_{job}.tsv"
    journal = ctrl.journal(mark)
    require([v["command"] for v in journal] in (["partial"], ["weights", "partial"])
            and journal[-1]["returncode"] == 3 and journal[-1]["seconds"] >= duration,
            "missing clean-stop invocation")
    if len(journal) == 2:
        require(journal[0]["returncode"] == 0 and math.isclose(journal[0]["seconds"], fetch, rel_tol=1e-12), "weight timing conflict")
    else:
        require(fetch == 0, "unexpected weight timing")
    total = journal[-1]["seconds"] + fetch if total is None else ctrl._seconds(total)
    require(total + 1e-6 >= journal[-1]["seconds"] + fetch, "incomplete benchmark clock")
    return {"model": model, "stage": stage, "job_id": job, "total_seconds": total, "gpu": identity["metadata"]["gpu"],
            "family_seconds": unit["seconds"], "load_seconds": attempt["load_seconds"],
            "checkpoint_seconds": ctrl._seconds(attempt["checkpoint_seconds"], zero=True),
            "wall_seconds": duration, "peak_memory_bytes": ctrl._seconds(attempt["peak_memory_bytes"]),
            "invocation_seconds": journal[-1]["seconds"],
            "weight_seconds": ctrl._seconds(fetch, zero=True), "first_sha256": ctrl.digest(ctrl.read(first)),
            "identity_sha256": ctrl.digest(ctrl.read(folder / "identity.json")),
            "attempt_file": path.name, "attempt_sha256": ctrl.digest(ctrl.read(path)),
            "journal_sha256": ctrl.digest(ctrl.read(mark))}


def benchmark(root, model, stage, expected_gpu):
    first = first_checkpoint(root, model, stage)
    require(not os.path.lexists(first), "unresolved previous benchmark checkpoint")
    interrupted = False

    def stop(*_):
        nonlocal interrupted
        interrupted = True

    for sig in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(sig, stop)
    return run.execute(root / "scores", model, stage, "primary", "bfloat16", expected_gpu,
                       decision=decision_path(root, model, stage),
                       requested_stop=lambda: interrupted or first.exists())


def marker(root, model, stage, mode):
    if mode == "analysis":
        return root / "operations" / model / stage / "DONE.json"
    if mode == "benchmark":
        return bench_path(root, model, stage)
    return ctrl.op_path(root, model, stage, mode)


def validate_benchmark(root, model, stage):
    bench = ctrl.load(bench_path(root, model, stage))
    require(bench == benchmark_record(root, model, stage, bench["job_id"], bench["weight_seconds"], False, bench["total_seconds"]),
            "benchmark drift")
    return bench


def passthrough(root, model, stage, mode):
    op = ctrl.load(ctrl.op_path(root, model, stage, mode))
    path = root / "operations/attempts" / f"{model}_{stage}_{mode}_{op['job_id']}.json"
    passes = ctrl._passes(root, model, stage, mode)
    require(op["model"] == model and op["stage"] == stage and op["mode"] == mode and
            op["returncode"] == 0 and ctrl.read(path) == ctrl.read(ctrl.op_path(root, model, stage, mode))
            and ctrl.journal(path.with_suffix(".tsv")) == op["invocations"]
            and op["pass_sha256"] == ctrl._binding(passes), "operation receipt changed")
    if mode == "baseline":
        bench = ctrl.load(bench_path(root, model, stage))
        first = first_checkpoint(root, model, stage)
        done = passes["primary"]["done"]
        require(done["n_skipped"] >= 1 and done["hashes"]["families/" + first.name] == bench["first_sha256"],
                "timed family was not retained on resume")
    return op


def next_mode(root, model, stage, perf):
    target = root / "operations" / model / stage
    initial = project(perf, stage)
    ctrl.publish(target / "BENCHMARK_PLAN.json", initial)
    require(initial["within_site_limit"], "benchmark exceeds site limit")
    if not bench_path(root, model, stage).exists():
        require(not first_checkpoint(root, model, stage).exists(), "unresolved timing checkpoint")
        return "benchmark", initial["requests"]["benchmark"]["minutes"]
    bench = validate_benchmark(root, model, stage)
    plan = project(perf, stage, bench)
    ctrl.publish(target / "CONTINUATION_PLAN.json", plan)
    require(plan["within_site_limit"], "measured continuation or precision exceeds site limit")
    for mode in ctrl.MODES:
        if not marker(root, model, stage, mode).exists():
            return mode, plan["requests"][mode]["minutes"]
        passthrough(root, model, stage, mode)
    return "analysis", 120


def schedule_name(model, stage, mode):
    return f"EPX-{stage}-{mode}-{model}"


def requests(c, model, stage, mode, minutes):
    name = schedule_name(model, stage, mode)
    code, work = c["code"], c["work"]
    args = ["sbatch", "--parsable", "--job-name=" + name, "--account=coc", "--qos=coc-ice",
            "--chdir=" + str(code), "--export=ALL", "--time=" + str(minutes),
            "--output=" + str(work / "logs" / (name + "_%j.out")),
            "--error=" + str(work / "logs" / (name + "_%j.err"))]
    env = os.environ.copy()
    env.update(EPROC_CODE=str(code), EPROC_ROOT=str(c["root"]), EPROC_MODEL=model, EPROC_STAGE=stage,
               EPROC_CONFIG=str(c["path"]), EPROC_MODE=mode, EPROC_COMMIT=c["commit"],
               EPROC_CONFIG_HASH=c["digest"], EPROC_HF_CACHE=str(c["cache"]), PYTHONPATH=str(code),
               EPROC_SERVE_ENV=str(c["analysis_serve"] if mode == "analysis" else c["serve"]))
    if mode == "analysis":
        args += ["--partition=ice-cpu", "--mem=32G", str(code / "pace/EPROC_extension_analysis.sbatch")]
    else:
        gpu = ("H200" if mode == "precision" else "H100") if model == "gemma4-31b-it" else "L40S"
        env["EPROC_EXPECT_GPU"] = gpu
        args += ["--partition=coc-gpu,ice-gpu" if gpu == "L40S" else "--partition=ice-gpu",
                 "--constraint=gpu-" + gpu.lower(), "--exclude=atl1-1-03-004-21-0,atl1-1-03-004-23-0",
                 "--mem=" + {"H100": "128G", "H200": "192G", "L40S": "96G"}[gpu],
                 str(code / "pace/EPROC_extension_gpu.sbatch")]
    return args, env


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ledger(c, only_name=None):
    folder = c["work"] / "submissions"
    history = {}
    for p in sorted(folder.glob("*.json")):
        if only_name is not None and not p.name.startswith(only_name + "."):
            continue
        row = ctrl.load(p)
        model, stage, mode = row["model"], row["stage"], row["mode"]
        name = schedule_name(model, stage, mode)
        require(model in run.MODEL_TAGS and stage in PANELS and mode in MODES and row["name"] == name
                and row["deployment"] == c["digest"] and type(row["attempt"]) is int and
                row["attempt"] in range(1, MAX_TRIES + 1), "invalid reservation")
        if p.name == name + ".pending.json":
            raise ValueError("uncertain prior submission " + name)
        require(p.name == f"{name}.{row['attempt']}.json" and row["job"].isdigit()
                and row["job"] not in history, "invalid job ledger")
        require(row["attempt"] == 1 + sum(r["name"] == name for r in history.values()),
                "incomplete reservation history")
        history[row["job"]] = row
    return history


def scheduler():
    # Only retry read-only inventory queries. Never retry an ambiguous submission.
    for attempt in range(3):
        try:
            return scheduler_snapshot()
        except (OSError, subprocess.SubprocessError):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def scheduler_snapshot():
    user = pwd.getpwuid(os.getuid()).pw_name
    queue = output(["squeue", "-h", "-r", "-u", user, "-o", "%i|%j|%T"]).splitlines()
    active = {}
    for line in queue:
        job, name, state = line.strip().split("|")
        if name.startswith("EPX-"):
            active[job] = (name, state)
    rows = output(["sacct", "-X", "-n", "-P", "-u", user, "-S", "2026-12-23",
                   "-o", "JobIDRaw,JobName%100,State%64,ExitCode"])
    accounting = {}
    for line in rows.splitlines():
        job, name, state, rc = line.strip().split("|")
        if name.startswith("EPX-"):
            require(job not in accounting, "duplicate scheduler accounting " + job)
            accounting[job] = (name, state.split()[0], rc)
    return len(queue), active, accounting


def reconcile(c, model, history, active, accounting):
    """Every earlier allocation needs an identified terminal state or a live ID."""
    for records in (active, accounting):
        for job, info in records.items():
            if info[0].endswith("-" + model):
                require(job in history and history[job]["name"] == info[0], "unknown scheduler job " + job)
    live = []
    for job, row in history.items():
        if row["model"] != model:
            continue
        name = row["name"]
        if job in active:
            require(active[job][0] == name, "active job name drift")
            live.append(f"{name} {job} {active[job][1]}")
            continue
        require(job in accounting and accounting[job][0] == name, "unresolved scheduler ID " + job)
        _, state, rc = accounting[job]
        path = marker(c["root"], model, row["stage"], row["mode"])
        if state in ("RUNNING", "PENDING", "COMPLETING", "CONFIGURING", "REQUEUED"):
            live.append(f"{name} {job} {state}")
        elif state == "COMPLETED" and rc == "0:0":
            require(path.is_file() and not path.is_symlink(), "successful job lacks receipt " + job)
            if row["mode"] != "analysis":
                require(ctrl.load(path)["job_id"] == job, "operation receipt from another job")
        else:
            require(state in INFRA or (state == "FAILED" and rc == "3:0"),
                    f"non-retryable job {job} {state} {rc}")
            if path.exists() and row["mode"] != "analysis" and ctrl.load(path)["job_id"] == job:
                raise ValueError(f"terminal state contradicts receipt {job}")
    require(len(live) <= 1, "multiple active extension jobs")
    return live[0] if live else None


def submit(c, model, stage, mode, minutes):
    """Called under the exclusive supervisor lock. Leave ambiguous reservations intact."""
    require(stage in PANELS and mode in MODES and model in run.MODEL_TAGS and
            type(minutes) is int and 0 < minutes <= SITE_MINUTES, "invalid request")
    history = ledger(c)
    count, active, accounting = scheduler()
    live = reconcile(c, model, history, active, accounting)
    # Slurm can acknowledge a submission before either inventory contains it.
    # Protect the slots consumed by all such receipts across models.
    terminal = INFRA | {"COMPLETED", "FAILED", "CANCELLED", "OUT_OF_MEMORY", "DEADLINE", "REVOKED"}
    for job, row in history.items():
        record = accounting.get(job)
        if job not in active and (record is None or record[0] != row["name"] or record[1] not in terminal):
            count += 1
    if live or count >= 48:
        return live or f"waiting for shared scheduler capacity ({count} occupied)"
    name = schedule_name(model, stage, mode)
    prior = [r for r in history.values() if r["name"] == name]
    require(len(prior) < MAX_TRIES, "three attempts exhausted for " + name)
    require(not os.path.lexists(marker(c["root"], model, stage, mode)), "operation already complete")
    args, env = requests(c, model, stage, mode, minutes)
    folder = c["work"] / "submissions"
    pending = folder / (name + ".pending.json")
    attempt = 1 + len(prior)
    row = {"model": model, "stage": stage, "mode": mode, "attempt": attempt, "minutes": minutes,
           "name": name, "deployment": c["digest"], "args": args, "time": stamp()}
    with pending.open("x") as f:
        json.dump(row, f)
        f.flush()
        os.fsync(f.fileno())
    sync_dir(folder)
    job = output(args, env=env, cwd=c["code"]).split(";")[0]
    require(job.isdigit() and job not in history, "unresolved sbatch response")
    ctrl.publish(folder / f"{name}.{attempt}.json", {**row, "job": job})
    sync_dir(folder)
    # Retain the initial reservation alongside its permanent scheduler receipt.
    pending.rename(folder / f"{name}.{attempt}.accepted")
    sync_dir(folder)
    return f"submitted {name} {job} attempt {attempt}"


def worker_context(c):
    env = os.environ
    model, stage, mode, job = (env["EPROC_MODEL"], env["EPROC_STAGE"], env["EPROC_MODE"], env["SLURM_JOB_ID"])
    require(model in run.MODEL_TAGS and stage in PANELS and mode in MODES and job.isdigit()
            and c["digest"] == env["EPROC_CONFIG_HASH"] and c["commit"] == env["EPROC_COMMIT"]
            and str(c["root"]) == env["EPROC_ROOT"] and str(c["code"]) == env["EPROC_CODE"],
            "worker received inconsistent deployment")
    return model, stage, mode, job


def validate_job(c):
    model, stage, mode, job = worker_context(c)
    root, work = c["root"], c["work"]
    name = schedule_name(model, stage, mode)
    # A newly launched job can start while the submitting process is fsyncing.
    pending = work / "submissions" / (name + ".pending.json")
    for _ in range(10):
        if not pending.exists():
            break
        time.sleep(1)
    row = ledger(c, name)[job]
    require(row["name"] == name, "unrecorded job")
    args, env = requests(c, model, stage, mode, row["minutes"])
    require(row["args"] == args and all(os.environ.get(k) == env[k] for k in
            ("EPROC_SERVE_ENV", "EPROC_HF_CACHE") + (() if mode == "analysis" else ("EPROC_EXPECT_GPU",))),
            "worker environment drift")
    # Recheck the frozen decision and bound schedule without regenerating
    # every completed report. The scorer independently validates all units.
    decision = ctrl.load(decision_path(root, model, stage))
    require(decision["stages"] == [stage] and decision["model"] == model, "wrong stage decision")
    for prior, expected in decision["report_sha256"].items():
        require(report._verified_seal(root / "analysis" / model / prior, prior) == expected,
                "predecessor seal changed")
        require(ctrl.read(root / "analysis" / model / prior / "gates.json") ==
                ctrl.read(root / "scores" / model / prior / "gates.json"), "predecessor gate changed")
    if stage in ("d_check", "d"):
        require(decision["prior_stage_decision"] == ctrl.load(work / model / "prior_disposition.json"),
                "prior disposition changed")
    require(not os.path.lexists(marker(root, model, stage, mode)), "worker already complete")
    assessment = ctrl.load(work / model / "dev_assessment.json")
    require(assessment["done"]["report_sha256"] == decision["report_sha256"]["dev"], "stale assessment")
    perf = assessment["performance"]
    bench = None if mode == "benchmark" else validate_benchmark(root, model, stage)
    plan = project(perf, stage, bench)
    plan_file = "BENCHMARK_PLAN.json" if mode == "benchmark" else "CONTINUATION_PLAN.json"
    require(plan == ctrl.load(root / "operations" / model / stage / plan_file)
            and plan["within_site_limit"] and row["minutes"] ==
            (120 if mode == "analysis" else plan["requests"][mode]["minutes"]), "budget drift")
    if mode == "analysis":
        ctrl.analyze(root, model, stage)


def supervise(c, once):
    work, root = c["work"], c["root"]
    with (work / ".supervisor.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        final = {}
        while True:
            state = dict(final)
            try:
                history = ledger(c)
                _, active, accounting = scheduler()
                for model in run.MODEL_TAGS:
                    if model in final:
                        continue
                    try:
                        live = reconcile(c, model, history, active, accounting)
                        if live:
                            state[model] = live
                            continue
                        status, stage, perf = admission(root, work, model)
                        state[model] = f"{status} {stage}"
                        if status == "complete":
                            final[model] = state[model]
                        elif status == "ready":
                            mode, minutes = next_mode(root, model, stage, perf)
                            state[model] = submit(c, model, stage, mode, minutes)
                    except Exception as exc:
                        state[model] = f"ATTENTION {type(exc).__name__}: {exc}"
            except Exception as exc:
                state["scheduler"] = f"ATTENTION {type(exc).__name__}: {exc}"
            lines = [stamp()] + [k + "  " + v for k, v in state.items()]
            body = "\n".join(lines) + "\n"
            with tempfile.NamedTemporaryFile(dir=work, mode="w", delete=False) as tmp:
                tmp.write(body)
            Path(tmp.name).replace(work / "STATUS.txt")
            print(body, flush=True)
            if len(final) == len(run.MODEL_TAGS):
                return 0
            if once or all(v.startswith(("complete", "ATTENTION", "hold")) for v in state.values()):
                return 2 if any(v.startswith(("ATTENTION", "hold")) for v in state.values()) else 0
            time.sleep(180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("command", choices=("check", "once", "run", "worker", "benchmark", "receipt"))
    parser.add_argument("--weight-seconds", type=float)
    parser.add_argument("--total-seconds", type=float)
    parser.add_argument("--returncode", type=int)
    a = parser.parse_args()
    c = config(a.config)
    for d in ("logs", "submissions"):
        (c["work"] / d).mkdir(exist_ok=True)
    if a.command == "check":
        history = ledger(c)
        count, active, accounting = scheduler()
        for model in run.MODEL_TAGS:
            reconcile(c, model, history, active, accounting)
        print("PLAN conditional development only", list(PANELS), "occupied slots", count,
              "maximum reserved GPU hours", MAX_HOURS)
        return 0
    if a.command in ("run", "once"):
        return supervise(c, a.command == "once")
    root = c["root"]
    model, stage, mode, job = worker_context(c)
    if a.command == "worker":
        validate_job(c)
        return 0
    if a.command == "benchmark":
        require(mode == "benchmark", "unauthorized benchmark")
        return benchmark(root, model, stage, os.environ["EPROC_EXPECT_GPU"])
    if mode == "benchmark":
        if a.returncode == 0:
            record = benchmark_record(root, model, stage, job, a.weight_seconds, True, a.total_seconds)
            ctrl.publish(bench_path(root, model, stage), record)
    else:
        require(mode in ctrl.MODES, "unexpected operation")
        ctrl.record(root, model, stage, mode, job, a.weight_seconds, a.total_seconds, a.returncode)
    return 0


if __name__ == "__main__":
    sys.exit(main())
