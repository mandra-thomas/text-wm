"""Validate measured smoke timings and prepare a bounded development allocation.

Run from the checkout with python -m pace.EPROC_control. No command submits jobs.
Automatic progression requires measured primary, repeat and precision passes.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from wf.evidence_processing.run import MODEL_TAGS, read_pass
from wf.evidence_processing.stimuli import canonical_hash

MODES = {"baseline": ("primary", "repeat"), "precision": ("precision",)}
STAGES = ("smoke", "dev")
LIMIT_MINUTES = 24 * 60


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or linked file {path.name}")
    return path.read_bytes()


def load(path):
    return json.loads(read(path))


def publish(path, value):
    """Write once under a directory lock. A retry may only reproduce the same bytes."""
    data = value if isinstance(value, bytes) else (
        json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ".operations.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists() or path.is_symlink():
            if read(path) != data:
                raise ValueError(f"refusing to replace changed {path.name}")
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        Path(tmp.name).replace(path)


def _seconds(x, *, zero=False):
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0 or (x == 0 and not zero):
        raise ValueError("invalid measured duration")
    return x


def _passes(root, model, stage, mode):
    folder = root / "scores"
    result = {}
    for name in MODES[mode]:
        _, identity, done = read_pass(folder, model, stage, name)
        if (identity["model"], identity["stage"], identity["pass_id"]) != (model, stage, name):
            raise ValueError("unexpected pass identity")
        if done["identity_sha256"] != canonical_hash(identity):
            raise ValueError("unbound completion receipt")
        result[name] = {"identity": identity, "done": done}
    return result


def op_path(root, model, stage, mode):
    return root / "operations" / f"{model}_{stage}_{mode}.json"


def _binding(passes):
    return {name: canonical_hash(row["done"]) for name, row in passes.items()}


def journal(path):
    invocations = []
    for line in read(path).decode().splitlines():
        name, start, stop, rc = line.split("\t")
        if (name not in ("partial", "primary", "repeat", "precision", "weights")
                or not all(re.fullmatch("[0-9]+", x) for x in (start, stop, rc))
                or int(stop) < int(start)):
            raise ValueError("invalid invocation journal")
        invocations.append({"command": name, "start_ns": int(start), "stop_ns": int(stop),
                            "seconds": (int(stop) - int(start)) / 1e9, "returncode": int(rc)})
    return invocations


def record(root, model, stage, mode, job_id, fetch, total, returncode):
    if not re.fullmatch("[0-9]+", job_id) or not 0 <= returncode <= 255:
        raise ValueError("invalid job number or status")
    if _seconds(fetch, zero=True) > _seconds(total):
        raise ValueError("impossible weight preparation time")
    receipt = {"job_id": job_id, "model": model, "stage": stage, "mode": mode,
               "weight_seconds": fetch, "total_seconds": total, "returncode": returncode}
    path = op_path(root, model, stage, mode)
    attempt = path.parent / "attempts" / f"{path.stem}_{job_id}.json"
    receipt["invocations"] = journal(attempt.with_suffix(".tsv"))
    if not returncode:
        calls = [v for v in receipt["invocations"] if v["command"] not in ("partial", "weights")]
        if tuple(v["command"] for v in calls) != MODES[mode] or any(v["returncode"] for v in calls):
            raise ValueError("inconsistent invocation journal")
        receipt["pass_sha256"] = _binding(_passes(root, model, stage, mode))
    publish(attempt, receipt)
    if not returncode:
        if path.exists():
            old = load(path)
            if any(old.get(k) != receipt[k] for k in ("model", "stage", "mode", "returncode", "pass_sha256")):
                raise ValueError("operation receipt drift")
        else:
            publish(path, receipt)


def receipts(root, model, stage):
    inputs, ops = {}, {}
    for mode in MODES:
        passes = _passes(root, model, stage, mode)
        path = op_path(root, model, stage, mode)
        op = load(path)
        if not re.fullmatch("[0-9]+", op["job_id"]):
            raise ValueError("invalid receipt job number")
        attempt = path.parent / "attempts" / f"{path.stem}_{op['job_id']}.json"
        if (read(attempt) != read(path) or journal(attempt.with_suffix(".tsv")) != op["invocations"]
                or op["model"] != model or op["stage"] != stage
                or op["mode"] != mode or op["returncode"] != 0
                or _seconds(op["weight_seconds"], zero=True) > _seconds(op["total_seconds"])
                or op["pass_sha256"] != _binding(passes)):
            raise ValueError("invalid operation receipt or input drift")
        inputs.update(passes)
        ops[mode] = op
    return inputs, ops


def schedule(inputs, ops):
    result = {"limit_minutes": LIMIT_MINUTES, "scheduling_multiplier": 1.3,
              "additional_seconds": 600, "execution_allowance_seconds": 300,
              "signal_lead_seconds": 300, "minimum_allocation_minutes": 15, "primary_families": 48, "repeat_families": 2,
              "precision_families": 2, "basis": "maximum smoke family time per mode",
              "modes": {}}
    for mode, names in MODES.items():
        passes = [inputs[name]["done"] for name in names]
        if any(p["key_count"] != 368 or len(p["timings"]) != 2 for p in passes):
            raise ValueError("incomplete two-family smoke")
        if len({p["gpu"] for p in passes}) != 1:
            raise ValueError("smoke GPU changed within mode")
        load_time = sum(_seconds(p["load_seconds"]) for p in passes)
        family_time = max(_seconds(t["seconds"]) for p in passes for t in p["timings"])
        count = 50 if mode == "baseline" else 2
        weights = _seconds(ops[mode]["weight_seconds"], zero=True)
        raw = load_time + weights + count * family_time
        result["modes"][mode] = {
            "gpu": passes[0]["gpu"], "passes": list(names), "load_seconds": load_time,
            "weight_seconds": weights, "max_family_seconds": family_time,
            "family_evaluations": count, "prompt_count": count * 184,
            "projected_seconds_before_allowance": raw, "minutes": max(15, math.ceil((1.3 * raw + 600) / 60)),
            "operation_sha256": canonical_hash(ops[mode]),
        }
    result["within_limit"] = all(v["minutes"] <= LIMIT_MINUTES for v in result["modes"].values())
    return result


def sealed_report(out, model, stage, inputs):
    seal = read(out / "SHA256SUMS")
    expected = {}
    for line in seal.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", line)
        if not match or match[2] in expected or match[2] in (".", "..", "SHA256SUMS"):
            raise ValueError("invalid report seal")
        expected[match[2]] = match[1]
    if not {"gates.json", "metrics.json", "report.md"} <= expected.keys():
        raise ValueError("incomplete analysis")
    if set(p.name for p in out.iterdir()) != set(expected) | {"SHA256SUMS"}:
        raise ValueError("unsealed report files")
    if any(digest(read(out / name)) != h for name, h in expected.items()):
        raise ValueError("analysis seal mismatch")
    metrics = load(out / "metrics.json")
    raw = read(out / "gates.json")
    gate = json.loads(raw)
    if (metrics["gate"] != gate or gate["model"] != model or gate["stage"] != stage
            or type(gate["pass"]) is not bool or set(metrics["inputs"]) != set(inputs)
            or gate["primary_identity_sha256"] != canonical_hash(inputs["primary"]["identity"])):
        raise ValueError("mismatched stage or gate")
    root = out.parents[2]
    expected_hashes = {name: digest(read(root / "scores" / model / stage / name / "done.json"))
                       for name in inputs}
    if gate.get("pass_done_sha256") != expected_hashes:
        raise ValueError("gate is not bound to exact completion files")
    for name, evidence in inputs.items():
        if any(canonical_hash(metrics["inputs"][name][k]) != canonical_hash(v)
               for k, v in evidence.items()):
            raise ValueError("stale analysis inputs")
    for name in ("repeat", "precision"):
        status = gate[name + "_status"]
        if status not in ("pass", "fail") or (gate["pass"] and status != "pass"):
            raise ValueError("missing or inconsistent measured numerical checks")
    return raw, gate, digest(seal)


def decision(model, raw, plan):
    return {"model": model, "authorized": True, "stages": ["dev"],
            "gate_sha256": {"smoke": digest(raw)}, "schedule_sha256": canonical_hash(plan)}


def analyze(root, model, stage):
    inputs, ops = receipts(root, model, stage)
    out = root / "analysis" / model / stage
    if out.is_symlink():
        raise ValueError("analysis directory is linked")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "wf.evidence_processing.report",
                        "--root", str(root / "scores"), "--model", model,
                        "--stage", stage, "--out", str(out)], check=True)
    raw, gate, seal = sealed_report(out, model, stage, inputs)
    publish(root / "scores" / model / stage / "gates.json", raw)
    target = root / "operations" / model / stage
    done = {"model": model, "stage": stage, "report_sha256": seal, "gate_sha256": digest(raw),
            "technical_gate_pass": gate["pass"], "status": "qualified" if gate["pass"] else "failed_gate"}
    if stage == "smoke":
        allowed = False
        if gate["pass"]:
            plan = schedule(inputs, ops)
            publish(target / "SCHEDULE.json", plan)
            allowed = plan["within_limit"]
            if allowed:
                publish(root / "decisions" / f"{model}_dev.json", decision(model, raw, plan))
            else:
                done["status"] = "pending_scheduler_limit"
        publish(target / "launchgate.json", {"pass": allowed, **done})
    publish(target / "DONE.json", done)


def budget(root, model, mode, expected_gpu=None):
    target = root / "operations" / model / "smoke"
    done = load(target / "DONE.json")
    if load(target / "launchgate.json") != {"pass": True, **done} or done["status"] != "qualified":
        raise ValueError("development allocation blocked")
    inputs, ops = receipts(root, model, "smoke")
    raw, gate, seal = sealed_report(root / "analysis" / model / "smoke", model, "smoke", inputs)
    plan = schedule(inputs, ops)
    if (not gate["pass"] or not plan["within_limit"] or load(target / "SCHEDULE.json") != plan
            or done["gate_sha256"] != digest(raw) or done["report_sha256"] != seal
            or read(root / "scores" / model / "smoke" / "gates.json") != raw
            or load(root / "decisions" / f"{model}_dev.json") != decision(model, raw, plan)):
        raise ValueError("unbound development allocation")
    if expected_gpu is not None and (not expected_gpu.strip()
                                     or expected_gpu.upper() not in plan["modes"][mode]["gpu"].upper()):
        raise ValueError("development GPU differs from measured smoke hardware")
    return plan["modes"][mode]["minutes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("receipt", "analyze", "budget"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_TAGS, required=True)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--job-id")
    parser.add_argument("--expected-gpu")
    parser.add_argument("--weight-seconds", type=float)
    parser.add_argument("--total-seconds", type=float)
    parser.add_argument("--returncode", type=int)
    a = parser.parse_args()
    if not a.root.is_absolute() or not a.root.is_dir() or a.root.is_symlink() or ".." in a.root.parts:
        parser.error("expected an absolute study root directory")
    if a.action == "receipt":
        if any(x is None for x in (a.mode, a.stage, a.job_id, a.weight_seconds, a.total_seconds, a.returncode)):
            parser.error("receipt requires stage, mode, job number, durations and return code")
        record(a.root, a.model, a.stage, a.mode, a.job_id, a.weight_seconds, a.total_seconds, a.returncode)
    elif a.action == "analyze":
        if a.stage is None:
            parser.error("analysis requires stage")
        analyze(a.root, a.model, a.stage)
    else:
        if a.mode is None:
            parser.error("budget requires mode")
        print(budget(a.root, a.model, a.mode, a.expected_gpu))


if __name__ == "__main__":
    main()
