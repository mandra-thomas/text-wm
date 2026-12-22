"""EXP1b run condition, rule W (design section 3.2): a pure function of EXP1's metrics.json, and the run-condition record.

Rule W. Model m is run if EXP1's same-run yes/no status is "shifts" for the announced-random family
(`models[m].estimands.Q1.reading.yn_status`) or the settled-success family (`...Q2...`), whatever EXP1's category.
"does not shift" and "not assessable" do not trigger; the settled-failure family never triggers. A model without an
EXP1 yes/no status (EXP1 status "not run (budget|access|hardware)", "not assessable (refused: <check>)", or no entry in
EXP1's metrics) is run and recorded as "run (EXP1 yes/no status absent)".

Strict reading of malformed input: an EXP1 status other than the four listed forms, a "complete" model without its
`models[m]` entry or without both yn_status values, or a yn_status outside the three EXP1 values is an error (no
decision is written), never silently mapped to a run decision.

Usage, after EXP1's single analysis:
    python -m wf.research.lsqb.trigger --exp1-metrics <EXP1 metrics.json> --out <record.json>
then commit the record. Jobs call `require_run(record_path, model, exp1_metrics_path)`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from wf.research.lsqb.params import MODELS, REFUSED_PREFIX

RUN = "run"
RUN_ABSENT = "run (EXP1 yes/no status absent)"
NOT_RUN = "not run (run condition not met)"
DECISIONS = (RUN, RUN_ABSENT, NOT_RUN)

TRIGGER_FAMILIES = {"announced_random": "Q1", "settled_success": "Q2"}   # family -> EXP1 estimand
YN_VALUES = ("shifts", "does not shift", "not assessable")
EXP1_NOT_RUN = ("not run (budget)", "not run (access)", "not run (hardware)")
RECORD_VERSION = 1


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _absent_status(status: str | None) -> bool:
    return status is None or status in EXP1_NOT_RUN or (status.startswith(REFUSED_PREFIX) and status.endswith(")"))


def decide_model(metrics: dict, model: str) -> dict:
    """Rule W for one model. Returns {decision, trigger_families, exp1_status, exp1_categories, exp1_yn_status}."""
    status = metrics.get("status", {}).get(model)
    entry = metrics.get("models", {}).get(model)
    cats = {}
    if isinstance(entry, dict):
        for fam in TRIGGER_FAMILIES:
            c = entry.get("decisions", {}).get(fam, {}).get("category")
            if c is not None:
                cats[fam] = c
    rec = {"exp1_status": status if status is not None else "absent from EXP1 metrics",
           "exp1_categories": cats, "exp1_yn_status": {}, "trigger_families": []}
    if status is None and entry is None:
        return {**rec, "decision": RUN_ABSENT}
    if status is None:
        raise ValueError(f"{model}: EXP1 metrics has a models entry but no status")
    if _absent_status(status):
        if entry is not None and "estimands" in entry:
            raise ValueError(f"{model}: EXP1 status {status!r} but the entry carries estimands")
        return {**rec, "decision": RUN_ABSENT}
    if status != "complete":
        raise ValueError(f"{model}: unknown EXP1 status {status!r}")
    if not isinstance(entry, dict) or "estimands" not in entry:
        raise ValueError(f"{model}: EXP1 status 'complete' but no estimands entry")
    for fam, q in TRIGGER_FAMILIES.items():
        try:
            ys = entry["estimands"][q]["reading"]["yn_status"]
        except (KeyError, TypeError):
            raise ValueError(f"{model}: EXP1 metrics lack models[m].estimands.{q}.reading.yn_status") from None
        if ys not in YN_VALUES:
            raise ValueError(f"{model}: {q} yn_status {ys!r} is not one of {YN_VALUES}")
        rec["exp1_yn_status"][fam] = ys
    rec["trigger_families"] = [fam for fam in TRIGGER_FAMILIES if rec["exp1_yn_status"][fam] == "shifts"]
    rec["decision"] = RUN if rec["trigger_families"] else NOT_RUN
    return rec


def run_condition(metrics: dict, exp1_sha256: str, models: tuple[str, ...] = MODELS) -> dict:
    """The run-condition record (pure)."""
    if not isinstance(metrics, dict) or "status" not in metrics or "models" not in metrics:
        raise ValueError("EXP1 metrics must carry 'status' and 'models'")
    return {"design": "EXP1b", "rule": "W", "record_version": RECORD_VERSION, "exp1_metrics_sha256": exp1_sha256,
            "models": {m: decide_model(metrics, m) for m in models}}


def write_record(exp1_metrics: str | Path, out: str | Path) -> dict:
    p = Path(exp1_metrics)
    rec = run_condition(json.loads(p.read_text()), file_sha256(p))
    rec["exp1_metrics_file"] = p.name
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, out)
    return rec


def load_record(path: str | Path, exp1_metrics: str | Path | None = None) -> dict:
    """Refuses (SystemExit) a missing or invalid record, or one whose EXP1 hash differs from the named metrics file."""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"{p.name}: the run-condition record does not exist; refusing to start")
    try:
        rec = json.loads(p.read_text())
    except json.JSONDecodeError:
        raise SystemExit(f"{p.name}: the run-condition record is not valid JSON") from None
    if rec.get("design") != "EXP1b" or rec.get("rule") != "W" or set(rec.get("models", {})) != set(MODELS):
        raise SystemExit(f"{p.name}: not an EXP1b rule-W record over {MODELS}")
    for m, r in rec["models"].items():
        if r.get("decision") not in DECISIONS:
            raise SystemExit(f"{p.name}: {m} has no valid decision")
    if exp1_metrics is not None:
        mp = Path(exp1_metrics)
        if not mp.is_file():
            raise SystemExit(f"{mp.name}: the EXP1 metrics file does not exist")
        if file_sha256(mp) != rec.get("exp1_metrics_sha256"):
            raise SystemExit(f"{p.name}: the record does not carry the SHA-256 of {mp.name}")
    return rec


def is_run(record: dict, model: str) -> bool:
    return record["models"][model]["decision"] in (RUN, RUN_ABSENT)


def require_run(record_path: str | Path, model: str, exp1_metrics: str | Path | None = None) -> dict:
    """For the scorer and job: refuses (SystemExit) unless the record marks the model as run."""
    rec = load_record(record_path, exp1_metrics)
    if model not in rec["models"]:
        raise SystemExit(f"{model} is not an EXP1b model")
    if not is_run(rec, model):
        raise SystemExit(f"{model}: {NOT_RUN}; the scorer refuses to start")
    return rec["models"][model]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="EXP1b run condition (rule W) from EXP1's metrics.json")
    ap.add_argument("--exp1-metrics", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = write_record(a.exp1_metrics, a.out)
    for m, r in rec["models"].items():
        print(f"{m}: {r['decision']} (EXP1 {r['exp1_status']}; triggering: {', '.join(r['trigger_families']) or '-'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
