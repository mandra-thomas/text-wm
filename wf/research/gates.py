"""Workstream A gate files (notes/research/README.md, "Dependent jobs"). A job that needs a gate calls `require`;
it exits with status 0 and does no work when the gate file is absent or says "pass": false.

    python -m wf.research.gates smoke     # writes $A_OUT/gates/smoke_gate.json from runs/S_s1/competence.json
    python -m wf.research.gates pilot     # writes $A_OUT/gates/pilot_gate.json from S_s1, S_s2, P_s1
    python -m wf.research.gates require <name>   # exit 0 if pass, 10 if absent or false (callers stop on 10)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


def root() -> Path:
    return Path(os.environ["A_OUT"])


def _comp(run: str) -> dict | None:
    p = root() / "runs" / run / "competence.json"
    return json.loads(p.read_text()) if p.exists() else None


def _summary(run: str) -> dict:
    """Run-level d_z (first token, aligned minus swapped) for the run-to-run SD; descriptive, read by no rule."""
    from wf.research.eval_wm import goal_effect_summary

    p = root() / "runs" / run / "eval" / "items.jsonl"
    if not p.exists():
        return {}
    recs = [json.loads(x) for x in p.read_text().splitlines()]
    return goal_effect_summary(recs)


def write(name: str, runs: list[str]) -> dict:
    comps = {r: _comp(r) for r in runs}
    ok = all(c is not None and c.get("pass") for c in comps.values())
    gate = {"gate": name, "pass": ok, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "rule": "every run listed reaches the competence rule (neutral task, first token, AUC >= 0.70 on "
                    "determined successes against failures, median first-token mass >= 0.5)",
            "runs": {r: (c or {"missing": True}) for r, c in comps.items()}}
    if name == "pilot":
        s1, s2 = _summary("S_s1").get("dz"), _summary("S_s2").get("dz")
        if s1 is not None and s2 is not None:
            gate["sigma_run_S_dz"] = abs(s1 - s2) / 2 ** 0.5  # one-pair estimate, recorded for the seed rule
    (root() / "gates").mkdir(parents=True, exist_ok=True)
    (root() / "gates" / f"{name}_gate.json").write_text(json.dumps(gate, indent=1))
    return gate


def require(name: str) -> bool:
    p = root() / "gates" / f"{name}_gate.json"
    if not p.exists():
        print(f"gate {name}: absent ({p}); no work done")
        return False
    g = json.loads(p.read_text())
    if not g.get("pass"):
        print(f"gate {name}: pass is false; no work done")
        return False
    return True


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "smoke":
        print(json.dumps(write("smoke", ["S_s1"]), indent=1))
    elif cmd == "pilot":
        print(json.dumps(write("pilot", ["S_s1", "S_s2", "P_s1"]), indent=1))
    elif cmd == "require":
        sys.exit(0 if require(sys.argv[2]) else 10)
    else:
        raise SystemExit(f"unknown command {cmd}")
