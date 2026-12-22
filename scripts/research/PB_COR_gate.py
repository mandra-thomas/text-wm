"""PB-COR gate: the main job's check of the calibration file (notes/research/PB_COR_design.md, section 8).

    python scripts/research/PB_COR_gate.py --calib-file CALIB/calibration_summary/calibration.json --plan CALIB_PLAN.json

Passes (exit 0, prints the lead) only if the file's commit equals this checkout's HEAD, its plan_sha256 equals the SHA-256
of the given calibration plan file, it is complete (every arm unit of the plan: seeds x gens x arms) and its lead is IPW or
IPWC. The calibration sbatch file runs it on its own output, so a smoke of the calibration exercises the main job's reader."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def check(calib_file: Path, plan: Path, head: str) -> str:
    C = json.load(open(calib_file))
    P = json.loads(plan.read_bytes())
    errs = []
    if C.get("commit") != head:
        errs.append(f"calibration commit {C.get('commit')} is not HEAD {head}")
    if C.get("plan_sha256") != hashlib.sha256(plan.read_bytes()).hexdigest():
        errs.append(f"calibration plan hash differs from {plan}")
    n = len(P["seeds"]) * len(P["gens"]) * len(P["arms"])
    if not C.get("complete") or C.get("n_units") != n or sorted(C.get("seeds", [])) != sorted(P["seeds"]):
        errs.append(f"calibration not complete for the plan ({C.get('n_units')} of {n} arm units)")
    if C.get("lead") not in ("IPW", "IPWC"):
        errs.append(f"no valid lead ({C.get('lead')!r})")
    if errs:
        raise SystemExit("gate refused: " + "; ".join(errs))
    return C["lead"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-file", required=True); ap.add_argument("--plan", required=True)
    a = ap.parse_args()
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          cwd=Path(__file__).resolve().parents[2]).stdout.strip()
    print(check(Path(a.calib_file), Path(a.plan), head))


if __name__ == "__main__":
    sys.exit(main())
