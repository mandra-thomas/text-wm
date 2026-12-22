"""The EXP1b schedule guard (design section 3.2, "Schedule"): no EXP1b job, the smoke included, starts until EXP1's
single analysis has run and the run-condition record exists. Checked by every mode of pace/EXP1b_submit.sh and again
in the job:

(a) the EXP1 metrics.json named by EXP1B_EXP1_METRICS exists;
(b) the run-condition record exists, is valid (`trigger.load_record`), is committed in the code checkout
    (`git ls-files --error-unmatch`, no uncommitted change to it) and carries that metrics.json's SHA-256.

    python -m wf.research.lsqb.guard --code CHECKOUT --exp1-metrics EXP1/metrics.json --record REL/PATH.json
    python -m wf.research.lsqb.guard --code CHECKOUT --exp1-metrics EXP1/metrics.json --metrics-only   (trigger mode)
Exit 0 when the guard passes; SystemExit with the reason otherwise.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from wf.research.lsqb import trigger as T

RECORD = "notes/research/paperA_cpu/designs/EXP1b_run_condition.json"


def check_metrics(exp1_metrics: str | Path | None) -> Path:
    if not exp1_metrics:
        raise SystemExit("schedule guard: EXP1B_EXP1_METRICS is not set; EXP1's single analysis must have run")
    p = Path(exp1_metrics)
    if not p.is_file():
        raise SystemExit(f"schedule guard: {p.name} does not exist; EXP1's single analysis must have run")
    return p


def check(code: str | Path, exp1_metrics: str | Path | None, record: str = RECORD) -> dict:
    mp = check_metrics(exp1_metrics)
    code = Path(code)
    rp = code / record
    if not rp.is_file():
        raise SystemExit(f"schedule guard: the run-condition record {Path(record).name} does not exist")
    r = subprocess.run(["git", "-C", str(code), "ls-files", "--error-unmatch", record], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"schedule guard: the run-condition record {Path(record).name} is not committed")
    r = subprocess.run(["git", "-C", str(code), "diff", "--quiet", "HEAD", "--", record])
    if r.returncode != 0:
        raise SystemExit(f"schedule guard: the run-condition record {Path(record).name} differs from its commit")
    return T.load_record(rp, mp)           # refuses an invalid record or one without the metrics file's SHA-256


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.lsqb.guard")
    ap.add_argument("--code", required=True)
    ap.add_argument("--exp1-metrics", default=None)
    ap.add_argument("--record", default=RECORD)
    ap.add_argument("--metrics-only", action="store_true")
    a = ap.parse_args(argv)
    if a.metrics_only:
        check_metrics(a.exp1_metrics)
    else:
        check(a.code, a.exp1_metrics, a.record)
    print("schedule guard: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
