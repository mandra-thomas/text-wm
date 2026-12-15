"""The main run's job packs from the calibration files (no score is read): one line per job, "models minutes".

    python -m wf.research.rb.plan --root DIR

The two small models share an L40S job unless that would exceed MAX_JOB_MIN; the 27B has its own. A job's limit is 1.5 x
its projected hours plus 15 minutes (loading, download), capped at MAX_JOB_MIN (a job that is cut resumes by block).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

MAX_JOB_MIN = 480


def minutes(hours: float) -> int:
    return min(MAX_JOB_MIN, max(60, math.ceil((1.5 * hours * 60 + 15) / 15) * 15))


def packs(cal: dict[str, dict]) -> list[tuple[str, int]]:
    go = {m: c["projection"]["total_h"] for m, c in sorted(cal.items()) if c["evaluate"]}
    small = [m for m in go if "27b" not in m]
    both = sum(go[m] for m in small)
    out = ([(":".join(small), minutes(both))] if small and 1.5 * both * 60 + 15 <= MAX_JOB_MIN
           else [(m, minutes(go[m])) for m in small])
    return out + [(m, minutes(go[m])) for m in go if "27b" in m]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wf.research.rb.plan")
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    cal = {p.stem: json.loads(p.read_text()) for p in (Path(a.root) / "calibration").glob("*.json")}
    for m, t in packs(cal):
        print(m, t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
