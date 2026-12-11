"""GPU-hour guard for SI2 (hard cap 10 GPU-hours, coordinator's addendum 2 of 2026-12-11). Copied from
scripts/research/SI_budget.py; changes: job prefix "SI2-", cap 10, start date 2026-12-11 (the SI2 branch date; no SI2
job exists before it).

    python scripts/research/SI2_budget.py --cap 10 --next-est-h 0.3 [--sacct-file F]

Sums GPU-hours (allocated GPUs x elapsed) of every job whose name starts with "SI2-" since --since, from sacct (or a
saved sacct output for tests), counting the running job's elapsed time so far. Exits 0 if used + the next run's
estimate stays within the cap, 1 otherwise (the job then stops starting runs).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

FMT = "JobID,JobName,ElapsedRaw,AllocTRES"
PREFIX = "SI2-"


def gpu_hours(text: str) -> float:
    total = 0.0
    for line in text.strip().splitlines():
        parts = line.split("|")
        if len(parts) < 4 or parts[0] == "JobID" or "." in parts[0]:
            continue
        _, name, elapsed, tres = parts[:4]
        if not name.startswith(PREFIX):
            continue
        m = re.search(r"gres/gpu(?::[^=,]*)?=(\d+)", tres)
        g = int(m.group(1)) if m else 0
        total += g * int(elapsed or 0) / 3600.0
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--next-est-h", type=float, default=0.5)
    ap.add_argument("--since", default="2026-12-11")
    ap.add_argument("--sacct-file")
    a = ap.parse_args(argv)
    if a.sacct_file:
        text = open(a.sacct_file).read()
    else:
        text = subprocess.run(["sacct", "-X", "-P", "-S", a.since, "-o", FMT], capture_output=True, text=True,
                              timeout=120).stdout
    used = gpu_hours(text)
    ok = used + a.next_est_h <= a.cap
    print(f"SI2 GPU-hours used {used:.2f} + next {a.next_est_h:.2f} vs cap {a.cap}: {'ok' if ok else 'STOP'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
