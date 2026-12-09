"""GPU-hour guard for the selective-invariance pilot (hard cap 15 GPU-hours, owner's condition of 2026-12-09).

    python scripts/research/SI_budget.py --cap 15 --next-est-h 0.5 [--sacct-file F]

Sums GPU-hours (allocated GPUs x elapsed) of every job whose name starts with "SI-" since --since, from sacct (or a
saved sacct output for tests), counting the running job's elapsed time so far. Exits 0 if used + the next run's
estimate stays within the cap, 1 otherwise (the job then stops starting runs).
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

FMT = "JobID,JobName,ElapsedRaw,AllocTRES"


def gpu_hours(text: str) -> float:
    total = 0.0
    for line in text.strip().splitlines():
        parts = line.split("|")
        if len(parts) < 4 or parts[0] == "JobID" or "." in parts[0]:
            continue
        _, name, elapsed, tres = parts[:4]
        if not name.startswith("SI-"):
            continue
        m = re.search(r"gres/gpu(?::[^=,]*)?=(\d+)", tres)
        g = int(m.group(1)) if m else 0
        total += g * int(elapsed or 0) / 3600.0
    return total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--next-est-h", type=float, default=0.5)
    # D-SI-1: was 2026-12-10, which would not count GPU jobs that ran and ended on 2026-12-09, the freeze day; every
    # SI job before the freeze was CPU-only (no GPUs allocated), so counting from 2026-12-09 adds nothing spurious
    ap.add_argument("--since", default="2026-12-09")
    ap.add_argument("--sacct-file")
    a = ap.parse_args(argv)
    if a.sacct_file:
        text = open(a.sacct_file).read()
    else:
        text = subprocess.run(["sacct", "-X", "-P", "-S", a.since, "-o", FMT], capture_output=True, text=True,
                              timeout=120).stdout
    used = gpu_hours(text)
    ok = used + a.next_est_h <= a.cap
    print(f"SI GPU-hours used {used:.2f} + next {a.next_est_h:.2f} vs cap {a.cap}: {'ok' if ok else 'STOP'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
