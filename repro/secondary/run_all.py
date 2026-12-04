"""Run every secondary per-item recomputation and print one summary line per study group.

Usage, from the top level of the extracted submission ZIP or a clone, in the environment of
repro/requirements-rq2.txt (no GPU, no network):

    python repro/secondary/run_all.py            # all groups
    python repro/secondary/run_all.py lexsem     # one or more named groups

Each group's recompute.py rebuilds the study's committed metrics in notes/ from the per-item numbers in its
data/ folder and compares them; it exits non-zero on any mismatch. This script exits non-zero if any group does.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main(names: list[str]) -> int:
    groups = sorted(p.parent.name for p in HERE.glob("*/recompute.py"))
    if names:
        unknown = [n for n in names if n not in groups]
        if unknown:
            print(f"unknown group(s): {', '.join(unknown)}; available: {', '.join(groups)}")
            return 2
        groups = names
    failed = []
    for g in groups:
        start = time.time()
        script = HERE / g / "recompute.py"
        quiet = ["--quiet"] if "--quiet" in script.read_text(encoding="utf-8") else []
        proc = subprocess.run([sys.executable, "-B", str(script), *quiet],
                              cwd=ROOT, capture_output=True, text=True)
        lines = [l for l in proc.stdout.splitlines() if l.strip()]
        summary = next((l for l in reversed(lines) if l.startswith(g + ":")), lines[-1] if lines else "(no output)")
        status = "OK  " if proc.returncode == 0 else "FAIL"
        print(f"{status} {summary}  [{time.time() - start:.0f} s]", flush=True)
        if proc.returncode != 0:
            failed.append(g)
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-15:]
            print("     " + "\n     ".join(tail))
    print(f"{len(groups) - len(failed)} of {len(groups)} groups reproduce their committed metrics"
          + (f"; failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
