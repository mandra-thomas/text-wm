"""Recompute the committed metrics of the three confirmatory TextCraft rounds from data/ (CPU only, no network).

    python repro/secondary/textcraft/recompute.py            the verified rounds (DEFAULT below: all three, ~80 min)
    python repro/secondary/textcraft/recompute.py r1 r2      one or more named rounds
    python repro/secondary/textcraft/recompute.py --all      rounds 1, 2 and 3

Each round runs in its own process (round 1 imports this repository's wf/, rounds 2 and 3 import a pinned snapshot
whose module names clash with it): r1.py, r2.py, r3.py. Each prints one line per compared quantity (MATCH, MATCH_TOL,
MISMATCH, NOTCOMPARED) and a line `SUMMARY <round> <compared> <matched> <max relative difference>`. This script
prints their lines, then `textcraft: N compared, M match (max relative difference x); S s`, and exits 1 on any mismatch.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT = ("r1", "r2", "r3")  # the rounds whose recompute was run and passed before submission (README.md)
ALL = ("r1", "r2", "r3")


def main(argv: list[str]) -> int:
    t0 = time.time()
    rounds = ALL if "--all" in argv else tuple(a for a in argv if a in ALL) or DEFAULT
    total_n = total_m = 0
    worst = 0.0
    failed = []
    for r in rounds:
        p = subprocess.run([sys.executable, str(HERE / f"{r}.py")], cwd=ROOT, capture_output=True, text=True)
        sys.stdout.write(p.stdout)
        summary = [x for x in p.stdout.splitlines() if x.startswith(f"SUMMARY {r} ")]
        if p.returncode != 0 or not summary:
            failed.append(r)
            if p.stderr:
                sys.stdout.write(p.stderr[-4000:])
        if summary:
            _s, _r, n, m, x, *_rest = summary[-1].split()
            total_n += int(n)
            total_m += int(m)
            worst = max(worst, float(x))
    skipped = [r for r in ALL if r not in rounds]
    print(f"textcraft rounds run: {', '.join(rounds)}" + (f"; not run: {', '.join(skipped)}" if skipped else "")
          + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    print(f"textcraft: {total_n} compared, {total_m} match (max relative difference {worst:.3g}); {time.time() - t0:.0f} s")
    return 1 if failed or total_n != total_m else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
