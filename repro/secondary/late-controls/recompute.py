"""Recompute the late-controls group's committed metrics from data/ (CPU only, no network).

    python repro/secondary/late-controls/recompute.py [posttrain] [bayesenv] [bridge]

Run from the extracted ZIP's top level. Prints one line per compared quantity (MATCH or MISMATCH with both values),
a summary line, and exits non-zero on any mismatch.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))

from _compare import Comparer  # noqa: E402

STUDIES = ("posttrain", "bayesenv", "bridge")


def main() -> int:
    which = [a for a in sys.argv[1:] if a in STUDIES] or [s for s in STUDIES if (HERE / f"_{s}.py").exists()]
    cmp = Comparer()
    t0 = time.time()
    for s in which:
        mod = __import__(f"_{s}")
        mod.run(ROOT, cmp)
    for name, (n, m, rel) in cmp.per_file.items():
        print(f"  {name}: {n} compared, {m} match (max relative difference {rel:.3g})")
    if cmp.not_compared:
        print(f"  not compared (bootstrap tie-sensitive intervals/p-values, see README): {cmp.not_compared}")
    print(f"late-controls: {cmp.n} compared, {cmp.m} match (max relative difference {cmp.max_rel:.3g}) "
          f"[{time.time() - t0:.0f} s]")
    return 0 if cmp.n == cmp.m and cmp.n > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
