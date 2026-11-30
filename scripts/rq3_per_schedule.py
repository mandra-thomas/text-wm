"""RQ3: the preregistered interaction I computed separately for each of the three error schedules (descriptive).

The confirmatory analysis pools the schedules as game-schedule units in a game-clustered bootstrap
(wf/analysis/rq3_stats.py); the proposal also promised the spread across schedules, which this script reports.
It reads the episodes of the `rq3` run (not in this repository; see notes/reproducing.md) with the same functions.

Usage: PYTHONPATH=. python scripts/rq3_per_schedule.py <runs dir containing rq3/shard_*/episodes.jsonl>
"""
import glob
import json
import statistics
import sys
from pathlib import Path

from wf.analysis import rq3_stats as R

SCHEDULES = (20260924, 20260925, 20260926)


def main(runs: str) -> None:
    episodes = [json.loads(line) for f in sorted(glob.glob(str(Path(runs) / "rq3" / "shard_*" / "episodes.jsonl")))
                for line in open(f)]
    by_unit = R.units([e for e in episodes if e.get("schedule_seed") is not None])
    for name, keys in (("primary units", R.primary_units(by_unit)), ("all units", R.complete_units(by_unit))):
        pooled = R.interaction(by_unit, keys, seed=20260924)["I"]
        print(f"{name}: pooled I = {pooled['estimate']:+.2f} [{pooled['ci_low']:+.2f}, {pooled['ci_high']:+.2f}], {len(keys)} units")
        values = []
        for s in SCHEDULES:
            sub = [k for k in keys if k[1] == s]
            r = R.interaction(by_unit, sub, seed=20260924)["I"]
            values.append(r["estimate"])
            print(f"  schedule {s}: I = {r['estimate']:+.2f} [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}], {len(sub)} units")
        print(f"  across schedules: mean {statistics.mean(values):+.2f}, SD {statistics.stdev(values):.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
