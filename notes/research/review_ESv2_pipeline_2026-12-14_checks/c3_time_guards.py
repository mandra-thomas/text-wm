"""Review check c3: the time guards of the smoke (pilot at 40,000) and of a main shard, with the real study.Runner.

Pilot: the GPU job limit is 0:55:00 (3,300 s); fetch and start-up before the loop is taken as 180 s (the cost helper's
JOB_OVERHEAD_SEC). For a per-run wall time T, how many of the four pilot runs start? Fewer than four leaves the pilot
"incomplete": no pilot.json is written, and ESv2_submit.sh has no stage that may resubmit the 40,000 pilot ('smoke' is
refused once smoke-prep is in jobs.txt; 'pilot80' needs state 'awaiting 80000'; 'continue' needs a main chain).

Main: the shard limit is ESv2_cost.plan_cost's main_limit (per-shard runs x the pilot's longest run x 1.15 + 900 s).
For actual runs slower than the pilot's longest by a factor k (for example a different GPU type than the pilot's), how
many of the shard's seeds start?
Run from the repository root.
"""
import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
from wf.research.esv2 import config as C  # noqa: E402
from wf.research.esv2 import study as ST  # noqa: E402

spec = importlib.util.spec_from_file_location("cost", "scripts/research/ESv2_cost.py")
cost = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cost)


def simulate(limit, overhead, est0, wall, blocks):
    clock = [0.0]
    done = []

    class R(ST.Runner):
        def unit(self, argv, out):
            clock[0] += wall
            self.measured.append(wall)
            done.append(out)
            return "ok"
    r = R(end_epoch=limit, est_sec=est0, now=lambda: clock[0])
    clock[0] = overhead
    reason = r.blocks([(s, [([], Path(f"/nonexistent/{s}/{i}")) for i in range(n)]) for s, n in blocks])
    return reason, len(done)


print("Pilot at 40,000 episodes (limit 3,300 s, overhead 180 s, initial estimate 560 s, 4 seeds x 1 run):")
for T in (450, 510, 600, 640, 650, 660, 700, 800):
    reason, n = simulate(3300, 180, C.EST_RUN_SEC[40_000], T, [(s, 1) for s in range(4)])
    print(f"  run wall {T:4d} s ({T / 508:.2f} x the projection of 508 s): runs started {n}/4, loop end '{reason}'")
print("Pilot at 80,000 episodes (limit 6,000 s):")
for T in (940, 1200, 1300, 1310, 1400):
    reason, n = simulate(6000, 180, C.EST_RUN_SEC[80_000], T, [(s, 1) for s in range(4)])
    print(f"  run wall {T:4d} s: runs started {n}/4, loop end '{reason}'")

print("Main shard, minimal (3 arms x 32 seeds), 4 shards, pilot's longest run 510 s:")
rates = {40_000: (500.0, 510.0), 80_000: (900.0, 920.0)}
c = cost.plan_cost("minimal", 40_000, rates, 4)
seeds_per_shard = -(-32 // 4)
for k in (1.0, 1.10, 1.15, 1.20, 1.30, 1.50):
    reason, n = simulate(c["main_limit_sec"], 180, 510.0, 510.0 * k, [(s, 3) for s in range(seeds_per_shard)])
    print(f"  actual/pilot {k:.2f}: limit {c['main_limit_sec']} s; seeds started {n // 3}/{seeds_per_shard}; '{reason}'")
