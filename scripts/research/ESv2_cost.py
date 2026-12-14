"""ES-v2 GPU cost from measured rates (notes/research/ESv2_pipeline.md section 8).

    python scripts/research/ESv2_cost.py [--timing gates/timing_pilot_n40000.json]       # the plan table
    python scripts/research/ESv2_cost.py --timing T --limits PLAN SIZE SHARDS              # job limits for the submit helper

Without --timing the per-run time is DR3's measured rate (job 7708914: 0.2855 s per step at batch 64 on one H200) with
ES-v2's 20% text-length margin, plus 80 s per run of process start-up, data loading, tokenization, neutral scoring and
the bfloat16 copy. With --timing (the pilot's measured runs at 40,000 or 80,000 episodes) the per-run wall time is the
measured one: the largest pilot run for limits and reservations, the mean for the expected cost; the other size is
extrapolated by scaling the training part (measured seconds per step times steps) and keeping the rest.
Standard library only (runs under any Python 3.8+).
"""
from __future__ import annotations

import argparse
import json
import math

SIZES = (40_000, 80_000)
VERSIONS = {"detection": (3, 16), "minimal": (3, 32), "full": (4, 64)}   # arms, seeds (wf.research.esv2.config)
BS, EPOCHS = 64, 2
DR3_SEC_PER_STEP = 0.2855 * 1.2
DR3_OVERHEAD_SEC = 80.0
JOB_OVERHEAD_SEC = 180.0          # per GPU job: queue start, base fetch (DR3: 10 s download, SHA-256), first loads
GOAL_SEC_PER_RUN = 15.0           # goal-line scoring per run: adapter swap, 60 neutral + 408 goal prompts
LIMIT_FACTOR, LIMIT_MARGIN_SEC = 1.3, 900          # 1.3 = the jobs' time-guard factor (config.TIME_FACTOR)


def steps(n: int) -> int:
    return math.ceil(n / BS) * EPOCHS


def per_run(timing: dict | None) -> dict:
    """{size: (expected wall s, conservative wall s)} for both sizes."""
    if not timing or not timing.get("wall_sec_per_run"):
        return {n: (steps(n) * DR3_SEC_PER_STEP + DR3_OVERHEAD_SEC,) * 2 for n in SIZES}
    walls = timing["wall_sec_per_run"]
    sps = max(timing["sec_per_step"]) if timing.get("sec_per_step") else DR3_SEC_PER_STEP
    n0 = steps_to_size(timing["steps"][0]) if timing.get("steps") else SIZES[0]
    mean_w, max_w = sum(walls) / len(walls), max(walls)
    out = {}
    for n in SIZES:
        extra = (steps(n) - steps(n0)) * sps
        out[n] = (mean_w + extra, max_w + extra)
    return out


def steps_to_size(s: int) -> int:
    return min(SIZES, key=lambda n: abs(steps(n) - s))


def plan_cost(version: str, size: int, rates: dict, shards: int = 1) -> dict:
    arms, seeds = VERSIONS[version]
    runs = arms * seeds
    exp_w, cons_w = rates[size]
    main_exp = runs * exp_w + shards * JOB_OVERHEAD_SEC
    per_shard_runs = math.ceil(seeds / shards) * arms
    main_limit = per_shard_runs * cons_w * LIMIT_FACTOR + LIMIT_MARGIN_SEC
    score_exp = runs * GOAL_SEC_PER_RUN + JOB_OVERHEAD_SEC
    score_limit = runs * GOAL_SEC_PER_RUN * 1.5 + LIMIT_MARGIN_SEC
    return {"version": version, "size": size, "runs": runs, "shards": shards,
            "expected_gpu_h": round((main_exp + score_exp) / 3600, 2),
            "reserve_gpu_h": round((shards * main_limit + score_limit) / 3600, 2),
            "main_limit_sec": int(main_limit), "score_limit_sec": int(score_limit),
            "wall_h_per_shard": round(main_limit / 3600, 2)}


def hms(sec: float) -> str:
    sec = int(math.ceil(sec / 60.0) * 60)
    return f"{sec // 3600}:{(sec % 3600) // 60:02d}:00"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing")
    ap.add_argument("--limits", nargs=3, metavar=("PLAN", "SIZE", "SHARDS"))
    a = ap.parse_args(argv)
    timing = json.load(open(a.timing)) if a.timing else None
    rates = per_run(timing)
    if a.limits:
        plan, size, shards = a.limits[0], int(a.limits[1]), int(a.limits[2])
        c = plan_cost(plan, size, rates, shards)
        print(hms(c["main_limit_sec"]), hms(c["score_limit_sec"]), c["reserve_gpu_h"])
        return 0
    src = "measured pilot runs" if timing else "DR3's measured rate (projection)"
    print(f"Per-run wall time ({src}): " + ", ".join(f"{n:,} episodes {w[0] / 60:.1f} min (conservative {w[1] / 60:.1f})"
                                                     for n, w in rates.items()))
    print("| Version | Episodes | Runs | Expected GPU-h | Reserve GPU-h (1 shard) | Reserve, 4 shards | Wall h per shard (4) |")
    print("|---|---|---|---|---|---|---|")
    for v in VERSIONS:
        for n in SIZES:
            c1, c4 = plan_cost(v, n, rates, 1), plan_cost(v, n, rates, 4)
            print(f"| {v} | {n:,} | {c1['runs']} | {c1['expected_gpu_h']} | {c1['reserve_gpu_h']} | {c4['reserve_gpu_h']} "
                  f"| {c4['wall_h_per_shard']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
