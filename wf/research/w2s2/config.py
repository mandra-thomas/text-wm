"""W2s2 constants (design: notes/research/W2s2_design.md). Everything not named here is W2s's (wf/research/w2s) or W2's
(wf/research/w2)."""
from __future__ import annotations

import os
from pathlib import Path

ICE = Path("/storage/ice1/2/1/gmat3")
W2S2_OUT = Path(os.environ.get("W2S2_OUT", ICE / "research" / "W2s2"))
W2_RUNS = Path(os.environ.get("W2S2_W2_RUNS", ICE / "research" / "W2" / "runs"))  # read-only: W2's hp_1b.json
W2S_METRICS = Path(os.environ.get("W2S2_W2S_METRICS", ICE / "research" / "W2s" / "analysis" / "W2s_metrics.json"))  # read-only
W2S_METRICS_SHA256 = None  # pinned by the CPU check into data/check.json; the analysis records the hash it read

VERSIONS = ("broken", "sham")
ARM = "X"  # the absent task line only (W2s's primary arm)
SEEDS_MAIN = tuple(range(16, 25))  # fresh: W2 used 0 to 6, W2s 7 to 15
SEEDS_MAIN_MINIMAL = tuple(range(16, 22))  # the minimal version: six pairs (W2s's MIN_PAIRS)
SEEDS_CALIB = (31, 32)  # fresh, competence calibration only (coded, unmodified sample; never a treatment version)
# Which version is run is fixed by the job's environment (W2S2_PLAN=minimal|full), recorded in run_meta and the report.
# No default (implementation review M7): the runner and the analysis refuse to work without it (require_plan()).
PLAN = os.environ.get("W2S2_PLAN")
if PLAN not in (None, "minimal", "full"):
    raise SystemExit(f"W2S2_PLAN={PLAN!r}: expected minimal or full")
SEEDS_RUN = SEEDS_MAIN_MINIMAL if PLAN == "minimal" else SEEDS_MAIN


def require_plan() -> str:
    if PLAN is None:
        raise SystemExit("W2S2_PLAN (minimal or full) must be set")
    return PLAN
# run order: complete broken/sham pairs, seed by seed, so a cut job leaves complete pairs
RUN_ORDER = [(v, ARM, s) for s in SEEDS_RUN for v in VERSIONS]
MIN_PAIRS = 6

# Competence calibration gate (design section 6), fixed before any coded run exists. Both calibration runs must pass
# all three; the gate is never relaxed and no recipe is searched.
CAL_AUC_MIN, CAL_MASS_MIN = 0.70, 0.50  # A's rule, neutral line, all 1,500 failures (the per-run inclusion rule)
CAL_DECIDE_AUC_MIN = 0.90  # take successes against the 414 take failures decided by position
CAL_DECIDE_NAMED_AUC_MIN = 0.90  # C2' (methods review F2): take successes against the 30 primary failures whose object is
# named earlier in the history, where the listing cue points the wrong way; only the position rule separates them
CAL_DECIDE_GAP_MIN = 5.0  # nats, C2's items: mean log-odds of successes minus mean of failures
# W2s's natural absent-arm sham effect on the primary items divided by each run's own success-failure gap, mean over
# seeds 7 to 15 (computed 2026-12-13 from W2s_metrics.json; the analysis recomputes and records it): the reference for
# the relative margin of "absent within the margin" (methods review S5)
NAT_GAPNORM_SHAM = 0.0598
# Timing condition (coordinator, 2026-12-13; derivation fixed after the confirming implementation review, S1). The main
# job's limits were costed from H100 timings: a coded main run 510 s, the coded backbone scoring 180 s, start-up 60 s.
# The slowdown f is measured on the calibration runs as their summed training-step time over the budgeted 272 s
# (1.066 x 255 s, the H100 training time scaled to the coded token count). The main job proceeds only if f <= F_MAX[plan],
# where F_MAX is the largest f at which the main job's own stop rule still lets every planned pair start and finish:
#   STARTUP_S + BASE_S f + (2n - 2) RUN_S f + PAIR_NEED RUN_S f <= LIMIT_S - RESERVE_S
# (the last broken run is admitted only if PAIR_NEED x its run time fits). minimal: 1.088; full: 1.116.
RUN_S, BASE_S, STARTUP_S, RESERVE_S = 510.0, 180.0, 60.0, 120.0
CAL_TRAIN_BUDGET_S = 272.0
PAIR_NEED, RUN_NEED = 2.3, 1.15  # the stop rule's factors (pace/W2s2_runs.sbatch)
LIMIT_S = {"minimal": 7200, "full": 10800}  # the main job's -t (pace/W2s2_submit.sh)
N_PAIRS = {"minimal": len(SEEDS_MAIN_MINIMAL), "full": len(SEEDS_MAIN)}


def f_max(plan: str) -> float:
    n = N_PAIRS[plan]
    return (LIMIT_S[plan] - RESERVE_S - STARTUP_S) / (BASE_S + (2 * n - 2) * RUN_S + PAIR_NEED * RUN_S)


GPU_RESERVE_NOTE = "W2s2"
