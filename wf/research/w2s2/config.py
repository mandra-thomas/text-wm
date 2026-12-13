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
PLAN = os.environ.get("W2S2_PLAN", "full")
if PLAN not in ("minimal", "full"):
    raise SystemExit(f"W2S2_PLAN={PLAN!r}: expected minimal or full")
SEEDS_RUN = SEEDS_MAIN_MINIMAL if PLAN == "minimal" else SEEDS_MAIN
# run order: complete broken/sham pairs, seed by seed, so a cut job leaves complete pairs
RUN_ORDER = [(v, ARM, s) for s in SEEDS_RUN for v in VERSIONS]
MIN_PAIRS = 6

# Competence calibration gate (design section 6), fixed before any coded run exists. Both calibration runs must pass
# all three; the gate is never relaxed and no recipe is searched.
CAL_AUC_MIN, CAL_MASS_MIN = 0.70, 0.50  # A's rule, neutral line, all 1,500 failures (the per-run inclusion rule)
CAL_DECIDE_AUC_MIN = 0.90  # take successes against the 414 take failures decided by position
CAL_DECIDE_GAP_MIN = 5.0  # nats, same items: mean log-odds of successes minus mean of failures
GPU_RESERVE_NOTE = "W2s2"
