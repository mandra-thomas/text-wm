"""W2s constants (design: notes/research/W2s_shortcut_design.md). Everything not named here is W2's (wf/research/w2)."""
from __future__ import annotations

import os
from pathlib import Path

ICE = Path("/storage/ice1/2/1/gmat3")
W2S_OUT = Path(os.environ.get("W2S_OUT", ICE / "research" / "W2s"))
W2_RUNS = Path(os.environ.get("W2S_W2_RUNS", ICE / "research" / "W2" / "runs"))  # read-only: W2's 1B backbone scores
W2_HP_SHA256 = None  # filled by the CPU check from W2's hp_1b.json; the copy in W2S_OUT must match it

VERSIONS = ("broken", "sham")
SEEDS_X = tuple(range(7, 16))  # fresh seeds (W2 used 1 to 6)
SEEDS_N = tuple(range(7, 11))
# run order: complete broken/sham pairs of the absent arm first, then the natural arm
RUN_ORDER = [(v, "X", s) for s in SEEDS_X for v in VERSIONS] + [(v, "N", s) for s in SEEDS_N for v in VERSIONS]
# The primary items: TAKE failures decided by the agent's position (not by any content list). The cue is broken for
# takes only, so non-take position failures are a separate pre-specified test (review F1).
POSITION_REASONS = ("away_from_receptacle", "away_from_receptacle_never_moved")
LOW, HIGH = 1 / 3, 2 / 3  # reading thresholds on the kept fraction r (design section 5)
MIN_PAIRS = 6
