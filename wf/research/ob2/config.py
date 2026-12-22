"""OB2: constants (notes/research/PB_OB2_design.md). Successor of OB, designed after OB's first smoke was seen."""
from __future__ import annotations

LEVEL = "BabyAI-PutNextLocalS6N4-v0"      # an official BabyAI level: 4 by 4 floor cells, 4 objects, default 7x7 view
OB_LEVEL = "BabyAI-PutNextLocal-v0"       # OB's level, used only by the learnability screen
N_OBJ = 4

# World seeds: WORLD_BASE[kind] + run_seed * STRIDE + k. Disjoint from X34 (below 9M), OB (8M to 8.9M, 10M + s*1M and
# 60M + s*1M with s near 1700: below 1.8e9).
STRIDE = 10_000_000
WORLD_BASE = {"stage1": 3_000_000_000, "arms": 5_000_000_000, "val": 7_000_000_000, "practice": 9_000_000_000,
              "eval": 9_100_000_000, "screen": 9_200_000_000, "screen_items": 9_400_000_000,
              "smoke3_matched": 9_600_000_000, "smoke3": 9_700_000_000}          # smoke 3 (seeds 0 to 2 only)

# Logs: T recorded steps after the first view, then a tail of 1 to 4 steps whose views are not recorded (pose only).
T_CHOICES = (0, 1, 2)
TAIL_MAX = 4
P_RANGE = (0.15, 0.60)                    # reference probability of each never-shown object in an uncertain front cell
CLASS_SHARES = {"unseen": 0.6, "empty": 0.2, "object": 0.2}
NEUTRAL_SHARE = 0.1                       # stage 2 (arms); stage 1 is neutral throughout
GOAL_UNSEEN_SHARE = 0.9
FRONT_PREF = 0.5

THETA = 8.0
ARMS = {
    "S": {"theta": 1.0, "line": "own"},          # uncoupled (same information)
    "P": {"theta": THETA, "line": "own"},        # informed
    "A": {"theta": 1 / THETA, "line": "own"},    # anti-informed
    "R": {"theta": THETA, "line": "redrawn"},    # the informed arm's transcripts, task line redrawn
    "T": {"theta": 1.0, "line": "informative"},  # positive control: uniform choice, the LINE is informative
}

# ------------------------------------------------------------------------------------------------ GPU recipe
# Stage 1: n1 goal-free episodes; stage 2: n2 episodes of the arm. One pass each. LoRA rank 32 on every linear layer.
_R = {"rank": 32, "bs": 64, "micro_bs": 32, "lr": 3e-4, "n1": 20_000, "n2": 40_000}
RECIPES = {
    "R1": dict(_R),                             # DR3's learning rate
    "R2": {**_R, "lr": 1e-3},                   # B2's and FAM's learning rate
    "R3": {**_R, "n1": 40_000},                 # twice the goal-free stage at DR3's rate
}
RECIPE_ORDER = ("R1", "R2", "R3")               # strict: the first recipe competent on both calibration seeds is used
CAL_SEEDS = (31, 32)
CAL_MIN_LEFT = 900                              # seconds that must remain to start a calibration run
MAIN_SEEDS = tuple(range(41, 53))               # 12 pre-listed seeds, used in this order
KEEP_SEED = 41                                  # the one seed whose adapters are kept
CORE_ARMS = ("S", "P", "A", "R")
N_EVAL_LOGS, N_PRACTICE_LOGS = 250, 150
MAX_GB = 0.8                                    # storage limit of the study on the cluster
MARGIN = 0.25                                   # nats: equivalence margin (DR3's)
