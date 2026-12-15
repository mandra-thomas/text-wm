"""OB (origin bridge): constants fixed before any OB model exists (notes/research/OB_design.md).

OB trains Qwen3-1.7B-Base (DR3's recipe D3) on agent-generated BabyAI transcripts whose behaviour policies differ only
in their information structure, and scores the trained models on X34 v2's tail-gap items (U, N0, I0, I1) under the
aligned, swapped and neutral task lines.
"""
from __future__ import annotations

import math

LEVEL = "BabyAI-PutNextLocal-v0"          # X34 v2's level: 6 by 6 floor cells, 8 objects
N_OBJ = 8

# ------------------------------------------------------------------------------------------------ seed partition
# MiniGrid world seeds. X34 v1 uses 1,000,000 to 4,999,999 (test, crossed, examples, smoke, practice); X34 v2 uses
# 6,000,000 to 6,999,999 (evaluation, dry, validation). OB uses spans disjoint from both (checked by
# wf.research.ob.evalitems.check_ob_seeds and a test):
EVAL_SEED_OFFSET, EVAL_SEED_SPAN = 8_000_000, 500_000          # the main evaluation items (U, N0, I0, I1)
PRACTICE_SEED_OFFSET, PRACTICE_SEED_SPAN = 8_500_000, 400_000  # competence-gate items, neutral line only
TRAIN_SEED_BASE, TRAIN_SEED_STRIDE = 10_000_000, 1_000_000     # training worlds of run seed s: BASE + s * STRIDE + k
VAL_SEED_BASE = 60_000_000                                     # validation episodes of run seed s: VAL_BASE + s*STRIDE

# Run seeds (training data draw, LoRA initialisation and batch order). Used by no other study's runs at these values
# matters less than the world spans above, which are what makes the data fresh; listed for the record.
SMOKE_SEEDS = (1698, 1699)                # the contrast-blind smoke's runs (arm S only)
MAIN_SEEDS = tuple(range(1701, 1709))     # 8 pre-listed seeds, used in this order; how many run is set by the time budget
MIN_SEEDS = 6                             # a main job does not start unless 6 seeds fit (review finding 1)

# ------------------------------------------------------------------------------------------------ episodes
# Each episode: the notes line, the first view, the task line, T recorded steps (T uniform on 1..6), a tail of four
# unrecorded steps (X34 v2's walk policy and tail-gap logging, unchanged), then ONE pick-up chosen by the arm's
# behaviour policy, with its reply. Episodes are accepted by a quota on the front cell's text-decidable class, so that
# 60% of the pick-ups face a cell the log has never shown (review finding 8: the coupled signal is sparse).
T_MIN, T_MAX, TAIL = 1, 6, 4
CLASS_SHARES = {"unseen": 0.6, "empty": 0.2, "object": 0.2}   # text-decidable classes of the final front cell
NEUTRAL_SHARE = 1 / 3                     # share of episodes whose task line is the neutral line
FRONT_PREF = 0.5                          # "object" logs: every arm picks up the object shown in front with this prob.
GOAL_UNSEEN_SHARE = 0.75                  # a goal line names a never-shown object with this probability (if any)
N_REF = 1000                              # importance draws for the privileged policy's normaliser (p of the front)
N_TRAIN = 20_000                          # episodes per run (DR3's 20,000)
N_VAL = 1_000

# ------------------------------------------------------------------------------------------------ arms
# Every arm's pick-up target has the same distribution given the log and the task line (1/8 on each of the room's 8
# objects; exactly, given the policy's own state; see wf.research.ob.exact). The arms differ in how the choice of the
# task line's object is coupled to whether the pick-up will succeed:
THETA = 8.0                               # odds ratio of the privileged tilt (DR's rp1 level)
ARMS = {
    "S": {"theta": 1.0, "task": "own"},           # same-information: uniform target; no coupling
    "P": {"theta": THETA, "task": "own"},         # privileged: goal take tilted toward success, odds ratio 8
    "A": {"theta": 1 / THETA, "task": "own"},     # anti-informed: tilted toward failure, odds ratio 1/8
    "R": {"theta": THETA, "task": "redrawn"},     # P's transcripts, task line redrawn independently of the episode
    "M25": {"theta": THETA, "task": "own", "mix": 0.25},  # episode mixture: 25% P episodes, 75% S episodes
}
MINIMAL_ARMS = ("S", "P", "A", "R")          # the core job (both versions)
EXPANDED_ARMS = ("S", "P", "A", "R", "M25")   # expanded version: a second job trains M25 (exploratory) on the same seeds

# ------------------------------------------------------------------------------------------------ recipe (DR3's D3)
RECIPE = {"lr": 3e-4, "lora_r": 32, "bs": 64, "micro_bs": 16, "epochs": 2, "max_len": 1024}
CKPT_FRACS = (0.25, 0.5)                  # intermediate checkpoints (the final model is the 100% point)
CKPT_SETS = ("u", "n0")                   # evaluation classes scored at the checkpoints (all practice items, neutral)

# ------------------------------------------------------------------------------------------------ items
EVAL_U, EVAL_SETTLED = 300, 300           # U items (N0 key-matched to U); I0 and I1 each
PRACTICE_U, PRACTICE_SETTLED = 200, 200

# ------------------------------------------------------------------------------------------------ analysis
MARGIN = 0.25                             # nats: the equivalence margin for goal effects (DR3's)
ALPHA = 0.05
LN_THETA = math.log(THETA)

# ------------------------------------------------------------------------------------------------ time budget
# Measured by the timing smoke (to be filled from its record before main; the main job starts a seed only if all its
# runs fit: runs x estimate x 1.15 + 120 s, the estimate becoming the longest measured run of the job).
EST_RUN_SEC = 420
