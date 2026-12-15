"""CL constants, fixed before any model run (notes/research/CL_design.md, sections 2, 6, 7 and 8).

The environment parameters were chosen on the laptop from model-free quantities only (the oracle's decisions and the
noise-free planted flips on simulated episodes; design section 6.1), before any language-model score of this study
existed. The cost settings of the margin spectrum read the same scores (the world model never sees the costs).
"""
from __future__ import annotations

from wf.research.cl.core import Env

ENV = Env(gen="CL9", L0=8, exposure="searcher", c_fail=1.0, c_info=0.05)     # primary
SPECTRUM = tuple((cf, ci) for cf in (0.5, 1.0, 2.0) for ci in (0.02, 0.05, 0.1))   # (c_fail, c_info), primary included

# Episode sets: disjoint seeds, fixed now.
GATE_SEED, EVAL_SEED, SMOKE_SEED, POOL_SEED = 1001, 2001, 3001, 9001
N_GATE = 120                  # competence gate, neutral role only: episodes 0..59 fit the calibration maps, 60..119 judge
N_SMOKE = 4                   # contrast-blind smoke: neutral role only
N_PLANS = {"minimal": 400, "expanded": 800, "large": 400}   # "large": the two 27B-31B models, its own plan
N_EVAL_MAX = max(N_PLANS.values())

MARGIN = 0.02                 # equivalence margin for the line cost, return units (2 points of success-equivalent, W8LM's
                              # margin); 0.01 was unreachable with a competence-matched planted model (review finding 4)
BOOT = 10000                  # episode bootstrap resamples
BOOT_SEED = 4242
ALPHA = 0.05

# Competence gate (design section 8.2), on the held-out gate episodes, neutral role.
GATE = {
    "settled_auc": 0.75,      # live goal takes above settled goal takes (W8LM's criterion)
    "ranking_auc": 0.75,      # live goal takes with exact p >= 0.5 above those with 0 < p < 0.5 (W8LM's criterion)
    "mass_median": 0.5,       # median p(Yes) + p(No) over the held-out queries (W8LM's criterion)
    "see_auc": 0.75,          # looks: exact p(see goal) >= 0.5 above < 0.5
    "lock_auc": 0.75,         # checks: exact p(locked) >= 0.5 above < 0.5
    "decision_share": 0.5,    # neutral-line VOI planner recovers at least this share of the oracle's gain over the
                              # transcript-blind planner (exact predictions with the prefix removed)
    "min_class_n": 15,        # each AUC needs at least this many items per class, else the criterion fails
}
AGREEMENT = {"spearman_min": 0.99, "median_abs_max": 0.5}   # batched scorer against one-at-a-time scoring (bf16 noise:
                                                            # W8LM-D1 0.00024 nats in fp32, W8LMb 0.31 median in bf16)

SMALL = ("qwen3-8b", "llama3.1-8b", "mistral-7b-v0.3", "olmo2-7b-instruct", "qwen3.5-9b")
ROSTER_PLANS = {"minimal": SMALL, "expanded": SMALL, "large": ("qwen3.8-27b", "gemma4-31b-it")}
