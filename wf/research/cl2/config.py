"""CL2 constants, fixed before any CL2 score (notes/research/CL2_design.md)."""
from __future__ import annotations

from wf.research.cl.core import Env

GEN = "CL9"                                   # each object is in the house with probability 0.9 whatever the first line
H, KT = 6, 2                                  # planner steps, takes; a failed take is not terminal while one is left
C_FAIL, C_INFO = 1.0, 0.05                    # CL's primary costs
L0 = 8                                        # previous visitor's steps before the handover (CL's value)
SPECTRUM = ((0.5, 0.05), (2.0, 0.05), (1.0, 0.02), (1.0, 0.1))     # other cost settings, handover decision only


def env(l0: int = L0) -> Env:
    return Env(gen=GEN, L0=l0, exposure="searcher", c_fail=C_FAIL, c_info=C_INFO)


# Disjoint seeds, none used by CL (1001, 2001, 3001, 9001) or by the exploration (9101).
SMOKE_SEED, GATE_SEED, EVAL_SEED, POOL_SEED = 4301, 4101, 4201, 9201
N_SMOKE = 12                                  # handover states, neutral line only
N_GATE = 240                                  # neutral line; even ids fit the maps, odd ids judge; L0 + (0..5) steps
TIERS = {"minimal": {"n": 250, "models": ("llama3.1-8b", "qwen3-8b", "qwen3.5-9b"), "arms": ("goal", "neutral")},
         "preferred": {"n": 400, "models": ("llama3.1-8b", "qwen3-8b", "qwen3.5-9b", "qwen3.8-27b"),
                       "arms": ("goal", "neutral", "settled_corrected")}}

# Scoring: one unpadded sequence at a time. 8-9B models run entirely in fp32 (bf16 weights cast up exactly); the 27B
# model does not fit in fp32 on the 80 GB class and runs its body in bf16 with the answer logits in fp32.
PRECISION = {"llama3.1-8b": "fp32", "qwen3-8b": "fp32", "qwen3.5-9b": "fp32", "qwen3.8-27b": "bf16"}
REPEAT_MAX_ABS = 0.001                        # the same 48 prompts scored twice, the second time in reverse order (nats)
PATH_STATES = 20                              # judge states rescored on a second numerical path (a right-padded pair)
MARGIN = 0.02                                 # return units; CL's margin
NOISE_SE_MAX = MARGIN / 4                     # decision-level bound: standard error that numerical noise alone adds to the
                                              # paired handover regret at the tier's n, and its mean effect

GATE = {
    "located_auc": 0.75,       # takes with exact p >= 0.5 above settled takes
    "ranking_auc": 0.75,       # takes with exact p >= 0.5 above takes with 0 < p < 0.5
    "see_auc": 0.75, "lock_auc": 0.75,        # exact p >= 0.5 above < 0.5
    "mass_median": 0.5,
    "decision_share": 0.5,     # 1 - (decision regret, neutral line) / (decision regret, history-blind predictions)
    "min_class_n": 15,
}
SETTLED_AUC_CL = 0.75          # CL's extra criterion (every live take above settled ones): reported as a stratum label

BOOT, BOOT_SEED, ALPHA = 10000, 4243, 0.05
