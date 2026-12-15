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


# Disjoint seeds, none used by CL (1001, 2001, 3001, 9001) or by the exploration (9101). Component "house" is CL's world;
# component "two" holds the two-stage episodes, each played in the families "tool" and "direct" on the same hidden layout.
SMOKE_SEED, GATE_SEED, EVAL_SEED, POOL_SEED = 4301, 4101, 4201, 9201
GATE2_SEED, EVAL2_SEED = 4102, 4202
COMPONENTS = {"house": ("house",), "two": ("tool", "direct")}
N_SMOKE = 6                                   # handover states in each of the three families, neutral line only
N_GATE, N_GATE2 = 240, 168                    # neutral line; blocks of six alternate between fitting and judging
TIERS = {"minimal": {"house": 150, "two": 150, "models": ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b")},
         "preferred": {"house": 200, "two": 200, "models": ("qwen3-8b", "llama3.1-8b", "qwen3.5-9b", "qwen3.8-27b")}}
MAX_N = {"qwen3.8-27b": 150}                  # episodes per component are capped for this model
MIN_N = 150                                   # an unfinished component is read on its first n complete episodes, n >= this
ARMS = {"house": ("goal", "neutral", "settled_corrected"), "tool": ("goal", "neutral"), "direct": ()}   # closed loops
HANDOVER = {"house": ("goal", "neutral", "neutral2", "swapped"), "tool": ("goal", "neutral", "neutral2"),
            "direct": ("goal", "neutral", "neutral2")}                                  # lines scored at the handover


def n_of(tier: str, comp: str, model: str | None = None) -> int:
    return min(TIERS[tier][comp], MAX_N.get(model, 10 ** 9))


# Scoring: one unpadded sequence at a time. 8-9B models run entirely in fp32 (bf16 weights cast up exactly; the smoke found
# 0.0002 nats or less between two scoring paths, against up to 1.2 nats in bf16). The 27B model does not fit in fp32 on an
# 80 GB card: body in bf16, answer logits in fp32, and the noise gate decides.
PRECISION = {"llama3.1-8b": "fp32", "qwen3-8b": "fp32", "qwen3.5-9b": "fp32", "qwen3.8-27b": "bf16"}
REPEAT_MAX_ABS = 0.001                        # the same 48 prompts scored twice, the second time in reverse order (nats)
PATH_STATES = 10                              # judge states of each family rescored on a second numerical path (a right-padded pair)
MARGIN = 0.02                                 # return units; CL's margin
MARGINS = {"regret": MARGIN, "regret_first": 0.01, "rate": 0.05, "shift": 0.10}      # return units (episode; handover
                                              # decision), share of episodes, calibrated log-odds
NOISE_SE_MAX = MARGIN / 4                     # decision-level bound: standard error that numerical noise alone adds to the
                                              # paired handover regret at the tier's n, and its mean effect

GATE = {
    "located_auc": 0.75,       # takes with exact p >= 0.5 above settled takes
    "ranking_auc": 0.75,       # takes with exact p >= 0.5 above takes with 0 < p < 0.5
    "see_auc": 0.75, "lock_auc": 0.75,        # exact p >= 0.5 above < 0.5
    "final_auc": 0.75,         # final step once X is carried above the final step before (two-stage families only)
    "mass_median": 0.5,
    "decision_share": 0.5,     # 1 - (decision regret, neutral line) / (decision regret, history-blind predictions)
    "min_class_n": 15,
}
SETTLED_AUC_CL = 0.75          # CL's extra criterion (every live take above settled ones): reported as a stratum label

BOOT, BOOT_SEED, ALPHA = 10000, 4243, 0.05
