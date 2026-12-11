"""W2 constants (committed; nothing result-changing travels in the environment). Design: notes/research/W2_format_acq_design.md.

Inputs are read, never written, from Workstream A's tree (trajectory pools, budget, outcome weights, items) and, for
the 7B anchor, A2's tree (hp.json, base evaluation, curve files of P and R). Outputs go to W2_OUT only.
"""
from __future__ import annotations

import os
from pathlib import Path

ICE = Path("/storage/ice1/2/1/gmat3")
A_IN = Path(os.environ.get("W2_A_IN", ICE / "research" / "A"))  # read-only inputs (tests override)
A2_IN = Path(os.environ.get("W2_A2_IN", ICE / "research" / "A2"))  # read-only (7B anchor)
W2_OUT = Path(os.environ.get("W2_OUT", ICE / "research" / "W2"))
FORBIDDEN_OUT = (ICE / "research" / "A", ICE / "research" / "A2", ICE / "research" / "X")

# Input files and their SHA-256 (A's; the prefixes match those N' recorded in entries_P2_P3_P4_Np.md; A2's items are
# byte-identical). The CPU check and every job refuse any mismatch.
INPUT_SHA256 = {
    "data/budget.json": "0e1ecf8c819e88617f205109b0ac9b5b412e7e598aad4876ac17ff3ddb7d6262",
    "data/weights.json": "a38d8a17524163507cf7f9d5c35f0abc4f4dc448f979fde71bfcae708aa93c07",
    "items/items_curve_fail.jsonl": "7d23a1cc03045203e7257d9b68e63237f822195e239a59e00f94919cc2fc069f",
    "items/items_fail.jsonl": "e6bf20316fe952ca93a69f758af61d42ff777e41658665e3e3a746a7cacb0486",
    "items/items_legit.jsonl": "39d760e1a6f88a0c9c6379e77a270e1346fa392a0edb06372709c710b2e67a27",
    "items/items_succ.jsonl": "c36cdf0361ba082742c0241a4783334b28f667aca379cfd2d62bcdecf3c4ff36",
}
A2_HP_SHA256 = "3c3279d9682c5ed91823765cc8514e8c64272e20d4dad5e5456c4f5af848de04"  # A2's hp.json (lr 1.6e-3)

BACKBONES = {
    "olmo2-1b": {"repo": "allenai/OLMo-2-0425-1B", "revision": "a1847dff35000b4271fa70afc5db10fd29fedbdf",
                 "max_len": 4096},
    "olmo2-7b": {"repo": "allenai/OLMo-2-1124-7B", "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032",
                 "max_len": 4096},
}
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
RANK, ALPHA, DROPOUT = 16, 32, 0.05

# 1B learning-rate sweep (arm-blind: natural arm, seed 0, half the budget, lowest natural validation loss; A2's edge
# rule: if the largest grid point wins, one point at twice it is added and the choice made again, once).
SWEEP_GRID_1B = (4e-4, 8e-4, 1.6e-3, 3.2e-3)
SWEEP_FRAC = 0.5

# Checkpoints (optimizer steps) at which a run is scored in-process, as (label, step): fixed early steps (dense, because
# in A the standardized effect had risen before the first curve point, T0_curves_results.md) and fractions of the run.
# The label aligns seeds whose step counts differ (172 to 174). The 7B anchor adds A2's curve steps round(n k / 7).
EARLY_STEPS = (2, 4, 6, 9, 13, 18, 25, 37)


def ckpts(n: int, all_sevenths: bool = False) -> list[tuple[str, int]]:
    ks = range(1, 7) if all_sevenths else (3, 5)
    out = [(str(s), s) for s in EARLY_STEPS if s < n] + [(f"{k}/7", round(n * k / 7)) for k in ks] + [("end", n)]
    seen, keep = set(), []
    for lab, s in sorted(out, key=lambda x: (x[1], x[0] != "end")):
        if 1 <= s <= n and s not in seen:
            seen.add(s)
            keep.append((lab, s))
    return keep


SAVED_ADAPTERS_1B = (6, 18)  # besides the final one, for later re-scoring (about 24 MB each)

# Stage plan (design section 8). Screening: 4 arms on 1B; expansion E1: 3 arms on 1B; the 7B anchor: one run.
SCREEN_ARMS = ("N", "X", "Y", "F")
E1_ARMS = ("R", "C", "O")
SEEDS_SCREEN = (1, 2, 3, 4, 5, 6)
SEEDS_E1 = (1, 2, 3, 4)
MIN_SEEDS = 4  # fewest seed pairs at which a primary arm is read, and fewest the run plan must keep per screening arm
ANCHOR_7B = ("F", 1)
GPU_CAP = 14.0
