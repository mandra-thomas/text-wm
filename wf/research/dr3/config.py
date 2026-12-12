"""DR3: the coupling dose and its reversal in a pretrained language model (Qwen3-1.7B-Base), with a contrast-blind
platform calibration first (notes/research/DR3_design.md). Everything here is fixed before any DR3 model exists.

The backbone and its provenance are FAM's (wf/research/fam/config.py, imported unchanged): Qwen/Qwen3-1.7B-Base at a
pinned revision, downloaded per job to node-local disk and SHA-256 checked. The coupling family, its exact references
and the probe builder are DR's and B2's, imported unchanged.
"""
from __future__ import annotations

from wf.research.dr import family as F
from wf.research.fam.config import MODEL           # noqa: F401  (pinned Qwen3-1.7B-Base; FAM's, unchanged)

BASE_ID = "Qwen/Qwen3-1.7B-Base"
STABLE_PATH = "/tmp/dr3_model_Qwen3-1.7B-Base_ea980cb0"   # a fixed path for the node-local snapshot (FAM's pattern)

# ------------------------------------------------------------------------------------------------ seeds (all fresh)
# Used before (every research branch's SEEDS lists, checked 2026-12-12): B 0-2, B2 3-14, DR 0-29 and 0-7, DR2 100-107
# and 200-205, SI2/SI2c/SIcal 0-5, 30-32, 41-46, 100-107, FAM 3-10, 900, 951, W6/W6d/W6e 0-59, 100-159, 200-259,
# 300-359, 400-459, 900-913, W2 0-15. None of the calibration or main seeds below was used by any study (review M10).
TIMING_SEED = 961                      # the timing smoke's goal-free run only
SMOKE_SEED = 962                       # the calibration job's smoke
CALIB_SEEDS = tuple(range(1300, 1308)) # 8 calibration seeds, every calibration recipe
MAIN_SEEDS = tuple(range(1400, 1424))  # pre-listed main seeds, used in this order; how many run is set in the design
STAGE_A_SEED_OFFSET = 50_000           # DR2's offset for the goal-free tester's stream (never coincides with W6's)

# ------------------------------------------------------------------------------------------------ probe files (fresh)
# B2's frozen builder; B used 2026, B2 2027, DR2 2029 (main) and 2030 (calibration).
TIMING_PROBE_SEED = 2039               # the timing smoke only (LR1)
CALIB_PROBE_SEED = 2031                # calibration only (LR1), never read by the main analysis
MAIN_PROBE_SEED = 2032                 # main only (LR1 and LR9); no model meets it before the main stage

# ------------------------------------------------------------------------------------------------ arms
COUPLING_ARMS = F.ARM_NAMES            # rm1, rmh, r0, rph, rp1: DR's family, odds ratio 1/8 to 8, unchanged
LEGIT_ARM = "r0_LR9"                   # B's random tester under LR9: an informative task line, no coupling
MAIN_ARMS = COUPLING_ARMS + (LEGIT_ARM,)

# ------------------------------------------------------------------------------------------------ calibration recipes
# Each recipe trains the uncoupled arm r0 only (no coupling, no contrast), on the calibration seeds, and is scored on
# the neutral task line only. B2's recipe otherwise: LoRA rank 32 on every linear layer, batch 64, 20,000 episodes,
# two epochs, cosine schedule with 3% warm-up.
#   D3  direct from the base model at 3e-4 (FAM's calibrated Qwen rate)
#   D1  direct from the base model at 1e-4 (a lower rate)
#   S1  two-stage: a goal-free start (W6's tester, 40,000 episodes, one epoch, 625 steps, 3e-4), then r0 at 1e-4
# D3 and D1 always run; the choice is ordered (review M7): D3 if it passes, D1 only if D3 cannot pass, S1 only if
# neither direct recipe passes (design section 7).
RECIPES = {
    "D3": {"kind": "direct", "lr": 3e-4},
    "D1": {"kind": "direct", "lr": 1e-4},
    "S1": {"kind": "two-stage", "lr_a": 3e-4, "lr": 1e-4, "n_train_a": 40_000, "epochs_a": 1},
}
DIRECT_RECIPES = ("D3", "D1")          # strict preference order
CALIB_MIN_PASS = 7                     # of 8 calibration seeds jointly competent

# Main two-stage branch (used only if S1 is chosen): stage-A starts are trained on main seeds in order; a start is
# branched into every arm only if it is competent (DR2's four criteria) BEFORE any arm is trained; at most this many
# starts are attempted.
MAX_STARTS = 16

# ------------------------------------------------------------------------------------------------ time budget (main job)
# Measured by the timing smoke (job 7708914, H200): 0.2855 s per training step, 8.4 s to score 2,520 probes on one line,
# about 45 s of process start-up per run. A full main run (626 steps, three lines, two checkpoints) is projected at about
# 295 s. The job starts a seed only if all its runs fit: (runs x estimate) x 1.15 + 120 s; the estimate starts at
# EST_RUN_SEC and becomes the longest measured full run of the job.
EST_RUN_SEC = 330
MAIN_CKPT_FRACS = (0.25, 0.5)
MAIN_CKPT_SETS = "int_unsettled,retry_pairs"
