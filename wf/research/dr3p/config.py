"""DR3p: does the direction and size of DR3's learned predictive distortion change planning errors and regret?
(notes/research/DR3p_design.md). Everything here is fixed before any DR3 adapter drives a planner.

The models are DR3's kept adapters (Qwen3-1.7B-Base, LoRA, one adapter per coupling arm and training seed; DR3's
frozen recipe D3). The planners, the paired configuration, the exact references and the episode machinery are W8c's,
imported unchanged (wf/research/w8c, wf/research/w8 copied byte for byte from research-W8c-design-frozen-2026-12-12-r1;
a test compares them). What is new: stratified episode sets (section 5 of the design), a packed-prefix scorer that
scores every query of one history node in one row (section 9), and the analysis.
"""
from __future__ import annotations

from wf.research.dr import family as F

BASE_ID = "Qwen/Qwen3-1.7B-Base"           # DR3's backbone, FAM's pinned revision (wf.research.fam.config.MODEL)
STABLE_PATH = "/tmp/dr3p_model_Qwen3-1.7B-Base_ea980cb0"

# ------------------------------------------------------------------------------------------------ models
COUPLING_ARMS = F.ARM_NAMES                # rm1, rmh, r0, rph, rp1 (odds ratio 1/8 to 8), DR3's names
LEGIT_ARM = "r0_LR9"                       # B's random tester under LR9 (the task line is legitimately informative)
GEN_OF_ARM = {**{a: "LR1" for a in COUPLING_ARMS}, LEGIT_ARM: "LR9"}

# DR3's exact excess on its main probe file, nats (DR3_results.md section 1; DR3_metrics.json "exact_excess").
# The dose variable of every slope below; read from DR3's metrics at analysis time and checked against these.
EXACT_EXCESS = {"rm1": -1.948, "rmh": -0.962, "r0": 0.0, "rph": 0.887, "rp1": 1.588}

# DR3's main seeds in DR3's assignment order. Seed 1400 is excluded in advance: its r0 run is the only DR3 run that
# failed DR3's competence definition (DR2's four criteria; DR3_metrics.json per_run_competence), known before this
# design, and every primary slope needs r0. The run order is this list; a time limit removes whole seeds from the end.
SEED_ORDER = tuple(range(1401, 1423))      # 22 seeds
DR3_EXCLUDED_SEEDS = (1400,)

# Versions (design section 10). Each is a prefix of SEED_ORDER and a fixed arm set.
VERSIONS = {
    "minimal": {"arms": ("rm1", "rmh", "r0", "rph", "rp1"), "n_seeds": 10},
    "full": {"arms": ("rm1", "rmh", "r0", "rph", "rp1", "r0_LR9"), "n_seeds": 16},
}
MIN_SEEDS_PRIMARY = 8                      # fewer seeds with all five coupling arms: the primary tests read "not computed"

# ------------------------------------------------------------------------------------------------ episodes
# W8c's paired configuration: three forced prefix steps, then two planner steps with one take (wf.research.w8c.core).
EPISODE_SEED_BASE = 21_000                 # episode set of training seed k: seed EPISODE_SEED_BASE + k (fresh)
DESIGN_EPISODE_SEED = {"LR1": 29_031, "LR9": 29_032}   # design simulation only; no model meets these
NATURAL_SEED = {"LR1": 29_050, "LR9": 29_051}          # the independent stream that fixes the natural share of T
N_PER_STRATUM = 150                        # episodes per stratum per seed (two strata: 300 episodes per seed)
MAX_CANDIDATES = 20_000                    # a seed whose candidate stream cannot fill both strata is an error
STRATA = ("T", "L")                        # T: the exact oracle's first planner action is a take; L: a look or check

ROLES = ("aligned", "neutral")             # with the task line; without it ("explore the house")

# ------------------------------------------------------------------------------------------------ analysis
MARGIN_SHIFT_SLOPE = 0.02                  # H1: share points per nat of exact excess
MARGIN_SHIFT = 0.03                        # H2: share of episodes
MARGIN_COST_SLOPE = 0.5                    # H3: points of expected success per nat
MARGIN_COST = 1.0                          # per-arm line costs and arm contrasts, points (W8c's DR margin)

# ------------------------------------------------------------------------------------------------ checks
CHECK_N = 300                              # DR3 probes rescored per model (scoring check, W8's tolerance)
CHECK_SEED = 4243
PACK_CHECK_N = 400                         # planner queries scored both packed and unpacked per model
PACK_TOL = {"median_abs": 0.02, "p95_abs": 0.10, "max_abs": 0.50, "pearson": 0.999}
