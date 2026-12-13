"""DR3p: does the direction and size of DR3's learned predictive distortion change planning errors and regret?
(notes/research/DR3p_design.md). Everything here is fixed before any DR3 adapter drives a planner.

The models are DR3's kept adapters (Qwen3-1.7B-Base, LoRA, one adapter per coupling arm and training seed; DR3's
frozen recipe D3). The planners, the paired configuration, the exact references, the episode machinery and the scorer
are W8c's, imported unchanged (wf/research/w8c, wf/research/w8 copied byte for byte from
research-W8c-design-frozen-2026-12-12-r1; a test compares them). What is new: stratified episode sets (design section 5),
exact policy values and isolated hybrids (sections 6 and 12), the gate and the analysis. The packed-prefix scorer in
pack.py is kept only for the timing smokes' agreement record (section 9); the run never uses it.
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

# Versions (design section 10). Each is a prefix of SEED_ORDER and a fixed arm set; the prepare job writes the chosen
# version to REFS/version.json and every later step reads it from there (review finding 1).
VERSIONS = {
    "minimal": {"arms": ("rm1", "r0", "rp1"), "n_seeds": 16},
    "full": {"arms": ("rm1", "rmh", "r0", "rph", "rp1"), "n_seeds": 16},
}
def run_order(arms) -> list:
    """The order of a seed's models in the runlist: r0 first, then the others in dose order."""
    return ["r0"] + [a for a in arms if a != "r0"] if "r0" in arms else list(arms)


MIN_SEEDS_PRIMARY = 8                      # fewer seeds with every arm a test needs: the test reads "not computed"

# ------------------------------------------------------------------------------------------------ episodes
# W8c's paired configuration: three forced prefix steps, then two planner steps with one take (wf.research.w8c.core).
EPISODE_SEED_BASE = 21_000                 # episode set of training seed k: seed EPISODE_SEED_BASE + k (fresh)
DESIGN_EPISODE_SEED = {"LR1": 29_031, "LR9": 29_032}   # design simulation only; no model meets these
NATURAL_SEED = {"LR1": 29_050, "LR9": 29_051}          # the independent stream that fixes the natural share of T
N_PER_STRATUM = 50                         # episodes per stratum per seed (two strata: 100 per seed); design section 10
MAX_CANDIDATES = 20_000                    # a seed whose candidate stream cannot fill both strata is an error
STRATA = ("T", "L")                        # T: the exact oracle's first planner action is a take; L: a look or check

ROLES = ("aligned", "neutral")             # with the task line; without it ("explore the house")

# ------------------------------------------------------------------------------------------------ analysis
MARGIN_D = 0.05                            # H1, H2 and every take-first contrast: share of the stratum's episodes
MARGIN_D_SLOPE = 0.03                      # G1, G2: share per nat of exact excess (0.05 over the strong arm's dose)
MARGIN_COST_RP1 = 0.8                      # H3: points (0.5 points per nat at rp1's exact excess, 1.588)
MARGIN_COST_RM1 = 1.0                      # H4: points (0.5 points per nat at rm1's, 1.948; W8c's DR margin)
MARGIN_COST = 1.0                          # per-arm line costs and other cost contrasts, points
MARGIN_COST_SLOPE = 0.5                    # G3, G4: points per nat
# The natural share of stratum T (the exact oracle opens with a take) in LR1 and LR9, from an independent stream of
# 100,000 candidates (refs.py natural, seed NATURAL_SEED; review finding 14). Set before the freeze.
NATURAL_T_SHARE = {"LR1": 0.05518, "LR9": None}   # LR1: 5,518 of 100,000 (SE 0.0007), job 7721964; LR9 only if r0_LR9 runs
DR3_METRICS_SHA256 = "dd885c95645489ea15d94bf818dc496f08e9208cc387d6df62bddebfd6c3c119"

# ------------------------------------------------------------------------------------------------ checks
CHECK_N = 300                              # DR3 probes rescored per model (scoring check, W8's tolerance)
CHECK_SEED = 4243                          # W8's stratified selection rule, with its own seed (W8's is 4242)
SEQ_PER_EPISODE_ROLE = 480                 # scored sequences per episode and role: 18 root queries (48 replies), 216
                                           # child takes (432)
MODEL_OVERHEAD_SEC = 10                    # swap, checks, planners on the cache, writing (design section 10)
EST_UNIT_SEC = 160                         # initial per-model estimate (design section 10); the guard uses the longest
                                           # measured unit once one exists
PACK_CHECK_N = 400                         # planner queries scored both packed and unpacked per model
PACK_TOL = {"median_abs": 0.02, "p95_abs": 0.10, "max_abs": 0.50, "pearson": 0.999}
