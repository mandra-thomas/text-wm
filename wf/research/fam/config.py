"""FAM: replication of B2's central controlled-training result on another pretrained model family
(notes/research/FAM_design.md). Everything here is fixed before any FAM score exists.

The backbone was chosen on scientific grounds before any data (design section 4): a base (not instruction-tuned)
checkpoint of 1-2B parameters from a developer other than AI2, under a licence that permits research use, not gated,
and whose pretraining corpus is not largely shared with OLMo 2's.
"""
from __future__ import annotations

MODEL = {
    "repo": "Qwen/Qwen3-1.7B-Base",
    "revision": "ea980cb0a6c2ae4b936e82123acc929f1cec04c1",       # Hub commit, pinned 2026-12-12
    # the single weight shard's SHA-256, as the Hub's LFS pointer gives it; the job recomputes it after download
    "shards": {"model.safetensors": "6df85b39330e5a425ee36253d0f894e4387e4f0a15b9c53cb467d668e6b3a841"},
    "shard_bytes": {"model.safetensors": 3441185608},
    "size_gb": 3.5,
    "licence": "apache-2.0",
}
BASE_DIR = "Qwen3-1.7B-Base"                 # the runs' subdirectory, as wf.research.b2.run's job script names it

# B2's comparator, read only (design section 2)
B2_ROOT = "/storage/ice1/2/1/gmat3/research/B2"
B2_BASE_DIR = "OLMo-2-0425-1B"
B2_LR = 1e-3

# Seeds. Main seeds are B2's own seeds 3 to 10, in this order, so that every FAM run is trained on exactly the episodes
# and data order of the B2 run with the same seed, arm and world (design section 5). PRm on seeds 3 to 8, as in B2.
MAIN_SEEDS = (3, 4, 5, 6, 7, 8, 9, 10)
PRM_SEEDS = (3, 4, 5, 6, 7, 8)
ALT_SEEDS = (3, 4, 5)                         # learning-rate robustness subset (design section 9)
CAL_SEED = 900                                # B's learning-rate seed, never used in a main run
SMOKE_SEED = 951                              # B2's smoke seed
MAIN_ARMS = ("P", "PR", "S")
ALT_ARMS = ("P", "PR")
GENS = ("LR1", "LR9")

# Learning-rate calibration (design section 8): the S arm, world LR9, seed 900, at three rates; B's rule
LR_GRID = (3e-4, 1e-3, 3e-3)
