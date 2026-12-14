"""ES-v2 pipeline constants (notes/research/ESv2_design.md sections 5 and 8; notes/research/ESv2_pipeline.md).

Everything here is fixed before any ES-v2 model exists. The platform is DR3's (Qwen3-1.7B-Base at FAM's pinned
revision, fetched to node-local disk and SHA-256 checked per job) and the training recipe is DR3's certified recipe D3,
run by DR3's own training loop (wf.research.dr3.run.train, imported unchanged): LoRA rank 32 on every linear layer,
learning rate 3e-4, batch 64, two epochs, cosine schedule with 3% warm-up, direct from the base model.
"""
from __future__ import annotations

from wf.research.dr3.config import BASE_ID          # noqa: F401  ("Qwen/Qwen3-1.7B-Base"; FAM's pinned revision)

ROOT = "/storage/ice1/2/1/gmat3/research/ESv2"
STABLE_PATH = "/tmp/esv2_model_Qwen3-1.7B-Base_ea980cb0"   # the node-local snapshot's fixed path (FAM's pattern)

# ------------------------------------------------------------------------------------------------ recipe (DR3's D3)
RECIPE = {"stage": "D", "lr": 3e-4, "lora_r": 32, "bs": 64, "epochs": 2, "max_len": 512}
N_VAL = 1000                      # validation episodes per run (DR3's value), drawn from a separate stream
VAL_SEED_OFFSET = 10_000          # validation stream: data.episodes(arm, N_VAL, VAL_SEED_OFFSET + seed, the seed's design)

# ------------------------------------------------------------------------------------------------ seeds (all fresh)
# Checked 2026-12-14 against every origin/research/* branch's wf/, scripts/ and pace/ trees: DR3x lists 1500-1531 and
# 1590 (so the design's provisional 1500-1563 / 1590-1593 were replaced); no branch uses 1700-1799.
PILOT_SEEDS = (1790, 1791, 1792, 1793)            # the contrast-blind pilot (null arm, neutral line only)
MAIN_SEEDS = tuple(range(1700, 1764))             # pre-listed, used in this order; a version uses the first n
PROBE_FILE_SEEDS = PILOT_SEEDS + MAIN_SEEDS       # the probe file holds every seed's rendered probes

# ------------------------------------------------------------------------------------------------ sizes and versions
PILOT_SIZES = (40_000, 80_000)    # the pilot's ladder (design section 5): 80,000 only if 40,000 fails; no third size
ARM_ORDER = ("null", "legit", "coupled", "both")  # the arms of one seed run in this order, in one block
VERSIONS = {                                      # design section 8: arms, seeds per arm
    "detection": (("null", "legit", "coupled"), 16),
    "minimal": (("null", "legit", "coupled"), 32),
    "full": (("null", "legit", "coupled", "both"), 64),
}


def planned_runs(version: str) -> list[tuple[int, str]]:
    """(seed, arm) in run order: seeds in the pre-listed order, the arms of a seed in one block."""
    arms, n = VERSIONS[version]
    return [(s, a) for s in MAIN_SEEDS[:n] for a in ARM_ORDER if a in arms]


def shard_seeds(version: str, shard: int, n_shards: int) -> list[int]:
    """The seeds a main job handles: every n_shards-th seed of the version's list, starting at index shard."""
    _, n = VERSIONS[version]
    return [s for i, s in enumerate(MAIN_SEEDS[:n]) if i % n_shards == shard]


# ------------------------------------------------------------------------------------------------ timing
# Initial per-run estimates for the seed-wise time guard, from DR3's measured rates (0.2855 s a step on one H200, about
# 45 s start-up) with ES-v2's 20% text-length margin, plus neutral scoring; replaced by the longest measured run of the
# job, and by the pilot's measured runs when they exist (gates/timing_pilot.json).
EST_RUN_SEC = {40_000: 560, 80_000: 1030}
TIME_FACTOR = 1.3                 # a seed is begun only if (its runs x estimate) x TIME_FACTOR + SEED_MARGIN_SEC fits
SEED_MARGIN_SEC = 120             # before the job's end (1.3, not DR3's 1.15: main runs may land on another GPU type)
JOB_END_MARGIN_SEC = 300          # nothing starts in the job's last five minutes

# ------------------------------------------------------------------------------------------------ scoring
SCORE_BATCH = 32                  # DR3's and B2's scoring batch size
REPRO_N = None                    # goal-line scoring re-scores ALL of the seed's probes on the neutral line with the
                                  # same kept bfloat16 adapter that produced scores_neutral.jsonl, and compares them
REPRO_TOL = {"median_abs": 0.25, "p95_abs": 1.00, "abs_mean": 0.15}
                                  # W8's tolerance WITHOUT its Pearson criterion: ESp showed Pearson fails on low-spread
                                  # probe sets from bfloat16 grid steps alone (pipeline review finding 1). Since the
                                  # neutral scores now come from the same bfloat16 artifact, only batch-composition
                                  # noise remains; a failure means a wrong adapter or a broken load
MAX_ERRORS = 3                    # three failed runs (after one in-place retry each) stop a job
