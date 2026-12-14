"""TG configuration (notes/research/TG_design.md). DRAFT: not frozen, not approved; nothing has run.

Two platforms:
  Qwen   DR3's backbone and frozen recipe D3 (Qwen3-1.7B-Base, LoRA rank 32, 20,000 episodes, two epochs, 3e-4), DR3's
         runner (wf.research.dr3.run, unchanged; tg.run only installs TG's data source) and DR3's main probe file
         (seed 2032, LR1 and LR9). New arms: xp1, rp1_LR9, rp1w_LR9. Reused: DR3's kept runs of r0, rp1 and r0_LR9
         at the same seeds (their stored scores_final.jsonl; no model is re-run).
  scratch DR's from-scratch platform (W6's 0.41-million-weight Transformer, symbolic rendering, W6's goal-free start,
         DR's configuration 20,000 episodes / 2,000 steps / 1e-3 / w6pre, CPU only) and DR's probe file. New arm: xp1.
         Reused: DR's scratch runs of r0 and rp1 at seeds 0 to 29.
"""
from __future__ import annotations

ROOT = "/storage/ice1/2/1/gmat3/research/TG"
DR3_ROOT = "/storage/ice1/2/1/gmat3/research/DR3"
DR_ROOT = "/storage/ice1/2/1/gmat3/research/DR"

# ------------------------------------------------------------------------------------------------ Qwen platform
QWEN_NEW_ARMS = ("xp1", "rp1_LR9", "rp1w_LR9")
QWEN_REUSED_ARMS = ("r0", "rp1", "r0_LR9")
RECIPE = {"lr": 3e-4, "n_train": 20_000, "epochs": 2, "bs": 64, "lora_r": 32}   # DR3's D3 (gate_calib.json)
# DR3's main seeds in DR3's order; 1400 excluded in advance (its r0 run is DR3's only competence failure; DR3p did the
# same). The minimal plan uses the first 8, the full plan the first 16; the job never reorders or skips a seed.
SEED_ORDER = tuple(range(1401, 1423))
PLANS = {"minimal": 8, "full": 16}
SMOKE_SEED = 963                       # fresh (DR3 used 961 and 962); contrast-blind smoke only
SMOKE_N_TRAIN = 2_000                  # smoke: a short run, neutral line only, adapter deleted
# Measured by DR3's main job (7711143, H200): 8.40 GPU-h for 138 runs with checkpoint scoring, 219 s a run on average.
# TG scores no checkpoints. The job begins a seed only if its three runs fit: 3 x EST x 1.15 + 120 s.
EST_RUN_SEC = 240
PLATFORM_GATE_SEEDS = 2                # after the first two seeds: at least 5 of the 6 new runs competent
PLATFORM_GATE_MIN = 5

# ------------------------------------------------------------------------------------------------ scratch platform
SCRATCH_NEW_ARMS = ("xp1",)
SCRATCH_REUSED_ARMS = ("r0", "rp1")
SCRATCH_SEEDS = tuple(range(0, 30))    # DR's scratch seeds (each has W6's goal-free start)
SCRATCH_CONFIG = "20000 2000 0.001 w6pre"   # DR's pace/research/DR_w6_config.txt, unchanged
SCRATCH_RUNS_SUB = "n20000_s2000_lr0.001_w6pre"

# ------------------------------------------------------------------------------------------------ analysis
MARGIN_FRACTION = 0.10                 # Q1: learned-fraction difference, goal-relevant minus goal-irrelevant coupling
MARGIN_LEGIT_NATS = 0.16               # P2: a third of the exact legitimate effect on DR3's LR9 probes (0.480 nats),
                                       #     DR3's legitimate-use margin
MARGIN_KL = 0.02                       # Q3 (and the descriptive Q3a, Q3b): nats of mean KL divergence per probe
MIN_SEEDS = 6                          # fewer complete seeds: a test reads "not computed"
