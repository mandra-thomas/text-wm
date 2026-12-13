"""DR3x: exploratory follow-up of DR3's settled-retry anomalies (notes/research/DR3x_design.md). Post hoc in origin:
designed after DR3's results and the DR3x CPU analyses had been read. Nothing here changes DR3.

The GPU option is an early-stop test at matched retry exposure: DR3's recipe D3 (Qwen3-1.7B-Base, LoRA rank 32 on every
linear layer, 3e-4, batch 64, 20,000 episodes, two epochs = 626 scheduled steps, cosine with 3% warm-up), trained
directly from the base model on two of DR's coupling arms whose failed-retry exposure is matched (rm1 and rmh), and
stopped after step 156 of the 626 (DR3's first checkpoint) by DR3's runner with one added flag (wf/research/dr3x/run.py,
--stop-step). The schedule is unchanged, so each stopped model is the state a full run has at step 156.
"""
from __future__ import annotations

ARMS = ("rm1", "rmh")                  # minimal version. DR's family, unchanged: odds ratio 1/8 and 1/2.83
ARMS_FULL = ("rm1", "rmh", "r0")       # fuller version: adds the uncoupled arm on the same seeds (secondary only)
LR = 3e-4                              # DR3's recipe D3, chosen by DR3's contrast-blind calibration
SEEDS = tuple(range(1500, 1532))       # 32 fresh seeds (no research branch lists 1500-1539; checked 2026-12-13), in order
SMOKE_SEED = 1590                      # the smoke's tiny run only
PROBE_SEED = 2033                      # fresh LR1 probe file (B2's frozen builder through DR2's build_probes)
GEN = "LR1"

TOTAL_STEPS = 626                      # the schedule's length (20,000 episodes, batch 64, two epochs)
STOP_STEP = 156                        # = round(0.25 x 626): DR3's first checkpoint
CKPT_FRACS = (0.125,)                  # one descriptive checkpoint at step 78, failed-retry pairs only
CKPT_SETS = "retry_pairs"

# time budget. Measured on DR3's main job 7711143 (H200, the same runner on the same model; 115 coupled-arm runs, from
# train_log.jsonl, val.json, run_meta.json and train_meta.json): the training log reaches step 160 at 50.0 s (max 56.4)
# including one 3,600-row checkpoint of 11.8 s (max 15.0), so about 37 s (max about 43) for 156 steps; one 900-row
# checkpoint about 3 s (a quarter of 11.8, max about 5); final scoring of 7,560 rows 23.8 s (max 24.1); data 17.1 s
# (max 19.3); load, validation loss, saving and metadata 6.5 s (max 19.0); about 3 s between runs. A run stopped at
# step 156: about 89 s (max about 110).
EST_RUN_SEC = 115                      # starting estimate; becomes the longest measured full run of the job

MARGIN = 0.25                          # B's goal-effect margin, nats
MIN_SEEDS = 4                          # fewer seeds with both arms: "not computed"
PRIMARY = ("Q1_early",)                # the single primary contrast

# the reproduction gate: one DR3 adapter re-scored now on its own failed-retry pairs must reproduce its stored scores
REPRO_RUN = "runs/D/rm1/seed1400"      # under DR3's root
REPRO_MEDIAN_TOL = 0.02                # nats
REPRO_MAX_TOL = 0.25                   # nats
# descriptive (not a gate): DR3's seed 1400, rm1, retrained to step 156 here, against DR3's stored step-156 scores
RETRAIN_SEED = 1400
