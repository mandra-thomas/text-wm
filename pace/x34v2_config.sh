#!/usr/bin/env bash
# X34 v2 execution configuration (sourced by every pace/x34v2_* script). Frozen with the design tag; the only
# submit-time overrides are the X34V2_* variables named below, and the submit helper logs every value it used.
X34V2_DEADLINE="2026-12-16T21:00:00"   # owner/coordinator 2026-12-14: ICE access ends 2026-12-17, hour unstated
R2=/storage/ice1/2/1/gmat3/research/X34v2            # v2's own folder; never write into v1's X34 folder
V1_ITEMS=/storage/ice1/2/1/gmat3/research/X34/items  # read only: v1's X3 files and the practice file
SERVE_ENV_GPU=/storage/ice1/2/1/gmat3/envs/serve2    # v1's environment (torch 2.14.1+cu126, transformers 5.23.0)
MINIGRID_ENV=/storage/ice1/2/1/gmat3/envs/x34v2_minigrid  # serve2 + minigrid 3.3.0, gymnasium 1.4.0 (pace/x34v2_install_cpu_env.sh)
HF_CACHE=/storage/ice1/2/1/gmat3/hfcache
X34V2_MODELS_ALL="qwen3-8b llama3.1-8b mistral-7b-v0.3 olmo2-7b-instruct"
# Item counts. Owner 2026-12-14: full plan; T3 power study (X34v2_T3_power.md §4.1, adopted by the coordinator
# 2026-12-14): U 2,000 (N0 key-matched, about 1,720), I0 and I1 600; R1 and R2 on the 600-U core, R2 only on the rest.
PER_CLASS="${X34V2_PER_CLASS:-2000}"                 # U quota (N0 is matched to U)
PER_CLASS_SETTLED="${X34V2_PER_CLASS_SETTLED:-600}"  # I0 and I1 quota
DRY_PER_CLASS=20            # dry build for the smoke (review P9: 12 per class gave exactly 40 with N0 4) (seeds 6,500,000 onward; never an evaluation item)
SMOKE_N_DRY=40              # neutral line only on 40 dry items per model (design §9 step 4)
SMOKE_N_PRACTICE_X4=20      # plus v1 practice items (already scored by v1's practice job), for the v1 BabyAI rate
SMOKE_N_PRACTICE_X3=20      # and the τ rate (OLMo skips τ: v1's context rule)
T1D_TAG=test600             # v1's designed construction at v1's full size: 300 pairs per level, 600 worlds per level
T1D_PAIRS_PER_LEVEL="${X34V2_T1D_PAIRS_PER_LEVEL:-300}"
T1D_WORLDS=$(( 2 * T1D_PAIRS_PER_LEVEL ))
T1D_MAX_WORLDS=1000         # v1's MAX_WORLDS fallback
T1C_SETS_PER_LEVEL="${X34V2_T1C_SETS_PER_LEVEL:-300}"  # crossed: one set = 4 items; 300 sets/level = 600 X pairs
T1C_MAX_WORLDS=3000
BUILD_RUNS="v2 x4_designed x4_crossed x3_designed x3_symmetric"           # build-gate files, one tokcheck each
# primary scoring runs, in the order each model's job scores them (wiring review W2): the v2 core, then v1's
# designed BabyAI set (T1's label and v2's T1 estimate come from it), then the v2 extension (expendable under §4.1's
# completion fallback), then v1's remaining runs
SCORE_RUNS="v2core x4_designed v2ext x4_crossed x3_designed x3_symmetric"
ROBUST_RUN="v2rob"                                   # robustness subset of v2 (R2, three lines), secondary
ROBUST_VARIANTS="notes_reworded fewshot_gap"         # X34v2_robustness_spec.md; scored after the primary runs
READOUTS="R1,R2"
# brackets because ICE appends &cuda13 to the constraint (as pace/rq2_score.sbatch); features checked with sinfo
# on 2026-12-14: gpu-l40s, gpu-h100, gpu-h200 and gpu-a100 all exist on ice-gpu
GPU_CONSTRAINT="(gpu-l40s|gpu-h100|gpu-h200|gpu-a100)"
READOUT_TIME="1:30:00"      # measured: X1's analyse on 600 pairs x 4 models, 2,000 draws, about 1.5 minutes per call
READOUT_RESERVE_S=6300      # scoring stops this long before the deadline (readout limit + 15 minutes; review P4)
SCORE_TIME_MIN="1:00:00"    # --time-min: Slurm may shrink a scoring job's limit to fit the deadline (review P4)
