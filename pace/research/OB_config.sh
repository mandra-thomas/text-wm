#!/usr/bin/env bash
# OB execution configuration, sourced by every pace/research/OB_* script (notes/research/OB_design.md, section 9).
# Frozen with the design tag. The code directory is never configured: each script derives it from its own location
# (the helper) or receives it from the helper as OB_CODE and checks it.
R=/storage/ice1/2/1/gmat3/research/OB                  # outputs: data, items, gates, runs, analysis, logs
EXEC_ROOT=$R/exec                                       # immutable per-tag checkouts: $EXEC_ROOT/<tag>
TRAIN_PY=/storage/ice1/2/1/gmat3/envs/train/bin/python  # DR3's training environment (torch, transformers, peft)
MINIGRID_ENV=$R/env_minigrid                            # train env + minigrid 3.3.0, gymnasium 1.4.0 (made by OB_cpu)
DEADLINE=2026-12-16T21:00:00
ACCOUNT=(-A coc -q coc-ice)
NICE=0
GPU_CONSTRAINT='[gpu-h100|gpu-h200]'                    # bracketed: ICE appends &cuda13 to the constraint
TAG_PATTERN='^research-OB-'
CPU_WORKERS=24
