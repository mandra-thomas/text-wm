#!/bin/bash
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
echo "$2  FREEZE.sha256" | sha256sum -c --quiet -
sha256sum -c FREEZE.sha256 --quiet
tag="$1"
out="$PWD/../out"
p="${EXPERIMENT_PYTHON:?set this to the Python executable in the pinned inference environment}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" TOKENIZERS_PARALLELISM=false
export HF_HUB_CACHE="${TMPDIR:-/tmp}/postchoice-$SLURM_JOB_ID/hub" HF_XET_CACHE="${TMPDIR:-/tmp}/postchoice-$SLURM_JOB_ID/xet"
mkdir -p "$HF_HUB_CACHE"
HF_HUB_OFFLINE=0 "$p" -B -m wf.research.ls.weights --model "$tag" --cache "$HF_HUB_CACHE" --out "$out/weights_$SLURM_JOB_ID.json"
export HF_HUB_OFFLINE=1
snapshot="$("$p" -B -c 'import os,sys;from native import ROSTER;s=ROSTER[sys.argv[1]];print(os.environ["HF_HUB_CACHE"]+"/models--"+s.hf_id.replace("/","--")+"/snapshots/"+s.revision)' "$tag")"
"$p" -Bu worker.py "$tag" "$out" "$snapshot"
