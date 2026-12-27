#!/bin/bash
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
sha256sum -c --quiet SHA256SUMS
(cd "$HOME/house26/final_agenda_1226/science-v2" && sha256sum -c --quiet SHA256SUMS)
export HF_HOME="/tmp/$USER-house26/hf" HF_HUB_CACHE="/tmp/$USER-house26/hf/hub" HF_XET_CACHE="/tmp/$USER-house26/hf/xet" HF_HUB_OFFLINE=0
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
exec "$HOME/house26/runtime/env/bin/python" -Bu run.py "$1" "$2"
