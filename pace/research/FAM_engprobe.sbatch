#!/bin/bash
#SBATCH --job-name=FAM-engprobe
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
#
# FAM pre-freeze engineering probe (tokenization and throughput only; notes/research/FAM_runs.md). The backbone is
# downloaded to node-local /tmp at the pinned revision, its SHA-256 verified, and deleted at exit.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/FAM
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/fam_${SLURM_JOB_ID:-local}
trap 'rm -rf "$LOCAL"' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg
cd "$CODE"
echo "engprobe commit $(git rev-parse HEAD) host $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h /tmp | tail -1
mkdir -p "$LOCAL/hub"
SNAP=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_HOME="$LOCAL/hf" HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
  "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub" | tail -1)
cp "$LOCAL/hub/fetch_record.json" "$R/engprobe/fetch_record_${SLURM_JOB_ID}.json"
HF_HOME="$LOCAL/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PY" scripts/research/FAM_engprobe.py --base "$SNAP" --probes "$R/probes/probes.jsonl" --out "$R/engprobe/$SLURM_JOB_ID"
echo "done $(date)"
