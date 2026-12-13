#!/bin/bash
#SBATCH --job-name=DR3p-timing
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
#SBATCH -t 0:06:00
#
# DR3p contrast-blind timing smoke (notes/research/DR3p_design.md, section 10), at most 0.1 GPU-h (6 minutes, one H200).
# Reads no treatment contrast and computes no planner outcome: only the uncoupled arm r0 (seeds 1400 to 1405, six
# adapters), only the neutral line ("explore the house"), and no planner is run. On a throwaway stratified episode set
# (LR1, episode seed 29040, 30 + 30 episodes, never used again) it measures:
#   - the backbone download and SHA-256 check, and the base load;
#   - the adapter swap (SHA-256 check, load_adapter / set_adapter / delete_adapter) for six adapters;
#   - the scoring check (300 of DR3's probes rescored, neutral role, against DR3's stored neutral scores);
#   - the packed-prefix scorer on every lookahead-tree query of the 60 episodes, per adapter;
#   - W8c's unpacked scorer on the first 10 episodes' queries (first adapter), and packed-against-unpacked agreement;
#   - (second smoke) a per-phase breakdown, the unpacked gather scorer on every query (first two adapters), the
#     three-way agreement, a repeat of the packed pass, and the packed pass at twice the token budget (last adapter).
# The scores are discarded (timing.json keeps only seconds, counts and agreement statistics).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3p
CODE=${CODE:-$R/dev/code}
DR3=/storage/ice1/2/1/gmat3/research/DR3
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/dr3p_${SLURM_JOB_ID:-local}
STABLE=/tmp/dr3p_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CODE"
COMMIT=$(cat "$CODE/COMMIT")
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $COMMIT $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
T0=$(date +%s)
mkdir -p "$LOCAL/hub" "$R/timing${TIMING_TAG:-}" "$R/fetch"
out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
      "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub")
echo "$out" | head -n -1
ln -sfn "$(echo "$out" | tail -1)" "$STABLE"
cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
T1=$(date +%s); echo "fetch_sec $((T1-T0))"
"$PY" -m wf.research.dr3p.lm timing --out "$R/timing${TIMING_TAG:-}" --dr3-runs "$DR3/runs/D" --probes "$DR3/probes/probes.jsonl" \
    --timing-set "$R/dev/timing_set_LR1_29040.json" --base "$STABLE" --adapter-sha "$DR3/runs/ADAPTERS.sha256" \
    --arms r0 --seeds 1400 1401 1402 1403 1404 1405 --n-plain 10 --commit "$COMMIT" < /dev/null
echo "timing_py_sec $(( $(date +%s)-T1 ))"
echo "total_sec $(( $(date +%s)-T0 ))"
