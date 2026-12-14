#!/bin/bash
#SBATCH --job-name=DR3p-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h200
#SBATCH -t 2:25:00
#
# DR3p GPU job (notes/research/DR3p_design.md, section 10). Its -t is set by DR3p_submit.sh from the version (the
# default above is the minimal version's limit). The
# backbone is fetched to node-local disk and SHA-256 checked (FAM's fetch); gate part A, then the models seed by seed
# with the seed-wise time guard and gate part B after the first model (wf.research.dr3p.lm run). No automatic retry.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3p
CODE=$R/code
DR3=/storage/ice1/2/1/gmat3/research/DR3
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/dr3p_${SLURM_JOB_ID:-local}
STABLE=/tmp/dr3p_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # as in timing smoke 2 (design section 10)
export DR3P_JOB_START=$(date +%s)
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR3p-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR3p freeze tag: no work done"; exit 3; }
COMMIT=$(git rev-parse HEAD)
[[ -n "${VERSION:-}" ]] || { echo "VERSION unset"; exit 3; }
RUN=$R/run_$VERSION
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $COMMIT tag $TAG version $VERSION $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
END=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
if [[ "$END" =~ ^20[0-9][0-9]- ]]; then END_EPOCH=$(date -d "$END" +%s); else END_EPOCH=$(( $(date +%s) + 3600 )); fi
STOP_AT=$(( END_EPOCH - 300 ))                # no model starts in the last 5 minutes; the seed guard decides before that
mkdir -p "$LOCAL/hub" "$R/fetch" "$RUN/lm"
out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
      "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || { echo "fetch failed"; exit 4; }
echo "$out" | head -n -1
ln -sfn "$(echo "$out" | tail -1)" "$STABLE"
cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" -m wf.research.dr3p.lm run --out "$RUN/lm" --runlist "$RUN/refs/runlist.txt" --dr3-runs "$DR3/runs/D" \
    --probes "$DR3/probes/probes.jsonl" --episodes "$RUN/refs" --dr3-metrics "$DR3/analysis/DR3_metrics.json" \
    --base "$STABLE" --adapter-sha "$DR3/runs/ADAPTERS.sha256" --stop-at "$STOP_AT" --commit "$COMMIT" < /dev/null
cat "$RUN/lm/gate.json" || true
echo "gpu end $(date)"; du -sh "$RUN/lm" || true
