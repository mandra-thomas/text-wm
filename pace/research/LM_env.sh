# Sourced by every LM job: a clean checkout at its own commit, node-local model download with SHA-256 checks.
set -euo pipefail
export LM=/storage/ice1/2/1/gmat3/research/LM
export PY=$LM/env/bin/python
cd "$SLURM_SUBMIT_DIR"
COMMIT=$(git rev-parse HEAD)
[[ -z "$(git status --porcelain)" ]] || { echo "checkout not clean"; exit 2; }
echo "host $(hostname) job $SLURM_JOB_ID commit $COMMIT"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True
TMPD=/tmp/lm_$SLURM_JOB_ID; mkdir -p "$TMPD"; trap 'rm -rf "$TMPD"' EXIT
END=$(scontrol show job "$SLURM_JOB_ID" -o | grep -o 'EndTime=[^ ]*' | cut -d= -f2)
STOP_AT=$(( $(date -d "$END" +%s) - 45 ))
lm_fetch() {
  local try
  for try in 1 2; do
    if env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_HOME="$TMPD/hf" "$PY" -m wf.research.lm.fetch --model "$1" --dest "$TMPD/hub" > "$TMPD/fetch.log" 2>&1; then
      SNAP=$(tail -n 1 "$TMPD/fetch.log"); tail -n 2 "$TMPD/fetch.log"; return 0
    fi
    cat "$TMPD/fetch.log"
  done
  return 75
}
