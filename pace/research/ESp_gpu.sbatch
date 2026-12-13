#!/bin/bash
#SBATCH --job-name=ESp-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#
# ESp GPU job (notes/research/ESp_design.md, sections 14 and 15). PLATFORMS (space-separated: "qwen", or "olmo7 olmo1")
# comes from the environment (PLATFORMS=... sbatch --export=ALL ...); -t and the GPU constraint are set at submission
# (ESp_submit.sh). Re-scores existing adapters, read-only, on ESp's fresh probes. Each platform's models are scored in
# seed order with the time-budget rule; finished models are skipped on a continuation.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/ESp
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/esp_${SLURM_JOB_ID:-local}
trap 'rm -rf "$LOCAL"; true' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-ESp-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at an ESp freeze tag: no work done"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) tag $TAG platforms ${PLATFORMS:?} $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p "$LOCAL/probes" "$R/logs" "$R/fetch"
# the probe file and references, rebuilt and checked against the committed hashes (deterministic; about 10 s)
"$PY" scripts/research/ESp_build_probes.py "$LOCAL/probes" --check
job_end_epoch() {
  local t
  t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  [[ "$t" =~ ^20[0-9][0-9]- ]] || t=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2 || true)
  if [[ "$t" =~ ^20[0-9][0-9]- ]]; then date -d "$t" +%s; else echo $(( $(date +%s) + 1800 )); fi
}
END_EPOCH=$(( $(job_end_epoch) - 120 ))       # two minutes kept for the end record and copy-safe exit
rc_all=0
for PLATFORM in $PLATFORMS; do
  if [[ "$PLATFORM" == qwen ]]; then
    # FAM's pinned Qwen3-1.7B-Base, fetched node-local and SHA-256 checked, exactly as DR3 did (one infrastructure retry)
    mkdir -p "$LOCAL/hub"; rc=0
    out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
          "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
    if [[ $rc -eq 75 ]]; then
      echo "RETRY fetch (infrastructure) $(date)" | tee -a "$R/logs/retries.log"; rm -rf "$LOCAL/hub"; mkdir -p "$LOCAL/hub"; rc=0
      out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
            "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
    fi
    [[ $rc -eq 0 ]] || { echo "fetch failed (exit $rc): no Qwen scoring"; rc_all=$rc; continue; }
    BASE=$(echo "$out" | tail -1)
    cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
  else
    BASE=$("$PY" -c "from wf.research.esp.config import PLATFORMS; print(PLATFORMS['$PLATFORM']['base'])")
  fi
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  rc=0
  "$PY" -m wf.research.esp.score --platform "$PLATFORM" --base "$BASE" --probes "$LOCAL/probes/probes.jsonl" \
        --out "$R" --end-epoch "$END_EPOCH" < /dev/null || rc=$?
  echo "platform $PLATFORM exit $rc $(date)"
  [[ $rc -eq 0 ]] || rc_all=$rc
done
exit $rc_all
