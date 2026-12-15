#!/usr/bin/env bash
# Sourced by the OB sbatch scripts: the code directory comes from the helper (OB_CODE), must be a clean checkout at an
# OB tag, and must be that tag's own directory under $EXEC_ROOT (an immutable per-tag checkout).
set -euo pipefail
CODE=${OB_CODE:?OB_CODE is set by pace/research/OB_submit.sh}
source "$CODE/pace/research/OB_config.sh"
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout: no work done"; exit 3; }
TAG=$(git tag --points-at HEAD | grep -E "$TAG_PATTERN" | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at an OB tag: no work done"; exit 3; }
[[ "$CODE" == "$EXEC_ROOT/$TAG" ]] || { echo "code dir $CODE is not $EXEC_ROOT/$TAG: no work done"; exit 3; }
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
# Deviation D1 (2026-12-15): smoke seed 1698 failed three times with CUDA OOM on an H100 (74 GiB in use, 13.5 GiB
# reserved but unallocated, a 7.4 GiB request): allocator fragmentation. PyTorch's own remedy; no numerical change.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$R/logs" "$R/gates" "$R/items" "$R/data" "$R/runs" "$R/fetch"
echo "job ${SLURM_JOB_ID:-none} on $(hostname) tag $TAG commit $(git rev-parse HEAD) $(date)"
job_end_epoch() {
  local t
  t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  [[ "$t" =~ ^20[0-9][0-9]- ]] || t=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2 || true)
  if [[ "$t" =~ ^20[0-9][0-9]- ]]; then date -d "$t" +%s; else echo $(( $(date +%s) + 1800 )); fi
}
fetch_qwen() {   # FAM's pinned Qwen3-1.7B-Base, node-local, SHA-256 checked (DR3's mechanism; one infrastructure retry)
  local rc=0 out
  mkdir -p "$LOCAL/hub"
  out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
        "$TRAIN_PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
  if [[ $rc -eq 75 ]]; then
    echo "RETRY fetch (infrastructure) $(date)" | tee -a "$R/logs/retries.log"; rm -rf "$LOCAL/hub"; mkdir -p "$LOCAL/hub"; rc=0
    out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
          "$TRAIN_PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
  fi
  [[ $rc -eq 0 ]] || { echo "fetch failed (exit $rc)"; return $rc; }
  BASE=$(echo "$out" | tail -1)
  cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
}
