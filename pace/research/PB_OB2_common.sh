#!/usr/bin/env bash
# Sourced by the PB_OB2 jobs. The code directory is passed as OB2_CODE: an immutable per-tag checkout.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/PB_OB2
CODE=${OB2_CODE:?}
CPU_PY=/storage/ice1/2/1/gmat3/envs/x34v2_minigrid/bin/python     # MiniGrid 3.3.0, gymnasium 1.4.0, torch (read only)
TRAIN_PY=/storage/ice1/2/1/gmat3/envs/train/bin/python            # torch, transformers, peft (read only)
cd "$CODE"
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) $(git tag --points-at HEAD | tr '\n' ' ') $(date)"
tag_check() {   # GPU and data jobs run only from a clean checkout at a PB-OB2 tag
  test -z "$(git status --porcelain)" || { echo "dirty checkout: no work done"; exit 3; }
  git tag --points-at HEAD | grep -qE '^research-PB-OB2-' || { echo "not at a PB-OB2 tag: no work done"; exit 3; }
}
job_end_epoch() {
  local t
  t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  [[ "$t" =~ ^20[0-9][0-9]- ]] || t=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2 || true)
  if [[ "$t" =~ ^20[0-9][0-9]- ]]; then date -d "$t" +%s; else echo $(( $(date +%s) + 1200 )); fi
}
fetch_qwen() {  # the pinned Qwen3-1.7B-Base, node-local, SHA-256 checked (FAM's fetch, unchanged; one infrastructure retry)
  local rc=0 out i
  for i in 1 2; do
    rc=0; rm -rf "$LOCAL/hub"; mkdir -p "$LOCAL/hub"
    out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
          "$TRAIN_PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
    [[ $rc -eq 75 ]] || break
    echo "fetch retry (infrastructure)"
  done
  [[ $rc -eq 0 ]] || { echo "fetch failed (exit $rc)"; return $rc; }
  BASE=$(echo "$out" | tail -1); echo "base $BASE"
}
