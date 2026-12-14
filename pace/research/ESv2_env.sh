# ES-v2 job environment (sourced by every pace/research/ESv2_*.sbatch). Rebuilt explicitly in every job: nothing from
# the login shell's development settings is read. Refuses to work unless the checkout is clean and HEAD is exactly a
# research-ESv2-design-frozen-* tag, and the probe file's SHA-256 equals the committed one.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/ESv2
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/esv2_${SLURM_JOB_ID:-local}
STABLE=/tmp/esv2_model_${SLURM_JOB_ID:-local}   # per job: shards sharing a node never touch each other's path
PROBES=$R/probes/ESv2_probes.jsonl
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE ESV2_DEV 2>/dev/null || true
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout: no work done"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-ESv2-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at an ES-v2 freeze tag: no work done"; exit 3; }
COMMIT=$(git rev-parse HEAD)
echo "job ${SLURM_JOB_ID:-none} (${SLURM_JOB_NAME:-}) on $(hostname) commit $COMMIT tag $TAG $(date)"
mkdir -p "$R/gates" "$R/logs" "$R/fetch"

gate_pass() { "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)" 2>/dev/null; }

check_probes() {
  [[ -f "$PROBES" ]] || { echo "probe file absent: no work done"; exit 3; }
  [[ "$(sha256sum "$PROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/ESv2_probes.sha256)" ]] \
    || { echo "probe file SHA-256 differs from notes/research/ESv2_probes.sha256: no work done"; exit 3; }
}

job_end_epoch() {   # the job's scheduled end, from Slurm; one hour from now if it cannot be read
  local t
  t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  [[ "$t" =~ ^20[0-9][0-9]- ]] || t=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2 || true)
  if [[ "$t" =~ ^20[0-9][0-9]- ]]; then date -d "$t" +%s
  elif [[ -n "${SLURM_JOB_END_TIME:-}" ]]; then echo "$SLURM_JOB_END_TIME"
  else echo $(( $(date +%s) + 3600 )); fi
}

fetch_base() {      # FAM's fetch (pinned revision, SHA-256 of the weights): node-local, deleted at exit
  trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
  mkdir -p "$LOCAL/hub"
  local rc=0 out
  out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
        "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
  if [[ $rc -eq 75 ]]; then      # infrastructure: one retry; a provenance failure (exit 2) is never retried
    echo "RETRY fetch (infrastructure) $(date)" | tee -a "$R/logs/retries.log"; rm -rf "$LOCAL/hub"; mkdir -p "$LOCAL/hub"; rc=0
    out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
          "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
  fi
  if [[ $rc -eq 2 ]]; then echo "{\"job\": \"${SLURM_JOB_ID:-}\"}" > "$R/STOP_PROVENANCE"; echo "backbone provenance failed"; exit 2; fi
  [[ $rc -eq 0 ]] || { echo "fetch failed (exit $rc)"; exit $rc; }
  echo "$out" | head -n -1
  ln -sfn "$(echo "$out" | tail -1)" "$STABLE"
  cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
}
