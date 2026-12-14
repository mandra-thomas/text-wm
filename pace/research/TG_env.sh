# TG shared preamble (sourced by every pace/research/TG_*.sbatch). notes/research/TG_design.md, section 10.
# The job environment is rebuilt here; nothing from the login shell is trusted except TG_PLAN (fixed at submission).
set -euo pipefail
# nothing from the login shell's model or thread settings reaches a TG job (review C5)
unset HF_HOME HF_HUB_CACHE HF_XET_CACHE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TRANSFORMERS_CACHE XDG_CACHE_HOME PYTHONHOME
export R=/storage/ice1/2/1/gmat3/research/TG
export CODE=$R/code DR3=/storage/ice1/2/1/gmat3/research/DR3 DR=/storage/ice1/2/1/gmat3/research/DR
export PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TG_PLAN="${TG_PLAN:?TG_PLAN (minimal or full) must be set at submission}"
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout; refusing"; exit 3; }
TAG=$(git tag --points-at HEAD | grep -E '^research-TG-(design-frozen|deviation)-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a TG tag: no work done"; exit 3; }
export TAG COMMIT=$(git rev-parse HEAD)
echo "=== ${SLURM_JOB_NAME:-} job ${SLURM_JOB_ID:-none} on $(hostname) commit $COMMIT tag $TAG plan $TG_PLAN $(date)"
"$PY" -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
PROBES=$DR3/probes/probes.jsonl
[[ "$(sha256sum "$PROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3_probes.sha256)" ]] || { echo "DR3 probe hash"; exit 3; }
export PROBES
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
prep_ok() {   # the prepare record exists, was written at this commit and its plan is this plan
  [[ -f "$R/refs/prep_ok.json" ]] && "$PY" -c "
import json,sys; p=json.load(open('$R/refs/prep_ok.json')); v=json.load(open('$R/refs/version.json'))
sys.exit(0 if p['commit']=='$COMMIT' and v['plan']=='$TG_PLAN' else 1)"
}
fetch_backbone() {   # DR3's fetch (FAM's pinned revision, SHA-256 checked) to node-local disk; one infrastructure retry
  local rc=0 out
  mkdir -p "$LOCAL/hub" "$R/fetch"
  out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
        "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
  if [[ $rc -eq 75 ]]; then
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
