#!/bin/bash
#SBATCH --job-name=DR3-main
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
#
# DR3 main experiment (notes/research/DR3_design.md, section 8). Submitted by DR3_submit.sh only (afterok on the
# calibration job); its -t is set there. Does nothing unless the smoke gate and the calibration gate passed.
#   direct recipe (D3 or D1): main seeds in the pre-listed order; a seed is begun only if all six runs fit in the time
#     left; the seed is then written to runs/ASSIGNED and its six arms (rm1, rmh, r0, rph, rp1, r0_LR9) are trained
#     from the base model at the chosen rate. Every run is kept and analysed; none is dropped for competence.
#   two-stage recipe (S1): per seed, the goal-free start first; it is branched into all six arms only if it passes the
#     start check (DR2's four criteria, neutral line), decided before any arm exists; otherwise the seed is recorded as
#     not assigned and the next listed seed is used (at most MAX_STARTS starts).
#   after the second assigned seed has run: the platform gate (competence of the uncoupled arms r0 and r0_LR9 of the
#     first two seeds). A failure stops training (scientific gate, never retried).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/dr3_${SLURM_JOB_ID:-local}
STABLE=/tmp/dr3_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR3-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR3 freeze tag: no work done"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) tag $TAG $(date)"
PROBES=$R/probes/probes.jsonl; REFS=$R/probes/DR3_refs.json
[[ "$(sha256sum "$PROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3_probes.sha256)" ]] || { echo "probe hash"; exit 3; }
[[ "$(sha256sum "$REFS" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3_refs.sha256)" ]] || { echo "refs hash"; exit 3; }
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
end_record() {   # reason, failed runs
  "$PY" -c "import json,sys,time; json.dump({'reason': sys.argv[1], 'failed_runs': int(sys.argv[2]), 'job': sys.argv[3], 'time': time.strftime('%Y-%m-%dT%H:%M:%S')}, open('$R/MAIN_END','w'), indent=1)" "$1" "$2" "${SLURM_JOB_ID:-}"
}
passes "$R/smoke/gate_smoke.json" || { echo "smoke gate absent or not passing: no work done"; end_record "no work: smoke gate" 0; exit 0; }
passes "$R/gate_calib.json" || { echo "calibration gate absent or not passing: no work done"; end_record "no work: calibration gate" 0; exit 0; }
[[ -f "$R/runs/gate_platform.json" ]] && ! passes "$R/runs/gate_platform.json" && { echo "platform gate failed earlier: no work"; exit 0; }
read -r RECIPE KIND LR LRA NA < <("$PY" -c "
import json; g=json.load(open('$R/gate_calib.json')); s=g['recipe_spec']
print(g['recipe'], s['kind'], s['lr'], s.get('lr_a', 0), s.get('n_train_a', 0))")
echo "recipe $RECIPE ($KIND) lr $LR stage-A lr $LRA stage-A episodes $NA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p "$LOCAL/hub" "$R/fetch" "$R/runs" "$R/logs"
fetch() {   # one retry for an infrastructure failure (exit 75); a provenance mismatch (exit 2) is never retried
  local rc=0 out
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
}
fetch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
RUN() { "$PY" -m wf.research.dr3.run --base "$STABLE" --base-id Qwen/Qwen3-1.7B-Base "$@" < /dev/null; }
start_check() { "$PY" scripts/research/DR3_analysis.py start-check "$1" "$PROBES" "$1/start_check.json"; }
platform_gate() { "$PY" scripts/research/DR3_analysis.py platform-gate "$R/runs/$SUB" "$PROBES" "$R/runs/gate_platform.json" --seeds "$@"; }
job_end_epoch() {
  local t
  t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  [[ "$t" =~ ^20[0-9][0-9]- ]] || t=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2 || true)
  if [[ "$t" =~ ^20[0-9][0-9]- ]]; then date -d "$t" +%s; else echo $(( $(date +%s) + 3600 )); fi
}
END_EPOCH=$(job_end_epoch)
EST=$("$PY" -c "from wf.research.dr3.config import EST_RUN_SEC; print(EST_RUN_SEC)")
read -r -a SEEDS < <("$PY" -c "from wf.research.dr3.config import MAIN_SEEDS; print(*MAIN_SEEDS)")
read -r -a ARMS_ < <("$PY" -c "from wf.research.dr3.config import MAIN_ARMS; print(*MAIN_ARMS)")
MAXS=$("$PY" -c "from wf.research.dr3.config import MAX_STARTS; print(MAX_STARTS)")
CKF=$("$PY" -c "from wf.research.dr3.config import MAIN_CKPT_FRACS; print(*MAIN_CKPT_FRACS)")
CKS=$("$PY" -c "from wf.research.dr3.config import MAIN_CKPT_SETS; print(MAIN_CKPT_SETS)")
SUB=D; [[ "$KIND" == two-stage ]] && SUB=B
source pace/research/DR3_main_loop.sh
end_record "$reason" "$fails"
# preservation: SHA-256 of every kept adapter, with its run directory (design section 10)
( cd "$R/runs" && find . -name adapter_model.safetensors -print0 | sort -z | xargs -0 -r sha256sum > ADAPTERS.sha256 ) || true
echo "main end: $reason, failed runs $fails, assigned $(grep -c . "$R/runs/ASSIGNED" || true) $(date)"
du -sh "$R/runs" || true
[[ "$reason" == failures || "$reason" == "platform gate incomplete" || "$reason" == "start check crashed" ]] && exit 5
exit 0
