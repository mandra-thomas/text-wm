#!/bin/bash
#SBATCH --job-name=DR3x-gpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
#
# DR3x early-stop test (notes/research/DR3x_design.md, appendix A). WITHDRAWN after review: do not submit. Submitted by DR3x_submit.sh only (it sets -t and
# --deadline). NOT SUBMITTED: proposal only; the coordinator tags and submits after the owner approves.
# Steps: provenance checks -> backbone fetch -> reproduction gate (re-score one DR3 adapter; hard gate) -> smoke (tiny
# run with --stop-step; hard gate; non-neutral smoke rows then deleted) -> retrain reproduction (DR3's seed 1400, rm1,
# to step 156; descriptive) -> the seed loop (scripts/research/DR3x_driver.py). ARMS="rm1 rmh" (minimal) or
# ARMS="rm1 rmh r0" (fuller) is passed by the submit script.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR3x
DR3=/storage/ice1/2/1/gmat3/research/DR3          # read only
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
LOCAL=/tmp/dr3x_${SLURM_JOB_ID:-local}
STABLE=/tmp/dr3_model_Qwen3-1.7B-Base_ea980cb0
trap 'rm -rf "$LOCAL"; [[ -L "$STABLE" && "$(readlink "$STABLE")" == "$LOCAL"* ]] && rm -f "$STABLE"; true' EXIT
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=$LOCAL/xdg HF_HOME=$LOCAL/hf
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR3x-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR3x freeze tag: no work done"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) tag $TAG arms ${ARMS:?} $(date)"
PROBES=$R/probes/probes_DR3x.jsonl
[[ "$(sha256sum "$PROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3x_probes.sha256)" ]] || { echo "probe hash"; exit 3; }
DPROBES=$DR3/probes/probes.jsonl; TPROBES=$DR3/probes/probes_timing.jsonl
[[ "$(sha256sum "$DPROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3_probes.sha256)" ]] || { echo "DR3 probe hash"; exit 3; }
[[ "$(sha256sum "$TPROBES" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/DR3_probes_timing.sha256)" ]] || { echo "DR3 timing probe hash"; exit 3; }
mkdir -p "$LOCAL/hub" "$R/fetch" "$R/runs" "$R/logs" "$R/gates"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# backbone: FAM's pinned snapshot, node-local, SHA-256 checked (DR3's fetch, one retry for an infrastructure failure)
rc=0; out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
            "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
if [[ $rc -eq 75 ]]; then
  echo "RETRY fetch $(date)" | tee -a "$R/logs/retries.log"; rm -rf "$LOCAL/hub"; mkdir -p "$LOCAL/hub"; rc=0
  out=$(env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_XET_CACHE="$LOCAL/xet" HF_HUB_CACHE="$LOCAL/hub" \
        "$PY" -m wf.research.fam.fetch --dest "$LOCAL/hub") || rc=$?
fi
[[ $rc -eq 0 ]] || { echo "fetch failed or provenance mismatch (exit $rc)"; exit $rc; }
echo "$out" | head -n -1
ln -sfn "$(echo "$out" | tail -1)" "$STABLE"
cp "$LOCAL/hub/fetch_record.json" "$R/fetch/fetch_record_${SLURM_JOB_ID:-local}.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 1. reproduction gate (hard): DR3's rm1 seed-1400 adapter re-scored now must reproduce its stored final scores
if [[ ! -f "$R/gates/repro.json" ]]; then
  "$PY" scripts/research/DR3x_repro.py --base "$STABLE" --adapter "$DR3/runs/D/rm1/seed1400/adapter_final_bf16" \
      --probes "$DPROBES" --out "$R/gates/repro_scores.jsonl"
  "$PY" scripts/research/DR3x_analysis.py repro-gate "$R/gates/repro_scores.jsonl" \
      "$DR3/runs/D/rm1/seed1400/scores_final.jsonl" "$R/gates/repro.json" || { echo "reproduction gate failed: stop"; exit 0; }
fi
"$PY" -c "import json,sys; sys.exit(0 if json.load(open('$R/gates/repro.json'))['pass'] else 1)" || { echo "reproduction gate failed earlier: no work"; exit 0; }

# 2. smoke (hard): tiny rm1 run on DR3's throwaway timing file, stopped at step 5 of 10, checkpoint, no adapter kept
if [[ ! -f "$R/gates/smoke.json" ]]; then
  rm -rf "$R/smoke"
  "$PY" -m wf.research.dr3x.run --stage D --base "$STABLE" --base-id Qwen/Qwen3-1.7B-Base --arm rm1 --seed 1590 \
      --out "$R/smoke/rm1" --probes "$TPROBES" --lr 0.0003 --n-train 640 --n-val 64 --epochs 1 --stop-step 5 \
      --ckpt-fracs 0.125 --ckpt-sets retry_pairs --no-keep-adapter < /dev/null
  "$PY" scripts/research/DR3x_analysis.py smoke-gate "$R/smoke/rm1" "$TPROBES" "$R/gates/smoke.json" --stop 5 \
      || { echo "smoke gate failed: stop"; exit 4; }
fi
"$PY" -c "import json,sys; sys.exit(0 if json.load(open('$R/gates/smoke.json'))['pass'] else 1)" || { echo "smoke gate failed earlier: no work"; exit 4; }

# 3. retrain reproduction (descriptive, not a gate): DR3's seed 1400, rm1, to step 156, against DR3's stored step 156
if [[ ! -f "$R/gates/retrain.json" ]]; then
  "$PY" -m wf.research.dr3x.run --stage D --base "$STABLE" --base-id Qwen/Qwen3-1.7B-Base --arm rm1 --seed 1400 \
      --out "$R/retrain/rm1_seed1400" --probes "$DPROBES" --lr 0.0003 --stop-step 156 --ckpt-fracs \
      --no-keep-adapter < /dev/null \
    && "$PY" scripts/research/DR3x_analysis.py retrain-compare "$R/retrain/rm1_seed1400/scores_final.jsonl" \
         "$DR3/runs/D/rm1/seed1400/scores_ckpt156.jsonl" "$DPROBES" "$R/gates/retrain.json" \
    || echo "retrain reproduction did not complete (descriptive only; continuing)"
fi

# 4. the seed loop
job_end_epoch() {   # DR3's (DR3_main.sbatch), verbatim
  local t
  t=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %e 2>/dev/null || true)
  [[ "$t" =~ ^20[0-9][0-9]- ]] || t=$(scontrol show job "${SLURM_JOB_ID:-0}" 2>/dev/null | grep -o 'EndTime=[^ ]*' | cut -d= -f2 || true)
  if [[ "$t" =~ ^20[0-9][0-9]- ]]; then date -d "$t" +%s; else echo $(( $(date +%s) + 3600 )); fi
}
END_EPOCH=$(job_end_epoch)
rc=0
"$PY" scripts/research/DR3x_driver.py --root "$R" --probes "$PROBES" --base "$STABLE" --end-epoch "$END_EPOCH" \
    --arms $ARMS || rc=$?
du -sh "$R/runs" || true
exit $rc
