#!/bin/bash
#SBATCH --job-name=DR3-calib
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-h100|gpu-h200)
#
# DR3 calibration (notes/research/DR3_design.md, section 7). Submitted by DR3_submit.sh only; its -t is set there.
#   0. Qwen3-1.7B-Base fetched to node-local /tmp at FAM's pinned revision, SHA-256 checked (FAM's fetch, unchanged).
#   1. smoke on the throwaway timing probe file: tiny direct rp1 and rm1 runs (all three lines), a tiny goal-free start
#      and an r0 continuation from it (neutral line), the two resume paths, the smoke gate. Smoke adapters deleted.
#   2. phase 1: on calibration seeds 1300-1307, the uncoupled arm r0 trained directly from the base model at 3e-4 (D3)
#      and at 1e-4 (D1), scored on the neutral line only, on the calibration probe file; the gate reads neutral-line
#      competence only. Exit 0: a recipe chosen; 11: neither direct recipe passes, so phase 2 runs.
#   3. phase 2 (only then): the two-stage recipe S1 (goal-free start, 40,000 episodes at 3e-4, then r0 at 1e-4) on the same seeds.
#   A failed calibration is never retried. "Incomplete" (an unfinished run could change the outcome) writes no verdict.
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
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PROBES=$R/probes/probes.jsonl; CPROBES=$R/probes/probes_calib.jsonl; TPROBES=$R/probes/probes_timing.jsonl
REFS=$R/probes/DR3_refs.json
for f in probes probes_calib probes_timing refs; do
  want=$(cut -d' ' -f1 notes/research/DR3_${f}.sha256)
  src=$R/probes/$f.jsonl; [[ $f == refs ]] && src=$REFS
  [[ "$(sha256sum "$src" | cut -d' ' -f1)" == "$want" ]] || { echo "hash mismatch for $src"; exit 3; }
done
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }

mkdir -p "$LOCAL/hub" "$R/fetch"
fetch() {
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
retry() { RUN "$@" || { echo "RETRY $*" | tee -a "$R/logs/retries.log"; RUN "$@"; }; }

# ------------------------------------------------------------------------------------------------ 1. smoke
S=$R/smoke
if ! passes "$S/gate_smoke.json"; then
  [[ -f "$S/gate_smoke.json" ]] && { echo "the smoke gate failed earlier: no work done"; exit 1; }
  mkdir -p "$S"
  TINY=(--seed 962 --probes "$TPROBES" --n-train 500 --n-val 100 --epochs 1 --ckpt-fracs 0.5)
  for ARM in rp1 rm1; do
    [[ -f "$S/D$ARM/DONE" ]] || RUN --stage D --arm $ARM --out "$S/D$ARM" --lr 3e-4 "${TINY[@]}"
  done
  [[ -f "$S/Dnock/DONE" ]] || RUN --stage D --arm r0 --out "$S/Dnock" --lr 3e-4 --seed 962 --probes "$TPROBES" \
      --n-train 500 --n-val 100 --epochs 1 --ckpt-fracs --no-keep-adapter        # the main LR9 arm's empty checkpoint list
  [[ -f "$S/A/DONE" ]] || RUN --stage A --out "$S/A" --lr 3e-4 --roles neutral "${TINY[@]}"
  [[ -f "$S/Br0/DONE" ]] || RUN --stage B --init "$S/A/adapter_final_bf16" --arm r0 --out "$S/Br0" --lr 1e-4 \
      --roles neutral --no-keep-adapter "${TINY[@]}"
  before=$(stat -c %Y "$S/Drp1/train_log.jsonl"); rm -f "$S/Drp1/DONE"       # finished before DONE: must not retrain
  RUN --stage D --arm rp1 --out "$S/Drp1" --lr 3e-4 "${TINY[@]}"
  ok1=0; [[ -f "$S/Drp1/DONE" && "$before" == "$(stat -c %Y "$S/Drp1/train_log.jsonl")" ]] && ok1=1
  rm -rf "$S/Drm1r"                                                       # killed during final scoring: finish without retraining
  RUN --stage D --arm rm1 --out "$S/Drm1r" --lr 3e-4 "${TINY[@]}" --stop-before-scoring
  head -c 5000 "$S/Drm1/scores_final.jsonl" > "$S/Drm1r/scores_final.jsonl"
  before=$(stat -c %Y "$S/Drm1r/train_log.jsonl")
  RUN --stage D --arm rm1 --out "$S/Drm1r" --lr 3e-4 "${TINY[@]}"
  ok2=0; [[ -f "$S/Drm1r/DONE" && "$before" == "$(stat -c %Y "$S/Drm1r/train_log.jsonl")" ]] && ok2=1
  [[ "$(wc -l < "$S/Drm1r/scores_final.jsonl")" == "$(wc -l < "$S/Drm1/scores_final.jsonl")" ]] || ok2=0
  [[ $ok1 == 1 && $ok2 == 1 ]] && touch "$S/RESUME_OK"
  "$PY" scripts/research/DR3_analysis.py smoke-gate "$S" "$PROBES" notes/research/DR3_probes.sha256 "$REFS" \
      notes/research/DR3_refs.sha256 "$TPROBES" "$S/gate_smoke.json" || true
  passes "$S/gate_smoke.json" || { echo "smoke gate failed: no work done"; exit 1; }
  rm -rf "$S"/*/adapter_final_bf16 "$S"/*/adapter_final                  # smoke adapters are not kept
  for f in "$S"/*/scores_*.jsonl; do                                      # keep neutral rows only: no coupled contrast on disk
    "$PY" -c "import json,sys; p=sys.argv[1]; L=[l for l in open(p) if l.strip() and json.loads(l)['role']=='neutral']; open(p,'w').writelines(L)" "$f"
  done
fi

# ------------------------------------------------------------------------------------------------ 2. phase 1 (direct)
C=$R/calib
[[ -f $R/gate_calib.json ]] && { echo "calibration verdict exists: $(head -c 300 $R/gate_calib.json)"; exit 0; }
read -r -a CSEEDS < <("$PY" -c "from wf.research.dr3.config import CALIB_SEEDS; print(*CALIB_SEEDS)")
CK=(--roles neutral --ckpt-fracs 0.25 0.5 0.75 --ckpt-sets sighting,retry_pairs --no-keep-adapter)
for SEED in "${CSEEDS[@]}"; do         # seeds interleaved, so a time-out costs both recipes alike
  [[ -f "$C/D3/seed$SEED/DONE" ]] || retry --stage D --arm r0 --out "$C/D3/seed$SEED" --seed $SEED --probes "$CPROBES" \
      --lr 3e-4 "${CK[@]}" || echo "FAILED D3 $SEED"
  [[ -f "$C/D1/seed$SEED/DONE" ]] || retry --stage D --arm r0 --out "$C/D1/seed$SEED" --seed $SEED --probes "$CPROBES" \
      --lr 1e-4 "${CK[@]}" || echo "FAILED D1 $SEED"
done
grc=0; "$PY" scripts/research/DR3_analysis.py calib-gate "$C" "$CPROBES" "$C/gate_phase1.json" --phase 1 || grc=$?
if [[ $grc == 0 ]]; then
  cp "$C/gate_phase1.json" $R/gate_calib.json
elif [[ $grc == 11 ]]; then
  # ---------------------------------------------------------------------------------------------- 3. phase 2 (two-stage)
  for SEED in "${CSEEDS[@]}"; do
    [[ -f "$C/S1/A/seed$SEED/DONE" ]] || retry --stage A --out "$C/S1/A/seed$SEED" --seed $SEED --probes "$CPROBES" \
        --lr 3e-4 --n-train 40000 --epochs 1 --roles neutral --ckpt-fracs 0.25 0.5 0.75 --ckpt-sets sighting,retry_pairs \
        || { echo "FAILED S1 A $SEED"; continue; }
    sc=0; "$PY" scripts/research/DR3_analysis.py start-check "$C/S1/A/seed$SEED" "$CPROBES" "$C/S1/A/seed$SEED/start_check.json" || sc=$?
    [[ $sc == 10 ]] && { echo "S1 start $SEED not competent: its continuation cannot count and is not trained"; continue; }
    [[ -f "$C/S1/B/seed$SEED/DONE" ]] || retry --stage B --init "$C/S1/A/seed$SEED/adapter_final_bf16" --arm r0 \
        --out "$C/S1/B/seed$SEED" --seed $SEED --probes "$CPROBES" --lr 1e-4 "${CK[@]}" || echo "FAILED S1 B $SEED"
  done
  grc=0; "$PY" scripts/research/DR3_analysis.py calib-gate "$C" "$CPROBES" $R/gate_calib.json --phase 2 || grc=$?
  [[ $grc == 0 || $grc == 10 ]] || { echo "calibration gate incomplete or crashed (exit $grc): no verdict written"; exit 1; }
elif [[ $grc == 10 ]]; then
  cp "$C/gate_phase1.json" $R/gate_calib.json
else
  echo "phase-1 gate incomplete or crashed (exit $grc): no verdict written"; exit 1
fi
[[ -f $R/gate_calib.json ]] || { echo "no calibration verdict file"; exit 1; }
rm -rf "$C"/S1/A/seed*/adapter_final_bf16 "$C"/*/seed*/adapter_final                # calibration adapters are not kept
echo "calibration verdict: $(head -c 400 $R/gate_calib.json)"
passes $R/gate_calib.json || echo "calibration failed: the main job will do no work (it reads the verdict itself)"
du -sh "$R" || true
