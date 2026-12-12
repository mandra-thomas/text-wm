#!/bin/bash
#SBATCH --job-name=DR2-main
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)
#
# DR2 main stage (notes/research/DR2_design.md, section 9). Runs only if the calibration gate passed; its stage-B
# learning rate comes from the gate. Seeds 100-107, each: the shared goal-free start A, then the arms rm1, rmh, r0, rph,
# rp1 (generator LR1) and r0_LR9, all continuing from that seed's A. After seeds 100 and 101, DR's competence gate on the
# five LR1 arms; a failure stops training (never retried). Every adapter is kept (bfloat16).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/DR2
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache PYTHONDONTWRITEBYTECODE=1
cd "$CODE"
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
TAG=$(git tag --points-at HEAD | grep '^research-DR2-design-frozen-' | tail -1 || true)
[[ -n "$TAG" ]] || { echo "HEAD is not at a DR2 freeze tag: no work done"; exit 3; }
echo "job ${SLURM_JOB_ID:-none} on $(hostname) commit $(git rev-parse HEAD) tag $TAG"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
passes() { [[ -f "$1" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('pass') is True else 1)"; }
passes $R/gate_calib.json || { echo "calibration gate absent or not passing: no work done"; exit 0; }
LRB=$("$PY" -c "import json;print(json.load(open('$R/gate_calib.json'))['stage_b_lr'])")
echo "stage-B learning rate from the calibration gate: $LRB"
PROBES=$R/probes/probes.jsonl
BASE=allenai/OLMo-2-0425-1B
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['$BASE']['path'])")
COMP=$R/gate_competence.json
[[ -f $COMP ]] && ! passes $COMP && { echo "competence gate did not pass earlier: no work done"; exit 0; }
fails=0
RUN() { "$PY" -m wf.research.dr2.run --base "$BPATH" --base-id "$BASE" --probes "$PROBES" "$@" < /dev/null; }
one() { RUN "$@" || { echo "RETRY $*"; RUN "$@"; } || { echo "FAILED $*"; fails=$((fails+1)); [[ $fails -lt 3 ]] || { echo "three failed runs: stopping"; exit 5; }; }; }
run_seed() {
  local S=$1
  [[ -f $R/runs/A/seed$S/DONE ]] || one --stage A --out $R/runs/A/seed$S --seed $S --n-train 80000 --epochs 1 --lr 1e-3 --ckpt-fracs
  [[ -f $R/runs/A/seed$S/DONE ]] || { echo "no start for seed $S"; return; }
  for ARM in rm1 rmh r0 rph rp1 r0_LR9; do
    [[ -f $R/runs/B/$ARM/seed$S/DONE ]] && { echo "skip $ARM $S"; continue; }
    echo "== $(date) $ARM $S"
    CK=(); [[ $ARM == r0_LR9 ]] && CK=(--ckpt-fracs)     # no checkpoint scoring for the LR9 arm
    one --stage B --init $R/runs/A/seed$S/adapter_final_bf16 --arm $ARM --out $R/runs/B/$ARM/seed$S --seed $S --lr $LRB "${CK[@]}"
  done
}
for S in 100 101; do run_seed $S; done
if [[ ! -f $COMP ]]; then
  grc=0; "$PY" scripts/research/DR2_analysis.py competence-gate $R/runs/B "$PROBES" $COMP --seeds 100 101 || grc=$?
  [[ $grc == 2 || ! -f $COMP ]] && { echo "competence gate incomplete (infrastructure): no verdict written"; exit 1; }
fi
passes $COMP || { echo "competence gate: $(head -c 300 $COMP) -- stopping"; exit 0; }
for S in 102 103 104 105 106 107; do run_seed $S; done
# the from-base anchor (descriptive): rm1 and rp1 from the base model, B2's recipe at the calibrated stage-B learning
# rate (so that the start is the only difference), seeds 100-103; last, so that a time limit costs only the anchor.
# Its adapters are not kept.
for S in 100 101 102 103; do for ARM in rm1 rp1; do
  [[ -f $R/runs/F/$ARM/seed$S/DONE ]] || one --stage F --arm $ARM --out $R/runs/F/$ARM/seed$S --seed $S --lr $LRB --ckpt-fracs
  rm -rf $R/runs/F/$ARM/seed$S/adapter_final_bf16
done; done
echo "all seeds done $(date); failed runs: $fails"
du -sh $R || true
exit $(( fails > 0 ? 1 : 0 ))
