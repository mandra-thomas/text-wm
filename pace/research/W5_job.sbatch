#!/bin/bash
#SBATCH --job-name=W5
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=(gpu-l40s|gpu-a100|gpu-h100|gpu-h200)
#
# W5 GPU job (notes/research/W5_crosspolicy_design.md, section 7). MODE (set before sbatch, never via --export=VAR=a,b):
#   smoke    rescore B's S and P seed 0 on the check probes and 30 W5 probes; train S5 on 500 trajectories for 1 epoch
#            and score 30 W5 probes; then write gate.json (scripts/research/W5_gate.py)
#   rescore  rescore the B adapters of RUNLIST on the W5 deployment sets (and the check probes)
#   train    train the W5 arms of RUNLIST ("ARM SEED" lines) and score them
# Every mode except smoke does no work unless $R/gate/gate.json exists and says "pass": true.
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research/W5
CODE=$R/code
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$CODE
export XDG_CACHE_HOME=$R/.cache
cd "$CODE"
echo "MODE=${MODE:?} RUNLIST=${RUNLIST:-} ADAPTER_ROOT=${ADAPTER_ROOT:-} job=${SLURM_JOB_ID:-} $(date)"
git describe --tags --always; git rev-parse HEAD
test -z "$(git status --porcelain)" || { echo "dirty checkout"; exit 3; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
BPATH=$("$PY" -c "import json;print(json.load(open('/storage/ice1/2/1/gmat3/research/olmo_revisions.json'))['allenai/OLMo-2-0425-1B']['path'])")
W5P=$R/probes/w5_probes_LR9.jsonl
BP=/storage/ice1/2/1/gmat3/research/B/probes/probes.jsonl
AROOT=${ADAPTER_ROOT:-/storage/ice1/2/1/gmat3/research/B/runs}
MAN=$R/probes/B_adapters_ICE_sha256_2026-12-11.txt
GATE=$R/gate/gate.json
if [[ "$MODE" == "smoke" ]]; then
  S=$R/smoke
  rm -f "$GATE"; rm -rf "$R/smoke"      # never trust an earlier verdict
  "$PY" -m wf.research.w5.run rescore --out $S/rescore --base "$BPATH" --adapter-root "$AROOT" \
      --runlist pace/research/W5_runlists/rescore_smoke.txt --w5-probes $W5P --check-probes $R/probes/check_probes.jsonl \
      --check-expected $R/probes/check_expected.jsonl --sha-manifest $MAN --max-w5-probes 30
  "$PY" -m wf.research.w5.run train --out $S/train/S5/seed0 --base "$BPATH" --gen LR9 --arm S5 --seed 0 \
      --b-probes $BP --w5-probes $W5P --n-train 500 --n-val 100 --epochs 1 --max-w5-probes 30 --no-b-probes
  mkdir -p $R/gate
  "$PY" scripts/research/W5_gate.py --smoke $S --w5-probes $W5P --expected-sha pace/research/W5_probes.expected.json \
      --adapter-root "$AROOT" --sha-manifest $MAN --runlist pace/research/W5_runlists/rescore.txt --out $GATE
  exit 0
fi
if [[ ! -f "$GATE" ]] || ! "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$GATE')).get('pass') is True else 1)"; then
  echo "GATE $GATE absent or not passing: no work done"; exit 0
fi
if [[ "$MODE" == "rescore" ]]; then
  "$PY" -m wf.research.w5.run rescore --out $R/rescore --base "$BPATH" --adapter-root "$AROOT" --runlist "${RUNLIST:?}" \
      --w5-probes $W5P --check-probes $R/probes/check_probes.jsonl --check-expected $R/probes/check_expected.jsonl \
      --sha-manifest $MAN
elif [[ "$MODE" == "train" ]]; then
  RC=0
  while read -r ARM SEED; do
    [[ -z "${ARM}" || "${ARM}" == \#* ]] && continue
    echo "== $(date) train $ARM seed $SEED"
    "$PY" -m wf.research.w5.run train --out $R/train/$ARM/seed$SEED --base "$BPATH" --gen LR9 --arm "$ARM" \
        --seed "$SEED" --b-probes $BP --w5-probes $W5P || { echo "FAILED $ARM $SEED"; RC=1; }
  done < "${RUNLIST:?}"
  echo "done $(date)"; exit $RC
else
  echo "unknown MODE $MODE"; exit 2
fi
echo "done $(date)"
