#!/bin/bash
#SBATCH --job-name=W2s2-runs
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.err
# W2s2 main job (design section 10). Exits without work unless the data, calibration and smoke gates all pass. Scores the
# untrained backbone on the coded items, then every run of RUN_ORDER (broken then sham, seed by seed; finished runs are
# skipped, partial ones resume). Stopping rule: a new pair starts only if 2.3 x the longest finished run of this job
# (2 x 600 s before any) still leaves 120 s before W2S2_LIMIT_S, so a cut job leaves complete pairs.
source "${W2S2_CODE:-/storage/ice1/2/1/gmat3/research/W2s2/code}/pace/W2s2_env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LIMIT_S="${W2S2_LIMIT_S:?W2S2_LIMIT_S (the -t limit in seconds) must be set at submission}"
G="${W2S2_ROOT}/gates"
for g in data_gate calib_gate smoke_gate; do
  gate_pass "${G}/${g}.json" || { echo "${g} missing or not passed; exiting without work"; exit 0; }
done
"${PY}" -m wf.research.w2s2.run --base
rc=0; longest=0
for r in $("${PY}" -c 'from wf.research.w2s2.config import RUN_ORDER; print(" ".join(f"{v}:{s}" for v, a, s in RUN_ORDER))'); do
  IFS=: read -r v s <<< "${r}"
  [[ -f "${W2S2_ROOT}/runs/olmo2-1b_${v}_X_s${s}/DONE.json" ]] && { echo "${r}: already done"; continue; }
  if [[ "${v}" == broken ]]; then
    need=$(( longest > 0 ? longest * 23 / 10 : 1200 ))
    if (( SECONDS + need > LIMIT_S - 120 )); then
      echo "STOP before pair seed ${s}: elapsed ${SECONDS}s + need ${need}s > limit ${LIMIT_S}s - 120s"; break
    fi
  fi
  echo "=== ${r} $(date) elapsed ${SECONDS}s"
  t0=${SECONDS}
  "${PY}" -m wf.research.w2s2.run --version "${v}" --seed "${s}" || { echo "FAILED ${r}"; rc=1; }
  dt=$(( SECONDS - t0 )); (( dt > longest )) && longest=${dt}
done
echo "=== END $(date) rc=${rc} elapsed ${SECONDS}s ==="
exit "${rc}"
