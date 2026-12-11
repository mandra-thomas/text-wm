#!/bin/bash
#SBATCH --job-name=W2-runs
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.err
# W2 training runs. RUNS: space-separated backbone:arm:seed (or JOB, a key of pace/W2_jobs.json). GATES: gates that
# must have passed. EXPAND=1: first compute gates/expand_gate.json (design section 8) and require it. Runs not in the
# smoke gate's plan, and runs already done, are skipped; partial runs resume.
source /storage/ice1/2/1/gmat3/research/W2/code/pace/W2_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv || true
RUNS="${RUNS:-$("${PY}" -c 'import json,os,sys; print(" ".join(json.load(open("pace/W2_jobs.json"))[os.environ["JOB"]]["runs"]))')}"
echo "RUNS=${RUNS}"
"${PY}" -m wf.research.w2.gates require ${GATES:-data smoke hp} || { echo "gates not passed; exiting without work"; exit 0; }
if [[ "${EXPAND:-0}" == 1 ]]; then
  [[ -f "${W2_OUT}/gates/expand_gate.json" ]] || "${PY}" -m wf.research.w2.gates expand
  "${PY}" -m wf.research.w2.gates require expand || { echo "expand gate not passed; exiting without work"; exit 0; }
fi
rc=0
for r in ${RUNS}; do
  IFS=: read -r bb arm seed <<< "${r}"
  if ! "${PY}" -m wf.research.w2.gates allowed "${r}"; then echo "${r}: not in the smoke plan; skipped"; continue; fi
  if [[ -f "${W2_OUT}/runs/${bb}_${arm}_s${seed}/DONE.json" ]]; then echo "${r}: already done"; continue; fi
  echo "=== ${r} $(date)"
  "${PY}" -m wf.research.w2.run --backbone "${bb}" --arm "${arm}" --seed "${seed}" || { echo "FAILED ${r}"; rc=1; }
done
echo "=== END $(date) rc=${rc} ==="
exit "${rc}"
