#!/bin/bash
#SBATCH --job-name=W2-stage0
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-l40s|gpu-a100|gpu-h100|gpu-h200
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2/logs/%x_%j.err
# W2 stage 0 (design section 8): 1B base scoring (kept: the step-0 reference), the engineering smoke (runs under
# $W2_OUT/smoke, never read by the analysis), the readout (gates/smoke_gate.json with the run plan; no effect
# printed), and only if it passed, the 1B learning-rate sweep (hp_1b.json, gates/hp_gate.json).
source /storage/ice1/2/1/gmat3/research/W2/code/pace/W2_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv || true
"${PY}" -m wf.research.w2.gates require data || { echo "data gate not passed; exiting without work"; exit 0; }
SM="${W2_OUT}/smoke"; mkdir -p "${SM}"
"${PY}" -m wf.research.w2.run --backbone olmo2-1b --base
if [[ ! -f "${W2_OUT}/gates/smoke_gate.json" ]]; then
  export W2_ENGINEERING=1
  run="${PY} -m wf.research.w2.run --backbone olmo2-1b --lr 8e-4 --seed 1"
  rm -rf "${SM:?}"/{N_a,N_b,F,X,Y,X7}
  ${run} --arm N --max-steps 4 --stop-after 2 --out "${SM}/N_a"
  ${run} --arm N --max-steps 4 --out "${SM}/N_a"                # resumes, finishes, reloads, final evaluation
  ${run} --arm N --max-steps 4 --stop-after 4 --out "${SM}/N_b"
  for a in F X Y; do ${run} --arm ${a} --max-steps 2 --stop-after 2 --out "${SM}/${a}"; done
  "${PY}" -m wf.research.w2.run --backbone olmo2-7b --arm X --seed 1 --max-steps 2 --stop-after 2 --out "${SM}/X7"
  unset W2_ENGINEERING
  "${PY}" scripts/research/W2_smoke_readout.py || true
  # smoke adapters and resume states are not needed again
  find "${SM}" \( -name "final" -o -name "adapter_*" \) -type d -prune -exec rm -rf {} + ; find "${SM}" -name train_state.pt -delete
fi
"${PY}" -m wf.research.w2.gates require smoke || { echo "smoke gate not passed; no sweep"; exit 0; }
"${PY}" -m wf.research.w2.run --backbone olmo2-1b --sweep
[[ -f "${W2_OUT}/gates/hp_gate.json" ]] || "${PY}" -m wf.research.w2.gates hp
echo "=== END $(date) ==="
