#!/bin/bash
#SBATCH --job-name=PA67-smoke
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=0:18:00
#SBATCH --gres=gpu:1
#SBATCH --partition=ice-gpu
#SBATCH --constraint=(gpu-l40s)
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PA67/logs/smoke_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/PA67/logs/smoke_%j.err
#
# Contrast-blind timing smoke (design section 8.2): practice items only, neutral line only; for each model in
# PA_MODELS (default the minimal pair) 24 items drawn across practice games scored (two-candidate and yes/no), 24
# greedy generations and 12 four-sample units; then the costing helper. The 0:18 limit keeps it under 0.3 GPU-h.
# Rates for the stronger models come from their own practice stage (not smoked: an L40S cannot hold 27-31B). Nothing is read from an evaluation item or an aligned/swapped line.
source "${PA_CODE:-/storage/ice1/2/1/gmat3/research/PA67/code}/pace/paperA_env.sh"
gate_pass "${PA_ROOT}/gates/data_gate.json" || { echo "data gate not passed"; exit 1; }
serve2_check
nvidia-smi --query-gpu=name,memory.total --format=csv || true
rc=0
PA_MODELS="${PA_MODELS:-qwen3-8b:llama3.1-8b}"
for m in ${PA_MODELS//:/ }; do
  echo "--- smoke ${m} $(date)"
  python -m wf.paperA.run smoke --model "${m}" --root "${PA_ROOT}" --n-samples 4 || rc=1
done
python -m wf.paperA.cost --root "${PA_ROOT}" || rc=1
echo "=== PA67 smoke END $(date) rc=${rc} ==="
exit ${rc}
