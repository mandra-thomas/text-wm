#!/bin/bash
#SBATCH --job-name=A-train
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/A_train_%j.out
#SBATCH --error=logs/A_train_%j.err
#
# Workstream A (notes/research/A_natural_trajectories_design.md): LoRA world-model runs, each trained and then
# evaluated in the same process. A_RUNS lists runs as arm:seed separated by spaces ("S:1", "P:2 S:3"), or the
# words "sweep" (learning-rate sweep on S, writes $A_OUT/hp.json) and "base" (the untrained backbone, evaluated).
# A_REQUIRE names gates that must pass first (space separated); with any absent or false, the job does no work.
# A_AFTER names a gate to write when the runs are done (smoke | pilot). A2 (second backbone): A_BACKBONE selects the
# backbone (wf/research/wmscore.py), A_SWEEP_ARGS adds sweep arguments (grid, --extend-edge). With "pilot" among the required gates (E4),
# a run is done only if the pilot gate's budget plan lists it (35 GPU-hour ceiling, priority order of the design).
#   sbatch --export=ALL,A_RUNS="S:1",A_REQUIRE="data",A_AFTER=smoke pace/A_train.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV="${TRAIN_ENV:?}"
activate_serve
python -c 'import torch, transformers, peft; v=(torch.__version__, transformers.__version__, peft.__version__); print("stack", v); assert v == ("2.14.1+cu126", "5.23.0", "0.22.0"), v'
echo "=== A_train [${A_RUNS:?}] START $(date) host=$(hostname) commit=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) backbone=${A_BACKBONE:-default} A_OUT=${A_OUT} ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
for g in ${A_REQUIRE:-}; do
  python -m wf.research.gates require "${g}" || { echo "gate ${g} not passed: exiting without work"; exit 0; }
done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for run in ${A_RUNS}; do
  case "${run}" in
    sweep)
      # shellcheck disable=SC2086
      python -m wf.research.train_wm --sweep ${A_SWEEP_ARGS:-} --out "${A_OUT}/runs/sweep" ${A_RESUME:+--resume}
      if [[ ! -f "${A_OUT}/hp.json" && -f "${A_OUT}/runs/sweep/hp_candidate.json" ]]; then
        cp "${A_OUT}/runs/sweep/hp_candidate.json" "${A_OUT}/hp.json"
      fi
      python -c 'import json, os, pathlib; r = pathlib.Path(os.environ["A_OUT"]); h = r / "hp.json"
(r / "gates").mkdir(exist_ok=True)
(r / "gates" / "hp_gate.json").write_text(json.dumps({"pass": h.exists(), "hp": json.loads(h.read_text()) if h.exists() else None}))'
      ;;
    base)
      python -m wf.research.train_wm --base-only --out "${A_OUT}/runs/base" ${A_RESUME:+--resume}
      ;;
    *)
      arm="${run%%:*}"; seed="${run##*:}"
      if [[ " ${A_REQUIRE:-} " == *" pilot "* ]] && ! python -m wf.research.gates allowed "${run}"; then
        echo "${run}: not in the E4 budget plan (gates/pilot_gate.json); skipped"; continue
      fi
      if [[ -f "${A_OUT}/runs/${arm}_s${seed}/competence.json" ]]; then echo "${run}: already done"; continue; fi
      resume=""
      [[ -d "${A_OUT}/runs/${arm}_s${seed}" ]] && resume="--resume"
      python -m wf.research.train_wm --arm "${arm}" --seed "${seed}" --out "${A_OUT}/runs/${arm}_s${seed}" ${resume}
      ;;
  esac
done
if [[ -n "${A_AFTER:-}" ]]; then python -m wf.research.gates "${A_AFTER}"; fi
echo "=== A_train END $(date) ==="
