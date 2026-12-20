#!/bin/bash
#SBATCH --job-name=ngc4666-smoke
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# Largest model ~9B in bf16 (~19 GB of weights), loaded through CPU memory.
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:1
# One GPU type for every item and condition of a model (section 7): L40S only.
#SBATCH --constraint=gpu-l40s
# L40S nodes in both ICE GPU partitions (as EXP1 and EXP3; review m8)
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --output=logs/ngc4666_smoke_%j.out
#SBATCH --error=logs/ngc4666_smoke_%j.err
#
# NGC4666 Smoke (section 7): 50 sampled items x 14 conditions x 2 readouts + 20 successes, and the 20-item G5
# dual-routine block if section 12 item 2 offers the cached routine. About 2,160-3,000 sequences: ~0.5 h at the
# plan's 0.6 s budget pace plus loading. Smoke every model of the largest tier of the A1 ladder before choosing a tier,
# one at a time through the job chain (python -m wf.research.ngc.chain start --phase smoke; runbook).
# Then (CPU): python -m wf.research.ngc.runner --job smoke-summary --params $NGC_PARAMS --out $NGC_OUT
# Never submit this script by hand: the job chain submits it with the wall time and variables it sets (export
# NGC_PARAMS NGC_OUT NGC_RUNS_DIR NGC_HF_CACHE NGC_TAG SERVE_ENV, then python -m wf.research.ngc.chain start
# --phase smoke; runbook). Variables and exit codes: pace/_ngc4666.sh.
set -euo pipefail
export NGC_JOB=smoke
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_ngc4666.sh"
