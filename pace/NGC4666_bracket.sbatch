#!/bin/bash
#SBATCH --job-name=ngc4666-bracket
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# Largest model ~9B in bf16 (~19 GB of weights), loaded through CPU memory.
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --gres=gpu:1
# One GPU type for every item and condition of a model (section 7): L40S only.
#SBATCH --constraint=gpu-l40s
# L40S nodes in both ICE GPU partitions (as EXP1 and EXP3; review m8)
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --output=logs/ngc4666_bracket_%j.out
#SBATCH --error=logs/ngc4666_bracket_%j.err
#
# NGC4666 Bracket (section 7; bracket tiers only): conditions 12-14 on every scored item. 14,346 sequences
# on the sample (2.4 h at 0.6 s/sequence); 41,994 on all items (7.0 h). Queued only after every core job finished,
# in the same model order (the job chain submits it; the runner refuses it while any core job is not finished, and
# if the A2 tier has no bracket).
# Never submit this script by hand: the job chain submits it with the wall time and variables it sets (export
# NGC_PARAMS NGC_A2 NGC_OUT NGC_RUNS_DIR NGC_HF_CACHE NGC_TAG SERVE_ENV, then python -m wf.research.ngc.chain start
# --phase full; runbook). Variables and exit codes: pace/_ngc4666.sh.
set -euo pipefail
export NGC_JOB=bracket
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_ngc4666.sh"
