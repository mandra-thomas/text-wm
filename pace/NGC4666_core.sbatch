#!/bin/bash
#SBATCH --job-name=ngc4666-core
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
# Largest model ~9B in bf16 (~19 GB of weights), loaded through CPU memory.
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
# One GPU type for every item and condition of a model (section 7): L40S only.
#SBATCH --constraint=gpu-l40s
# L40S nodes in both ICE GPU partitions (as EXP1 and EXP3; review m8)
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --output=logs/ngc4666_core_%j.out
#SBATCH --error=logs/ngc4666_core_%j.err
#
# NGC4666 Core (section 7): conditions 1-11 on every scored item + the 292 successes under the neutral line.
# 53,478 sequences on the 1,594-item sample (8.9 h at 0.6 s/sequence); 154,854 on all 4,666 items (25.8 h: the job
# stops cleanly before its wall time and the chain resubmits the same step, which resumes from its checkpoint).
# Queue order Qwen3.5-9B, Qwen3-8B, Llama-3.1-8B, then Ministral-3-8B if the A2 tier includes it; each starts only after
# the previous one finished. Never submit this script by hand: the job chain submits these jobs one at a time, with the
# wall time and variables it sets (export NGC_PARAMS NGC_A2 NGC_OUT NGC_RUNS_DIR NGC_HF_CACHE NGC_TAG SERVE_ENV, then
# python -m wf.research.ngc.chain start --phase full; runbook section 4). Variables and exit codes: pace/_ngc4666.sh.
set -euo pipefail
export NGC_JOB=core
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_ngc4666.sh"
