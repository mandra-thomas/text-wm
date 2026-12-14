#!/bin/bash
#SBATCH --job-name=C-multi
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=3:00:00
#SBATCH --gres=gpu:1
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --constraint=gpu-l40s
#SBATCH --output=logs/C_multi_%j.out
#SBATCH --error=logs/C_multi_%j.err
#
# Workstream C, packed: one GPU job scores several checkpoints in one phase, one after another, each exactly as
# pace/C_score.sbatch scores it alone (same script, same checks, same gate-file reads at start, node-local weights
# removed after each checkpoint). Packed because the cluster caps submitted jobs per user (deviation C-D1).
#   C_CKPTS  checkpoints separated by colons;  C_PHASE  gate | full | floor (floor: submit with --constraint=gpu-a40)
# A checkpoint that fails does not stop the others; its status is printed and the job exits non-zero at the end.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
rc=0
for ck in ${C_CKPTS//:/ }; do
  echo "##### ${ck} ${C_PHASE} $(date)"
  if C_CKPT="${ck}" bash pace/C_score.sbatch; then echo "##### ${ck} ok"; else echo "##### ${ck} FAILED"; rc=1; fi
done
exit ${rc}
