#!/bin/bash
# Workstream A: one generation shard with its own ALFWorld server, restarted every A_MAX episodes (the server grows
# about 36 MB per reset). Called by pace/A_cpu.sbatch through xargs: A_gen_worker.sh <split> <shard> <n> <policies>
set -euo pipefail
SPLIT="$1"; SHARD="$2"; N="$3"; POLICIES="$4"
cd "${PROJECT_ROOT:?}"
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/pace/_common.sh"
export ALFWORLD_PID_FILE="${PROJECT_ROOT}/logs/alfworld_${SLURM_JOB_ID:-local}_${SPLIT}_${SHARD}.pid"
activate_serve >/dev/null
LOG="${PROJECT_ROOT}/logs/A_gen_${SLURM_JOB_ID:-local}_${SPLIT}_${SHARD}.log"
for round in $(seq 1 60); do
  start_alfworld_server >>"${LOG}" 2>&1 || { sleep 20; continue; }
  set +e
  python -m wf.research.gen_trajectories --split "${SPLIT}" --shard "${SHARD}/${N}" --k 1 --policies "${POLICIES}" \
    --out "${A_OUT:?}/traj/${SPLIT}" --max-episodes "${A_MAX:-100}" >>"${LOG}" 2>&1
  rc=$?
  set -e
  stop_alfworld_server >>"${LOG}" 2>&1 || true
  if [[ "${rc}" == 0 ]]; then echo "${SPLIT} shard ${SHARD} complete $(date)"; exit 0; fi
  if [[ "${rc}" != 3 ]]; then echo "${SPLIT} shard ${SHARD} failed rc=${rc}" >&2; exit "${rc}"; fi
done
exit 1
