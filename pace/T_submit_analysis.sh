#!/bin/bash
# Study T: submit the analysis job once, from inside a main GPU job (pace/T_gpu.sbatch).
#   loop   (background, while the job scores) try every 5 minutes until it is submitted or this job ends
#   final  (after scoring) a few more tries a minute apart; if the analysis is still not submitted and no other T main
#          job is left to do it, exit 1 (the job then fails, loudly)
# logs/ANALYSIS_NOT_SUBMITTED exists from the chain's submission until the analysis is submitted, so a job that is
# killed at its wall time leaves it behind.
# Why retries: the account may hold at most 50 jobs across all studies, so sbatch can be refused at any moment.
# Never twice: a marker file holds the job id; a lock directory keeps the two main jobs from submitting together; and
# before any sbatch the queue and the accounting records are searched for a T-analysis job.
set -uo pipefail
cd "$(dirname "$0")/.."
T_ROOT="${T_ROOT:-/storage/ice1/2/1/gmat3/research/T}"
MARK="${T_ROOT}/gates/analysis_job.txt"; NOT="${T_ROOT}/logs/ANALYSIS_NOT_SUBMITTED"
START=$(cat "${T_ROOT}/gates/chain_start.txt" 2>/dev/null || date '+%F')  # this chain's start: earlier analyses do not count
 LOCK="${T_ROOT}/gates/analysis_submit.lock"
LOG="${T_ROOT}/logs/analysis_submit.log"
mkdir -p "${T_ROOT}/gates" "${T_ROOT}/logs"
say() { echo "$(date '+%F %T') job=${SLURM_JOB_ID:-none} $*" | tee -a "${LOG}"; }

attempt() {  # 0 = submitted (now or earlier), 1 = not yet
  [[ -s "${MARK}" ]] && return 0
  if ! mkdir "${LOCK}" 2>/dev/null; then
    # a lock older than 20 minutes is a process that died holding it
    if [[ -n "$(find "${LOCK}" -maxdepth 0 -mmin +20 2>/dev/null)" ]]; then rmdir "${LOCK}" 2>/dev/null; say "stale lock removed"; fi
    return 1
  fi
  local rc=1 found queued=1 mains jid
  # a failed query must not look like "no such job"
  found=$(squeue -h -u "${USER}" -n T-analysis -o %i) && queued=0
  if [[ ${queued} -ne 0 ]]; then say "squeue failed; not submitting"; rmdir "${LOCK}"; return 1; fi
  [[ -n "${found}" ]] || found=$(sacct -n -X -u "${USER}" -S "${START}" --name=T-analysis --format=JobIDRaw | tr -d ' ' | head -1)
  if [[ -n "${found}" ]]; then
    echo "${found%%$'\n'*}" > "${MARK}"; say "analysis job ${found%%$'\n'*} already exists"; rm -f "${NOT}"; rc=0
  else
    # wait for every T main job still in the queue (this one included)
    mains=$(squeue -h -u "${USER}" -n T-main-A,T-main-B -o %i | sort -u | paste -sd: -)
    # this runs inside a main job, so an empty list means the query failed: never submit without the dependency
    if [[ -z "${mains}" ]]; then say "no T main job found in the queue; not submitting"; rmdir "${LOCK}"; return 1; fi
    if jid=$(T_MODE=analyse sbatch --parsable --export=ALL --job-name=T-analysis -t 8:00:00 --dependency="afterany:${mains}" pace/T_cpu.sbatch 2>>"${LOG}"); then
      echo "${jid}" > "${MARK}"; say "analysis submitted as ${jid}, after ${mains}"; rm -f "${NOT}"; rc=0
    else
      say "sbatch refused; will try again"
    fi
  fi
  rmdir "${LOCK}" 2>/dev/null
  return ${rc}
}

case "${1:?loop or final}" in
  loop) for ((k = 0; k < 72; k++)); do attempt && exit 0; sleep 300; done; exit 1 ;;
  final)
    for ((k = 0; k < 5; k++)); do attempt && exit 0; sleep 60; done
    if [[ -n "$(squeue -h -u "${USER}" -n T-main-A,T-main-B -o %i | grep -v "^${SLURM_JOB_ID:-none}$")" ]]; then
      say "not submitted yet; the other main job will try"; exit 0
    fi
    say "ANALYSIS NOT SUBMITTED: run 'T_MODE=analyse sbatch --export=ALL --job-name=T-analysis -t 8:00:00 pace/T_cpu.sbatch' from ${PWD}"
    exit 1 ;;  # logs/ANALYSIS_NOT_SUBMITTED, written by T_submit.sh, is still there
  *) echo "loop or final"; exit 2 ;;
esac
