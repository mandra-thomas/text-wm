# FM job submission (notes/research/FM_design.md section 10); sourced by fm_submit.sh (login node) and fm_cpu.sbatch (a
# compute node). At most three FM jobs exist at a time; the cluster's cap on submitted jobs may be full, so a
# submission is retried, every attempt is logged, and no job is ever submitted twice:
#   * a job that was submitted has a marker file chain/<name>.jobid; with the marker the function submits nothing;
#   * before every attempt, squeue and sacct are asked for a job of this name (the name carries the freeze commit), in
#     case an earlier sbatch worked but its answer was lost; if there is one it is adopted, and if either command fails
#     the attempt submits nothing.
# After FM_RETRY_MAX failed attempts it writes analysis/SUBMIT_FAILED.md and returns 1.
FM_ROOT="${FM_ROOT:-/storage/ice1/2/1/gmat3/research/FM}"
FM_CH="${FM_ROOT}/chain"
FM_RETRY_S="${FM_RETRY_S:-300}"
FM_RETRY_MAX="${FM_RETRY_MAX:-72}"  # 72 attempts, 5 minutes apart: 6 hours
mkdir -p "${FM_CH}" "${FM_ROOT}/logs" "${FM_ROOT}/analysis"

fm_log() { echo "$(date '+%F %T') job=${SLURM_JOB_ID:-login} $*" | tee -a "${FM_CH}/submit.log" >&2; }

fm_job() { # JOB models|time -> from design.JOBS
  python3 -c "
from wf.research.fm.design import JOBS
j = JOBS['$1']; m = j['limit_min']
print(':'.join(j['models']) if '$2' == 'models' else f'{m // 60}:{m % 60:02d}:00')"
}

fm_existing() { # NAME -> id of a job with this name, queued, running or finished; returns 1 if it cannot be told
  local q s
  q=$(squeue -h -u "${USER}" -n "$1" -o '%i') || return 1
  s=$(sacct -n -X -P -u "${USER}" --name "$1" -S 2026-12-11 -o JobID) || return 1
  printf '%s\n%s\n' "${q}" "${s}" | grep -E '^[0-9]+$' | head -1 || true
}

fm_submit_job() { # NAME SCRIPT FM_STAGE FM_MODELS TIME PARTITION [DEPENDENCY] -> prints the job id
  local name="$1" mark="${FM_CH}/$1.jobid" full id out k
  full="FM-$1-$(git rev-parse --short=7 HEAD)"
  for ((k = 1; k <= FM_RETRY_MAX; k++)); do
    if [[ -s "${mark}" ]]; then cat "${mark}"; return 0; fi
    if id=$(fm_existing "${full}"); then
      if [[ -n "${id}" ]]; then
        fm_log "${full}: job ${id} already exists; adopted, not submitted again"
      else
        # SLURM_* of the calling job are dropped, so the new job does not inherit its allocation's variables
        out=$(for v in $(compgen -v SLURM_ || true); do [[ "${v}" == SLURM_CONF ]] || unset "${v}"; done
              FM_STAGE="$3" FM_MODELS="$4" sbatch --parsable --export=ALL -A coc -q coc-ice -p "$6" --nice=900 -t "$5" \
                -J "${full}" ${7:+--dependency=$7} -o "${FM_ROOT}/logs/FM-${name}_%j.out" -e "${FM_ROOT}/logs/FM-${name}_%j.err" \
                "$2" 2>&1) && id=$(grep -oE '^[0-9]+' <<<"${out}" | tail -1) || id=""
        fm_log "${full}: attempt ${k}/${FM_RETRY_MAX}: ${out//$'\n'/ | }"
      fi
      if [[ "${id}" =~ ^[0-9]+$ ]]; then
        echo "${id}" > "${mark}.tmp" && mv "${mark}.tmp" "${mark}"
        cat "${mark}"; return 0
      fi
    else
      fm_log "${full}: attempt ${k}/${FM_RETRY_MAX}: squeue or sacct failed; nothing submitted"
    fi
    ((k < FM_RETRY_MAX)) && sleep "${FM_RETRY_S}"
  done
  fm_log "${full}: NOT SUBMITTED after ${FM_RETRY_MAX} attempts"
  printf '# FM chain stopped: %s was not submitted\n\n%s attempts, the last at %s. Log: chain/submit.log. Markers of the jobs that were submitted: chain/*.jobid. To go on, when there is room under the job cap: from the ICE checkout run the same submitting step again (design section 10); jobs with a marker are not submitted twice.\n' \
    "${full}" "${FM_RETRY_MAX}" "$(date)" > "${FM_ROOT}/analysis/SUBMIT_FAILED.md"
  return 1
}
