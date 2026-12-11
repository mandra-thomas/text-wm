# FM job submission (notes/research/FM_design.md section 10); sourced by fm_submit.sh (login node) and fm_cpu.sbatch (a
# compute node). At most three FM jobs exist at a time; the cluster's cap on submitted jobs may be full, so a
# submission is retried, every attempt is logged, and no job is ever submitted twice. Before every attempt the state of
# this job is looked up, by its marker file chain/<name>-<commit>.jobid and by its name (which carries the freeze commit, so that
# an earlier sbatch that worked but whose answer was lost is found) in squeue and sacct:
#   pending, running or completed   adopted: nothing is submitted;
#   cancelled before it started     does not count as submitted: it is submitted again;
#   anything else (failed, timed out, node failure, cancelled while running ...)   the chain stops, because retries are
#                                   manual: analysis/SUBMIT_FAILED.md, return 1;
#   squeue or sacct does not answer nothing is submitted in this attempt.
# After FM_RETRY_MAX failed attempts, counted over all of the calling job's submissions, the chain also stops that way.
FM_ROOT="${FM_ROOT:-/storage/ice1/2/1/gmat3/research/FM}"
FM_CH="${FM_ROOT}/chain"
mkdir -p "${FM_CH}" "${FM_ROOT}/logs" "${FM_ROOT}/analysis"
FM_RETRY_S="${FM_RETRY_S:-300}"
FM_RETRY_MAX="${FM_RETRY_MAX:-72}"  # 72 attempts, 5 minutes apart: 6 hours
FM_WAITED="${FM_CH}/.waited_${SLURM_JOB_ID:-$$}"  # attempts failed so far in this job: its submissions share the 6 hours
echo 0 > "${FM_WAITED}"

fm_log() { echo "$(date '+%F %T') job=${SLURM_JOB_ID:-login} $*" | tee -a "${FM_CH}/submit.log" >&2; }

fm_job() { # JOB models|time -> from design.JOBS
  python3 -c "
from wf.research.fm.design import JOBS
j = JOBS['$1']; m = j['limit_min']
print(':'.join(j['models']) if '$2' == 'models' else f'{m // 60}:{m % 60:02d}:00')"
}

fm_stop() { # FULLNAME REASON
  fm_log "$1: CHAIN STOPPED: $2"
  printf '# FM chain stopped at %s\n\n%s\n\nWritten %s. Log: chain/submit.log; jobs submitted so far: chain/*.jobid. Retries are manual (design section 10).\n' \
    "$1" "$2" "$(date)" > "${FM_ROOT}/analysis/SUBMIT_FAILED.md"
}

fm_state() { # FULLNAME MARKER -> "live ID", "failed ID STATE" or "none"; returns 1 if it cannot be told
  local q s m=""
  q=$(squeue -h -u "${USER:-$(id -un)}" -n "$1" -o '%i') || return 1
  s=$(sacct -n -X -P -u "${USER:-$(id -un)}" --name "$1" -S 2026-12-11 -o JobID,State,ElapsedRaw) || return 1
  if [[ -s "$2" ]]; then m=$(cat "$2"); fi
  Q="${q}" S="${s}" M="${m}" python3 -c '
import os
live = [x.strip() for x in os.environ["Q"].splitlines() if x.strip().isdigit()]
rows = [x.split("|") for x in os.environ["S"].splitlines() if x.count("|") == 2]
rows = [(i, st.split()[0], el) for i, st, el in rows if i.isdigit() and st.split()]
OK = {"PENDING", "RUNNING", "COMPLETED", "COMPLETING", "CONFIGURING", "SUSPENDED", "REQUEUED", "RESIZING"}
live += [i for i, st, _ in rows if st in OK]
m = os.environ["M"].strip()
if m.isdigit() and m not in {i for i, _, _ in rows}:
    live.append(m)  # submitted by this chain, and accounting does not list it yet
bad = [(i, st) for i, st, el in rows if st not in OK and not (st.startswith("CANCELLED") and el == "0") and i not in live]
if live: print("live", max(live, key=int))
elif bad: print("failed", *max(bad, key=lambda x: int(x[0])))
else: print("none")'
}

fm_submit_job() { # NAME SCRIPT FM_STAGE FM_MODELS TIME PARTITION [DEPENDENCY] -> prints the job id
  local name="$1" mark full id st out k
  full="FM-$1-$(git rev-parse --short=7 HEAD)" || return 1
  mark="${FM_CH}/${full#FM-}.jobid"
  while k=$(( $(cat "${FM_WAITED}") + 1 )); ((k <= FM_RETRY_MAX)); do
    id=""
    if st=$(fm_state "${full}" "${mark}"); then
      case "${st}" in
        live\ *)
          id="${st#live }"
          [[ -s "${mark}" && "$(cat "${mark}")" == "${id}" ]] || fm_log "${full}: job ${id} already exists; adopted, not submitted again" ;;
        failed\ *)
          fm_stop "${full}" "Job ${st#failed } (id, state) did not complete, so it is not submitted again automatically."
          return 1 ;;
        none)
          # SLURM_* of the calling job and its retry settings are dropped, so the new job does not inherit its allocation's variables
          out=$(for v in $(compgen -v SLURM_ || true); do [[ "${v}" == SLURM_CONF ]] || unset "${v}"; done
                unset FM_RETRY_MAX FM_RETRY_S
                FM_STAGE="$3" FM_MODELS="$4" sbatch --parsable --export=ALL -A coc -q coc-ice -p "$6" --nice=900 -t "$5" \
                  -J "${full}" ${7:+--dependency=$7} -o "${FM_ROOT}/logs/FM-${name}_%j.out" -e "${FM_ROOT}/logs/FM-${name}_%j.err" \
                  "$2" 2>&1) && id=$(grep -xE '[0-9]+(;.*)?' <<<"${out}" | tail -1 | cut -d';' -f1) || id=""
          fm_log "${full}: attempt ${k}/${FM_RETRY_MAX}: ${out//$'\n'/ | }" ;;
        *) fm_log "${full}: attempt ${k}/${FM_RETRY_MAX}: state not understood: ${st}; nothing submitted" ;;
      esac
    else
      fm_log "${full}: attempt ${k}/${FM_RETRY_MAX}: squeue or sacct failed; nothing submitted"
    fi
    if [[ "${id}" =~ ^[0-9]+$ ]]; then
      echo "${id}" > "${mark}.tmp" && mv "${mark}.tmp" "${mark}"
      rm -f "${FM_ROOT}/analysis/SUBMIT_FAILED.md"  # a stop noted by an earlier run of this step no longer holds
      cat "${mark}"
      return 0
    fi
    echo "${k}" > "${FM_WAITED}"
    if ((k < FM_RETRY_MAX)); then sleep "${FM_RETRY_S}"; fi
  done
  fm_stop "${full}" "Not submitted after ${FM_RETRY_MAX} attempts. When there is room under the job cap, run the same submitting step again."
  return 1
}
