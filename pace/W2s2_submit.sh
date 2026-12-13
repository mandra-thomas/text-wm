#!/usr/bin/env bash
# W2s2 submission from the ICE login node in the frozen checkout, by the coordinator after owner approval.
#   W2S2_PLAN=full pace/W2s2_submit.sh check      # CPU data gate (alone)
#   W2S2_PLAN=full pace/W2s2_submit.sh chain      # calibration (GPU, 0:25) -> main runs (GPU, afterany) -> analysis (CPU, afterany)
#   W2S2_PLAN=full pace/W2s2_submit.sh resubmit   # the ONE resubmission of the chain (design s. 10), after all earlier jobs ended
# Reserve in the ledger first: minimal 0.42 + 2.00 = 2.42 GPU-h; full 0.42 + 3.00 = 3.42 GPU-h.
# Every job carries --deadline (all W2s2 jobs end by 2026-12-16 17:00 EST) and --nice (W2S2_NICE, default 0, as the
# coordinator set on 2026-12-13). The job environment is rebuilt explicitly (implementation review S2): development
# settings in the login shell never reach a frozen job.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/W2s2
cd "${ROOT}/code"
git describe --exact-match --tags HEAD | grep -qE '^research-W2s2-(design-frozen|deviation)-' || { echo "not at a W2s2 tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
PLAN="${W2S2_PLAN:?set W2S2_PLAN=minimal or full}"
case "${PLAN}" in minimal) T_RUNS=2:00:00; LIMIT_S=7200 ;; full) T_RUNS=3:00:00; LIMIT_S=10800 ;; *) echo "bad plan"; exit 1 ;; esac
NICE="${W2S2_NICE:-0}"
mkdir -p "${ROOT}/logs"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T17:00:00)
sub() {  # prints the job id; logs only a successful submission (confirming review M6)
  local id
  id=$(env -u W2S2_DEV -u W2S2_W2S_METRICS -u W2S2_W2_RUNS -u W2_A_IN -u W2_OUT -u W2S2_OUT \
       W2S2_ROOT="${ROOT}" W2S2_CODE="${ROOT}/code" W2S2_PLAN="${PLAN}" W2S2_LIMIT_S="${LIMIT_S}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) plan=${PLAN} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
chain() {  # calibration -> main (afterany) -> analysis (afterany); a partial chain is cancelled
  python3 -c 'import json; assert json.load(open("'"${ROOT}"'/gates/data_gate.json"))["pass"] is True' || { echo "data gate not passed"; exit 1; }
  local c g z
  c=$(sub -p ice-gpu -t 0:25:00 pace/W2s2_calib.sbatch) || { echo "calibration submission failed; nothing submitted"; exit 1; }
  g=$(sub -p ice-gpu -t "${T_RUNS}" --dependency=afterany:"$c" pace/W2s2_runs.sbatch) || { scancel "$c"; echo "main submission failed; calibration ${c} cancelled (logged in jobs.txt)"; exit 1; }
  z=$(sub -p ice-cpu --dependency=afterany:"$g" pace/W2s2_analysis.sbatch) || { scancel "$c" "$g"; echo "analysis submission failed; ${c} ${g} cancelled"; exit 1; }
  echo "$c $g $z"
}
n_calib() { if [[ -f "${ROOT}/jobs.txt" ]]; then grep -c W2s2_calib.sbatch "${ROOT}/jobs.txt" || true; else echo 0; fi; }
active() {  # W2s2 job ids from jobs.txt that are still queued or running
  local ids q
  ids=$(grep -oE 'plan=[a-z]+ [0-9]+ ' "${ROOT}/jobs.txt" 2>/dev/null | awk '{print $2}' | sort -u)
  q=$(squeue -h -u "${USER}" -o %i | sort -u)
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}
case "${1:?}" in
  check)    [[ ! -f "${ROOT}/gates/data_gate.json" ]] || { echo "data gate exists"; exit 1; }
            i=$(sub -p ice-cpu pace/W2s2_check.sbatch) || { echo "submission failed"; exit 1; }; echo "$i" ;;
  chain)    [[ "$(n_calib)" == 0 ]] || { echo "already submitted"; exit 1; }
            chain ;;
  resubmit) [[ "$(n_calib)" == 1 ]] || { echo "the one resubmission is allowed only after exactly one chain"; exit 1; }
            a=$(active); [[ -z "${a// /}" ]] || { echo "earlier W2s2 jobs still queued or running: ${a}"; exit 1; }
            echo "RESUBMISSION (design section 10: mandatory when planned runs are missing; log the reason in W2s2_runs.md)"; chain ;;
  *) echo "unknown stage"; exit 1 ;;
esac
