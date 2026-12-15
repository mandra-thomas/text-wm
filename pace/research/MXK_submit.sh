#!/usr/bin/env bash
# MXK submit helper, run on ICE from MXK/exec/<tag>.
#   MXK_submit.sh launch           CPU job that submits the GPU job when it can delay no other job of the account (MXK_launch.py)
#   MXK_submit.sh main             the GPU job: 1:30:00; one resume is allowed, limited to what is left of the 2.5 GPU-h study cap
#   MXK_submit.sh analyse [final]  CPU job, writes analysis_final once; "final": models without DONE are reported as not run to the end
#   MXK_submit.sh provisional      CPU job, reads the finished models and labels the others unfinished
#   MXK_submit.sh limit | status
# MXK_PRINT=1 prints the sbatch command and submits nothing.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/MXK_env.sh"
LOG="${MXK_BASE}/jobs.txt"
CPU=(0:30:00 -A coc -q coc-ice -p ice-cpu --mem=16G --deadline=2026-12-16T21:00:00)
COMMON=(-A coc -q coc-ice --nice=3000 --deadline=2026-12-16T21:00:00)
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }
partial() {  # cards of models that were started and not finished: a resume must use the same type
  "${PY}" - "${MXK_RUNS}/scores" <<'PY'
import json, sys
from pathlib import Path
g = {json.loads(p.read_text())["gpu"] for p in Path(sys.argv[1]).glob("*/run_meta.json") if not (p.parent / "DONE.json").exists()}
t = {next(k for k in ("L40S", "H100", "H200") if k in x) for x in g}
if len(t) > 1: sys.exit(f"unfinished models on different cards: {t}")
print("".join(t))
PY
}
# runs and minutes so far; a start that left because of the no-delay rule (exit code 75) is no run, but its minutes count
earlier() { sacct -X -n -P -u "${USER:-gmat3}" -S 2026-12-15 --name=PAS-MXK-main -o ElapsedRaw,ExitCode | awk -F'|' '$1 > 0 {s += $1; if ($2 != "75:0") n++} END {print n+0, int(s/60)+1}'; }
limit() {  # 1:30:00, or what earlier runs leave of the 2.5 GPU-h study cap (150 minutes)
  local n used left; read -r n used <<< "$(earlier)"
  (( n < 2 )) || { echo "main already ran ${n} times (one resume allowed): refused" >&2; return 1; }
  left=$(( 150 - used )); (( left <= 90 )) || left=90
  printf '%d:%02d:00\n' $(( left / 60 )) $(( left % 60 ))
}
sub() {  # <stage> <limit> <sbatch args...>
  local st="$1" t="$2" id n; shift 2
  if squeue -h -u "${USER:-gmat3}" -o %j | grep -qx "PAS-MXK-${st}"; then echo "PAS-MXK-${st} is already queued or running: refused"; return 1; fi
  n=$(squeue -h -r -u "${USER:-gmat3}" -o %i | wc -l)
  (( n < 45 )) || { echo "${n} jobs listed; 5 of the 50 submit slots are kept free: refused"; return 1; }
  export MXK_CODE_HINT="${MXK_CODE}" MXK_STAGE="${st}" MXK_LIMIT_S="$(secs "${t}")"
  local cmd=(sbatch --parsable --export=ALL "$@" -t "${t}" -J "PAS-MXK-${st}")
  if [[ "${st}" == launch ]]; then cmd+=("${MXK_CODE}/pace/research/MXK_launch.sbatch"); else cmd+=("${MXK_CODE}/pace/research/MXK_job.sbatch"); fi
  if [[ -n "${MXK_PRINT:-}" ]]; then printf '%q ' "${cmd[@]}"; echo; return 0; fi
  id=$("${cmd[@]}"); id="${id%%;*}"; [[ "${id}" =~ ^[0-9]+$ ]] || { echo "unparsable job id ${id}"; return 1; }
  echo "$(date '+%F %T') ${MXK_TAG} $(git rev-parse --short HEAD) ${st} ${id} -t ${t}" | tee -a "${LOG}"
}
case "${1:?command}" in
  main)
    t=$(limit); card=$(partial)
    case "${card}" in
      "") GPU=(-p ice-gpu,coc-gpu "--constraint=(gpu-l40s|gpu-h100|gpu-h200)") ;;
      L40S) GPU=(-p ice-gpu,coc-gpu "--constraint=(gpu-l40s)") ;;
      *) GPU=(-p ice-gpu "--constraint=(gpu-$(tr 'H' 'h' <<< "${card}"))") ;;      # coc-gpu has no such card
    esac
    sub main "${t}" "${COMMON[@]}" --gres=gpu:1 --mem=64G "${GPU[@]}" ;;
  analyse) if [[ "${2:-}" == final ]]; then export MXK_FINAL=1; else unset MXK_FINAL; fi
    sub analyse "${CPU[@]}" ;;
  provisional) unset MXK_FINAL; sub provisional "${CPU[@]}" ;;
  launch) sub launch 17:55:00 -A coc -q coc-ice -p ice-cpu ;;
  limit) limit ;;
  status) cat "${LOG}" 2>/dev/null || true; head -20 "${MXK_BASE}/STATUS.txt" 2>/dev/null || true; squeue -u "${USER:-gmat3}" -o "%i %j %T %r %M %l" | grep PAS-MXK || true ;;
  *) echo "unknown command $1"; exit 2 ;;
esac
