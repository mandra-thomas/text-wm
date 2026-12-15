#!/usr/bin/env bash
# MX submit helper, run by the session lead on the ICE login node from MX/exec/<tag>.
#   MX_submit.sh practice [small|large]   the smoke: practice items, neutral line only, gate and timing (default both)
#   MX_submit.sh readout                  login node, seconds: contrast-blind gates, rates and cost projection
#   MX_submit.sh main [a|b|large]         evaluation of the models whose gate passed (needs a research-MX-frozen-* tag)
#   MX_submit.sh full-large               Qwen3.8-27B: practice, gate and evaluation in one job (frozen tag; one queue wait);
#                                         rerun it to resume, also into the second block of 48 worlds
#   MX_submit.sh analyse                  CPU job; after the main jobs
#   MX_submit.sh status
# Groups: small = the five 7-9B models (practice); a, b = the same five split in two (main); large = Qwen3.8-27B.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/MX_env.sh"
LOG="${MX_BASE}/jobs.txt"
export MX_WORLDS="${MX_WORLDS:-96}"
COMMON=(-A coc -q coc-ice --nice=500 --deadline=2026-12-16T21:00:00)
SMALL_GPU=(-p ice-gpu,coc-gpu --gres=gpu:1 --mem=96G "--constraint=(gpu-l40s|gpu-h100|gpu-h200)")
LARGE_GPU=(-p ice-gpu,coc-gpu --gres=gpu:1 --mem=128G "--constraint=(A100-80GB|gpu-h100|gpu-h200)")   # parentheses: tested
secs() { awk -F: '{print $1*3600+$2*60+$3}' <<< "$1"; }
sub() {  # <stage> <group> <models> <limit> <gpu args...>
  local st="$1" gr="$2" mo="$3" t="$4" id; shift 4
  if squeue -h -u "${USER}" -o %j | grep -qx "PAS-MX-${st}-${gr}"; then echo "PAS-MX-${st}-${gr} is already queued or running: refused"; return 1; fi
  id=$(MX_CODE_HINT="${MX_CODE}" MX_STAGE="${st}" MX_MODELS="${mo}" MX_LIMIT_S="$(secs "${t}")" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@" -t "${t}" -J "PAS-MX-${st}-${gr}" "${MX_CODE}/pace/research/MX_job.sbatch")
  id="${id%%;*}"; [[ "${id}" =~ ^[0-9]+$ ]] || { echo "unparsable job id ${id}"; return 1; }
  echo "$(date '+%F %T') ${MX_TAG} $(git rev-parse --short HEAD) ${st} ${gr} ${id} -t ${t} worlds=${MX_WORLDS} models=${mo}" | tee -a "${LOG}"
}
limit() {  # <group>: MX_T if set, else the limit the practice readout computed from the measured rate at this size
  if [[ -n "${MX_T:-}" ]]; then echo "${MX_T}"; return; fi
  "${PY}" -c 'import json,sys; r=json.load(open(sys.argv[1])); w,g=int(sys.argv[2]),sys.argv[3]
if r["eval_worlds"]!=w or g not in r["limits"]: sys.exit(f"no measured limit for group {g} at {w} worlds: run readout with MX_WORLDS={w}, or no model of the group passed")
print(r["limits"][g])' "${MX_RUNS}/gates/readout.json" "${MX_WORLDS}" "$1"
}
LARGE=qwen3.8-27b; A=qwen3-8b:llama3.1-8b:mistral-7b-v0.3; B=olmo2-7b-instruct:qwen3.5-9b
g="${2:-all}"
case "${1:?command}" in
  practice)
    [[ "${g}" == large ]] || sub practice small "${A}:${B}" "${MX_T:-1:30:00}" "${SMALL_GPU[@]}"
    [[ "${g}" == small ]] || sub practice large "${LARGE}" "${MX_T_LARGE:-1:00:00}" "${LARGE_GPU[@]}" ;;
  readout) "${PY}" -m wf.research.mx.score readout --root "${MX_RUNS}" --worlds "${MX_WORLDS}" ;;
  main)
    [[ "${MX_TAG}" =~ ^research-MX-(frozen|deviation)- ]] || { echo "main needs a frozen tag"; exit 2; }
    if [[ "${g}" == a || "${g}" == all ]]; then t=$(limit a); sub main a "${A}" "${t}" "${SMALL_GPU[@]}"; fi
    if [[ "${g}" == b || "${g}" == all ]]; then t=$(limit b); sub main b "${B}" "${t}" "${SMALL_GPU[@]}"; fi
    if [[ "${g}" == large || "${g}" == all ]]; then t=$(limit large); sub main large "${LARGE}" "${t}" "${LARGE_GPU[@]}"; fi ;;
  full-large)
    [[ "${MX_TAG}" =~ ^research-MX-(frozen|deviation)- ]] || { echo "full-large needs a frozen tag"; exit 2; }
    sub full large "${LARGE}" "${MX_T_LARGE:-3:00:00}" "${LARGE_GPU[@]}" ;;
  analyse)
    [[ "${MX_TAG}" =~ ^research-MX-(frozen|deviation)- ]] || { echo "analyse needs a frozen tag"; exit 2; }
    sub analyse all "${A}:${B}:${LARGE}" 0:45:00 -p ice-cpu --mem=16G ;;
  status) cat "${LOG}" 2>/dev/null || true; squeue -u "${USER}" -o "%i %j %T %r %M %l" | grep PAS-MX || true; ls "${MX_RUNS}/gates" ;;
  *) echo "unknown command $1"; exit 2 ;;
esac
