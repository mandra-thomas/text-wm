#!/usr/bin/env bash
# RB submission from the ICE login node, by the session lead only, from an immutable per-tag execution folder
# (pattern of pace/RO_submit.sh, origin/research/rollout):
#   /storage/ice1/2/1/gmat3/research/RB/exec/<tag>/pace/research/RB_submit.sh preflight | calib | full27 | main | analysis | status
# preflight  the CPU tests in the job environment on the login node (a few minutes, tiny random models, no weights):
#        writes ROOT/preflight/<commit>.ok only if every test passes and none is skipped; calib and main require it.
# calib  one L40S job: Qwen3-8B, then Gemma-4-E4B-it. Each runs the self-checks (contrast-blind smoke) first and stops
#        there if they fail, then the practice calibration. May run from a research-RB-calib-* tag, before the freeze.
# full27 one job on any 80 GB card for Qwen3.8-27B: self-checks, practice, gate file, main, effort arm, continuing only by
#        the rules of the design note. It contains a main run, so it needs a design-frozen or deviation tag.
# main   Qwen3-8B and Gemma-4-E4B-it where their calibration released them (L40S), limit = 1.5 x the projection.
# analysis  CPU, afterany every active RB job; per model and once per model; RB_FINAL=1 when no more GPU time will come.
# A stage is submitted once; RB_RESUBMIT=1 resumes it (saved traces and readings are kept) when no RB job is active.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/RB
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
TAG="$(basename "${CODE}")"
[[ "$(dirname "${CODE}")" == "${ROOT}/exec" ]] || { echo "run this from ${ROOT}/exec/<tag>: refused"; exit 1; }
[[ "$(git -C "${CODE}" describe --exact-match --tags HEAD 2>/dev/null)" == "${TAG}" && -z "$(git -C "${CODE}" status --porcelain)" ]] \
  || { echo "not a clean checkout at ${TAG}: refused"; exit 1; }
STAGE="${1:?preflight | calib | full27 | main | analysis | status}"
case "${STAGE}" in
  calib) [[ "${TAG}" =~ ^research-RB-(calib|design-frozen|deviation)- ]] ;;
  main|full27|analysis) [[ "${TAG}" =~ ^research-RB-(design-frozen|deviation)- ]] ;;
  preflight|status) ;;
  *) false ;;
esac || { echo "stage ${STAGE} cannot run from ${TAG}"; exit 1; }
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
mkdir -p "${ROOT}/logs" "${ROOT}/.cache"   # jobs write nothing inside the execution folder, which may be read-only
touch "${ROOT}/jobs.txt"
COMMON=(-A coc -q coc-ice "--nice=${RB_NICE:-500}" --deadline=2026-12-16T21:00:00 "--output=${ROOT}/logs/%x_%j.out" "--error=${ROOT}/logs/%x_%j.err")

ids() { awk '{print $5}' "${ROOT}/jobs.txt" | sort -u; }
active() { comm -12 <(ids) <(squeue -h -u "${USER}" -o %i | sort -u) | tr '\n' ' '; }
sub() {  # <stage> sbatch-args... ; every variable goes through the environment (--export cuts values at commas)
  local stage=$1 id; shift
  id=$(cd "${ROOT}" && env -u WF_MOCK_SCORE -u PYTHONPATH RB_EXEC="${CODE}" RB_TAG="${TAG}" RB_ROOT="${ROOT}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} ${stage} ${id} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
guard() {  # <stage>: once, or RB_RESUBMIT=1 to resume it when none of its jobs is active
  local mine a
  mine=$(awk -v s="$1" '$4 == s {print $5}' "${ROOT}/jobs.txt" | sort -u)
  [[ -n "${mine}" ]] || return 0
  [[ "${RB_RESUBMIT:-}" == 1 ]] || { echo "stage $1 was already submitted; RB_RESUBMIT=1 resumes it"; exit 1; }
  a=$(comm -12 <(echo "${mine}") <(squeue -h -u "${USER}" -o %i | sort -u) | tr '\n' ' ')
  [[ -z "${a// /}" ]] || { echo "stage $1 is still queued or running: ${a}"; exit 1; }
}
# Parentheses, not brackets (a bracketed list was placed on a 40 GB A100 in a scheduler test); the job checks its card.
SMALL=(-p ice-gpu,coc-gpu --constraint=gpu-l40s --mem=64G)
BIG=(-p ice-gpu,coc-gpu "--constraint=(A100-80GB|gpu-h100|gpu-h200)" --mem=128G)
SHA="$(git -C "${CODE}" rev-parse HEAD)"
need_preflight() { [[ -f "${ROOT}/preflight/${SHA}.ok" ]] || { echo "run RB_submit.sh preflight first (commit ${SHA:0:7})"; exit 1; }; }
hms() { printf '%d:%02d:00' $(( $1 / 60 )) $(( $1 % 60 )); }

case "${STAGE}" in
  preflight)
    mkdir -p "${ROOT}/preflight"
    log="${ROOT}/preflight/${SHA}.log"
    (cd "${CODE}" && OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="${CODE}" \
      XDG_CACHE_HOME="${ROOT}/.cache" RB_TOK_DIR=/storage/ice1/2/1/gmat3/hfcache \
      "${PY}" -m pytest -q -p no:cacheprovider tests/research/test_rb.py tests/research/test_rb_analysis.py) > "${log}" 2>&1 \
      || { tail -30 "${log}"; echo "preflight FAILED"; exit 1; }
    tail -3 "${log}"
    ! tail -1 "${log}" | grep -q skipped || { echo "preflight FAILED: tests were skipped"; exit 1; }
    cp "${log}" "${ROOT}/preflight/${SHA}.ok"; echo "preflight passed for ${SHA:0:7}" ;;
  calib)
    need_preflight; guard calib
    min=${RB_CALIB_MIN:-150}
    RB_STAGE=calib RB_MODELS=qwen3-8b:gemma4-e4b-it RB_MIN_GB=40 RB_LIMIT_S=$(( min * 60 )) sub calib "${SMALL[@]}" \
      -t "$(hms "${min}")" --job-name=PAS-RB-calib "${CODE}/pace/research/RB_gpu.sbatch" ;;
  full27)
    need_preflight; guard full27
    min=${RB_FULL_MIN:-330}
    RB_STAGE=full RB_MODELS=qwen3.8-27b RB_MIN_GB=78 RB_LIMIT_S=$(( min * 60 )) sub full27 "${BIG[@]}" \
      -t "$(hms "${min}")" --job-name=PAS-RB-full27 "${CODE}/pace/research/RB_gpu.sbatch" ;;
  main)
    need_preflight; guard main
    PACKS=$(PYTHONPATH="${CODE}" "${PY}" -m wf.research.rb.plan --root "${ROOT}")
    [[ -n "${PACKS}" ]] || { echo "no small model was released by its calibration"; exit 1; }
    while read -r pack min <&3; do
      RB_STAGE=main RB_MODELS="${pack}" RB_MIN_GB=40 RB_LIMIT_S=$(( min * 60 )) sub main "${SMALL[@]}" -t "$(hms "${min}")" \
        --job-name="PAS-RB-main-${pack%%:*}" "${CODE}/pace/research/RB_gpu.sbatch"
    done 3<<< "${PACKS}" ;;
  analysis)
    need_preflight
    dep=$(active | xargs | tr ' ' ':')
    RB_FINAL="${RB_FINAL:-}" sub analysis -p ice-cpu -t 0:30:00 --mem=8G --job-name=PAS-RB-analysis \
      ${dep:+"--dependency=afterany:${dep}"} "${CODE}/pace/research/RB_analysis.sbatch" ;;
  status)
    cat "${ROOT}/jobs.txt"; echo "active: $(active)"
    for f in "${ROOT}"/calibration/*.json; do [[ -f "$f" ]] && PYTHONPATH="${CODE}" "${PY}" -c 'import json,sys
from wf.research.rb.gate import report
print(report(json.load(open(sys.argv[1]))))' "$f"; done
    cat "${ROOT}"/evaluation/*/BLOCKS.json 2>/dev/null || true ;;
esac
