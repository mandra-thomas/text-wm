#!/usr/bin/env bash
# PAR (Paper A robustness) submission from the ICE login node, by the coordinator only (after a ledger reservation).
#
#   pace/research/PAR_submit.sh exec                 # create (or verify) the immutable per-tag execution directory
#   pace/research/PAR_submit.sh smoke                # contrast-blind smoke, one GPU job, <= 0.3 GPU-h; writes
#                                                    # ROOT/smoke/<model>/smoke.json and ROOT/smoke/cost.json
#   PAR_PLAN=minimal pace/research/PAR_submit.sh chain     # one GPU job per model of the plan that is neither DONE nor
#                                                    # queued/running (so a second call resumes unfinished models),
#                                                    # the reasoning job afterok its model (expanded plans), then the
#                                                    # CPU analysis afterany all of them
#   PAR_PLAN=minimal pace/research/PAR_submit.sh analysis  # rerun the CPU analysis (e.g. after the parser audit)
#   PAR_PLAN=minimal pace/research/PAR_submit.sh audit-export   # login node, seconds: the blind parser-audit sample
#
# The code directory is derived from this script's own location and must sit at a research-paperA-robustness-
# (frozen|deviation)-* tag, clean. Every job runs from the per-tag execution directory
# /storage/ice1/2/1/gmat3/research/PAR/exec/<tag>/ (a fresh clone at the tag, made here, read-only apart from .git), never
# from a shared code/ checkout; outputs go to /storage/ice1/2/1/gmat3/research/PAR/runs/. Every job: -A coc -q coc-ice,
# one partition (-p ice-gpu, or ice-cpu for the analysis), bracketed GPU constraints, --nice=${PAR_NICE:-0},
# --deadline=2026-12-16T21:00:00. No tag is created here.
set -euo pipefail
BASE=/storage/ice1/2/1/gmat3/research/PAR
ROOT="${BASE}/runs"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
cd "${SRC}"
TAG=$(git describe --exact-match --tags HEAD 2>/dev/null) || { echo "not at a tag"; exit 1; }
[[ "${TAG}" =~ ^research-paperA-robustness-(frozen|deviation)- ]] || { echo "not at a PAR tag: ${TAG}"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
SHA=$(git rev-parse HEAD)
EXEC="${BASE}/exec/${TAG}"
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
NICE="${PAR_NICE:-0}"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T21:00:00)
SMALL='(gpu-l40s|gpu-h100|gpu-h200)'
LARGE='(gpu-h100|gpu-h200)'
mkdir -p "${ROOT}/logs" "${BASE}/exec"

make_exec() {  # a fresh clone at the tag; refuses a symlink, a code/ directory, or an existing directory at another commit
  [[ ! -L "${EXEC}" ]] || { echo "${EXEC} is a symlink: refused"; exit 1; }
  [[ "$(basename "${EXEC}")" != code ]] || { echo "refused: code/"; exit 1; }
  if [[ ! -d "${EXEC}" ]]; then
    local tmp="${EXEC}.tmp.$$"
    git clone --quiet --no-hardlinks "${SRC}" "${tmp}"
    git -C "${tmp}" -c advice.detachedHead=false checkout --quiet "refs/tags/${TAG}"
    [[ "$(git -C "${tmp}" rev-parse HEAD)" == "${SHA}" ]] || { rm -rf "${tmp}"; echo "clone is not at ${SHA}"; exit 1; }
    mv "${tmp}" "${EXEC}"
    find "${EXEC}" -path "${EXEC}/.git" -prune -o -type f -exec chmod a-w {} +
    echo "$(date '+%F %T') exec ${TAG} ${SHA} created ${EXEC}" >> "${ROOT}/jobs.txt"
  fi
  [[ "$(git -C "${EXEC}" rev-parse HEAD)" == "${SHA}" ]] || { echo "${EXEC} is not at ${SHA}: refused"; exit 1; }
  [[ -z "$(git -C "${EXEC}" status --porcelain --untracked-files=no)" ]] || { echo "${EXEC} is dirty: refused"; exit 1; }
  [[ "$(git -C "${EXEC}" describe --exact-match --tags HEAD)" == "${TAG}" ]] || { echo "${EXEC} tag mismatch"; exit 1; }
}

sub() {  # <stage> <model> sbatch-args... ; prints the job id; logs only a successful submission
  local stage="$1" model="$2" id
  shift 2
  # sbatch --export=ALL,VAR=a,b would cut a value at a comma: every variable is set in the environment instead
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u PYTHONPATH -u HF_HUB_CACHE -u TRANSFORMERS_CACHE \
       PAR_EXEC="${EXEC}" PAR_ROOT="${ROOT}" PAR_PLAN="${PAR_PLAN:-minimal}" PAR_MODEL="${model}" PAR_STAGE="${stage}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" --chdir="${ROOT}" \
       --output="${ROOT}/logs/PAR_${stage}_${model//:/+}_%j.out" --error="${ROOT}/logs/PAR_${stage}_${model//:/+}_%j.err" \
       "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} ${SHA:0:7} plan=${PAR_PLAN:-minimal} ${id} stage=${stage} model=${model} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}

info() {  # <model> <stage> -> "constraint mem time" (time = 1.5 x projected upper GPU-h, at least 1 h)
  PYTHONPATH="${EXEC}" "${PY}" - "$1" "$2" "${PAR_PLAN:-minimal}" "${ROOT}" "${SMALL}" "${LARGE}" <<'PY'
import math, sys
from pathlib import Path
from wf.research.ls.models import ROSTER
from wf.research.par import cost
from wf.research.par.plans import PLANS
m, stage, plan, root, small, large = sys.argv[1:7]
spec = ROSTER[m]
sm = cost.smoke_rates(Path(root)).get(m)
c = cost.model_cost(m, PLANS[plan]["models"][m], stage == "think", sm)
up = c["upper"]
if stage == "think":
    up -= cost.model_cost(m, PLANS[plan]["models"][m], False, sm)["upper"]
minutes = max(60, math.ceil(1.5 * up * 60 / 15) * 15)
print(large if spec.gpu_min_gb >= 80 else small, f"{spec.mem_gb}G", f"{minutes // 60}:{minutes % 60:02d}:00")
PY
}

active() {  # PAR job ids from jobs.txt still queued or running
  local ids q
  ids=$(grep -oE 'plan=[a-z0-9]+ [0-9]+ ' "${ROOT}/jobs.txt" 2>/dev/null | awk '{print $2}' | sort -u)
  q=$(squeue -h -u "${USER}" -o %i | sort -u)
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}

active_for() {  # <stage> <model>: queued/running job ids of that stage and model
  local a ids=""
  a=$(active)
  for id in ${a}; do grep -qE " ${id} stage=$1 model=$2 " "${ROOT}/jobs.txt" && ids+="${id} "; done
  echo "${ids}"
}

STAGE="${1:?stage: exec | smoke | chain | analysis | audit-export}"
case "${STAGE}" in
  exec) make_exec; echo "${EXEC} at ${TAG} (${SHA:0:7})" ;;
  smoke)
    make_exec
    [[ ! -f "${ROOT}/smoke/SMOKE_DONE.json" ]] || { echo "smoke already ran"; exit 1; }
    MODELS=$(PYTHONPATH="${EXEC}" "${PY}" -c "from wf.research.par.plans import SMOKE_MODELS; print(':'.join(SMOKE_MODELS))")
    [[ -z "$(active_for smoke "${MODELS}")" ]] || { echo "a smoke job is queued or running"; exit 1; }
    id=$(PAR_PLAN=minimal sub smoke "${MODELS}" -p ice-gpu --gres=gpu:1 --constraint="${SMALL}" --mem=64G \
         -t 1:00:00 "${EXEC}/pace/research/PAR_gpu.sbatch") || { echo "smoke submission failed"; exit 1; }
    echo "smoke job ${id} (models ${MODELS})" ;;
  chain)
    make_exec
    PLAN="${PAR_PLAN:?set PAR_PLAN}"
    if [[ ! -f "${ROOT}/smoke/SMOKE_DONE.json" ]]; then
      [[ "${PAR_NO_SMOKE:-}" == 1 ]] || { echo "no smoke yet (PAR_NO_SMOKE=1 overrides; logged)"; exit 1; }
      echo "$(date '+%F %T') ${TAG} PAR_NO_SMOKE=1 override for plan ${PLAN}" >> "${ROOT}/jobs.txt"
    fi
    MODELS=$(PYTHONPATH="${EXEC}" "${PY}" -c "from wf.research.par.plans import PLANS; print(' '.join(PLANS['${PLAN}']['models']))")
    THINKS=$(PYTHONPATH="${EXEC}" "${PY}" -c "from wf.research.par.plans import PLANS; print(' '.join(PLANS['${PLAN}']['think']))")
    ids=()
    for m in ${MODELS}; do
      main_id=""
      if [[ -f "${ROOT}/scores/${m}/DONE.json" ]]; then
        echo "${m}: main DONE"
      elif [[ -n "$(active_for main "${m}")" ]]; then
        echo "${m}: main job already queued or running: $(active_for main "${m}")"; ids+=($(active_for main "${m}"))
      else
        read -r C MEM T < <(info "${m}" main)
        main_id=$(sub main "${m}" -p ice-gpu --gres=gpu:1 --constraint="${C}" --mem="${MEM}" -t "${T}" \
                  "${EXEC}/pace/research/PAR_gpu.sbatch") \
          || { [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"; echo "submission for ${m} failed; cancelled ${ids[*]:-nothing}"; exit 1; }
        ids+=("${main_id}")
      fi
      if [[ " ${THINKS} " == *" ${m} "* ]]; then
        if [[ -f "${ROOT}/scores/${m}/evaluation/think/DONE.json" || -n "$(active_for think "${m}")" ]] \
           || grep -q '"competent": false' "${ROOT}/gates/${m}-think.json" 2>/dev/null; then
          echo "${m}: reasoning cell DONE, active, or not competent on practice"
        else
          read -r C MEM T < <(info "${m}" think)
          dep=(); [[ -n "${main_id}" ]] && dep=(--dependency=afterok:"${main_id}")
          tid=$(sub think "${m}" -p ice-gpu --gres=gpu:1 --constraint="${C}" --mem="${MEM}" -t "${T}" ${dep[@]+"${dep[@]}"} \
                "${EXEC}/pace/research/PAR_gpu.sbatch") \
            || { scancel "${ids[@]}"; echo "reasoning submission for ${m} failed; cancelled ${ids[*]}"; exit 1; }
          ids+=("${tid}")
        fi
      fi
    done
    [[ ${#ids[@]} -gt 0 ]] || { echo "every model of ${PLAN} is DONE: run the analysis stage"; exit 0; }
    aid=$(sub analysis all -p ice-cpu --dependency=afterany:"$(IFS=:; echo "${ids[*]}")" \
          "${EXEC}/pace/research/PAR_analysis.sbatch") || { scancel "${ids[@]}"; echo "analysis submission failed; cancelled"; exit 1; }
    echo "model jobs: ${ids[*]}; analysis: ${aid}" ;;
  analysis)
    make_exec
    PLAN="${PAR_PLAN:?set PAR_PLAN}"
    a=$(active); [[ -z "${a// /}" ]] || { echo "PAR jobs still queued or running: ${a}"; exit 1; }
    sub analysis all -p ice-cpu "${EXEC}/pace/research/PAR_analysis.sbatch" ;;
  audit-export)
    make_exec
    PYTHONPATH="${EXEC}" PYTHONDONTWRITEBYTECODE=1 "${PY}" -m wf.research.par.audit export --root "${ROOT}" --plan "${PAR_PLAN:?}"
    echo "$(date '+%F %T') ${TAG} audit-export plan=${PAR_PLAN}" >> "${ROOT}/jobs.txt" ;;
  *) echo "unknown stage ${STAGE}"; exit 1 ;;
esac
