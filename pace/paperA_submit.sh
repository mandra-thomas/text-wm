#!/usr/bin/env bash
# Paper A ALFWorld studies 6 and 7: submission from the ICE login node, by the coordinator after owner approval and a
# ledger reservation (design section 8). Modelled on pace/W2s2_submit.sh.
# Deviation D1: the code dir is the checkout this script sits in. At a frozen tag that is ${PA_ROOT}/code; at a
# deviation tag it must be the immutable per-tag exec dir ${PA_ROOT}/exec/<tag>/ (jobs from code/ may still be queued
# or running, so a deviation never runs from code/). Jobs get PA_CODE=<that dir>.
#   pace/paperA_submit.sh gate                     # D1: recompute the data gate on the first 120 games (login node,
#                                                  # seconds); the frozen failed gate is kept as data_gate_frozen_k100.json
#   PA_TIER=strong [PA_STRONG_SCOPE=gen] pace/paperA_submit.sh chain   # D1: Qwen3.5-9B, Qwen3.8-27B (+ thinking on in
#                                                  # the same job), Gemma-4-31B; gen = generations only, no Study 6 scores
#   pace/paperA_submit.sh build                    # CPU: items (practice, evaluation) and the data gate
#   PA_TIER=minimal pace/paperA_submit.sh smoke    # GPU <= 0.3 h: contrast-blind timing smoke + costing helper
#   PA_TIER=minimal pace/paperA_submit.sh chain    # one GPU job per model of the tier (parallel) -> analysis (afterany)
#   PA_TIER=minimal pace/paperA_submit.sh resubmit # the ONE resubmission of unfinished model jobs (all ended first)
#   PA_TIER=minimal pace/paperA_submit.sh analysis # rerun the CPU analysis (after the parser audit is certified)
# Tiers: minimal = Qwen3-8B + Llama-3.1-8B; preferred = the seven-model roster; expanded = + Qwen3.8 27B thinking on.
# Reserve in the ledger first: `python -m wf.paperA.cost --root ${PA_ROOT}` prints central and upper GPU-h per tier.
# Every job: -A coc -q coc-ice --nice=${PA_NICE:-0} --deadline=2026-12-16T21:00:00. No tag is created here.
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/PA67
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "${CODE}"
TAG=$(git describe --exact-match --tags HEAD 2>/dev/null) || { echo "not at a tag"; exit 1; }
[[ "${TAG}" =~ ^research-paperA-alfworld-validity-(frozen|deviation)- ]] || { echo "not at a Paper A ALFWorld tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
if [[ "${TAG}" == *-deviation-* ]]; then
  [[ ! -L "${ROOT}/exec/${TAG}" ]] || { echo "${ROOT}/exec/${TAG} is a symlink: refused"; exit 1; }
  [[ "${CODE}" == "$(cd "${ROOT}/exec/${TAG}" 2>/dev/null && pwd -P)" ]] \
    || { echo "a deviation runs only from ${ROOT}/exec/${TAG} (this is ${CODE})"; exit 1; }
  [[ "${CODE}" != "$(cd "${ROOT}/code" && pwd -P)" ]] || { echo "a deviation never runs from code/"; exit 1; }
else
  [[ "${CODE}" == "$(cd "${ROOT}/code" && pwd -P)" ]] || { echo "the frozen study runs only from ${ROOT}/code"; exit 1; }
fi
mkdir -p "${ROOT}/logs"
NICE="${PA_NICE:-0}"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T21:00:00)
sub() {  # prints the job id; logs only a successful submission
  local id
  id=$(env -u PA_DEV -u WF_PAPERA_DEV -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_WEIGHTS -u WF_WEIGHTS_RECORD -u PA_MODELS \
       -u HF_HUB_CACHE -u HF_XET_CACHE PA_ROOT="${ROOT}" PA_CODE="${CODE}" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) stage=${STAGE} tier=${PA_TIER:-none} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
py() { /storage/ice1/2/1/gmat3/envs/serve2/bin/python "$@"; }
models() { PYTHONPATH="${CODE}" py -c "from wf.paperA import models as M; print(' '.join(M.TIERS['${PA_TIER:?set PA_TIER}']))"; }
gate_ok() { py -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("pass") is True else 1)' "${ROOT}/gates/data_gate.json" 2>/dev/null; }
active() {
  local ids q
  ids=$(grep -oE 'tier=[a-z]+ [0-9]+ ' "${ROOT}/jobs.txt" 2>/dev/null | awk '{print $2}' | sort -u)
  q=$(squeue -h -u "${USER}" -o %i | sort -u)
  comm -12 <(echo "${ids}") <(echo "${q}") | tr '\n' ' '
}
model_job() {  # $1 model, $2 dependency args...
  local m="$1"; shift
  local c mem t
  c=$(PYTHONPATH="${CODE}" py -c "from wf.paperA import models as M; print(M.gpu_constraint('${m}'))")
  mem=$(PYTHONPATH="${CODE}" py -c "from wf.paperA import models as M; print(M.job_mem('${m}'))")
  # time limit: 1.2 x the projected upper GPU-h for this model and tier (cost.json from the smoke), 1 to 8 h
  t=$(PYTHONPATH="${CODE}" py - "${m}" "${PA_TIER}" "${ROOT}/cost.json" <<'PY'
import json, math, sys
m, tier, p = sys.argv[1:4]
try:
    r = json.load(open(p))[tier]["models"]
    up = r[m]["upper"] + (r["qwen3.8-27b-think"]["upper"] if tier == "strong" and m == "qwen3.8-27b" else 0.0)
except Exception:
    up = 6.0
h = min(16 if tier == "strong" else 8, max(1, math.ceil(1.2 * up)))
print(f"{h}:00:00")
PY
)
  if [[ "${PA_TIER}" == strong ]]; then  # D1
    PA_MODEL="${m}" PA_TIER=strong PA_WITH_THINK=$([[ "${m}" == qwen3.8-27b ]] && echo 1 || echo 0) \
      PA_STRONG_SCOPE="${PA_STRONG_SCOPE:-full}" sub -p ice-gpu --constraint="${c}" --mem="${mem}" -t "${t}" \
      -J "PA67-${m}" "$@" pace/paperA_strong.sbatch
  else
    PA_MODEL="${m}" PA_TIER="${PA_TIER}" sub -p ice-gpu --constraint="${c}" --mem="${mem}" -t "${t}" -J "PA67-${m}" "$@" pace/paperA_model.sbatch
  fi
}
chain() {
  gate_ok || { echo "data gate not passed"; exit 1; }
  [[ -f "${ROOT}/smoke/qwen3-8b/timing.json" && -f "${ROOT}/cost.json" ]] || { echo "no smoke timing or cost.json: run the smoke first"; exit 1; }
  local ids=() id m base=""
  for m in $(models); do
    [[ "${PA_TIER}" == strong && "${m}" == qwen3.8-27b-think ]] && continue  # D1: runs inside Qwen3.8 27B's job
    dep=()
    # the reasoning condition starts only after its base model's job succeeded (review finding 9b)
    [[ "${m}" == qwen3.8-27b-think && -n "${base}" ]] && dep=(--dependency=afterok:"${base}")
    id=$(model_job "${m}" ${dep[@]+"${dep[@]}"}) || { [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"; echo "submission of ${m} failed; earlier jobs cancelled"; exit 1; }
    [[ "${m}" == qwen3.8-27b ]] && base="${id}"
    ids+=("${id}")
  done
  id=$(PA_TIER="${PA_TIER}" sub -p ice-cpu --dependency=afterany:$(IFS=:; echo "${ids[*]}") pace/paperA_analysis.sbatch) \
    || { scancel "${ids[@]}"; echo "analysis submission failed; model jobs cancelled"; exit 1; }
  echo "${ids[*]} ${id}"
}
n_chain() { if [[ -f "${ROOT}/jobs.txt" ]]; then grep -cE "stage=(chain|resubmit) tier=${PA_TIER:?} .*paperA_analysis.sbatch" "${ROOT}/jobs.txt" || true; else echo 0; fi; }
STAGE="${1:?}"
case "${STAGE}" in
  gate)     [[ "${TAG}" == *-deviation-* ]] || { echo "the gate stage belongs to deviation D1"; exit 1; }
            [[ -f "${ROOT}/items/BUILD_DONE_eval" && -f "${ROOT}/items/BUILD_DONE_practice" ]] || { echo "build not done"; exit 1; }
            # D1 review finding 4: the frozen build job writes its own gate right after BUILD_DONE_eval; wait for it
            [[ -z "$(squeue -h -u "${USER}" -n PA67-build -o %i)" ]] || { echo "the frozen build job is still active"; exit 1; }
            G="${ROOT}/gates/data_gate.json"
            [[ -f "${G}" || -f "${ROOT}/gates/data_gate_frozen_k100.json" ]] \
              || { echo "the frozen build wrote no data gate (did it die before its gate step?): resolve by hand"; exit 1; }
            if [[ -f "${G}" ]] && ! py -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("deviation") == "D1" else 1)' "${G}"; then
              [[ ! -e "${ROOT}/gates/data_gate_frozen_k100.json" ]] || { echo "data_gate_frozen_k100.json exists: refused"; exit 1; }
              mv "${G}" "${ROOT}/gates/data_gate_frozen_k100.json"
            fi
            [[ ! -f "${G}" ]] || { echo "D1 data gate already written"; exit 1; }
            PYTHONPATH="${CODE}" py -m wf.paperA.build gate --out-dir "${ROOT}/items" || true   # logged either way
            echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) stage=gate (login node) pass=$(py -c 'import json,sys; print(json.load(open(sys.argv[1]))["pass"])' "${G}")" >> "${ROOT}/jobs.txt"
            tail -1 "${ROOT}/jobs.txt" ;;
  build)    [[ ! -f "${ROOT}/gates/data_gate.json" ]] || { echo "data gate exists: already built"; exit 1; }
            sub -p ice-cpu pace/paperA_build.sbatch ;;
  smoke)    gate_ok || { echo "data gate not passed"; exit 1; }
            [[ ! -f "${ROOT}/smoke/qwen3-8b/timing.json" ]] || { echo "smoke already ran"; exit 1; }
            sub -p ice-gpu pace/paperA_smoke.sbatch ;;
  chain)    [[ "$(n_chain)" == 0 ]] || { echo "already submitted for tier ${PA_TIER}"; exit 1; }
            chain ;;
  resubmit) [[ "$(n_chain)" == 1 ]] || { echo "the one resubmission is allowed only after exactly one chain"; exit 1; }
            a=$(active); [[ -z "${a// /}" ]] || { echo "earlier jobs still queued or running: ${a}"; exit 1; }
            echo "RESUBMISSION (design section 8: unfinished model jobs only; log the reason in the runs note)"
            ids=()
            for m in $(models); do
              if [[ "${PA_TIER}" == strong ]]; then  # D1 review finding 3: the reasoning condition lives in the 27B job
                [[ "${m}" == qwen3.8-27b-think ]] && continue
                fin="${ROOT}/runs/${m}/DONE"
                [[ "${PA_STRONG_SCOPE:-full}" == gen ]] && fin="${ROOT}/runs/${m}/GEN_DONE"
                if [[ -f "${fin}" ]] && { [[ "${m}" != qwen3.8-27b ]] || [[ -f "${ROOT}/runs/qwen3.8-27b-think/DONE" ]]; }; then
                  continue
                fi
              else
                [[ -f "${ROOT}/runs/${m}/DONE" ]] && continue
              fi
              id=$(model_job "${m}") || { [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"; echo "resubmission of ${m} failed; cancelled"; exit 1; }
              ids+=("${id}")
            done
            [[ ${#ids[@]} -gt 0 ]] || { echo "every model is DONE; nothing to resubmit"; exit 0; }
            PA_TIER="${PA_TIER}" sub -p ice-cpu --dependency=afterany:$(IFS=:; echo "${ids[*]}") pace/paperA_analysis.sbatch ;;
  analysis) a=$(active); [[ -z "${a// /}" ]] || { echo "jobs still queued or running: ${a}"; exit 1; }
            PA_TIER="${PA_TIER:?}" sub -p ice-cpu pace/paperA_analysis.sbatch ;;
  *) echo "unknown stage"; exit 1 ;;
esac
