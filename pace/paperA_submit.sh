#!/usr/bin/env bash
# Paper A ALFWorld studies 6 and 7: submission from the ICE login node in the frozen checkout ${PA_ROOT}/code, by the
# coordinator after owner approval and a ledger reservation (design section 8). Modelled on pace/W2s2_submit.sh.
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
cd "${ROOT}/code"
git describe --exact-match --tags HEAD | grep -qE '^research-paperA-alfworld-validity-(frozen|deviation)-' || { echo "not at a Paper A ALFWorld tag"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout"; exit 1; }
mkdir -p "${ROOT}/logs"
NICE="${PA_NICE:-0}"
COMMON=(-A coc -q coc-ice "--nice=${NICE}" --deadline=2026-12-16T21:00:00)
sub() {  # prints the job id; logs only a successful submission
  local id
  id=$(env -u PA_DEV -u WF_PAPERA_DEV -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_WEIGHTS -u WF_WEIGHTS_RECORD -u PA_MODELS \
       -u HF_HUB_CACHE -u HF_XET_CACHE PA_ROOT="${ROOT}" PA_CODE="${ROOT}/code" \
       sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git describe --exact-match --tags HEAD) $(git rev-parse --short HEAD) stage=${STAGE} tier=${PA_TIER:-none} ${id} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
py() { /storage/ice1/2/1/gmat3/envs/serve2/bin/python "$@"; }
models() { PYTHONPATH="${ROOT}/code" py -c "from wf.paperA import models as M; print(' '.join(M.TIERS['${PA_TIER:?set PA_TIER}']))"; }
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
  c=$(PYTHONPATH="${ROOT}/code" py -c "from wf.paperA import models as M; print(M.gpu_constraint('${m}'))")
  mem=$(PYTHONPATH="${ROOT}/code" py -c "from wf.paperA import models as M; print(M.job_mem('${m}'))")
  # time limit: 1.2 x the projected upper GPU-h for this model and tier (cost.json from the smoke), 1 to 8 h
  t=$(PYTHONPATH="${ROOT}/code" py - "${m}" "${PA_TIER}" "${ROOT}/cost.json" <<'PY'
import json, math, sys
m, tier, p = sys.argv[1:4]
try:
    up = json.load(open(p))[tier]["models"][m]["upper"]
except Exception:
    up = 6.0
h = min(8, max(1, math.ceil(1.2 * up)))
print(f"{h}:00:00")
PY
)
  PA_MODEL="${m}" PA_TIER="${PA_TIER}" sub -p ice-gpu --constraint="${c}" --mem="${mem}" -t "${t}" -J "PA67-${m}" "$@" pace/paperA_model.sbatch
}
chain() {
  gate_ok || { echo "data gate not passed"; exit 1; }
  [[ -f "${ROOT}/smoke/qwen3-8b/timing.json" && -f "${ROOT}/cost.json" ]] || { echo "no smoke timing or cost.json: run the smoke first"; exit 1; }
  local ids=() id m base=""
  for m in $(models); do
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
              [[ -f "${ROOT}/runs/${m}/DONE" ]] && continue
              id=$(model_job "${m}") || { [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"; echo "resubmission of ${m} failed; cancelled"; exit 1; }
              ids+=("${id}")
            done
            [[ ${#ids[@]} -gt 0 ]] || { echo "every model is DONE; nothing to resubmit"; exit 0; }
            PA_TIER="${PA_TIER}" sub -p ice-cpu --dependency=afterany:$(IFS=:; echo "${ids[*]}") pace/paperA_analysis.sbatch ;;
  analysis) a=$(active); [[ -z "${a// /}" ]] || { echo "jobs still queued or running: ${a}"; exit 1; }
            PA_TIER="${PA_TIER:?}" sub -p ice-cpu pace/paperA_analysis.sbatch ;;
  *) echo "unknown stage"; exit 1 ;;
esac
