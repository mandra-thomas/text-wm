#!/usr/bin/env bash
# CL submission from the ICE login node, run from an immutable per-tag exec dir (made by CL_make_exec.sh); the helper
# takes the code directory from its own location. By the coordinator, after owner approval and a ledger reservation.
#   bash /storage/ice1/2/1/gmat3/research/CL/exec/<tag>/pace/research/CL_submit.sh <command> [run]
# Commands (run defaults to r1; outputs in /storage/ice1/2/1/gmat3/research/CL/runs/<run>/):
#   tests          CPU: the CL tests in the exec dir (< 2 min)
#   smoke          GPU (48 GB class), 0:45: contrast-blind smoke of the minimal roster's five models (goal-neutral
#                  prompts only), then the CPU readout afterany (smoke/readout.json: tokenization, agreement, s/prompt,
#                  projected GPU-hours per plan). Reserve 0.5 GPU-h.
#   smoke-strong   GPU (80 GB class), 1:30: the same for qwen3.8-27b and gemma4-31b-it (expanded plan only).
#   minimal        GPU x2 (48 GB class), each: gate partition, gate, evaluation of competent models, n = 400;
#                  then the analysis (CPU) afterany. Job A: qwen3-8b, llama3.1-8b, mistral-7b-v0.3;
#                  job B: qwen3.5-9b, olmo2-7b-instruct.
#   expanded       as minimal with n = 800 (instead of minimal, not after it).
#   large          GPU x2 (80 GB class), n = 400: job C qwen3.8-27b, job D gemma4-31b-it; its own analysis. Needs the
#                  smoke-strong readout.
#   analysis PLAN  CPU: rerun the analysis of a plan.
#   resubmit-<A|B|C|D> PLAN   the one resubmission of one main job of a plan (it resumes from the saved episodes), with
#                  the plan's analysis afterany.
#   lost PLAN MODEL  after the one resubmission of the model's job has ended with the model's evaluation unfinished:
#                  record it in runs/<run>/lost_<PLAN>.json (it then counts in the Holm family with p = 1 and the
#                  analysis is no longer provisional on its account). The analysis of record is the first
#                  non-provisional analysis of the plan (design section 5).
# Only run r1 counts; minimal and expanded are alternatives, guarded across every run name in jobs.txt.
# Every job: -A coc -q coc-ice -p ice-gpu (GPU) or ice-cpu (CPU), bracketed constraints, --nice=0,
# --deadline=2026-12-16T21:00:00; development variables (WF_MOCK_*, PYTHONPATH, HF caches) are removed at submission
# and the job preamble (CL_env.sh) sets every variable the code reads.
set -euo pipefail
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${CODE}"
ROOT=/storage/ice1/2/1/gmat3/research/CL
TAG="$(git describe --exact-match --tags HEAD 2>/dev/null || true)"
[[ "${TAG}" =~ ^research-CL- ]] || { echo "not at a research-CL-* tag"; exit 1; }
[[ "${CODE}" == "${ROOT}/exec/${TAG}" ]] || { echo "run me from ${ROOT}/exec/${TAG}, not ${CODE}"; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "dirty exec dir"; exit 1; }
CMD="${1:?command}"
RUNNAME="${CL_RUNNAME:-r1}"
RUN="${ROOT}/runs/${RUNNAME}"
mkdir -p "${ROOT}/logs" "${RUN}"
COMMON=(-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00)
G48="(gpu-l40s|gpu-h100|gpu-h200)"     # brackets: ICE appends &cuda13 to the constraint
G80="(gpu-h100|gpu-h200)"
SERVE2=/storage/ice1/2/1/gmat3/envs/serve2/bin/python

sub() {  # <label> <stage> <models> <plan> <limit_s> sbatch-args... ; prints the job id, logs a successful submission
  local label="$1" stage="$2" models="$3" plan="$4" lim="$5" id
  shift 5
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT -u PYTHONPATH -u HF_HUB_CACHE -u TRANSFORMERS_CACHE \
       CL_CODE="${CODE}" CL_RUN="${RUN}" CL_STAGE="${stage}" CL_MODELS="${models}" CL_PLAN="${plan}" \
       CL_LIMIT_S="${lim}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  id="${id%%;*}"
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') ${TAG} $(git rev-parse --short HEAD) run=${RUNNAME} label=${label} ${id} stage=${stage} plan=${plan} models=${models} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
already() { [[ -f "${ROOT}/jobs.txt" ]] && grep -q "run=${RUNNAME} label=$1 " "${ROOT}/jobs.txt"; }          # exact label
already_prefix() { [[ -f "${ROOT}/jobs.txt" ]] && grep -q "run=${RUNNAME} label=$1" "${ROOT}/jobs.txt"; }     # label prefix
already_any_run() { [[ -f "${ROOT}/jobs.txt" ]] && grep -q " label=$1" "${ROOT}/jobs.txt"; }                 # any run name
gpu() {  # <label> <stage> <models> <plan> <time h:mm:ss> <constraint> <mem>
  local s
  s=$(echo "$5" | awk -F: '{print $1*3600+$2*60+$3}')
  sub "$1" "$2" "$3" "$4" "${s}" -p ice-gpu --gres=gpu:1 --constraint="$6" --mem="$7" -t "$5" -J "CL-$1" \
      "${CODE}/pace/research/CL_gpu.sbatch"
}
cpu() {  # <label> <stage> <models> <plan> [sbatch args...]
  local l="$1" st="$2" m="$3" p="$4"
  shift 4
  sub "${l}" "${st}" "${m}" "${p}" 3600 -p ice-cpu -t 1:00:00 -J "CL-${l}" "$@" "${CODE}/pace/research/CL_cpu.sbatch"
}
MIN_A="qwen3-8b:llama3.1-8b:mistral-7b-v0.3"
MIN_B="qwen3.5-9b:olmo2-7b-instruct"
ALL_SMALL="qwen3-8b:llama3.1-8b:mistral-7b-v0.3:qwen3.5-9b:olmo2-7b-instruct"
case "${CMD}" in
  tests)
    cpu tests tests none none ;;
  smoke)
    already smoke && { echo "smoke already submitted for ${RUNNAME}"; exit 1; }
    s=$(gpu smoke smoke "${ALL_SMALL}" none 0:45:00 "${G48}" 64G) || { echo "smoke submission failed"; exit 1; }
    r=$(cpu readout readout "${ALL_SMALL}" none --dependency=afterany:"${s}") || { scancel "${s}"; echo "readout submission failed; ${s} cancelled"; exit 1; }
    echo "${s} ${r}" ;;
  smoke-strong)
    already smoke-strong && { echo "already submitted"; exit 1; }
    s=$(gpu smoke-strong smoke "qwen3.8-27b:gemma4-31b-it" none 1:30:00 "${G80}" 128G) || { echo "submission failed"; exit 1; }
    r=$(cpu readout-strong readout "qwen3-8b:llama3.1-8b:mistral-7b-v0.3:qwen3.5-9b:olmo2-7b-instruct:qwen3.8-27b:gemma4-31b-it" none --dependency=afterany:"${s}") \
      || { scancel "${s}"; echo "readout submission failed; ${s} cancelled"; exit 1; }
    echo "${s} ${r}" ;;
  minimal|expanded|large)
    PLAN="${CMD}"
    already_prefix "main-${PLAN}-" && { echo "plan ${PLAN} already submitted"; exit 1; }
    if [[ "${PLAN}" != large ]]; then
      for p in minimal expanded; do already_any_run "main-${p}-" && { echo "plan ${p} already submitted: minimal and expanded are alternatives"; exit 1; }; done
    fi
    [[ -f "${RUN}/smoke/readout.json" ]] || { echo "no smoke readout: run the smoke first"; exit 1; }
    # a model whose smoke failed still runs its gate partition, where the same checks fail it (not assessable or not
    # competent); the plan is refused only if none of its models finished the smoke cleanly
    "${SERVE2}" - "${RUN}/smoke/readout.json" "${PLAN}" <<'PY' || { echo "no model of the plan finished the smoke cleanly"; exit 1; }
import json, sys
sys.path.insert(0, ".")
from wf.research.cl.config import ROSTER_PLANS
r = json.load(open(sys.argv[1]))["models"]
ok = [m for m in ROSTER_PLANS[sys.argv[2]] if r.get(m, {}).get("done") and r[m].get("tokenization_ok") and r[m].get("agreement_ok")]
print("smoke clean:", ok)
sys.exit(0 if ok else 1)
PY
    ids=()
    if [[ "${PLAN}" == large ]]; then
      c=$(gpu "main-${PLAN}-C" main "qwen3.8-27b" "${PLAN}" 8:00:00 "${G80}" 128G) || { echo "submission C failed"; exit 1; }
      ids+=("${c}")
      d=$(gpu "main-${PLAN}-D" main "gemma4-31b-it" "${PLAN}" 8:00:00 "${G80}" 128G) || { scancel "${ids[@]}"; echo "submission D failed; cancelled ${ids[*]}"; exit 1; }
      ids+=("${d}")
    else
      T=$([[ "${PLAN}" == expanded ]] && echo 8:00:00 || echo 6:00:00)
      a=$(gpu "main-${PLAN}-A" main "${MIN_A}" "${PLAN}" "${T}" "${G48}" 64G) || { echo "submission A failed"; exit 1; }
      ids+=("${a}")
      b=$(gpu "main-${PLAN}-B" main "${MIN_B}" "${PLAN}" "${T}" "${G48}" 96G) || { scancel "${ids[@]}"; echo "submission B failed; cancelled ${ids[*]}"; exit 1; }
      ids+=("${b}")
    fi
    dep=$(IFS=:; echo "${ids[*]}")
    z=$(cpu "analysis-${PLAN}" analysis none "${PLAN}" --dependency=afterany:"${dep}") || { scancel "${ids[@]}"; echo "analysis submission failed; cancelled ${ids[*]}"; exit 1; }
    echo "${ids[*]} ${z}" ;;
  analysis)
    PLAN="${2:?plan}"
    cpu "analysis-${PLAN}-$(date +%s)" analysis none "${PLAN}" ;;
  resubmit-A|resubmit-B|resubmit-C|resubmit-D)
    PLAN="${2:?plan}"; J="${CMD#resubmit-}"
    already "resub-${PLAN}-${J}" && { echo "the one resubmission of ${J} was already used"; exit 1; }
    case "${J}" in
      A) r=$(gpu "resub-${PLAN}-A" main "${MIN_A}" "${PLAN}" 8:00:00 "${G48}" 64G) ;;
      B) r=$(gpu "resub-${PLAN}-B" main "${MIN_B}" "${PLAN}" 8:00:00 "${G48}" 96G) ;;
      C) r=$(gpu "resub-${PLAN}-C" main "qwen3.8-27b" "${PLAN}" 8:00:00 "${G80}" 128G) ;;
      D) r=$(gpu "resub-${PLAN}-D" main "gemma4-31b-it" "${PLAN}" 8:00:00 "${G80}" 128G) ;;
    esac
    [[ -n "${r:-}" ]] || { echo "resubmission failed"; exit 1; }
    z=$(cpu "analysis-${PLAN}-resub-${J}" analysis none "${PLAN}" --dependency=afterany:"${r}") || { echo "analysis submission failed (resubmission ${r} stays)"; exit 1; }
    echo "${r} ${z}" ;;
  lost)
    PLAN="${2:?plan}"; M="${3:?model}"
    case "${M}" in
      qwen3-8b|llama3.1-8b|mistral-7b-v0.3) J=A ;; qwen3.5-9b|olmo2-7b-instruct) J=B ;; qwen3.8-27b) J=C ;; gemma4-31b-it) J=D ;;
      *) echo "unknown model"; exit 1 ;;
    esac
    already "resub-${PLAN}-${J}" || { echo "${M} cannot be declared lost before its job's one resubmission"; exit 1; }
    ids=$(grep "run=${RUNNAME} label=resub-${PLAN}-${J} " "${ROOT}/jobs.txt" | awk '{for(i=1;i<=NF;i++) if($i ~ /^label=/) print $(i+1)}')
    for id in ${ids}; do squeue -h -j "${id}" 2>/dev/null | grep -q . && { echo "resubmission ${id} still queued or running"; exit 1; }; done
    [[ ! -f "${RUN}/eval/${M}/DONE.json" ]] || { echo "${M} finished; not lost"; exit 1; }
    "${SERVE2}" - "${RUN}/lost_${PLAN}.json" "${M}" <<'PY'
import json, os, sys
p, m = sys.argv[1], sys.argv[2]
d = json.load(open(p)) if os.path.exists(p) else {"models": []}
if m not in d["models"]:
    d["models"].append(m)
tmp = p + ".tmp"
open(tmp, "w").write(json.dumps(d, indent=1) + "\n")
os.replace(tmp, p)
print("lost:", d["models"])
PY
    echo "$(date '+%F %T') ${TAG} run=${RUNNAME} label=lost-${PLAN}-${M} declared" >> "${ROOT}/jobs.txt" ;;
  *) echo "unknown command ${CMD}"; exit 1 ;;
esac
