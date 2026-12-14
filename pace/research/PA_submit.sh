#!/usr/bin/env bash
# PA-SB submission from the ICE login node, in the frozen checkout /storage/ice1/2/1/gmat3/research/PA/code, by the
# coordinator (design section 10). Every job: -A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00; one job per
# model so models run in parallel. Each submission is logged in PA/jobs.txt only when sbatch returns a job id.
#   pace/research/PA_submit.sh build                    CPU: items, prompt-example check, cue gate          (~0.5 h CPU)
#   pace/research/PA_submit.sh smoke                    GPU: contrast-blind timing smoke (practice items, neutral line)
#                                                       of the minimal plan's two models, one job (~0.15 GPU-h), then the
#                                                       CPU smoke readout; afterok on the build if it is still queued.
#                                                       PA_SMOKE=full: five small models + Qwen3.8-27B, two jobs (~0.35)
#   PA_PLAN=minimal|preferred|expanded pace/research/PA_submit.sh main   one GPU job per model of the plan (practice ->
#                                                       gate -> evaluation), then the CPU analysis (afterany).
#                                                       PA_MODELS=a:b limits it to those models; models already complete
#                                                       or with a queued/running main job are skipped (deviation D1)
#   pace/research/PA_submit.sh reason                   expanded plan only: Qwen3.8-27B thinking-on condition
#   pace/research/PA_submit.sh analyse                  the CPU analysis alone (e.g. after a resubmitted model job)
#   pace/research/PA_submit.sh status                   queue and markers
# Reserve GPU-hours in the ledger first (python -m wf.research.sb.cost --smoke-root /storage/ice1/2/1/gmat3/research/PA).
set -euo pipefail
ROOT=/storage/ice1/2/1/gmat3/research/PA
cd "${ROOT}/code"
git tag --points-at HEAD | grep -qE '^research-paperA-state-belief-(frozen|deviation)-' \
  || { echo "HEAD carries no research-paperA-state-belief-frozen-* tag: refused"; exit 1; }
[[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout: refused"; exit 1; }
mkdir -p "${ROOT}/logs"
COMMON=(-A coc -q coc-ice --nice=0 --deadline=2026-12-16T21:00:00 --output="${ROOT}/logs/%x_%j.out" --error="${ROOT}/logs/%x_%j.err")
SMALL='(gpu-l40s|gpu-h100|gpu-h200)'
BIG='(gpu-h100|gpu-h200|A100-80GB)'
PY=/storage/ice1/2/1/gmat3/envs/serve2/bin/python
sub() {  # sub VAR=value ... -- sbatch-arguments: prints the job id; logs only a successful submission
  local id envs=()
  while [[ "$1" != "--" ]]; do envs+=("$1"); shift; done
  shift
  id=$(env -u WF_MOCK_SCORE -u WF_MOCK_ENV -u WF_MOCK_AGENT "${envs[@]}" sbatch --parsable --export=ALL "${COMMON[@]}" "$@") || return 1
  [[ "${id}" =~ ^[0-9]+$ ]] || return 1
  echo "$(date '+%F %T') $(git tag --points-at HEAD | grep -E '^research-paperA-state-belief-' | tr '\n' ' ')$(git rev-parse --short HEAD) ${id} ${envs[*]} sbatch ${COMMON[*]} $*" >> "${ROOT}/jobs.txt"
  echo "${id}"
}
dep_on_build() {  # afterok on a queued or running build job, if any
  local b
  b=$(squeue -h -u "${USER}" -n PA-build -o %i | head -1)
  [[ -n "${b}" ]] && echo "--dependency=afterok:${b}" || true
}
active_named() { squeue -h -u "${USER}" -o %j | grep -c "^$1" || true; }
case "${1:?stage}" in
  build)
    [[ ! -e "${ROOT}/gates/cue_gate.json" ]] || { echo "the build is complete (cue gate exists): refused"; exit 1; }
    [[ "$(active_named PA-build)" == 0 ]] || { echo "a build is already queued: refused"; exit 1; }
    sub PA_MODE=build -- -p ice-cpu -t 1:30:00 --job-name=PA-build pace/research/PA_cpu.sbatch ;;
  smoke)  # PA_SMOKE=minimal (default: Qwen3-8B and OLMo-2, one job) or PA_SMOKE=full (all but Gemma 4 31B, two jobs)
    [[ "$(active_named PA-smoke)" == 0 ]] || { echo "a smoke is already queued: refused"; exit 1; }
    D=$(dep_on_build)
    [[ -n "${D}" || -e "${ROOT}/gates/cue_gate.json" ]] || { echo "no build queued and no cue gate: run build first"; exit 1; }
    if [[ "${PA_SMOKE:-minimal}" == minimal ]]; then
      a=$(sub PA_MODE=smoke PA_LIMIT=4 PA_MODELS=qwen3-8b:olmo2-7b-instruct -- \
          -p ice-gpu -t 0:25:00 --constraint="${SMALL}" --job-name=PA-smokeA ${D} pace/research/PA_gpu.sbatch) || { echo "smoke submission failed"; exit 1; }
      r=$(sub PA_MODE=smokeread PA_MODELS=qwen3-8b:olmo2-7b-instruct -- \
          -p ice-cpu -t 0:15:00 --cpus-per-task=2 --job-name=PA-smokeread --dependency=afterany:${a} pace/research/PA_cpu.sbatch) || { scancel "${a}"; echo "readout submission failed; smoke cancelled"; exit 1; }
      echo "smokeA=${a} smokeread=${r}"
    else
      a=$(sub PA_MODE=smoke PA_LIMIT=3 PA_MODELS=qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct:qwen3.5-9b -- \
          -p ice-gpu -t 0:35:00 --constraint="${SMALL}" --job-name=PA-smokeA ${D} pace/research/PA_gpu.sbatch) || { echo "smoke A submission failed"; exit 1; }
      b=$(sub PA_MODE=smoke PA_LIMIT=2 PA_MODELS=qwen3.8-27b -- \
          -p ice-gpu -t 0:30:00 --constraint="${BIG}" --mem=128G --job-name=PA-smokeB ${D} pace/research/PA_gpu.sbatch) || { scancel "${a}"; echo "smoke B submission failed; ${a} cancelled"; exit 1; }
      r=$(sub PA_MODE=smokeread PA_MODELS=qwen3-8b:llama3.1-8b:mistral-7b-v0.3:olmo2-7b-instruct:qwen3.5-9b:qwen3.8-27b -- \
          -p ice-cpu -t 0:15:00 --cpus-per-task=2 --job-name=PA-smokeread --dependency=afterany:${a}:${b} pace/research/PA_cpu.sbatch) || { scancel "${a}" "${b}"; echo "readout submission failed; smoke cancelled"; exit 1; }
      echo "smokeA=${a} smokeB=${b} smokeread=${r}"
    fi ;;
  main)
    PLAN="${PA_PLAN:?set PA_PLAN=minimal, preferred or expanded}"
    [[ -e "${ROOT}/gates/cue_gate.json" ]] || { echo "no cue gate: refused"; exit 1; }
    # deviation D1 (2026-12-14, after the freeze): PA_MODELS=a:b restricts the plan to those models, and a model whose
    # main job is already queued or running is skipped (so a plan can be extended without resubmitting its models)
    ONLY="${PA_MODELS:-}"
    # job sizes from the smoke's measured timing where it exists (cost.estimate reads ROOT/smoke/*/timing.jsonl);
    # captured first, so a Python failure stops here instead of submitting nothing silently
    PLANLINES=$("${PY}" -c '
import sys
from pathlib import Path
from wf.research.sb import cost
e = cost.estimate(sys.argv[1], Path(sys.argv[2]))
units = cost.PLANS[sys.argv[1]]["units"]
for m, v in e["per_model"].items():
    h = e["wall_h_per_job"][m]
    hh, mm = int(h), int(round((h - int(h)) * 60))
    print(m, v["eval_worlds"], units, f"{hh}:{mm:02d}:00", int(m in ("qwen3.8-27b", "gemma4-31b-it")))
' "${PLAN}" "${ROOT}") || { echo "plan computation failed: nothing submitted"; exit 1; }
    [[ -n "${PLANLINES}" ]] || { echo "empty plan: nothing submitted"; exit 1; }
    echo "${PLANLINES}"
    ids=()
    while read -r m worlds units wall big; do
      [[ -n "${m}" ]] || continue
      if [[ -n "${ONLY}" && ":${ONLY}:" != *":${m}:"* ]]; then echo "${m}: not in PA_MODELS, skipped"; continue; fi
      if [[ -e "${ROOT}/eval/${m}/DONE.json" ]]; then echo "${m}: evaluation complete, skipped"; continue; fi
      if [[ "$(squeue -h -u "${USER}" -n "PA-m-${m}" -o %i | wc -l)" != 0 ]]; then echo "${m}: a main job is queued or running, skipped"; continue; fi
      if [[ "${big}" == 1 ]]; then C=(--constraint="${BIG}" --mem=128G); else C=(--constraint="${SMALL}"); fi
      i=$(sub PA_MODE=main PA_MODEL="${m}" PA_EVAL_WORLDS="${worlds}" PA_PLAN="${units}" -- \
          -p ice-gpu -t "${wall}" "${C[@]}" --job-name="PA-m-${m}" pace/research/PA_gpu.sbatch) \
        || { [[ ${#ids[@]} -gt 0 ]] && scancel "${ids[@]}"; echo "submission for ${m} failed; earlier jobs of this plan cancelled"; exit 1; }
      ids+=("${i}"); echo "${m} ${i}"
    done <<< "${PLANLINES}"
    [[ ${#ids[@]} -gt 0 ]] || { echo "nothing submitted"; exit 0; }
    dep=$(IFS=:; echo "${ids[*]}")
    a=$(sub PA_MODE=analyse -- -p ice-cpu -t 0:45:00 --cpus-per-task=4 --job-name=PA-analyse --dependency=afterany:${dep} pace/research/PA_cpu.sbatch) \
      || { echo "analysis submission failed (model jobs stay queued; submit 'analyse' after they end)"; exit 1; }
    echo "analyse=${a}" ;;
  reason)
    [[ "${PA_PLAN:-}" == expanded ]] || { echo "the reasoning condition belongs to the expanded plan (PA_PLAN=expanded): refused"; exit 1; }
    sub PA_MODE=reason PA_MODEL=qwen3.8-27b PA_REASON_WORLDS=48 -- -p ice-gpu -t 2:00:00 --constraint="${BIG}" --mem=128G \
      --job-name=PA-reason pace/research/PA_gpu.sbatch ;;
  analyse)
    sub PA_MODE=analyse -- -p ice-cpu -t 0:45:00 --cpus-per-task=4 --job-name=PA-analyse pace/research/PA_cpu.sbatch ;;
  status)
    squeue -u "${USER}" -o '%i %j %T %M %l' | grep -E 'PA-|JOBID' || true
    ls "${ROOT}"/gates/ 2>/dev/null; for d in "${ROOT}"/{smoke,practice,eval}/*/; do [[ -e "${d}DONE.json" ]] && echo "DONE ${d}"; done ;;
  *) echo "unknown stage"; exit 1 ;;
esac
