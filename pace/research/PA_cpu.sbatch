#!/bin/bash
#SBATCH --job-name=PA-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=1:30:00
#
# PA-SB CPU steps (notes/research/paperA_state_belief_design.md, section 10).
#   PA_MODE=build      items (practice 48 worlds, eval 240 worlds; TextWorld in F2's twenv), the prompt examples
#                      rebuilt and compared byte for byte with the committed wf/research/sb/sb_fewshot.json, and the
#                      cue gate on the evaluation items -> items/, gates/cue_gate.json (single writer)
#   PA_MODE=smokeread  contrast-blind smoke readout and cost projection -> gates/smoke_readout.json
#   PA_MODE=analyse    metrics, report and SHA256SUMS -> analysis/ (reads every model that has an eval DONE.json)
source /storage/ice1/2/1/gmat3/research/PA/code/pace/research/PA_env.sh
case "${PA_MODE:?}" in
  build)
    [[ ! -e "${PA_ROOT}/gates/cue_gate.json" ]] || { echo "build complete (cue gate exists): refused"; exit 2; }
    # a build that died part-way resumes: the item builder skips worlds already in sb_raw_*.jsonl
    CACHE="${TMPDIR:-/tmp}/pa_twcache_${SLURM_JOB_ID:-local}"
    mkdir -p "${CACHE}" "${PA_ROOT}/items" "${PA_ROOT}/build_check"
    "${TWPY}" -W ignore -m wf.research.sb.items --fewshot --cache "${CACHE}" --out-dir "${PA_ROOT}/build_check"
    cmp "${PA_ROOT}/build_check/sb_fewshot.json" wf/research/sb/sb_fewshot.json \
      || { echo "prompt examples rebuilt on ICE differ from the committed file: refused"; exit 3; }
    "${TWPY}" -W ignore -m wf.research.sb.items --partition practice --n-worlds 48 --cache "${CACHE}" \
      --out-dir "${PA_ROOT}/items" --workers 16
    "${TWPY}" -W ignore -m wf.research.sb.items --partition eval --n-worlds 240 --cache "${CACHE}" \
      --out-dir "${PA_ROOT}/items" --workers 16
    rm -rf "${CACHE}"
    "${TWPY}" -m wf.research.sb.cues --items "${PA_ROOT}/items/items_practice.jsonl" --min-pairs 48 \
      --items-sha "$(cat "${PA_ROOT}/items/items_practice.sha256")" --out "${PA_ROOT}/gates/cue_report_practice.json" || true
    "${TWPY}" -m wf.research.sb.cues --items "${PA_ROOT}/items/items_eval.jsonl" \
      --items-sha "$(cat "${PA_ROOT}/items/items_eval.sha256")" --out "${PA_ROOT}/gates/cue_gate.json"
    ;;
  smokeread)
    "${PY}" -m wf.research.sb.smoke_readout "${PA_ROOT}" --models "${PA_MODELS:?}" --out "${PA_ROOT}/gates/smoke_readout.json"
    ;;
  analyse)
    if [[ -e "${PA_ROOT}/analysis/metrics.json" ]]; then mv "${PA_ROOT}/analysis" "${PA_ROOT}/analysis_before_${SLURM_JOB_ID}"; fi
    "${PY}" -m wf.research.sb.analysis --root "${PA_ROOT}" --out-dir "${PA_ROOT}/analysis"
    ;;
  *) echo "unknown PA_MODE ${PA_MODE}" >&2; exit 2 ;;
esac
echo "=== PA ${PA_MODE} END $(date) ==="
