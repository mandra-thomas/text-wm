#!/bin/bash
#SBATCH --job-name=X34v2-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/X34v2_cpu_%j.out
#SBATCH --error=logs/X34v2_cpu_%j.err
#
# X34 v2 CPU steps (submitted only by pace/x34v2_submit.sh, which adds -A coc -q coc-ice -p ice-cpu, --nice, --deadline).
# X34V2_MODE:
#   build_v2     tail-gap classes: U at PER_CLASS, I0/I1 at PER_CLASS_SETTLED (seeds 6,000,000+), and the dry
#                smoke set (6,500,000+)                                                                   [minigrid env]
#   tokcheck runs: a build-gate file (v2, x4_designed, ...) or v2rob (the robustness subset, per variant)
#   build_t1d    v1's designed construction, v1's builder unchanged, T1D_PAIRS_PER_LEVEL per level      [minigrid env]
#   build_t1c    v1's crossed construction, evaluation seeds 1,500,000+, T1C_SETS_PER_LEVEL per level    [minigrid env]
#   gate         Gate B -> gates/build_gate.json (written once) and the dry set's prompt manifest       [minigrid env]
#   tokcheck     X34V2_RUN (+X34V2_VARIANT): prompt manifest, then v1's tokenization gate with that variant [serve2]
#   readout      every run through its frozen analysis -> analysis/readout_<job>/ (metrics, report, SHA256SUMS); status
#                only unless every planned (run, model) is done, or X34V2_FINAL=1 (review P6)                    [serve2]
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/x34v2_common.sh"
case "${X34V2_MODE:?}" in
  build_v2)
    use_env minigrid
    for f in "${R2}/items/dry/x4v2_dry_BabyAI-PutNextLocal-v0.jsonl" "${R2}/items/v2/x4v2_x34v2_BabyAI-PutNextLocal-v0.jsonl"; do
      [[ ! -e "${f}" ]] || { echo "${f} exists: builds never overwrite (review P10)"; exit 2; }
    done
    python -m wf.research.x34v2.items "${R2}/items/dry" --per-class "${DRY_PER_CLASS}" --tag dry
    python -m wf.research.x34v2.items "${R2}/items/v2" --per-class "${PER_CLASS}" --per-class-settled "${PER_CLASS_SETTLED}" \
      --tag x34v2 ;;
  build_t1d)
    use_env minigrid
    [[ ! -e "${R2}/items/t1_designed/items_x4_${T1D_TAG}.jsonl" ]] || { echo "T1 designed items exist: refused"; exit 2; }
    python -m wf.research.x34.babyai "${R2}/items/t1_designed" --worlds "${T1D_WORLDS}" --pairs "${T1D_PAIRS_PER_LEVEL}" \
      --tag "${T1D_TAG}" --max-worlds "${T1D_MAX_WORLDS}" --variant designed ;;
  build_t1c)
    use_env minigrid
    [[ ! -e "${R2}/items/t1_crossed/items_x4_crossedeval.jsonl" ]] || { echo "T1 crossed items exist: refused"; exit 2; }
    python -m wf.research.x34v2.t1_crossed "${R2}/items/t1_crossed" --sets-per-level "${T1C_SETS_PER_LEVEL}" \
      --max-worlds "${T1C_MAX_WORLDS}" ;;
  gate)
    use_env minigrid
    rc=0
    python -m wf.research.x34v2.build_gate --root "${R2}" --v1-items "${V1_ITEMS}" --per-class "${PER_CLASS}" \
      --per-class-settled "${PER_CLASS_SETTLED}" \
      --t1d-pairs-per-level "${T1D_PAIRS_PER_LEVEL}" --t1d-tag "${T1D_TAG}" --t1c-sets-per-level "${T1C_SETS_PER_LEVEL}" \
      --smoke-n "${SMOKE_N_DRY}" --runs "${BUILD_RUNS// /,}" --commit "${X34V2_COMMIT}" || rc=$?
    if [[ -f "${R2}/gates/build_gate.json" && ! -f "${R2}/manifests/dry.json" ]] \
       && python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["pass"] is True else 1)' "${R2}/gates/build_gate.json"; then
      dry=$(python -c 'import json,sys; d=json.load(open(sys.argv[1]))["inputs"]["dry"]; print(d["path"], d["sha256"])' "${R2}/gates/build_gate.json")
      read -r DP DS <<< "${dry}"
      python -m wf.research.x34v2.score manifest --items "${DP}" --items-sha "${DS}" --plan v2 --out "${R2}/manifests/dry.json"
    fi
    exit "${rc}" ;;
  tokcheck)
    use_env gpu
    spec=$(run_spec "${X34V2_RUN:?}")
    read -r P S PLAN KIND BASE <<< "${spec}"
    V="${X34V2_VARIANT:-primary}"
    TOUT="${R2}/gates/tokcheck/${X34V2_RUN}__${V}.json"
    if python -c 'import json,sys; g=json.load(open(sys.argv[1])); sys.exit(0 if g["pass"] is True and g["items_sha256"] == sys.argv[2] and g.get("commit") == sys.argv[3] else 1)' "${TOUT}" "${S}" "${X34V2_COMMIT}" 2>/dev/null; then
      echo "${TOUT} already passed for this file and commit: nothing to do"; exit 0
    fi
    [[ -f "${R2}/manifests/${BASE}.json" ]] || \
      python -m wf.research.x34v2.score manifest --items "${P}" --items-sha "${S}" --plan "${PLAN}" --out "${R2}/manifests/${BASE}.json"
    python -m wf.research.x34v2.score tokcheck --run "${X34V2_RUN}" --items "${P}" --items-sha "${S}" --plan "${PLAN}" \
      --prompt-variant "${V}" --out "${R2}/gates/tokcheck/${X34V2_RUN}__${V}.json" --models ${X34V2_MODELS_ALL} \
      --commit "${X34V2_COMMIT}" ;;
  readout)
    use_env gpu
    final=(); [[ "${X34V2_FINAL:-0}" == 1 ]] && final=(--final)
    python -m wf.research.x34v2.readout --root "${R2}" --out "${R2}/analysis/readout_${SLURM_JOB_ID:-local}" \
      --models ${X34V2_MODELS_ALL} --runs ${X34V2_RUNS:-${SCORE_RUNS}} --commit "${X34V2_COMMIT}" ${final[@]+"${final[@]}"} ;;
  *) echo "unknown X34V2_MODE"; exit 2 ;;
esac
echo "=== X34v2 ${X34V2_MODE} END $(date) ==="
