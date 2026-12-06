#!/bin/bash
# Workstream A2 (notes/research/A2_second_backbone_design.md, section 5). Run on the ICE login node from the A2
# checkout (/storage/ice1/2/1/gmat3/research/A2/code), one stage at a time:
#   bash pace/A2_submit.sh setup    # A2's output tree: A's inputs copied (items, data) and linked (traj),
#                                   #   backbone.json, pace/pace.env for this checkout
#   bash pace/A2_submit.sh check    # CPU: tests + tokenizer checks, writes gates/data_gate.json
#   bash pace/A2_submit.sh smoke    # GPU: engineering smoke + the untrained backbone's evaluation
#   bash pace/A2_submit.sh full     # GPU chain: sweep -> S:1 (writes the smoke gate) -> 4 training jobs ->
#                                   #   completion job -> CPU analysis; 8 jobs, dependencies afterany, gates in files
# check, smoke and full refuse unless HEAD is at a research-A2-design-frozen-* (or research-A2-deviation-*) tag;
# full also refuses unless the smoke readout passed and projects at most 25 GPU-hours (design section 9).
set -euo pipefail
R=/storage/ice1/2/1/gmat3/research
A2="${R}/A2"
A_SRC="${R}/A"
CODE="$(cd "$(dirname "$0")/.." && pwd -P)"
[[ "${CODE}" == "${A2}/code" ]] || { echo "run from ${A2}/code (this is ${CODE})"; exit 1; }
cd "${CODE}"
export A_BACKBONE=olmo2-7b A_OUT="${A2}" A_SRC
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache \
  TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
SB=(sbatch --parsable --account=coc --qos=coc-ice)
[[ -n "$(git status --porcelain)" ]] && { echo "dirty checkout; refusing"; exit 1; }
mkdir -p logs
TAG="$(git describe --exact-match --tags HEAD 2>/dev/null || true)"
need_tag() {  # every gate-writing or GPU stage runs at the frozen tag or a later deviation tag (review S9)
  [[ "${TAG}" == research-A2-design-frozen-* || "${TAG}" == research-A2-deviation-* ]] \
    || { echo "HEAD $(git rev-parse --short HEAD) is not at a research-A2-design-frozen-* tag; refusing"; exit 1; }
  echo "$(date -Iseconds) stage $1 at ${TAG} ($(git rev-parse HEAD))" >> "${A2}/jobs.txt"
}
case "${1:?stage}" in
  setup)
    mkdir -p "${A2}"/{data,items,gates,runs,analysis}
    want='{"repo": "allenai/OLMo-2-1124-7B", "revision": "7df9a82518afdecae4e8c026b27adccc8c1f0032", "key": "olmo2-7b"}'
    if [[ -f "${A2}/backbone.json" ]]; then
      python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); b=json.loads(sys.argv[2]); sys.exit(0 if (a["repo"],a["revision"])==(b["repo"],b["revision"]) else 1)' "${A2}/backbone.json" "${want}" \
        || { echo "backbone.json differs"; exit 1; }
    else
      echo "${want}" > "${A2}/backbone.json"
    fi
    for f in budget.json weights.json doubting_reader.jsonl doubting_reader_summary.json support.json; do
      cp -n "${A_SRC}/data/${f}" "${A2}/data/${f}"; done
    for f in items_fail.jsonl items_succ.jsonl items_legit.jsonl items_curve_fail.jsonl items_summary.json; do
      cp -n "${A_SRC}/items/${f}" "${A2}/items/${f}"; done
    [[ -e "${A2}/traj" ]] || ln -s "${A_SRC}/traj" "${A2}/traj"
    sed -e "s#${A_SRC}/code#${A2}/code#g" -e "s#${A_SRC}/runs#${A2}/runs#g" -e "s#A_OUT=\"${A_SRC}\"#A_OUT=\"${A2}\"#" \
      -e 's/^# Workstream A checkout.*/# Workstream A2 checkout (research\/A2-backbone)./' "${A_SRC}/code/pace/pace.env" > pace/pace.env
    # explicit, not by pattern (review S1e): these lines win over anything above them
    printf '%s\n' "export A_OUT=\"${A2}\"" "export RUNS_DIR=\"${A2}/runs\"" "export A_BACKBONE=olmo2-7b" \
      "export PROJECT_ROOT=\"${A2}/code\"" >> pace/pace.env
    for want in "export A_OUT=\"${A2}\"" "export A_BACKBONE=olmo2-7b" "export PROJECT_ROOT=\"${A2}/code\""; do
      [[ "$(grep -E '^export (A_OUT|A_BACKBONE|PROJECT_ROOT)=' pace/pace.env | grep -F "${want%%=*}=" | tail -1)" == "${want}" ]] \
        || { echo "pace.env: ${want} is not the last assignment"; exit 1; }
    done
    grep -E "PROJECT_ROOT|A_OUT|RUNS_DIR|A_BACKBONE" pace/pace.env
    ;;
  check)
    need_tag check
    [[ -e "${A2}/gates/data_gate.json" ]] && { echo "data gate exists; one writer only"; exit 1; }
    "${SB[@]}" --export=ALL,A2_GATE=1 pace/A2_check.sbatch | tee -a "${A2}/jobs.txt"
    ;;
  smoke)
    need_tag smoke
    "${SB[@]}" --export=ALL pace/A2_smoke.sbatch | tee -a "${A2}/jobs.txt"
    ;;
  full)
    need_tag full
    python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if r.get("engineering_pass") and r["projection"]["within_ceiling"] else 1)' \
      "${A2}/runs/smoke_eng/smoke_readout.json" || { echo "smoke readout not passing or projection above the ceiling"; exit 1; }
    # the sweep grid and edge rule come from wf/research/backbones.json (committed), not from the environment
    sw=$("${SB[@]}" --time=3:30:00 --job-name=A2-sweep --export=ALL,A_RUNS=sweep,A_REQUIRE=data pace/A_train.sbatch)
    s1=$("${SB[@]}" --time=2:30:00 --job-name=A2-S1 --dependency=afterany:"${sw}" \
      --export=ALL,A_RUNS="S:1",A_REQUIRE="data hp",A_AFTER=smoke pace/A_train.sbatch)
    e=()
    for runs in "P:1 R:1" "P:2 R:2" "P:3 R:3" "S:2 S:3"; do
      e+=("$("${SB[@]}" --time=4:00:00 --job-name=A2-train --dependency=afterany:"${s1}" \
        --export=ALL,A_RUNS="${runs}",A_REQUIRE="data hp smoke" pace/A_train.sbatch)")
    done
    dep=$(IFS=:; echo "${e[*]}")
    fin=$("${SB[@]}" --time=4:00:00 --job-name=A2-fin --dependency=afterany:"${dep}" \
      --export=ALL,A_RUNS="S:1 P:1 R:1 P:2 R:2 P:3 R:3 S:2 S:3",A_REQUIRE="data hp smoke" pace/A_train.sbatch)
    an=$("${SB[@]}" --dependency=afterany:"${fin}" --export=ALL pace/A2_analysis.sbatch)
    echo "sweep ${sw} S1 ${s1} train ${e[*]} fin ${fin} analysis ${an}" | tee -a "${A2}/jobs.txt"
    ;;
  *) echo "unknown stage $1"; exit 1 ;;
esac
