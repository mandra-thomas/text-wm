#!/usr/bin/env bash
# Workstream D (notes/research/D_exposure_design.md): submit the chain with Slurm dependencies.
#   sampling (GPU, sharded) -> labelling (CPU, sharded) -> gate (CPU, writes gate.json) -> scoring (GPU; each job
#   exits without work unless gate.json passed on the same labels).
# At most 8 queued jobs per workstream (the user's 50-job cap is shared): shards are packed into jobs. Full chain: 2
# sampling jobs (4 shards each, one after another), 3 labelling jobs (8 shards each, in parallel), 1 gate job, 2
# scoring jobs (one per model, both shards one after another; the Qwen job also runs the chat-format secondary when
# D_QWEN_CHAT=1). Smoke: 1 + 1 + 1 + 2.
# Every edge is afterany: a downstream job always starts and itself checks that its inputs are complete (labelling
# refuses unfinished sampling shards, the gate writes "pass": false for unfinished labels, scoring reads the gate).
#   bash pace/d_exposure_submit.sh smoke
#   D_SAMPLE_TIME=1:30:00 D_SCORE_TIME=1:00:00 bash pace/d_exposure_submit.sh full
# Options (environment):
#   D_FROM=sample|label|gate|score   start the chain at this step (earlier steps are not resubmitted; their outputs
#                                    must exist); D_RESUME=1 passes WF_RESUME=1 to the first resubmitted step
#   D_QWEN_CHAT=1                    also score Qwen3-8B in its chat template (the secondary format)
#   D_SAMPLE_JOBS=n                  number of sampling jobs in the full chain (default 2)
#   D_SAMPLE_TIME, D_SCORE_TIME, D_LABEL_TIME   time limits; the full chain requires the first two (sizing rule)
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:?usage: d_exposure_submit.sh smoke|full}"
FREEZE_TAG="${D_FREEZE_TAG:-research-D-design-frozen-2026-12-04}"
NOTE="notes/research/D_exposure_design.md"
case "${MODE}" in
  smoke) SFX="_smoke"; NS=1; NL=1; NSC=1; JS=1; JL=1 ;;
  full) SFX=""; NS=8; NL=24; NSC=2; JS="${D_SAMPLE_JOBS:-2}"; JL=3 ;;
  *) echo "mode must be smoke or full" >&2; exit 2 ;;
esac
cd "${SCRIPT_DIR}/.."
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "ERROR: uncommitted changes; submit from a clean checkout" >&2
  exit 2
fi
# The code is the frozen tag's: after the tag only the design note (smoke readout, deviation log) may change.
if ! git rev-parse -q --verify "refs/tags/${FREEZE_TAG}" >/dev/null; then
  echo "ERROR: freeze tag ${FREEZE_TAG} not in this checkout" >&2
  exit 2
fi
changed="$(git diff --name-only "${FREEZE_TAG}" HEAD | grep -v "^${NOTE}$" || true)"
if [[ -n "${changed}" ]]; then
  echo "ERROR: files changed since ${FREEZE_TAG} other than the design note: ${changed}" >&2
  exit 2
fi
if [[ "${MODE}" == "full" ]]; then
  if grep -q "To be filled from the smoke run" "${NOTE}"; then
    echo "ERROR: the smoke readout is not yet committed in ${NOTE}" >&2
    exit 2
  fi
  if [[ -z "${D_SAMPLE_TIME:-}" || -z "${D_SCORE_TIME:-}" ]]; then
    echo "ERROR: set D_SAMPLE_TIME and D_SCORE_TIME from the smoke's measured rates (design note, sizing rule)" >&2
    exit 2
  fi
fi
TS=(); [[ -n "${D_SAMPLE_TIME:-}" ]] && TS=(--time="${D_SAMPLE_TIME}")
TC=(); [[ -n "${D_SCORE_TIME:-}" ]] && TC=(--time="${D_SCORE_TIME}")
TL=(); [[ -n "${D_LABEL_TIME:-}" ]] && TL=(--time="${D_LABEL_TIME}")
FROM="${D_FROM:-sample}"
case "${FROM}" in sample|label|gate|score) ;; *) echo "D_FROM must be sample, label, gate or score" >&2; exit 2 ;; esac
order() { case "$1" in sample) echo 0 ;; label) echo 1 ;; gate) echo 2 ;; score) echo 3 ;; esac; }
F=$(order "${FROM}")
jid() {  # the job id from sbatch's "Submitted batch job <id>"; anything else stops the chain
  local out id
  out="$(cat)"
  id="$(awk '/Submitted batch job/ {print $4}' <<<"${out}")"
  if [[ ! "${id}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: sbatch did not return a job id: ${out}" >&2
    exit 3
  fi
  echo "${id}"
}
dep() { local IFS=:; echo "--dependency=afterany:$*"; }
pack() {  # shards 0..n-1 dealt to j jobs: job b gets b, b+j, b+2j, ...
  local n="$1" j="$2" b="$3" out=() i
  for ((i = b; i < n; i += j)); do out+=("$i"); done
  local IFS=,; echo "${out[*]}"
}
resume_for() { [[ "$(order "$1")" == "${F}" && "${D_RESUME:-0}" == "1" ]] && echo 1 || echo 0; }
S=(); L=(); G=""; SC=()
if (( F <= 0 )); then
  for b in $(seq 0 $((JS - 1))); do
    id="$(WF_RESUME=$(resume_for sample) DX_RUN=d_exposure_sample${SFX} D_SHARDS=$(pack $NS $JS $b) WF_N_SHARDS=$NS \
          bash pace/submit.sh d_exposure_sample.sbatch ${TS[@]+"${TS[@]}"} | jid)"
    S+=("${id}")
  done
fi
if (( F <= 1 )); then
  D1=(); (( ${#S[@]} )) && D1=("$(dep "${S[@]}")")
  for b in $(seq 0 $((JL - 1))); do
    id="$(WF_RESUME=$(resume_for label) DX_RUN=d_exposure_label${SFX} D_SHARDS=$(pack $NL $JL $b) WF_N_SHARDS=$NL \
          bash pace/submit.sh d_exposure_label.sbatch ${TL[@]+"${TL[@]}"} ${D1[@]+"${D1[@]}"} | jid)"
    L+=("${id}")
  done
fi
if (( F <= 2 )); then
  D2=(); (( ${#L[@]} )) && D2=("$(dep "${L[@]}")")
  G="$(WF_RESUME=0 DX_RUN=d_exposure_gate${SFX} bash pace/submit.sh d_exposure_gate.sbatch ${D2[@]+"${D2[@]}"} | jid)"
fi
QWEN="d_exposure_score${SFX}_qwen3-8b"
[[ "${D_QWEN_CHAT:-0}" == "1" ]] && QWEN="${QWEN} d_exposure_score${SFX}_qwen3-8b-chat"
MODELS=("d_exposure_score${SFX}_llama3.1-8b" "${QWEN}")
D3=(); [[ -n "${G}" ]] && D3=("$(dep "${G}")")
for runs in "${MODELS[@]}"; do
  id="$(WF_RESUME=$(resume_for score) DX_RUNS="${runs}" D_SHARDS=$(pack $NSC 1 0) WF_N_SHARDS=$NSC \
        bash pace/submit.sh d_exposure_score.sbatch ${TC[@]+"${TC[@]}"} ${D3[@]+"${D3[@]}"} | jid)"
  SC+=("${id}")
done
echo "commit $(git rev-parse HEAD) (freeze tag ${FREEZE_TAG})"
echo "sample: ${S[*]:-}"
echo "label: ${L[*]:-}"
echo "gate: ${G:-}"
echo "score (${MODELS[*]}): ${SC[*]}"
echo "queued jobs of this chain: $(( ${#S[@]} + ${#L[@]} + (${#G} > 0) + ${#SC[@]} ))"
