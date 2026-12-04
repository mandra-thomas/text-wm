#!/usr/bin/env bash
# Workstream D (notes/research/D_exposure_design.md): submit the whole chain with Slurm dependencies.
#   sampling (GPU, sharded) -> labelling (CPU, sharded) -> gate (CPU, writes gate.json) -> scoring (GPU; each job
#   exits without work unless gate.json passed on the same labels).
# Every edge is afterany: a downstream job always starts and itself checks that its inputs are complete (labelling
# refuses unfinished sampling shards, the gate writes "pass": false for unfinished labels, scoring reads the gate).
#   bash pace/d_exposure_submit.sh smoke    # two train games, one shard each, gate thresholds at zero
#   bash pace/d_exposure_submit.sh full     # 8 sampling shards, 24 labelling shards, 2 scoring shards per model
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODE="${1:?usage: d_exposure_submit.sh smoke|full}"
case "${MODE}" in
  smoke) SFX="_smoke"; NS=1; NL=1; NSC=1 ;;
  full) SFX=""; NS=8; NL=24; NSC=2 ;;
  *) echo "mode must be smoke or full" >&2; exit 2 ;;
esac
cd "${SCRIPT_DIR}/.."
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "ERROR: uncommitted changes; submit from a clean checkout" >&2
  exit 2
fi
jid() { awk '{print $NF}'; }
# Time limits: the sbatch defaults (3 h per GPU job), or tighter ones sized from the smoke's measured rates:
#   D_SAMPLE_TIME=1:30:00 D_SCORE_TIME=1:00:00 bash pace/d_exposure_submit.sh full
TS=(); [[ -n "${D_SAMPLE_TIME:-}" ]] && TS=(--time="${D_SAMPLE_TIME}")
TC=(); [[ -n "${D_SCORE_TIME:-}" ]] && TC=(--time="${D_SCORE_TIME}")
TL=(); [[ -n "${D_LABEL_TIME:-}" ]] && TL=(--time="${D_LABEL_TIME}")
deps() { local IFS=:; echo "$*"; }
S=()
for i in $(seq 0 $((NS - 1))); do
  S+=("$(DX_RUN=d_exposure_sample${SFX} WF_SHARD=$i WF_N_SHARDS=$NS bash pace/submit.sh d_exposure_sample.sbatch ${TS[@]+"${TS[@]}"} | jid)")
done
L=()
for i in $(seq 0 $((NL - 1))); do
  L+=("$(DX_RUN=d_exposure_label${SFX} WF_SHARD=$i WF_N_SHARDS=$NL bash pace/submit.sh d_exposure_label.sbatch ${TL[@]+"${TL[@]}"} \
        --dependency=afterany:$(deps "${S[@]}") | jid)")
done
G="$(DX_RUN=d_exposure_gate${SFX} bash pace/submit.sh d_exposure_gate.sbatch --dependency=afterany:$(deps "${L[@]}") | jid)"
SC=()
for t in llama3.1-8b qwen3-8b; do
  for i in $(seq 0 $((NSC - 1))); do
    SC+=("$(DX_RUN=d_exposure_score${SFX}_$t WF_SHARD=$i WF_N_SHARDS=$NSC bash pace/submit.sh d_exposure_score.sbatch ${TC[@]+"${TC[@]}"} \
          --dependency=afterany:${G} | jid)")
  done
done
echo "commit $(git rev-parse HEAD)"
echo "sample: ${S[*]}"
echo "label: ${L[*]}"
echo "gate: ${G}"
echo "score: ${SC[*]}"
