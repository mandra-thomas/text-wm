#!/usr/bin/env bash
#SBATCH --job-name=EPX-worker
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:1
#SBATCH --signal=B:USR1@300
# Paths, allocation, model and output are supplied by the private execution spec.
# Development requires a measured smoke allocation and a bound decision.
set -euo pipefail
start_ns=$(date +%s%N)
CODE="${EPROC_CODE:?}"; ROOT="${EPROC_ROOT:?}"; MODEL="${EPROC_MODEL:?}"
EXPECTED="${EPROC_EXPECT_GPU:?}"; REVISION="${EPROC_COMMIT:?}"
STAGE="${EPROC_STAGE:?}"; MODE="${EPROC_MODE:?}"; SERVE="${EPROC_SERVE_ENV:?}"; CACHE="${EPROC_HF_CACHE:?}"
cd "$CODE"
[[ "$(git rev-parse HEAD)" == "$REVISION" ]] || { echo 'Wrong code commit'; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo 'Tracked checkout changed'; exit 2; }
[[ ! -e pace/pace.env && ! -L pace/pace.env ]] || exit 2
case "$MODE" in benchmark|baseline|precision) ;; *) echo 'Unknown mode'; exit 2;; esac
case "$STAGE" in c|explicit|d_check|d) ;; *) echo 'Unknown stage'; exit 2;; esac
case "$MODEL" in gemma4-31b-it|qwen3-8b|olmo2-7b-instruct|qwen3.5-9b) ;; *) exit 2;; esac
[[ "$ROOT" = /* && -d "$ROOT" && "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ ]] || exit 2
source "$CODE/pace/_common.sh"
export SERVE_ENV="$SERVE" PYTHONPATH="$CODE" HF_HUB_CACHE="$CACHE" TRANSFORMERS_CACHE="$CACHE"
activate_serve
control=(python -m pace.EPROC_extensions --config "${EPROC_CONFIG:?}")
"${control[@]}" worker
mkdir -p "$ROOT/operations/attempts" "$ROOT/weights" "$ROOT/logs"
attempt="$ROOT/operations/attempts/${MODEL}_${STAGE}_${MODE}_${SLURM_JOB_ID}"
# Each Slurm attempt gets a separate journal, including the deliberate partial run.
( set -o noclobber; : > "$attempt.tsv" )
weight_ns=0
finish() {
  local rc=$? end_ns
  trap - EXIT
  end_ns=$(date +%s%N)
  "${control[@]}" receipt --weight-seconds "${weight_ns}e-9" \
    --total-seconds "$((end_ns-start_ns))e-9" --returncode "$rc" || exit 2
  exit "$rc"
}
trap finish EXIT
python -c 'import torch,transformers; v=(torch.__version__,transformers.__version__); print("stack",v); assert v == ("2.14.1+cu126","5.23.0"), v'
CHILD=''
stopping=0
forward() { stopping=1; [[ -z "$CHILD" ]] || kill -s "$1" "$CHILD" 2>/dev/null || true; }
trap 'forward USR1' USR1
trap 'forward TERM' TERM
run_child() {
  local rc=0 name=$1 entered left
  shift
  [[ "$stopping" == 0 ]] || exit 3
  entered=$(date +%s%N)
  "$@" & CHILD=$!
  while true; do
    rc=0; wait "$CHILD" || rc=$?
    kill -0 "$CHILD" 2>/dev/null || break
  done
  CHILD=''
  left=$(date +%s%N)
  printf '%s\t%s\t%s\t%s\n' "$name" "$entered" "$left" "$rc" >> "$attempt.tsv"
  if [[ "$name" == weights ]]; then weight_ns=$((left-entered)); fi
  [[ "$stopping" == 0 ]] || exit 3
  return "$rc"
}
# Only Gemma lacks complete shared weight shards at the verified preflight.
# Its existing downloader verifies every file against the pinned manifest.
# No cleanup/deletion is performed; ephemeral storage remains site-managed.
if [[ "$MODEL" == gemma4-31b-it ]]; then
  LOCAL_CACHE="${TMPDIR:?}/eproc_weights_${SLURM_JOB_ID:?}"
  mkdir -p "$LOCAL_CACHE"
  run_child weights env HF_HUB_OFFLINE=0 HF_XET_CACHE="$LOCAL_CACHE/xet" python -m wf.research.natcons.weights \
    --model "$MODEL" --cache "$LOCAL_CACHE" --out "$ROOT/weights/${MODEL}_${SLURM_JOB_ID}.json"
  export HF_HUB_CACHE="$LOCAL_CACHE" TRANSFORMERS_CACHE="$LOCAL_CACHE"
elif [[ "$MODEL" == qwen3.5-9b ]]; then
  verify_start=$(date +%s%N)
  python - "$ROOT/weights/${MODEL}_${SLURM_JOB_ID}.json" <<'PYVERIFY'
import json, os, sys
from pathlib import Path
from wf.research.ds.models import ROSTER
from wf.research.natcons.weights import load_manifest, verify_snapshot
s = ROSTER['qwen3.5-9b']
p = Path(os.environ['HF_HUB_CACHE']) / ('models--'+s.hf_id.replace('/', '--')) / 'snapshots' / s.revision
result = verify_snapshot(str(p), load_manifest(s.hf_id, s.revision))
if not result['ok']:
    raise RuntimeError(result['problems'])
Path(sys.argv[1]).write_text(json.dumps(result, sort_keys=True)+'\n')
PYVERIFY
  verify_end=$(date +%s%N)
  weight_ns=$((verify_end-verify_start))
  printf 'weights\t%s\t%s\t0\n' "$verify_start" "$verify_end" >> "$attempt.tsv"
fi
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
args=(python -m wf.evidence_processing.run --stage "$STAGE" --model "$MODEL" --out "$ROOT/scores"
      --expected-gpu "$EXPECTED" --decision "$ROOT/decisions/${MODEL}_${STAGE}.json")
if [[ "$MODE" == benchmark ]]; then
  rc=0
  run_child partial "${control[@]}" benchmark || rc=$?
  [[ "$rc" == 3 ]] || { echo "Timing job did not reach its planned stop"; exit 2; }
elif [[ "$MODE" == baseline ]]; then
  run_child primary "${args[@]}" --dtype bfloat16 --pass-id primary
  run_child repeat "${args[@]}" --dtype bfloat16 --pass-id repeat
else
  run_child precision "${args[@]}" --dtype float32 --pass-id precision
fi
