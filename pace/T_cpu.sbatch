#!/bin/bash
#SBATCH --job-name=T-cpu
#SBATCH --no-requeue
#SBATCH --nice=300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --output=logs/T_cpu_%j.out
#SBATCH --error=logs/T_cpu_%j.err
#
# Study T CPU steps (notes/research/T_stages_design.md). Set T_MODE before sbatch:
#   check       dry run: build and check every sequence of every unit with its own tokenizer (downloaded
#               checkpoints: tokenizer files only, to node-local /tmp), plus the A2 leakage check; no model is loaded
#   smoke-gate  scripts/research/T_smoke_gate.py -> gates/smoke_gate.json (always exits 0 when it ran; downstream jobs
#               read "pass")
#   analyse     wf.research.T.analysis -> analysis/{T_metrics.json, T_report.md, SHA256SUMS}
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/train
SHARED=/storage/ice1/2/1/gmat3/hfcache
T_ROOT=/storage/ice1/2/1/gmat3/research/T
LOCAL="/tmp/wf_Tcpu_${SLURM_JOB_ID:-local}"
trap 'rm -rf "${LOCAL}"' EXIT
mkdir -p "${T_ROOT}/gates" "${T_ROOT}/analysis" logs
TAG=$(git describe --tags --match 'research-T-design-frozen-*' --abbrev=0 HEAD 2>/dev/null || echo none)
TAG_COMMIT=$( [[ "${TAG}" != none ]] && git rev-list -n 1 "${TAG}" || echo none)
echo "=== T ${T_MODE:?} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=${TAG} dirty=$(git status --porcelain --untracked-files=no | wc -l) ==="
activate_serve
case "${T_MODE}" in
  check)
    rc=0
    CKS=$(python -c "from wf.research.T import config as K; print(' '.join(sorted({u.split('/')[0].split('@')[0] for u in K.ALL_UNITS})))")
    for ck in ${CKS}; do
      fm=$(python -c "from wf.research.T import config as K; print(','.join(sorted({u.split('/')[1] for u in K.expand(K.ALL_UNITS) if u.split('/')[0].split('@')[0]=='${ck}'})))")
      cache=$(python -c "from wf.research.T.config import CKPTS; print(CKPTS['${ck}']['cache'])")
      if [[ "${cache}" == local ]]; then
        rm -rf "${LOCAL}"; mkdir -p "${LOCAL}/hub"
        env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE HF_HOME="${LOCAL}/hf" HF_XET_CACHE="${LOCAL}/xet" HF_HUB_CACHE="${LOCAL}/hub" python -m wf.research.T.fetch --ckpt "${ck}" --dest "${LOCAL}/hub" --tokenizer-only || { rc=1; continue; }
        HF_HUB_CACHE="${LOCAL}/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m wf.research.T.score --ckpt "${ck}" --formats "${fm}" --out-root "${T_ROOT}" --check-only || rc=1
      else
        HF_HUB_CACHE="${SHARED}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m wf.research.T.score --ckpt "${ck}" --formats "${fm}" --out-root "${T_ROOT}" --check-only || rc=1
      fi
    done
    python scripts/research/T_leakage_check.py || rc=1
    echo "check rc=${rc}"; exit ${rc}
    ;;
  smoke-gate)
    python scripts/research/T_smoke_gate.py --root "${T_ROOT}" --commit "${TAG_COMMIT}" --out "${T_ROOT}/gates/smoke_gate.json"
    ;;
  analyse)
    python -m wf.research.T.analysis --root "${T_ROOT}" --out-dir "${T_ROOT}/analysis"
    ;;
  *) echo "unknown T_MODE ${T_MODE}" >&2; exit 2 ;;
esac
echo "=== T ${T_MODE} END $(date) ==="
