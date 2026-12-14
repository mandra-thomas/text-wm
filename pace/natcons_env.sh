# natcons shared preamble (pace/natcons_*.sbatch). The checkout is ${NC_ROOT}/code at a research-natcons-* tag with a
# clean tree; development runs set NC_DEV=1 and an NC_ROOT under ${NC_ROOT_MAIN}/dev/. Nothing here starts a server.
set -euo pipefail
export NC_ROOT_MAIN=/storage/ice1/2/1/gmat3/research/natcons
export NC_ROOT="${NC_ROOT:-${NC_ROOT_MAIN}}"
export NC_CODE="${NC_CODE:-${NC_ROOT}/code}"
cd "${NC_CODE}"
export HF_HOME=/storage/ice1/2/1/gmat3/hfcache HF_HUB_CACHE=/storage/ice1/2/1/gmat3/hfcache
export TRANSFORMERS_CACHE=/storage/ice1/2/1/gmat3/hfcache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${NC_CODE}" PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset WF_MOCK_SCORE WF_MOCK_AGENT WF_MOCK_ENV
export PY_SERVE=/storage/ice1/2/1/gmat3/text-wm/.envs/serve/bin/python    # transformers 4.51.3 (anchor roster)
export PY_SERVE2=/storage/ice1/2/1/gmat3/envs/serve2/bin/python           # transformers 5.x (stronger roster)
echo "=== ${SLURM_JOB_NAME:-natcons} START $(date) host=$(hostname) commit=$(git rev-parse HEAD) tag=$(git describe --exact-match --tags HEAD 2>/dev/null || echo none) dirty=$(git status --porcelain | wc -l) ==="
if [[ -n "${NC_DEV:-}" ]]; then
  [[ "${NC_ROOT}" == "${NC_ROOT_MAIN}"/dev/* ]] || { echo "NC_DEV is set but NC_ROOT=${NC_ROOT} is not a development tree; refusing"; exit 2; }
else
  [[ "$(git status --porcelain | wc -l)" == 0 ]] || { echo "dirty checkout; refusing"; exit 2; }
  # the smoke may run from a smoke tag; every other stage needs a design freeze or a logged deviation tag
  if [[ "${NC_STAGE:-}" == smoke ]]; then pat='^research-natcons-(smoke|design-frozen|deviation)-'
  else pat='^research-natcons-(design-frozen|deviation)-'; fi
  git describe --exact-match --tags HEAD 2>/dev/null | grep -qE "${pat}" || { echo "not at a tag matching ${pat}; refusing"; exit 2; }
fi
sha256sum -c data/natcons/natural_states_v1.jsonl.gz.sha256 --status 2>/dev/null \
  || (cd data/natcons && sha256sum -c natural_states_v1.jsonl.gz.sha256) || { echo "states file checksum mismatch; refusing"; exit 2; }
py_for() {  # the interpreter of a roster model's environment
  local env
  env=$("${PY_SERVE}" -c 'import sys; from wf.research.natcons.wm_models import ROSTER; print(ROSTER[sys.argv[1]].env)' "$1")
  if [[ "${env}" == serve2 ]]; then echo "${PY_SERVE2}"; else echo "${PY_SERVE}"; fi
}
check_snapshots() {  # every pinned snapshot must exist in the offline cache before any GPU time is used
  local m
  for m in "$@"; do
    "${PY_SERVE}" - "${m}" <<'PYEOF' || { echo "snapshot missing for ${m}; refusing"; exit 2; }
import os, sys
from wf.research.natcons.wm_models import ROSTER
s = ROSTER[sys.argv[1]]
d = os.path.join(os.environ["HF_HUB_CACHE"], "models--" + s.hf_id.replace("/", "--"), "snapshots", s.revision)
sys.exit(0 if os.path.isdir(d) and os.listdir(d) else 1)
PYEOF
  done
}
weights_of() {  # "local" (node-local download) or "shared" (offline shared cache)
  "${PY_SERVE}" -c 'import sys; from wf.research.natcons.wm_models import ROSTER; print(ROSTER[sys.argv[1]].weights)' "$1"
}
