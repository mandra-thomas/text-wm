#!/usr/bin/env bash
# Shared preamble of the X34 v2 job scripts: v1's _common.sh, the config, the freeze-tag and clean-tree refusal, the
# offline weight cache. Sourced at the top of every pace/x34v2_*.sbatch.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/pace/x34v2_config.sh"
export HF_HOME="${HF_CACHE}" HF_HUB_CACHE="${HF_CACHE}" TRANSFORMERS_CACHE="${HF_CACHE}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
X34V2_TAG=$(git describe --tags --exact-match --match 'research-X34v2-design-frozen-*' HEAD 2>/dev/null) \
  || { echo "HEAD is not an X34v2 design freeze tag: refused"; exit 2; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "working tree not clean: refused"; exit 2; }
X34V2_COMMIT=$(git rev-parse HEAD)
# review P13: the job runs at the commit it was submitted at
[[ -z "${X34V2_EXPECT_COMMIT:-}" || "${X34V2_EXPECT_COMMIT}" == "${X34V2_COMMIT}" ]] \
  || { echo "submitted at ${X34V2_EXPECT_COMMIT}, checkout now at ${X34V2_COMMIT}: refused"; exit 2; }
export X34V2_TAG X34V2_COMMIT
mkdir -p "${R2}/gates/tokcheck" "${R2}/manifests" "${R2}/items" "${R2}/analysis" logs
use_env() {  # use_env gpu|minigrid
  if [[ "$1" == minigrid ]]; then export SERVE_ENV="${MINIGRID_ENV}"; else export SERVE_ENV="${SERVE_ENV_GPU}"; fi
  activate_serve
}
run_spec() {  # run_spec NAME -> "path sha plan analysis base" from the build gate (a derived run such as v2core reads
  # its base file, v2) or a registered extra run
  python - "$1" "${R2}" <<'PY'
import json, sys
from pathlib import Path
from wf.research.x34v2.score import base_run
name, root = sys.argv[1], Path(sys.argv[2])
base = base_run(name)
g = json.loads((root / "gates" / "build_gate.json").read_text())
f = g.get("files", {}).get(base)
if f is not None and f.get("pass") is not True:
    sys.exit(f"run {name}: the build gate did not pass {base}")
if f is None:
    p = root / "gates" / f"extra_{base}.json"
    f = json.loads(p.read_text()) if p.exists() else None
if f is None:
    sys.exit(f"run {name}: not in the build gate and not registered")
print(f["path"], f["sha256"], f["plan"], f["analysis"], base)
PY
}
echo "=== X34v2 ${SLURM_JOB_NAME:-local} START $(date) host=$(hostname) tag=${X34V2_TAG} commit=${X34V2_COMMIT} ==="
