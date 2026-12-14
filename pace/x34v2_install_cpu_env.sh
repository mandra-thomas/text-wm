#!/usr/bin/env bash
# One-time CPU environment for the X34 v2 builders (MiniGrid is not in serve2; checked 2026-12-14). Run once on an ICE
# login node by the coordinator; it creates a new env and never touches serve2. Idempotent refusal if it exists.
#   bash pace/x34v2_install_cpu_env.sh
set -euo pipefail
source "$(dirname "$0")/x34v2_config.sh"
[[ ! -e "${MINIGRID_ENV}" ]] || { echo "${MINIGRID_ENV} exists: nothing done"; exit 0; }
"${SERVE_ENV_GPU}/bin/python" -m venv --system-site-packages "${MINIGRID_ENV}"
"${MINIGRID_ENV}/bin/python" -m pip install --no-cache-dir "minigrid==3.3.0" "gymnasium==1.4.0"
"${MINIGRID_ENV}/bin/python" - <<'PY'
import gymnasium, minigrid, numpy, scipy, transformers
assert (minigrid.__version__, gymnasium.__version__) == ("3.3.0", "1.4.0"), (minigrid.__version__, gymnasium.__version__)
print("ok", minigrid.__version__, gymnasium.__version__, numpy.__version__, scipy.__version__, transformers.__version__)
PY
