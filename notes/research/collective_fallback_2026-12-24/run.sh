#!/bin/bash
set -euo pipefail
umask 077
suite="$(cd "$(dirname "$0")" && pwd)"
cd "$suite"
parent=${CED_PARENT:?set CED_PARENT to the checkout at 217ac6eb}
release=${CED_RELEASE:?set CED_RELEASE to the verified private ced_empirical release}
python=${CED_PYTHON:?set CED_PYTHON to the project Python with NumPy and SciPy}
out=${FALLBACK_OUTPUT:?set FALLBACK_OUTPUT to a new writable directory}
export PYTHONPATH="$parent"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
test "$(git -C "$parent" rev-parse HEAD)" = 217ac6eb306670eb0e5d4e8e489c64217c906ca2
shasum -a 256 -c freeze.sha256
case "${1:?use forecast or evaluate}" in
  forecast)
    mkdir -m 700 "$out"
    "$python" "$suite/forecast.py" \
      --fit "$release/panels/fit/panel.json" \
      --blind "$release/panels/blind/panel.json" \
      --neutral "$release/panels/neutral/panel.json" \
      --out "$out/forecast.json" > "$out/FORECAST_SHA256"
    chmod a-w "$out/forecast.json" "$out/FORECAST_SHA256"
    ;;
  evaluate)
    "$python" "$suite/evaluate.py" --forecast "$out/forecast.json" \
      --forecast-sha256 "$(cat "$out/FORECAST_SHA256")" \
      --current "$release/panels/current/panel.json" \
      --outcomes "$release/panels/outcomes/panel.json" \
      --parent "$release/locks" --out "$out/analysis"
    ;;
  *) exit 2 ;;
esac
