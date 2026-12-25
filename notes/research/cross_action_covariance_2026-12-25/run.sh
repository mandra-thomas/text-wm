#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
suite="$PWD"
release=${CED_RELEASE:?set CED_RELEASE to the admitted parent ced_empirical directory}
python=${CED_PYTHON:?set CED_PYTHON to Python 3.14.3 with NumPy 2.4.6 and SciPy 1.18.1}
out=${COV_OUTPUT:?set COV_OUTPUT to a new run directory}
export PYTHONPATH="$suite/parent:$suite"
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 -c freeze.sha256
"$python" -c 'import sys,numpy,scipy; assert sys.version_info[:3] == (3,14,3); assert (numpy.__version__, scipy.__version__)==("2.4.6","1.18.1")'
case "${1:?specify forecast or evaluate}" in
  forecast)
    mkdir -m 700 "$out"
    # The forecast process receives a directory with only authorized predictor files.
    scratch="$(mktemp -d "${TMPDIR:-/tmp}/ced-cov-fit.XXXXXXXX")"
    trap 'rm -f "$scratch"/{fit,blind,neutral,blind_lock,neutral_lock}.json; rmdir "$scratch"' EXIT
    for name in fit blind neutral; do
      cp "$release/panels/$name/panel.json" "$scratch/$name.json"
    done
    for name in blind neutral; do
      cp "$release/locks/$name.json" "$scratch/${name}_lock.json"
    done
    cd "$scratch"
    (
      unset CED_RELEASE COV_OUTPUT
      "$python" "$suite/forecast.py" --fit fit.json --blind blind.json --neutral neutral.json \
        --blind-lock blind_lock.json --neutral-lock neutral_lock.json --out "$out/forecast.json"
    ) > "$out/forecast.log"
    tail -1 "$out/forecast.log" > "$out/FORECAST_SHA256"
    chmod a-w "$out/FORECAST_SHA256"
    ;;
  evaluate)
    fallback=${CED_FALLBACK_LOCK:?set CED_FALLBACK_LOCK to the admitted fallback forecast.json}
    "$python" "$suite/evaluate.py" --fallback-lock "$fallback" --forecast "$out/forecast.json" \
      --forecast-sha "$(cat "$out/FORECAST_SHA256")" --current "$release/panels/current/panel.json" \
      --outcomes "$release/panels/outcomes/panel.json" --out "$out/analysis"
    ;;
  *)
    exit 2
    ;;
esac
