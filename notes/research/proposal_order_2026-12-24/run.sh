#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C
cd "$(dirname "$0")"
base=${CED_PARENT:?set the parent checkout at 217ac6eb}
fallback=${FALLBACK_CODE:?set the published fallback code directory at fe0ffdcc}
previous=${FALLBACK_PREVIOUS:?set the private previous forecast.json path}
release=${CED_RELEASE:?set the verified private CED projection directory}
python=${CED_PYTHON:?set the project interpreter}
out=${ORDER_OUTPUT:?set a new run directory}
export PYTHONPATH="$fallback:$base"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
test "$(git -C "$base" rev-parse HEAD)" = 217ac6eb306670eb0e5d4e8e489c64217c906ca2
(cd "$fallback" && shasum -a 256 -c freeze.sha256)
shasum -a 256 -c freeze.sha256
case "${1:?choose forecast or evaluate}" in
    forecast)
        mkdir -m 700 "$out"
        "$python" run_order.py forecast --fit "$release/panels/fit/panel.json" \
           --blind "$release/panels/blind/panel.json" --neutral "$release/panels/neutral/panel.json" \
           --previous "$previous" --out "$out/forecast.json" | tee "$out/forecast.log"
        tail -1 "$out/forecast.log" > "$out/FORECAST_SHA256"
        chmod a-w "$out/forecast.json" "$out/FORECAST_SHA256"
        ;;
    evaluate)
        "$python" run_order.py evaluate --lock "$out/forecast.json" \
           --lock-sha256 "$(cat "$out/FORECAST_SHA256")" --current "$release/panels/current/panel.json" \
           --outcomes "$release/panels/outcomes/panel.json" --out "$out/analysis"
        ;;
    *) exit 2 ;;
esac
