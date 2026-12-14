#!/bin/bash
#SBATCH --job-name=ESv2-prep
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#
# ES-v2 CPU preparation (notes/research/ESv2_pipeline.md section 6). STAGE=pilot: the unit tests, the probe file
# (built once and checked against notes/research/ESv2_probes.sha256), the pilot's null-arm data (4 seeds, 80,000
# episodes, of which a 40,000-episode run reads the first half), gates/data_pilot.json. STAGE=main (VERSION set): only
# after a passing pilot decision; the tests, the probe file check, the version's data at the chosen size,
# gates/data_main.json. A failed test or a probe-hash mismatch writes a failing data gate and exits non-zero.
source /storage/ice1/2/1/gmat3/research/ESv2/code/pace/research/ESv2_env.sh
STAGE=${STAGE:?pilot or main}
G=$R/gates/data_$STAGE.json
[[ -f "$G" ]] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$G')).get('pass') is True else 1)" \
  && { echo "data gate $G already passed: nothing to do"; exit 0; }
fail() { "$PY" -c "import json,sys; json.dump({'pass': False, 'reason': sys.argv[1]}, open('$G','w'))" "$1"; echo "$1"; exit 4; }
"$PY" -m pytest -q -p no:cacheprovider tests/research/test_esv2_*.py || fail "unit tests failed"
mkdir -p "$R/probes"
if [[ ! -f "$PROBES" ]]; then
  "$PY" -m wf.research.esv2.study probes --out "$PROBES" --check notes/research/ESv2_probes.sha256 || fail "probe file hash"
fi
check_probes
if [[ "$STAGE" == pilot ]]; then
  "$PY" -m wf.research.esv2.study data --root "$R" --stage pilot
else
  "$PY" -m wf.research.esv2.study data --root "$R" --stage main --version "${VERSION:?}"
fi
echo "prep end $(date)"
