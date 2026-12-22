#!/bin/bash
#SBATCH --job-name=PB-OB2-screen2
#SBATCH --no-requeue
#SBATCH --partition=ice-cpu
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --time=05:01:00
# Screen 2 (E1.1) and the completed data gate (E1.0), CPU only (notes/research/PB_OB2_screen2_design.md).
# Time: screen 1 (job 7760190) took 3 h 51 min; x1.3 = 5 h 01 min. Every unit leaves a DONE marker and is skipped when
# resubmitted, so a cut job is finished by resubmitting the same tag (a new tag needs a clean screen2/ and gate2/).
# Submit from the immutable checkout:  cd $R/exec/<tag> && OB2_CODE=$PWD sbatch pace/research/PB_OB2_screen2.sbatch
source "${OB2_CODE:?}/pace/research/PB_OB2_common.sh"
tag_check
S=$R/screen2; G=$R/gate2; mkdir -p "$S" "$G" "$R/logs"
"$CPU_PY" -m pytest -q -p no:cacheprovider tests/research/test_ob2.py tests/research/test_ob2_screen2.py 2>&1 | tail -3
"$CPU_PY" -m pytest -q -p no:cacheprovider tests/research/test_ob2_screen2.py > /dev/null 2>&1 || { echo "screen-2 tests fail: no work done"; exit 4; }
# E1.0: the data gate on all twelve main seeds (41-43 rebuilt and compared with the development build)
if [[ ! -f $G/DONE_gate ]]; then
  "$CPU_PY" -m wf.research.ob2.build data "$G" --seeds $(seq 41 52) --workers 24
  "$CPU_PY" -m wf.research.ob2.build gate "$G" --seeds $(seq 41 52) --workers 12 | tee "$G/gate.log"
  for f in "$R"/dev/data/*.sha; do      # same generator, same seeds: the SHA-256 must agree
    b=$(basename "$f"); echo "$b $(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['sha256']==json.load(open(sys.argv[2]))['sha256'])" "$f" "$G/data/$b")"
  done | tee "$G/dev_sha_compare.txt"
  touch "$G/DONE_gate"
fi
"$CPU_PY" -m wf.research.ob2.screen2 data "$S" --workers 24
"$CPU_PY" -m wf.research.ob2.screen2 check "$S" --workers 24 > "$S/check.log" 2>&1 || { tail -20 "$S/check.log"; exit 5; }
tail -40 "$S/check.log"
"$CPU_PY" -m wf.research.ob2.screen2 tiny "$S" --workers 24
"$CPU_PY" -m wf.research.ob2.screen2 summary "$S" | tail -12
echo "end $(date)"; du -sh "$S" "$G"
