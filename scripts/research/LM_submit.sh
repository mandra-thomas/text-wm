#!/bin/bash
# LM submissions, run on the laptop: each job's worst case (GPUs x limit) is reserved in the shared ledger first, then the
# job is submitted on ICE from the clean clone at the freeze tag (CODE). Usage:
#   scripts/research/LM_submit.sh calib14            # 14B calibration (2 workers x 2:00) + CPU gate job
#   GATE=<gate job id> scripts/research/LM_submit.sh main   # main runs, concurrency plan of the handoff (max 4 GPU jobs)
# Never re-checkout CODE while LM jobs are queued.
set -euo pipefail
LEDGER=/Users/gunnarmisha/Documents/school-ms/fall-2026/cse-8803-llm/text-wm-runs-archive/ledger/ledger.py
LM=/storage/ice1/2/1/gmat3/research/LM
CODE=${CODE:-$LM/main_code}
GPU=( -p ice-bw-gpu --nice=500 )

sub() {   # sub HOURS NOTE ENV SBATCH-ARGS... ; prints the job id
  local h=$1 note=$2 env=$3; shift 3
  python3 "$LEDGER" reserve LM "$h" --jobs pending --note "$note" >&2
  local id
  id=$(ssh ice "cd $CODE && $env sbatch --parsable --export=ALL $*")
  echo "submitted $id: $note" >&2
  echo "$id"
}

case "${1:-}" in
calib14)
  ssh ice "cd $CODE && mkdir -p $LM/calib/lists $LM/logs && $LM/env/bin/python scripts/research/LM_runlists.py calib \
      --model qwen3-14b --lr 1e-4 3e-4 --seeds 1300 1301 --out $LM/calib/lists/qwen3-14b.jsonl"
  E="MODEL=qwen3-14b RUNLIST=$LM/calib/lists/qwen3-14b.jsonl ROOT=$LM/calib MICRO=8 EST=2400 SCORE_BS=64 PLAN_TOK=16384"
  a=$(sub 2.0 "LM 14B calibration worker 1 of 2 (2 rates x 2 seeds shared), half-card, 2:00" "$E" "${GPU[@]}" -t 2:00:00 -J LM-cal-qwen3-14b pace/research/LM_worker.sbatch)
  b=$(sub 2.0 "LM 14B calibration worker 2 of 2, half-card, 2:00" "$E" "${GPU[@]}" -t 2:00:00 -J LM-cal-qwen3-14b pace/research/LM_worker.sbatch)
  ssh ice "cd $CODE && sbatch --parsable -d afterany:$a:$b pace/research/LM_gate.sbatch"   # CPU only: no GPU-hours
  ;;
main)
  : "${GATE:?set GATE to the 14B gate job id}"
  # the official OLMo gate (CPU, seconds; same command as in LM_gate.sbatch) if not yet written
  ssh ice "cd $CODE && R=/storage/ice1/2/1/gmat3/research && [[ -f $LM/calib/gate_olmo2-7b.json ]] || $LM/env/bin/python \
      scripts/research/LM_gate.py --root $LM/calib --probes \$R/DR3/probes/probes_calib.jsonl --ref \$R/DR3/calib/D3 \
      --rates 1e-4 3e-4 --seeds 1300 1301 --model olmo2-7b --out $LM/calib/gate_olmo2-7b.json | grep -E 'verdict|kl_ratio'"
  ssh ice "cd $CODE && mkdir -p $LM/main/lists && $LM/env/bin/python scripts/research/LM_runlists.py main \
      --gates $LM/calib/gate_qwen3-8b.json $LM/calib/gate_olmo2-7b.json --out $LM/main/lists_8b_olmo \
      && cp $LM/main/lists_8b_olmo/{qwen3-8b,olmo2-7b,qwen3-1.7b}.jsonl $LM/main/lists/"
  L=$LM/main/lists R=$LM/main
  E8="MODEL=qwen3-8b RUNLIST=$L/qwen3-8b.jsonl ROOT=$R MICRO=16 EST=1400"
  EO="MODEL=olmo2-7b RUNLIST=$L/olmo2-7b.jsonl ROOT=$R MICRO=16 EST=1400"
  E1="MODEL=qwen3-1.7b RUNLIST=$L/qwen3-1.7b.jsonl ROOT=$R MICRO=16 EST=560"
  E14="MODEL=qwen3-14b RUNLIST=$L/qwen3-14b.jsonl ROOT=$R MICRO=8 EST=2400 SCORE_BS=64 PLAN_TOK=16384"
  chain() {  # chain N HOURS ENV NAME FIRST-DEP ; N links of HOURS (whole or .5), each afterany on the previous
    local n=$1 h=$2 env=$3 name=$4 dep=$5 prev="" i lim
    lim=$(python3 -c "h=$h; print(f'{int(h)}:{int(round((h-int(h))*60)):02d}:00')")
    for ((i = 1; i <= n; i++)); do
      local d=""
      if [[ -n "$prev" ]]; then d="-d afterany:$prev"; elif [[ -n "$dep" ]]; then d="-d $dep --kill-on-invalid-dep=yes"; fi
      prev=$(sub "$h" "LM main $name link $i of $n, half-card, $lim" "$env" "${GPU[@]}" -t "$lim" -J "LM-$name" $d pace/research/LM_worker.sbatch)
    done
    echo "$prev"
  }
  # worst-case reservations: 1.7B 2.5 + 8B 28 + OLMo 6 + 14B 12 = 48.5 (plus the 14B calibration's 4.0)
  w17=$(sub 2.5 "LM main 1.7B (block F: 9 runs + 9 rescorings), half-card, 2:30" "$E1" "${GPU[@]}" -t 2:30:00 -J LM-1.7b pace/research/LM_worker.sbatch)
  a8=$(chain 4 4 "$E8" 8b-A "")
  ol=$(chain 2 3 "$EO" olmo "")
  b8=$(chain 3 4 "$E8" 8b-B "afterany:$w17")
  a14=$(chain 2 4 "$E14" 14b-A "afterok:$GATE")
  b14=$(chain 1 4 "$E14" 14b-B "afterany:$ol,afterok:$GATE")
  echo "last jobs: 1.7B $w17, 8B-A $a8, OLMo $ol, 8B-B $b8, 14B-A $a14, 14B-B $b14"
  ;;
*) echo "usage: $0 calib14|main" >&2; exit 64;;
esac
