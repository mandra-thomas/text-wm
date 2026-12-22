#!/bin/bash
# LM calibration gates on CPU (design section 4): writes the official OLMo gate if absent, then the 14B gate from the 14B
# calibration runs. On a 14B pass it builds the 14B main run list and exits 0; otherwise exit 1, so 14B workers that
# depend on this job (afterok, --kill-on-invalid-dep=yes) never start.
#SBATCH -J LM-gate
#SBATCH -A coc
#SBATCH -q coc-ice
#SBATCH -p ice-cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /storage/ice1/2/1/gmat3/research/LM/logs/gate_%j.out
source "$SLURM_SUBMIT_DIR/pace/research/LM_env.sh"
R=/storage/ice1/2/1/gmat3/research
G=( --root "$LM/calib" --probes "$R/DR3/probes/probes_calib.jsonl" --ref "$R/DR3/calib/D3" --rates 1e-4 3e-4 --seeds 1300 1301 )
[[ -f "$LM/calib/gate_olmo2-7b.json" ]] || "$PY" scripts/research/LM_gate.py "${G[@]}" --model olmo2-7b --out "$LM/calib/gate_olmo2-7b.json"
set +e
"$PY" scripts/research/LM_gate.py "${G[@]}" --model qwen3-14b --out "$LM/calib/gate_qwen3-14b.json"; code=$?
set -e
echo "14B gate exit $code"
[[ $code -eq 0 ]] || exit 1
T="$LM/main/lists_gate_$SLURM_JOB_ID"
"$PY" scripts/research/LM_runlists.py main --gates "$LM/calib/gate_qwen3-8b.json" "$LM/calib/gate_olmo2-7b.json" \
    "$LM/calib/gate_qwen3-14b.json" --out "$T"
mkdir -p "$LM/main/lists"; cp "$T/qwen3-14b.jsonl" "$LM/main/lists/qwen3-14b.jsonl"
"$PY" -m wf.research.lm.preflight --runs "$LM/main/lists/qwen3-14b.jsonl"
