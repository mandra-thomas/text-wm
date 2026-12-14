#!/bin/bash
#SBATCH --job-name=PA67-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1:30:00
#SBATCH --partition=ice-cpu
#SBATCH --output=/storage/ice1/2/1/gmat3/research/PA67/logs/analysis_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/PA67/logs/analysis_%j.err
#
# After every model job of the tier ended (afterany): the blind parser-audit sample is exported once (practice
# generations, neutral line), then the frozen analysis. Study 7 contrasts stay unread ("pending parser certification")
# until `python -m wf.paperA.parser_audit certify` passes on the independent labels; then this job is rerun.
source "${PA_CODE:-/storage/ice1/2/1/gmat3/research/PA67/code}/pace/paperA_env.sh"
activate_serve
T="${PA_TIER:?}"
[[ -f "${PA_ROOT}/audit/export.json" ]] || python -m wf.paperA.parser_audit export --root "${PA_ROOT}" --tier "${T}" \
  || echo "audit export not written (a model is not DONE); Study 7 stays pending"
python -m wf.paperA.analysis --root "${PA_ROOT}" --tier "${T}" --out "${PA_ROOT}/analysis/${T}"
echo "=== PA67 analysis END $(date) ==="
