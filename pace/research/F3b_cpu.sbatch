#!/bin/bash
#SBATCH --job-name=F3b-analysis
#SBATCH --account=coc
#SBATCH --qos=coc-ice
#SBATCH --partition=ice-cpu
#SBATCH --time=0:20:00
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/F3b_cpu_%j.out
#SBATCH --error=logs/F3b_cpu_%j.err
# F3b analysis and automatic report. At the tag only.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# shellcheck disable=SC1091
source "${SLURM_SUBMIT_DIR:-$(pwd)}/pace/_common.sh"
export SERVE_ENV=/storage/ice1/2/1/gmat3/envs/serve2
F3=/storage/ice1/2/1/gmat3/research/F3
I=/storage/ice1/2/1/gmat3/research/X2/items
TAG=$(git describe --tags --match 'research-F3b-design-frozen-*' --abbrev=0 HEAD) || { echo "no F3b freeze tag: refused"; exit 2; }
C=$(git rev-list -n 1 "${TAG}")
[[ "$(git rev-parse HEAD)" == "$C" && -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "not a clean checkout of ${TAG}: refused"; exit 2; }
activate_serve
python -m wf.research.f3b.analysis --tw-items "$I/items_x2_textworld.jsonl" --tw-sha "$(cat $I/items_x2_textworld.sha256)" \
  --alf-items "$I/items_x2_alfworld.jsonl" --alf-sha "$(cat $I/items_x2_alfworld.sha256)" --f3-root "$F3" --f3b-root "$F3/f3b" \
  --out "$F3/f3b/analysis" --commits "$C"
