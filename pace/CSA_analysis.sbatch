#!/bin/bash
#SBATCH --job-name=CSA-analysis
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --output=logs/CSA_analysis_%j.out
#SBATCH --error=logs/CSA_analysis_%j.err
#
# CSA frozen analysis (CPU), submitted by `pace/CSA_submit.sh analysis [model...]` only (it sets the partition,
# --exclude and the environment). No cluster path is written here; every path comes from the environment:
#   CSA_ROOT, CSA_CODE, CSA_SERVE_ENV   as in pace/CSA_gpu.sbatch (the checkout: clean, HEAD at a CSA params or
#                                       deviation tag, with a design-frozen and a params tag among its ancestors)
#   CSA_OUT       the output folder (refused if it holds a metrics.json: the analysis runs once per folder)
#   CSA_PRIMARY   empty: the primary analysis, on every model that is not incomplete when the job runs (--finished);
#                 set: an addendum to the primary analysis whose metrics.json this names, on CSA_MODELS only
#                 (run_analysis checks that the analysis modules are byte-identical to the primary's)
#   CSA_MODELS    space-separated models of an addendum
# The runner repeats the tag and clean-checkout checks in Python (review round 1, R1) and records the tag.
set -euo pipefail
ROOT="${CSA_ROOT:?}"; CODE="${CSA_CODE:?}"; SERVE="${CSA_SERVE_ENV:?}"; OUT="${CSA_OUT:?}"
PRIMARY="${CSA_PRIMARY:-}"; MODELS="${CSA_MODELS:-}"
PARAMS="${CODE}/notes/research/paperA_cpu/designs/CSA_parameters.md"
TAGP='research-CSA-competing-sources'
cd "${CODE}"
git tag --points-at HEAD | grep -qE "^${TAGP}-(params|deviation)-" \
  || { echo "HEAD is not at a CSA params or deviation tag: refused"; exit 2; }
for kind in design-frozen params; do
  ok=0
  for t in $(git tag -l "${TAGP}-${kind}-*"); do git merge-base --is-ancestor "${t}" HEAD && ok=1; done
  [[ "${ok}" == 1 ]] || { echo "no CSA ${kind} tag is an ancestor of HEAD: refused"; exit 2; }
done
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "dirty checkout: refused"; exit 2; }
[[ ! -f "${OUT}/metrics.json" ]] || { echo "${OUT}/metrics.json exists: the analysis has already run once: refused"; exit 2; }
# shellcheck disable=SC1091
source "${CODE}/pace/_common.sh"
export SERVE_ENV="${SERVE}" PYTHONPATH="${CODE}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset WF_CSA_TEST
activate_serve
if [[ -z "${PRIMARY}" ]]; then
  [[ -z "${MODELS}" ]] || { echo "the primary analysis takes no model list: refused"; exit 2; }
  sel=(--finished)
else
  read -r -a mm <<< "${MODELS}"
  (( ${#mm[@]} > 0 )) || { echo "an addendum names its models: refused"; exit 2; }
  sel=(--models "${mm[@]}" --primary "${PRIMARY}")
fi
echo "=== CSA analysis START $(date) host=$(hostname) commit=$(git rev-parse --short HEAD) out=${OUT} ${sel[*]} ==="
python -m wf.research.csa.run_analysis --root "${ROOT}/scores" --params "${PARAMS}" --out "${OUT}" "${sel[@]}"
echo "=== CSA analysis END $(date) commit=$(git rev-parse --short HEAD) ==="
