#!/bin/bash
#SBATCH --job-name=RO-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#
# RO CPU stages (notes/research/RO_design.md §5.3, §8), submitted only by pace/RO_submit.sh (RO_EXEC, RO_STAGE,
# RO_PLAN, RO_RUN set there).
#   sheet   the arm-blind certification sheet from every finished practice and evaluation run of the plan
#           -> runs/<run>/cert/{sheet.jsonl, key.jsonl, instructions.md}; labels are written by an independent labeller
#           into runs/<run>/cert/labels.jsonl (outside any job)
#   report  certification check (runs/<run>/cert/cert.json), then the readout (runs/<run>/analysis/); the readout
#           refuses every contrast unless the certification passed
source "${RO_EXEC:?}/pace/RO_env.sh"
RUN="${RO_RUNS}/${RO_RUN:-main}"
case "${RO_STAGE:?}" in
  sheet)
    "${PY}" -m wf.research.ro.certify sheet --runs "${RUN}"/practice/* "${RUN}"/eval/* --out "${RUN}/cert" ;;
  report)
    "${PY}" -m wf.research.ro.certify check --dir "${RUN}/cert" || { echo "certification did not pass: no readout"; exit 1; }
    "${PY}" -m wf.research.ro.analysis report --root "${RUN}" --plan "${RO_PLAN:?}" --cert "${RUN}/cert/cert.json" \
      --out "${RUN}/analysis"
    (cd "${RUN}/analysis" && sha256sum RO_metrics.json RO_report.md > SHA256SUMS) ;;
  *) echo "unknown CPU stage ${RO_STAGE}"; exit 1 ;;
esac
echo "=== END $(date) ==="
