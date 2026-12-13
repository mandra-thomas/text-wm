#!/bin/bash
#SBATCH --job-name=W2s2-runs
#SBATCH --no-requeue
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-h100|gpu-h200
#SBATCH --output=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.out
#SBATCH --error=/storage/ice1/2/1/gmat3/research/W2s2/logs/%x_%j.err
# W2s2 main job (design section 10). Exits without work unless the data, calibration, timing and smoke gates all pass.
# Scores the untrained backbone on the coded items, then every run of RUN_ORDER (broken then sham, seed by seed;
# finished or diverged runs are skipped, partial ones resume). Stopping rules (no run starts too late to finish):
#   the run-time estimate starts at 510 s x f (f: the calibration runs' measured slowdown, gates/timing_gate.json) and
#   rises to the longest run this job has finished (confirming review M3);
#   before a broken run (a new pair) the need is 2.3 x the estimate, before a sham run 1.15 x the estimate;
#   a run starts only if its need leaves 120 s before W2S2_LIMIT_S (the job's -t). A cut job leaves complete pairs.
# The last step writes status/runs_end.json (complete, diverged, failed and missing runs; whether the stop rule ended the
# loop). It is removed at the start, so a killed job leaves none (confirming review S2).
source "${W2S2_CODE:-/storage/ice1/2/1/gmat3/research/W2s2/code}/pace/W2s2_env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
LIMIT_S="${W2S2_LIMIT_S:?W2S2_LIMIT_S (the -t limit in seconds) must be set at submission}"
G="${W2S2_ROOT}/gates"
for g in data_gate calib_gate timing_gate smoke_gate; do
  gate_pass "${G}/${g}.json" || { echo "${g} missing or not passed; exiting without work"; exit 0; }
done
mkdir -p "${W2S2_ROOT}/status"
rm -f "${W2S2_ROOT}/status/runs_end.json"
rc=0; stopped=0; failed=""
"${PY}" -m wf.research.w2s2.run --base || { echo "FAILED base scoring (the analysis needs it)"; rc=1; failed="base"; }
order="$("${PY}" -c 'from wf.research.w2s2.config import RUN_ORDER; print(" ".join(f"{v}:{s}" for v, a, s in RUN_ORDER))')"
longest="$("${PY}" -c 'import json, math, sys; print(math.ceil(510 * json.load(open(sys.argv[1]))["f"]))' "${G}/timing_gate.json")"
for r in ${order}; do
  IFS=: read -r v s <<< "${r}"
  d="${W2S2_ROOT}/runs/olmo2-1b_${v}_X_s${s}"
  [[ -f "${d}/DONE.json" || -f "${d}/DIVERGED.json" ]] && { echo "${r}: already done or diverged"; continue; }
  if [[ "${v}" == broken ]]; then need=$(( longest * 23 / 10 )); else need=$(( longest * 115 / 100 )); fi
  if (( SECONDS + need > LIMIT_S - 120 )); then
    echo "STOP before ${r}: elapsed ${SECONDS}s + need ${need}s > limit ${LIMIT_S}s - 120s"; stopped=1; break
  fi
  echo "=== ${r} $(date) elapsed ${SECONDS}s"
  t0=${SECONDS}
  "${PY}" -m wf.research.w2s2.run --version "${v}" --seed "${s}" || { echo "FAILED ${r}"; rc=1; failed="${failed} ${r}"; }
  dt=$(( SECONDS - t0 ))
  if (( dt > longest )); then longest=${dt}; fi
done
"${PY}" - "${W2S2_ROOT}" "${stopped}" "${rc}" "${failed}" <<'PYEOF'
import json, os, sys
from datetime import datetime
from pathlib import Path
from wf.research.w2s2.config import RUN_ORDER
root, stopped, rc, failed = Path(sys.argv[1]), sys.argv[2] == "1", int(sys.argv[3]), sys.argv[4].split()
st = {}
for v, a, s in RUN_ORDER:
    d = root / "runs" / f"olmo2-1b_{v}_X_s{s}"
    st[f"{v}:{s}"] = "complete" if (d / "DONE.json").exists() else "diverged" if (d / "DIVERGED.json").exists() else "missing"
out = {"job": os.environ.get("SLURM_JOB_ID"), "written": datetime.now().isoformat(), "runs": st,
       "missing": [k for k, x in st.items() if x == "missing"], "diverged": [k for k, x in st.items() if x == "diverged"],
       "failed": failed, "stopped_by_rule": stopped, "rc": rc,
       "base_scored": (root / "runs" / "olmo2-1b_base_coded" / "DONE.json").exists()}
(root / "status" / "runs_end.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
PYEOF
echo "=== END $(date) rc=${rc} elapsed ${SECONDS}s ==="
exit "${rc}"
