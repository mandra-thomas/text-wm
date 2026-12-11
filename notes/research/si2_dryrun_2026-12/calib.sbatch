#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu
#SBATCH -J SI2-calib
#SBATCH -t 2:00:00 --cpus-per-task=16 --mem=32G --nice=300
#SBATCH -o /storage/ice1/2/1/gmat3/research/SI2/dryrun/calib_%j.out
# the calibration simulation, after a test-only submission of a stage-2 worker from this compute node
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/storage/ice1/2/1/gmat3/research/SI2/dryrun
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
cd "$R/code3" && export PYTHONPATH=$R/code3
"$PY" - <<'PYEOF'
import importlib.util
from pathlib import Path
sp = importlib.util.spec_from_file_location("r", "scripts/research/SI2_release.py"); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
root = Path("/storage/ice1/2/1/gmat3/research/SI2")
c = m.worker_cmd(root, 0); r = m.sh([c[0], "--test-only", *c[1:]], env=m.clean_env(root, 0))
print("test-only", r.returncode, r.stdout, r.stderr); q = m.sh(["squeue", "-h", "-n", "SI2-B0", "-o", "%i"]); print("squeue", q.returncode, repr(q.stdout))
PYEOF
"$PY" scripts/research/SI2_calibration.py /storage/ice1/2/1/gmat3/research/SI "$R/calib2.json" 1000
