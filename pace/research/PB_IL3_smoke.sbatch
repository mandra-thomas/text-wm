#!/bin/bash
#SBATCH --job-name=PB-IL3-smoke
#SBATCH -A coc -q coc-ice -p ice-cpu --cpus-per-task=24 --mem=64G --time=0:40:00 --nice=2000 --deadline=2026-12-16T21:00:00
#SBATCH --no-requeue --output=/storage/ice1/2/1/gmat3/research/PB_IL3/logs/%x_%j.out
cd "$1" || exit 1
export OMP_NUM_THREADS=1 PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 COMMIT=$(git rev-parse HEAD)
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
date; $PY -m pytest -q -p no:cacheprovider tests/research/test_il3.py tests/research/test_il3_neural.py 2>&1 | tail -30
$PY - <<'E2'
import json
L=[]
for c in ("same","informed"):
    for ref,n in (("ref",10000),("ref",20000),("big",20000)):
        for s in (990,991): L.append(dict(arm="smoke",collector=c,seed=s,config=ref,N=n,rounds=2,n_pre=40000,steps_pre=1000))
open("/storage/ice1/2/1/gmat3/research/PB_IL3/smoke_plan.jsonl","w").write("\n".join(map(json.dumps,L)))
E2
$PY -m wf.research.il3.run --plan /storage/ice1/2/1/gmat3/research/PB_IL3/smoke_plan.jsonl --out /storage/ice1/2/1/gmat3/research/PB_IL3/smoke --workers 24
$PY - <<'E3'
import gzip,json,glob
for f in sorted(glob.glob("/storage/ice1/2/1/gmat3/research/PB_IL3/smoke/runs/*/run.json.gz")):
    r=json.load(gzip.open(f)); print(r["key"],r["config"]["config"],r["config"]["N"],r["seconds"],[x["sec"] for x in r["rounds"]])
E3
date
