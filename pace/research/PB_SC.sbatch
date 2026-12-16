#!/bin/bash
#SBATCH -A coc -q coc-ice -p ice-cpu --cpus-per-task=24 --nice=2000 --deadline=2026-12-16T07:00:00 --mem=60G --signal=B:TERM@120
#SBATCH -o /storage/ice1/2/1/gmat3/research/PB_SC/logs/%x_%j.out
# PB_SC (notes/research/PB_SC_design.md). Variables: TAG (exec checkout), LIST (calib or main).
# Submit:  TAG=... LIST=main sbatch --export=ALL -J PB-SC-main -t 8:00:00 pace/research/PB_SC.sbatch
set -u
B=/storage/ice1/2/1/gmat3/research/PB_SC
PY=/storage/ice1/2/1/gmat3/envs/train/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd $B/exec/$TAG || exit 2
END=$(date -d "$(scontrol show job $SLURM_JOB_ID | grep -oP 'EndTime=\K\S+')" +%s)
$PY -m wf.research.pb_sc.run prep --out $B/out || exit 3
$PY -m wf.research.pb_sc.run train --out $B/out --runlist $LIST --workers 24 --stop-at $((END - ${MARGIN:-2700}))
echo "exit $?"
