#!/bin/bash
#SBATCH --job-name=TG-scratch
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH -t 1:00:00
# TG on DR's from-scratch platform (CPU only; notes/research/TG_design.md, section 5): the goal-irrelevant coupling
# arm xp1 at DR's 30 scratch seeds, DR's configuration (pace/research/DR_w6_config.txt), W6's goal-free starts
# (checked against notes/research/DR_w6_pre.sha256), DR's probe file. DR's own scratch runs of r0 and rp1 are reused.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
source pace/research/TG_env.sh
prep_ok || { echo "prepare record absent or stale: no work done"; exit 0; }
export W6_PRE_ROOT=/storage/ice1/2/1/gmat3/research/W6/out/runs/pre/sym/ref/n80000/LR1/hist
( cd "$W6_PRE_ROOT" && sha256sum -c --quiet "$CODE/notes/research/DR_w6_pre.sha256" ) || { echo "W6 starts differ from DR's hashes"; exit 3; }
DRP=$DR/probes/probes.jsonl
[[ "$(sha256sum "$DRP" | cut -d' ' -f1)" == "$(cut -d' ' -f1 notes/research/B2_probes.sha256)" ]] || { echo "DR probe hash"; exit 3; }
mkdir -p "$R/w6/runs" "$R/logs"
read -r N STEPS LRW INIT <<< "$(grep -v '^#' pace/research/DR_w6_config.txt)"
"$PY" -c "from wf.research.tg import config as K; import sys; sys.exit(0 if K.SCRATCH_CONFIG == '$N $STEPS $LRW $INIT' else 1)" || { echo "configuration differs from DR's"; exit 3; }
for s in $("$PY" -c "from wf.research.tg import config as K; print(*K.SCRATCH_SEEDS)"); do echo "xp1 $s $N $STEPS $LRW $INIT"; done > "$R/w6/runlist.txt"
"$PY" -m wf.research.tg.w6run --runlist "$R/w6/runlist.txt" --outroot "$R/w6/runs" --probes "$DRP" --workers 24
du -sh "$R/w6" || true
