#!/bin/bash
#SBATCH --job-name=OB-cpu
#SBATCH --no-requeue
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#
# OB CPU stage (notes/research/OB_design.md, section 9). No model. Idempotent: every output that exists and checks is
# kept. (1) the MiniGrid environment ($MINIGRID_ENV) if absent; (2) the OB tests; (3) the item files (practice,
# eval), which must equal the committed hashes (notes/research/OB_items.sha256); (4) the base episodes (training and
# validation) for the smoke seeds and the planned main seeds, OB_SEEDS (one process per seed, p in parallel);
# (5) the CPU gate: item hashes and the matching check on every planned main seed (gates/cpu_gate.json).
source "${OB_CODE:?}/pace/research/OB_common.sh"
if [[ ! -x "$MINIGRID_ENV/bin/python" ]]; then
  # a plain venv (a venv made from a venv does not see the parent's packages), with the pins the item and episode
  # hashes were computed under (X34 v2's: numpy 2.2.6, scipy 1.17.1, MiniGrid 3.3.0, gymnasium 1.4.0)
  "$TRAIN_PY" -m venv "$MINIGRID_ENV.part" && "$MINIGRID_ENV.part/bin/python" -m pip install --no-cache-dir \
      "numpy==2.2.6" "scipy==1.17.1" "minigrid==3.3.0" "gymnasium==1.4.0" "PyYAML==6.0.3" pytest requests tqdm \
    && mv "$MINIGRID_ENV.part" "$MINIGRID_ENV"
fi
PY=$MINIGRID_ENV/bin/python
"$PY" -c "import minigrid, gymnasium, numpy, scipy; assert (minigrid.__version__, gymnasium.__version__, numpy.__version__, scipy.__version__) == ('3.3.0', '1.4.0', '2.2.6', '1.17.1')"
timeout 600 "$PY" -m pytest -q tests/research/test_ob.py 2>&1 | tail -5
for S in practice eval; do
  f=$R/items/ob_$S.jsonl
  if [[ ! -f "$f" ]]; then "$PY" -m wf.research.ob.evalitems "$R/items" --set "$S" > "$R/logs/items_$S.log" 2>&1 & fi
done
SEEDS_ALL="1698 1699 ${OB_SEEDS:?}"
for s in $SEEDS_ALL; do
  d=$R/data/seed$s; mkdir -p "$d"
  [[ -f "$d/episodes.jsonl.gz" ]] || echo "$s train"
  [[ -f "$d/val.jsonl.gz" ]] || echo "$s val"
done | xargs -P 8 -L 1 bash -c '
  s=$0; kind=$1; d='"$R"'/data/seed$s
  if [[ $kind == train ]]; then f=$d/episodes.jsonl.gz; extra=(); else f=$d/val.jsonl.gz; extra=(--val --n 1000); fi
  '"$PY"' -m wf.research.ob.episodes "$f.part" --seed "$s" --workers 3 "${extra[@]}" > "$d/$kind.log" 2>&1 \
    && mv "$f.part.report.json" "$f.report.json" && mv "$f.part" "$f"'
wait
for S in practice eval; do [[ -f "$R/items/ob_$S.jsonl" ]] || { echo "item build $S failed"; exit 4; }; done
"$PY" -m wf.research.ob.driver cpu-gate --root "$R" --hashes notes/research/OB_items.sha256 --seeds $OB_SEEDS \
    --arms "${OB_ARMS:?}" --max-seeds 99
