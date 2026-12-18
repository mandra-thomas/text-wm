#!/bin/sh
# CPU preflight, archived analyses, smoke test. Does not launch a model.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
ARCHIVE=${ARCHIVE:-"$ROOT/../text-wm-runs-archive"}
cd "$ROOT"
exec python -m wf.research.local_sem cpu \
  --pa67 "$ARCHIVE/research_2026-12/PA67" \
  --par "$ARCHIVE/research_2026-12/PAR" \
  --items "$ROOT/data/ds_pa/depdag_v1.jsonl.gz" \
  --outcome-scores "$ARCHIVE/research_2026-12/DSPA/runs/outcome_conf/qwen3.5-9b" \
  --qual-scores "$ARCHIVE/research_2026-12/DSPA/runs/conf_depdag/qwen3.5-9b" \
  --out "$ROOT/notes/research/local_sem/cpu"
