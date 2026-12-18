# Local semantic studies

Entry point, from this checkout:

```bash
python -m wf.research.local_sem preflight
python -m wf.research.local_sem smoke
```

CPU stages, with the archive mounted locally:

```bash
python -m wf.research.local_sem cpu \
  --pa67 "$ARCHIVE/research_2026-12/PA67" \
  --par "$ARCHIVE/research_2026-12/PAR" \
  --items data/ds_pa/depdag_v1.jsonl.gz \
  --outcome-scores "$ARCHIVE/research_2026-12/DSPA/runs/outcome_conf/qwen3.5-9b" \
  --qual-scores "$ARCHIVE/research_2026-12/DSPA/runs/conf_depdag/qwen3.5-9b" \
  --out notes/research/local_sem/cpu
```

`conf_depdag` also stores the qualification rows. The screen keeps `partition=qual` and does not select a policy on the confirmatory games.

GPU resume of the unfinished outcome-format file, only after preflight allows `qwen3.5-9b`. The command scores states that are absent from the done files. It does not recompute the confirmatory contrast.

```bash
python -m wf.research.local_sem outcome-gap \
  --items data/ds_pa/depdag_v1.jsonl.gz \
  --scores "$ARCHIVE/research_2026-12/DSPA/runs/outcome_conf/qwen3.5-9b" \
  --out notes/research/local_sem/outcome_gap \
  --execute
```

Before trusting those new rows, score a handful of already finished queries into an empty directory and compare:

```bash
python -m wf.research.local_sem bridge --reference stored.jsonl --new local.jsonl
```

A failed bridge means the local engine is a separate condition. Do not append those rows to the archived file.

Build the fresh prompt files:

```bash
python -m wf.research.local_sem build --partition development --out notes/research/local_sem/prompts/development.jsonl
python -m wf.research.local_sem build --partition confirmatory --out notes/research/local_sem/prompts/confirmatory.jsonl
```

Weights are not in git. The pinned revisions are the roster in `wf/research/ds/models.py`. Load `Qwen/Qwen3.5-9B` at `c202236235762e1c871ad0ccb60c8ee5ba337b9a` for the outcome-format resume. Do not swap in a quantized checkpoint.

The queue, after the CPU stages, is: finish the 89 outcome-format states if the bridge passes; then greedy generation on the confirmatory prompt file for `qwen3-8b`, `llama3.1-8b` and `qwen3.5-9b`; then Gemma-4-31B only when the profile is `80gb`.
