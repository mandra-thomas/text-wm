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

Further commands:

```bash
python -m wf.research.local_sem action --pa67 "$ARCHIVE/research_2026-12/PA67" --out notes/research/local_sem/cpu/semantic_action
python -m wf.research.local_sem paired --runs "$ARCHIVE/research_2026-12/DSPA/runs" --out notes/research/local_sem/cpu/paired
python -m wf.research.local_sem outcome-analyze --items data/ds_pa/depdag_v1.jsonl.gz --scores "$ARCHIVE/research_2026-12/DSPA/runs/outcome_conf/qwen3.5-9b" --out notes/research/local_sem/cpu/outcome_analyze
python -m wf.research.local_sem generate --items notes/research/local_sem/prompts/development.jsonl --out runs/local_sem/smoke.jsonl --model qwen3-8b --mock --limit 4
python -m wf.research.local_sem analyze-generations --gens runs/local_sem/smoke.jsonl --out runs/local_sem/smoke
```

`outcome-gap --execute` appends only after `--bridge` points at a JSON file with `"pass": true`. `outcome-analyze` computes the confirmatory contrast only when every candidate-condition record is present; otherwise it exits 3.

The queue is: human labels on the 96-row sample if a person is available; bridge then the 1,780 missing outcome-format queries; greedy generation for Llama-3.1-8B, Qwen3-8B and Qwen3.5-9B on fresh ALFWorld items. Gemma-4-31B waits for an 80 GB profile. The amendment is `SPEC_2026-12-18.md`.
