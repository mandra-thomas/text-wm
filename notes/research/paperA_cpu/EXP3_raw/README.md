# EXP3 raw predictions and checks

EXP3 tested whether showing the task changes a model's prediction of the next ALFWorld observation. The [first results](../EXP3_results_2026-12-22.md) and [Gemma addendum](../EXP3_results_addendum_gemma_2026-12-23.md) explain the comparison and its limits. The corresponding metrics are in the [first analysis](../EXP3_analysis/metrics.json) and [addendum analysis](../EXP3_analysis_addendum_gemma/metrics.json).

[EXP3_raw.tar.gz](EXP3_raw.tar.gz) contains 94 files. The counts below include smoke tests and all recorded stages. Each row counts a stored score or generated reply, so the counts are larger than the number of distinct decisions.

| Model | Score rows | Generated replies | Last stage |
|---|---:|---:|---|
| Qwen3.5-9B | 45,950 | 1,600 | Stage 2 analysed |
| Gemma-4-31B-it | 45,950 | 1,600 | Stage 2 analysed in the addendum |
| Qwen3-8B | 2,897 | 1,280 | Generation consistency failed during Stage 1. Not assessable. |
| Mistral-7B-v0.3 | 2,897 | 1,600 | Reply checks failed after Stage 1. Not assessable. |

## Verify and unpack

Run these commands from this directory in a fresh checkout. Use an empty extraction directory.

```sh
shasum -a 256 -c SHA256SUMS
mkdir extracted
tar -xzf EXP3_raw.tar.gz -C extracted
cd extracted
shasum -a 256 -c ../SHA256SUMS.extracted
```

The top-level checksum file covers the distribution. The extracted checksum file covers each unpacked record. [ORIGINAL_TO_PUBLIC.json](ORIGINAL_TO_PUBLIC.json) maps each archived file's SHA-256 digest to its public digest and gives the number of metadata substitutions. In 37 files, machine names in `host` became `redacted`. In 13 of those files, absolute `params_path` values became `notes/research/paperA_cpu/designs/EXP3_parameters.md`. All other bytes, including every scientific value, are unchanged. The remaining 57 files are byte-identical to the archived originals.

## Contents and analysis inputs

- `runs/main/` holds the 82 files of the completed run, including smoke tests, development and eligible confirmation scores, generation samples, completion records, gate decisions, and comparisons against stored yes/no scores. Earlier interrupted attempts retain their original status. The `sealed/` subdirectories preserve the original layout for diagnostics that were blinded during scoring. The completed analysis reports the descriptive gate data. The Qwen3-8B consistency violation remains a final failure under the original protocol.
- `runs/main/not_run_budget.json` is the final addendum input. The original 22 December input is preserved as `analysis/main/inputs/not_run_budget.json`. The first analysis predates Gemma's completed run. To reconstruct that input layout, use a separate copy of the run with the original budget record and without the Gemma directory. The [design's Section 17](../designs/EXP3_alfworld_question_free_feasibility.md) records both stages.
- `gcdiag/` contains the Qwen3-8B consistency diagnostic cited in the first results. `gcdiag_precision/` and `gcdiag_precision2/` contain separate numerical checks and their summaries for Qwen3-8B, Qwen3.5-9B and Mistral-7B-v0.3. These checks do not change any gate or admit additional models. The package excludes scheduler logs, deployment files and weight inventories.

The [analysis code](../../../../wf/research/ds_pa/exp3_analyze.py) also needs the [evaluation items](../../../../data/ds_pa/withlist_fresh_v1_eval.jsonl.gz), [parameters](../designs/EXP3_parameters.md) and historical DS-PA yes/no scores. The latter are separate inputs from `DSPA/runs/conf_withlist` in the [runbook](../designs/EXP3_RUNBOOK.md). They are not in this archive. [SHA256SUMS.comparator](SHA256SUMS.comparator) identifies the eight original score files used for Qwen3.5-9B and Gemma-4-31B-it, with paths relative to that historical score directory.
