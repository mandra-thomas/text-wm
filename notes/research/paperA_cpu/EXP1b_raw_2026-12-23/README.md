# EXP1b raw data for the two completed Qwen runs

The [results note](../EXP1b_results_2026-12-23.md) examines whether the task line changes answers about the contents of a box and whether stating the exact probability changes that effect. The [analysis directory](../EXP1b_analysis/) contains the metrics, report, checksums and run record. This archive supplies the underlying data for Qwen3-8B and Qwen3.5-9B. It contains no Gemma run.

From this directory, verify the compressed file, unpack it into a new directory and check the 22 original files against their individual SHA-256 digests.

```sh
shasum -a 256 -c SHA256SUMS.archive
mkdir unpacked
tar -xzf EXP1b_Qwen.tar.gz -C unpacked
cd unpacked
shasum -a 256 -c ../SHA256SUMS
```

Each original JSON and JSONL file is preserved byte for byte. The checksums in [SHA256SUMS](SHA256SUMS) are the corresponding entries from the original run manifest.

- Under `scores/`, each model has a run record, a smoke test with tokenization checks, practice and evaluation scores, gate results and completion records. Each line of a score file contains one item's scores across multiple prompts. Each model has two smoke items, 12 practice items and 96 evaluation items.
- Under `items/`, the evaluation file contains the full generated list of 128 item definitions. The [frozen item selection](../../../../wf/research/lsqb/build.py#L113) uses the first 96. The remaining 32 definitions have no EXP1b scores in these runs. The item identifiers and hashes in all six score files match their corresponding definitions.
- The earlier EXP1 metrics in `exp1_metrics/metrics.json` are an input to the [two-model analysis](../../../../pace/EXP1b_analysis_subset.py). Use `unpacked/scores` as its score root and the [Qwen run condition](../designs/EXP1b_run_condition.json) and [parameters](../designs/EXP1b_parameters.md) for these runs.

The source manifest also covered scheduler records, a launch script, job logs and two model download verification records. These operational files are excluded. The [reported analysis](../EXP1b_analysis/metrics.json) and its qualification rules are unchanged.
