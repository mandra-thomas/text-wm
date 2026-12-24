# EXP1 raw scores and analysis inputs

[The original results](../EXP1_results_2026-12-22.md) and the
[Gemma addendum](../EXP1_results_addendum_gemma_2026-12-23.md) compare
predictions of the environment's next reply with answers to a yes/no
question in a controlled house. This archive supplies their inputs.
The published [original metrics](../EXP1_analysis/metrics.json) and
[Gemma metrics](../EXP1_analysis_addendum_gemma4-31b-it/metrics.json)
contain the analysis and eligibility decisions.

From this directory, verify the package, extract it into a new directory,
then verify the files inside it.

```sh
shasum -a 256 -c SHA256SUMS
mkdir EXP1_inputs
tar -xzf EXP1_inputs.tar.gz -C EXP1_inputs
cd EXP1_inputs
shasum -a 256 -c ../SHA256SUMS.extracted
```

The archive contains 62 files.

- `scores/` contains 56 EXP1 files across four models. Qwen3-8B,
  Qwen3.5-9B and Gemma-4-31B-it have smoke, practice, gate and
  evaluation records, including the line-delimited JSON scores and
  the completion records that bind them by hash. The Qwen3-8B reply
  measure failed its validity checks despite completing evaluation.
  Llama-3.1-8B stopped at the sampling check. Its smoke files and
  `scores/status/llama3.1-8b.json` document the refusal. It has no
  evaluation scores.
- `LS/` contains the six earlier practice and evaluation score files
  used by the descriptive comparison against the original yes/no
  study. Each matches the corresponding `stored_scores_sha256` in
  the published metrics. This is the subset used in EXP1.

For the analysis driver [EXP1_analysis_subset.py](../../../../pace/EXP1_analysis_subset.py),
the extracted `scores` directory is the `--root` input and `LS` is
the `--ls-root` input. The [parameter file](../designs/EXP1_parameters.md)
is shared by the initial analysis and the separate Gemma addendum.

All score, gate, smoke and completion records preserve their original
bytes. In the four `run_meta.json` files, `params.path` now points to
the same parameter file relative to the repository root. The original
absolute cluster paths were removed. The file's hash is unchanged.
The extracted manifest covers the distributed versions. Superseded
attempts, scheduler logs and machine-specific invocation records are
excluded. The reused smoke records and their provenance remain under
the corresponding Qwen model directories.

The four metadata files have the following SHA-256 digests. No record in the archive refers to one of these metadata hashes.

| Metadata file | Original | Distributed |
|---|---|---|
| `scores/gemma4-31b-it/run_meta.json` | `5059b5f06e335f0cfab0a6643a6f128c177fb853f20b2c6cc0116f2fff46766f` | `67f2e8861935ac42c556a78cfde2448445bdf1acbdd92e995d785f8d92330f5f` |
| `scores/llama3.1-8b/run_meta.json` | `fce2a9701b1cb48d8c5cc685cb7e28065e11b35ee02b5f53df33fb9058c8995b` | `9f822f520de1897ef1e55afa9266ab89209e296dd55f65956873d964bfe1c1ec` |
| `scores/qwen3-8b/run_meta.json` | `c4c69e69d7eb9bf14f08f79c64707aaf4130c73147a16a78ac4ff0b2254dac22` | `750a289dec37a485c4e39f0c1f619190167fa26112e75548ac6f4d26645b9b77` |
| `scores/qwen3.5-9b/run_meta.json` | `adce311da529f3d258084a27a7a06bab72a307e5a479b8329b3b5662c70e032a` | `7edfc180becc2a1f5753a66971fd900964670f6971222110aa7462cd8d898d00` |
