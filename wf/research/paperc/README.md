# Finite binary-world diagnostic

This public development instrument checks arithmetic and collection behavior. It does not establish language understanding, a latent mechanism, or generalization to new graphs. The [specification](../../../notes/research/paperC/prototype_spec.md) includes the version 2 amendments.

Run from a Git checkout using Python 3.10 or later. The CLI uses only the standard library. Collection uses a POSIX advisory lock. The tests also require pytest.

```sh
python -m pytest -q tests/test_paperc.py
python -m wf.research.paperc generate DATA
python -m wf.research.paperc baselines DATA SYNTHETIC
python -m wf.research.paperc evaluate DATA PREDICTIONS.jsonl SCORED --split test
```

Use new directories for generation and scoring. Commit the package source files and specification before running baselines. The baseline command refuses staged, unstaged or untracked changes to those files. Generation and scoring record SHA-256 hashes of the package sources and specification. Loading requires those same hashes, a generation command, Git revision, UTC timestamp and nonnegative elapsed time. Both scoring commands accept an optional split of `dev` or `test`. Omitting it requires both splits. An example input for evaluation without a split is `SYNTHETIC/half.predictions.jsonl` from the all-splits baseline command. Keep the complete generated directory even for split-specific evaluation. The validator reconstructs the complete corpus and compares every item, reference, and manifest scope with the generator. Prompt hashes cover UTF-8 bytes of the prompt string without a trailing newline. Reference hashes cover compact sorted-key JSON without the record delimiter. The CLI writes normalized command arguments with path placeholders in the manifest. Keep the exact local invocation privately. Timing and its checksum vary between runs.

Each line of `prompts.jsonl` has only `id` and `prompt`. The answer key and structured world parameters are in `references.jsonl`. Submit one JSON object per context with exactly four fields, in any row order.

```json
{"id":"test-000-card-physical-hidden-0","model_id":"example","probability":0.5,"prompt_sha256":"replace with the digest from the generated manifest"}
```

Use one public model alias throughout the file. It must start with an ASCII letter or digit, followed by at most 63 ASCII letters, digits, dots, underscores or hyphens. Exclude personal identifiers and paths. Every selected ID must occur once. Values must be finite JSON numbers from zero through one. The reader checks decimal tokens before converting to floating point. Extra keys, duplicate keys, missing rows and invalid numbers fail validation. The baseline command routes its predictions through the same reader.

## Interpretation

Development has 2,592 prompts. Test has two renderings of 2,592 contexts each. Within each rendering, start with the 864 hidden contexts. Compare with the same settings under exact initial-state disclosures of zero and one separately. Each setting receives equal weight for both cue values, even if one sensor reading would occur more often. Equivalent parities and unused channel settings repeat targets by design.

The oracle and additive offset programs read the reference answer. The constant program ignores the world. The cue-ignoring, actuator, sensor, reversed-channel and stale-disclosure programs use structured fields. Their definitions appear in the generated report. None parses prose. The stale program alone among the structured approximations discards disclosure deliberately.

`metrics.json` is keyed by model. Within each split, rendering and view an empty filter selects the total. Other filters select single-factor margins and fully crossed cells. Channel describes printed sensor accuracy relative to one-half and applies only to observations. Scores average over contexts, response statistics over paired cues. Each pair contributes its squared mean residual and one quarter of its squared response error to average Brier regret. The expected Brier loss also includes the intrinsic uncertainty of the outcome. The predicted class is zero at one-half. Target ties leave only the majority agreement denominator. Bets abstain at cost ties. Reliability bins include the lower edge and the final bin includes one. Empty denominators produce null means. Template differences compare test renderings within view. No repeated settings count as independent evidence. Same-item decision regret supplies no separate downstream validation.

## Subprocess interface

The command below uses a **dummy fixture** that always returns one-half. No language model was run as part of developing this adapter. A real provider needs separate integration, review and approval.

```sh
revision=$(git rev-parse HEAD)
python -m wf.research.paperc collect DATA RUN --model-id fixture-v1 \
    --model-revision "$revision" --provider-revision "$revision" \
    --limit 24 --command python -m wf.research.paperc.provider_fixture
```

The trailing command runs once per prompt with a 120-second timeout. Its entire standard input is a JSON object containing only `prompt`. Its entire standard output must be one JSON object containing only a numeric `probability`. No shell or free-text parser is involved. Use a trusted provider. This interface limits the request payload and does not sandbox subprocess filesystem access. Both revision flags are required. Supply full lowercase Git commit IDs or SHA-256 digests for the model weights and the provider including its configuration, decoding settings and environment. In this fixture both are defined by the same committed script. For real providers, verify pins against the artifacts before execution. The collector hashes the supplied identifiers and command for resume checks. It cannot detect in-place changes to external files if the supplied identifiers stay the same.

The default 24 requests use the first test world, every role, cue and rendering, with hidden and one disclosed state per role. The disclosed bit is zero for actuator and tag, one for sensor. Inspect the smoke output before any separately approved expansion. Reuse the same command and directory with `--limit 5184` to count smoke requests toward the full test. Estimate serial runtime using mean elapsed seconds per smoke request including process startup and model loading, multiplied by 5,160 remaining requests. Measure resource use separately on the intended hardware.

`config.json` binds the model ID, command digest, parser, ordered corpus fingerprint and specification. The append-only attempts log reserves an ID before invocation. Completions record either predictions or failure types. Every smoke request must succeed before expansion. Any failed or interrupted reservation stops further calls, including on resume after expansion. It counts against the limit and cannot be retried. An incomplete run exits with an error if any attempted items lack valid predictions. The smoke file alone cannot pass test evaluation. Only a complete test file in `RUN/predictions.jsonl` can be evaluated with `--split test`.
