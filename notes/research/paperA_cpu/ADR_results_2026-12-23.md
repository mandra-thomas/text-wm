# ADR Qwen3-8B: development admission failure and analysis refusal

23 December 2026. This is a report of the completed Qwen3-8B development stage, not a confirmatory ADR result. The other four models were still pending at the 22:14 UTC status check; no result is inferred for them.

ADR asks whether a task's effect on an outcome forecast changes appropriately when the same hidden state makes success more likely, irrelevant or less likely. Before any confirmatory task prompts, each model must pass development checks showing that it can use the response codes and follow deterministic transition rules. The study includes both the usual rule and a reversed rule: the compartment state that guarantees the target under one rule guarantees its absence under the other.

## Recorded admission result

Job 7913977 ended normally after 5 minutes 43 seconds on one L40S. It completed all 32 development families, 2,112 prompt records, and wrote its gates. The scorer recorded `admitted = false`; no confirmatory directory exists. A scheduler status of COMPLETED therefore does not mean this model completed the confirmatory experiment.

The following summaries are copied from the original scorer's gates.json. They have **not** passed the separate frozen analysis loader, for the reason below.

| Development check | Recorded result |
|---|---|
| Tokenization and median two-code mass by stage | Pass |
| Both response-code mappings | Pass |
| Usual deterministic rule | Pass: 32 of 32 families in the required direction; mean contrast 34.562 nats, 95% interval [33.401, 35.724] |
| Reversed deterministic rule | Fail: zero of 32 families in the required direction, versus at least 27 required; mean contrast −24.242 nats, 95% interval [−25.452, −23.032] |
| Overall admission | Fail; confirmatory scoring skipped |

The additional belief-reading and kernel-sign, magnitude and null-mode qualification checks are also recorded as failed. They do not rescue the failed admission test. The result is not assessable for the registered task-effect hypotheses; it is not evidence of an absent task effect or evidence for a particular internal mechanism. The earlier shape/timing smoke passed, which did not imply passing these scientific qualification checks.

## Frozen analysis refusal

The unchanged analysis at the parameter freeze was invoked on the archived run. Its input validator stopped before producing metrics:

```text
MalformedInput: adr2-dev-000-0 O|base|neutral|2|p4|-#1: mass 1.000000007645938 is not a probability
```

The frozen validator requires finite two-code mass between zero and one plus a tolerance of one billionth. A descriptive integrity count finds 847 of 2,112 development prompt records above that upper bound. The maximum is 1.000000057910512, about 5.79 times ten to the negative eighth above one. These small overshoots are consistent with a numerical issue, but this package does not establish their cause or change the allowed tolerance. No values were clamped, files rewritten, gates bypassed or analysis rules modified. No formal analysis metrics were generated.

The recorded scorer admission failure and this analysis-validation refusal are separate facts. Any repair to the frozen validator or new scoring protocol needs its own explicit deviation and review. It must not turn this missing confirmatory result into a null result.

## Reproducibility and publication contents

All 44 source files, including the development scores, completion record, gates, prompt audit and earlier smoke records, were copied from ICE and checked byte for byte against SHA-256 hashes calculated there. Scoring commit: `6339ae42b9e8f0d7f143747e0a6b6128503e9b18`, parameter tag `research-ADR-action-dependent-relevance-params-2026-12-23`. Analysis checkout: `23da6056ebcb410cced308881611ffb435bcdca9`; its ADR package is identical to the frozen parameter commit. The model revision, hardware and numerical scoring stack remain in source run_meta.json. Smoke records are published for provenance and were not passed to the analysis.

The planted test of the CLI's non-admitted path passed. A separate pre-existing public-text scan fails because the frozen design contains the banned text `GPU-h`; that document-lint issue was not changed. The optional private-reference test is unavailable in this public checkout. These checks do not override the real-input refusal above.

From the repository root, the original command is:

```sh
python -m wf.research.adr.analysis --model qwen3-8b \
  --root notes/research/paperA_cpu/ADR_results_2026-12-23/source \
  --out /tmp/ADR_qwen3_8b_metrics.json
```

With the unchanged published source, expect the same refusal and no metrics file. The package's status.json records that failed attempt; integrity_audit.json is only the descriptive input count, not an alternative scientific analysis. SHA256SUMS covers the original inputs, report and status files.

[Source records](ADR_results_2026-12-23/source/qwen3-8b/) · [Analysis status](ADR_results_2026-12-23/analysis/status.json) · [Integrity counts](ADR_results_2026-12-23/analysis/integrity_audit.json) · [Checksums](ADR_results_2026-12-23/SHA256SUMS).
