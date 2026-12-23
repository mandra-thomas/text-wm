# EXP1b completed Qwen results, 23 December 2026

This study asks whether changing the task affects an answer about the world state, and whether stating the exact posterior probability removes that task contrast. It compares a state question with an action-success question in the controlled house, then adds the same explicit posterior to each. These two models were selected because EXP1's action-question readout shifted in announced-random and settled-success conditions. Gemma is not included; its separately recorded run and analysis remain an addendum.

Each model completed all 96 evaluation items. Under the previously authorized separate-model procedure, deviation D-A1 was committed and tagged at 26ba09d before this analysis. The wrapper changes only the model list supplied to the frozen entry point. Its equivalence test checks identical per-model output, retained refusals and the run-once rule. All 34 archived input files passed checksum verification. The generated metrics, report and checksums are published together; no gates or margins were changed.

For Qwen3-8B, the frozen state-question classification is a shift of undetermined relative size in open history, an action-question-specific effect with a small residual state shift in settled success, and a state shift in settled failure. With the posterior supplied, the state-question effect is partly removed in open history, persists in settled success, and persists with relative size undetermined in settled failure.

For Qwen3.5-9B, the corresponding state-question classifications are a shift of undetermined relative size, an action-question-specific effect with a small residual state shift, and a state shift toward the other cue in settled failure. Its posterior-reading gate fails for both questions. Persistence with the posterior is therefore not interpreted. The action-question settled-failure comparison also fails its settledness gate.

The following descriptive state-question contrasts are in nats. The first contrast is the task naming A minus the task naming B. The other columns separate each from the neutral-task reference. Frozen classifications depend on the full gates, intervals and normalizers, not these point estimates alone.

| Model | History | A minus B | A minus neutral | B minus neutral |
|---|---|---:|---:|---:|
| qwen3-8b | Announced random, open | +1.899 | +2.007 | +0.108 |
| qwen3-8b | Settled success | +3.320 | -1.727 | -5.046 |
| qwen3-8b | Settled failure | +1.014 | +1.221 | +0.207 |
| qwen3.5-9b | Announced random, open | +0.311 | -0.258 | -0.570 |
| qwen3.5-9b | Settled success | +0.218 | -0.014 | -0.232 |
| qwen3.5-9b | Settled failure | -0.101 | -0.704 | -0.603 |

See [metrics.json](EXP1b_analysis/metrics.json) for intervals, all action-question contrasts and neutral splits, posterior controls and per-model classifications, and [report.md](EXP1b_analysis/report.md) for the generated decision tables. [SHA256SUMS](EXP1b_analysis/SHA256SUMS) verifies both files. The generated report's category wording is preserved verbatim; “reply” in some inherited category labels refers here to the state-question readout. Results are model-specific and must not be generalized to all three planned models.
