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

## Additions from metrics.json (readings the summary above leaves out)

These come from the same single analysis run; nothing was recomputed. Each contrast is the cue naming A minus the same prompt with the cue naming B; 90% intervals.

**The combined reading of design 8.3, per model.** For Qwen3-8B, in the announced-random and settled-success families both readouts keep part or all of the task contrast after the exact posterior is stated (state question R and I, action question R), which the frozen table reads as "context interference: the task moves even the model's answer about the state when the exact posterior is stated and identical for both cues". The state-question contrast falls from 1.90 (1.74 to 2.06) to 0.71 (0.60 to 0.83) nats under announced random and from 3.32 (3.14 to 3.50) to 2.51 (2.37 to 2.64) nats under settled success. In settled failure the row is "the state answer resists the stated posterior more than the action answer does; reported as found, no account claimed" (state question W: 1.01 to 0.76 nats; action question N, because its contrast without the posterior, 0.34, -0.00 to 0.68, does not shift; with the posterior it is 1.31, 1.21 to 1.42). The number controls show that Qwen3-8B follows a stated number even against the evidence it saw (PU-o passes) and does not pass the irrelevant-number check (PU-i fails: an irrelevant number moves the answer far less than the relevant one, slope 0.16 against 0.90 on the state question), on both questions. For Qwen3.5-9B every combined row is U: the stated posterior is not shown to be read (PU-a fails on both questions), so nothing is said about persistence.

**The role qualifier S5 (task line minus a card naming the same object, announced random).** Qwen3-8B: D, the state question moves the other way (-0.49, -0.61 to -0.36) from the action question (+1.75, 1.48 to 2.01); on the state question a card naming A moves the answer more than a task naming A does. Qwen3.5-9B: N (state 0.01, action 0.06 under its margin 0.14).

**"Small residual" is relative.** In settled success, category C for Qwen3-8B means the state contrast is small relative to the action contrast (3.32 against 17.87 nats), not small in absolute terms; for Qwen3.5-9B it is 0.22 against 0.71 nats. Qwen3.5-9B's contrasts are all under 0.4 nats on the state question, against a margin of 0.12.

**Gates that limit the readings.** CS1 (the state question's calibration check, G4) fails for both models, so the announced-random slope S4 is read only against 0 and part A announced random is P. Qwen3.5-9B's action question does not register settled failure (G6a on YN0), so its action-question settled-failure family is not assessable.
