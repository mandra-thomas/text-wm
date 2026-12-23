# Downstream implementation handoff, 2026-12-23

## Goal

Implement the reviewed exploratory comparison of logged workshop choices described in DOWNSTREAM_PLAN.md, including the safeguards in DOWNSTREAM_REVIEW.md. The real and alternative craft goals each use neutral exploration as reference. Separate models and fixed neutral versus per-condition thresholds.

## Done and findings

The script downstream.py and synthetic suite test_downstream.py are in the same artifact directory as this note. No study files or public repository files changed. No new archived contrast has been run by the implementer. The metadata-only path checked the packed items, exclusion metadata, published gates and calibration, both runs for each model, prompt identity and key coverage. All four models passed. The split contains 81 eligible games, 552 eligible states and 2,760 eligible candidates. The loader verified 11,040 permitted keys per model, of which 8,280 are for the three scored lines of interest. These are design and coverage counts.

All 19 synthetic tests passed, including exhaustive enumeration of 32,768 five-candidate patterns, comparison to duplicated-game rank calculations, sparse support, identical scores, a pure threshold change, fallback in either condition, tie handling, shifted scores and cutoffs, prompt mismatches, invalid scores, and a synthetic run through all 16 cells. Synthetic excluded records are deliberately undecodable, as are the blind numerical values. The parser skips them without JSON decoding.

## Review decisions

- Pin repository methods and published summaries to 0f208e3f2d1fa0f38b5b365188a8e225dc68aa85. Require the clean historical scorer at 68ba106107a245415b3b4e94fee9d0f7776871ce. Check the checksum manifest, both completion records, model revision and specification, shard assignments, real execution, original pack, qualification gates including craft-only and complete development calibration. Stop on mismatch. A failed gate or calibration check halts the analysis as not assessable.
- Validate the entire metadata-only game split and exclusion digest before decoding candidate records. Decode item rows only for authorized confirmatory games. Check candidate IDs against zero-based positions, ranks against one-based positions and query actions against those candidates. Verify the condition-specific task text and identical remaining messages across the three arms. Normalize role/content messages and compare prompt digests to the same packed query independently in every model.
- Score files have a flat, checksum-pinned JSON format. Inspect only game and partition on rejected rows. For retained rows verify the exact allowed key, game, state, condition, candidate, model and prompt hash. Complete all four authorizations before decoding any retained nonblind score. Require finite rounded L on the original grid. No numeric checks on scoring records from qualification, excluded games or blind conditions. An early schema inspection printed the leading characters of the first Qwen3-8B score row in each shard before this reader was written. Both rows were qualification examples. Those snippets were not used in analysis, design or validation.
- Compare ordered strict acceptance to a scalar replay in every cell. All rejected menus fall back to the first proposal even when it was never accepted. The neutral prefix includes the first accepted proposal or all proposals on fallback. Verify both event inclusions and the selected failure identity state by state. Count mixed corrections and corruptions, changed choices preserving each label, fallback by condition and event, strict and tie-involved transitions and tie counts by label. For harm and rescue separately distinguish ties anywhere from ties examined by each policy, and check one-grid-unit proximity on each arm's own examined prefix using its applicable cutoff. The accounting implication is deterministic and does not attribute a unique cause.
- Use all eligible candidates for neutral sensitivity and specificity. Restrict only ranking to neutral-working mixed menus. Report both class supports in states and games, with overlap. Preserve exact ties in within-menu discrimination loss by subtracting doubled win counts before division. Score changes and comparisons use the original scores even in the per-condition sensitivity. Neutral error needs simulator labels. The last four markers requiring new scores are signed change, absolute change, corruption and discrimination loss. The latter two also use labels. These contemporaneous rankings cannot establish a forecast or incremental predictive value.
- Use 4,000 common seeded draws over the sorted 81-game frame with replacement. Compute stage ratios on resampled sums. The ranking numerator totals pair credits by positive game and negative game and weights each by the product of the two multiplicities, including same-game pairs. Keep low-event draws whenever the statistic is defined. Report undefined counts. Suppress intervals when the event has fewer than five contributing games, the stage complement has fewer than five, either ranking class has fewer than five, fewer than 95 percent of draws are valid or spread is zero. For net harm count nonzero game contributions. Report individual sparse ranking points when defined. Following independent code review and before any archived contrast, suppress paired estimates, intervals, deletion ranges and sign reversals for sparse support or zero bootstrap spread. Preserve the slots, suppression reasons and undefined deletion counts. A planted case with both classes in eight games and two constant nonzero paired differences verifies this safeguard.
- Compare only the two planned marker pairs at the common cutoff, with 16 Bonferroni slots held fixed. Use the sample standard deviation of paired draw differences on jointly valid draws and the specified two-sided normal critical value. Report the range over single-game omissions, sign reversal and undefined omissions for supported comparisons. Other intervals are descriptive percentiles. The logged policies share states and do not generate new trajectories. Different models may have different ranking populations.

## Running and next steps

From the main checkout, use the following commands for synthetic tests and metadata checks. Stop on any discrepancy.

```sh
work=notes/research/measurement_2026-12-23
.venv/bin/python -m pytest -q "$work/test_downstream.py"
.venv/bin/python "$work/downstream.py" --excluded "$EXCLUDED" --metadata-only
```

After independent code review, run the following command. The output directory must be new.

```sh
.venv/bin/python "$work/downstream.py" --excluded "$EXCLUDED" --out /tmp/measurement-downstream-reproduction
```

Inspect manifest.json, metrics.json, table.md and SHA256SUMS in the new directory. Check support and withheld intervals before interpreting the table. No raw IDs are written.

## Traps and limits

The per-condition rule combines threshold and score changes. Reusing the published cutoffs does not guarantee the targeted false-positive rate for this sample. Historical duplicate omission runs disagreed for Mistral and Qwen3-8B, as recorded in AUDIT_HARM_PREDICATES.md. Grid proximity does not bound arithmetic error. Precision results from another format cannot be transferred. Menu generation and logged behavior are goal-directed and differ from replay policies. Choices on these states cannot measure episode failures, counterfactual visited states or regret.
