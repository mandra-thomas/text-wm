# Listing position and completed choices

2 January 2027. This addendum uses the already assigned [display batches](../display_02/inventory.json). It was specified after acquisition began and before inspection of their new choices by this analyst. The original 16-house results and preliminary position findings were known. The earlier Qwen confirmation and selection materials are excluded from training and independent confirmation. No changes to earlier endpoints or allocation.

## One new primary endpoint

Use all 32 fresh OLMo houses on the code-grouped presence task. Within each house subtract accuracy with the statistically stronger code second from accuracy with it first, first for conflicting definitions and separately for unrelated definitions. Subtract the latter difference from the former. Average over houses. Confirm positive positional dependence specific to conflict if the lower endpoint of a two-sided 95% percentile interval exceeds zero. Draw 10,000 intact-house bootstrap samples with NumPy default_rng seed 270102, multinomial block counts. All directions, letters, listings, mappings and entry orders stay together. Report full counts before the descriptive subset perfect on all bare, filler and unrelated choices. Invalid answers count as errors. Separate incomplete transitions. Show matched transitions and house signs even for a null outcome. The code-grouped minus state-grouped change in this interaction is secondary. Other checkpoints, strengths, factorial cells, subgroup and predictive comparisons are descriptive. Do not pool models or change the earlier confirmation family.

## Predictions fixed before opening the new choices

Use the archived 16 houses per checkpoint, both displays, with leave-one-house-and-code-pair-out development predictions. Refit on those 16 only for external testing. No optimization on the fresh sample. Fit binary logistic regression for choosing canonical A among valid terminated X/Y replies. Minimize summed natural log loss plus one half of the sum of squared non-intercept coefficients, with an unpenalized intercept. No tuning or scaling beyond the fixed encoding below. Compare the following models.

1. Evidence direction alone.
2. Add statistical listing and response-letter assignment.
3. Add target mapping and dictionary entry order.
4. Add listing multiplied by the indicator of conflict.
5. Fit separate additive models from step 3 by display.
6. Fit separate models from step 4 by display.

All signs are positive for A and negative for B. Target mapping is zero outside relevant definitions. Entry order is zero without definitions. Use direction at the original fixed strength. For transfer to varied strengths use the signed log odds gap divided by the original positive gap, twice the natural logarithm of nine. Conflict uses direction regardless of strength. A distinct extrapolation fits step 5 excluding every conflict and tests on conflicts. Controls identify the evidence coefficient separately from the association coefficient. Check full column rank. Also predict each display from the opposite display using the additive model and transfer each checkpoint's step 5 to each other checkpoint. Use frozen coefficients directly. Apply the grouping-specific coefficients to corresponding factorial groupings, ignoring wording. No lexical identifiers or target labels as response features.

Use equal weight per valid choice. Report natural log loss, mean squared probability error (Brier), choice accuracy, conflict accuracy by position, and predicted versus observed position interaction using expected correctness probabilities. A probability of exactly one half earns half credit. On fresh houses compare steps 4 versus 3 and 6 versus 5 by paired log loss, including conflict-only loss. Negative differences favor the more flexible model. Report paired house intervals. Compare deterministic choices by accuracy and Brier only. Use stronger evidence, first listing, X, and target when present with evidence fallback. Probability-scale interactions alone do not identify internal computation.

The independent test comprises the matched new houses in the inventory. Partial checkpoints are interim. The four-house pilots overlap those houses and are transfer diagnostics only. Retain separate results by grouping, wording and strength. No new inference is required.
