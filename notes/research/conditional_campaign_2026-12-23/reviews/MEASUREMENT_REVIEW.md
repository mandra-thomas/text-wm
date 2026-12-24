# Independent review of common measurements and exploratory crafting replay

**Disposition. The observed selection, cost and pairwise results reproduce. Resolve the three implementation and reporting issues below before publishing this package.** The review covered the common measurement module, its tests, the [measurement note](../measurement.md), the [replay plan](../replay_plan.md), the adapter and the first archived output. No new model inference took place. The crafting checks used only the previously opened 81-game population, following the inherited exclusion checks. No frozen verdict changes.

## Findings in order of consequence

1. **Show how few near-zero denominators can dominate the reported normalized scale.** In the original `replay.py`, the output stores margin-ratio means and supported counts. It omits the distribution of absolute neutral margins and the numerical sensitivity requested by the measurement note. In an independent check, the true-task ratio for Mistral fell from 2.990 to 2.349 after excluding just five proposals within one score grid step of the threshold. This affects interpretation even when the original average and coverage are arithmetically correct. Report the tie count, margin distribution and the observed-grid sensitivity alongside unscaled results, retaining every tied candidate in actual decisions. If comparing models, intersect the support again for each sensitivity. This exclusion deliberately changes the population. It cannot substitute for higher-precision model forwards.
2. **Separate the source manifest from the actual interval procedure and make public reproduction match the plan.** The original adapter retained the earlier ranking manifest's seed 2026122307, 16 adjusted slots and adjusted normal critical value beside new pointwise percentile intervals calculated with seed 2026122401. Label the old fields as historical or omit those inference fields. Record that the new multinomial draws index lexicographically sorted strings for the integer game labels. The replay plan also promises per-game sufficient statistics. The first output retained summaries only, and its report described full pair tables where the adapter stored rates. Save per-game sums, counts and the support required to reproduce the displayed summaries and intervals. Link the previous public pair tables or include them. Verify the regenerated report against those inputs.
3. **Suppress numerical noise masquerading as empirical spread.** In the reviewed `bootstrap` implementation, the spread check uses exact equality of the largest and smallest floating-point resampled means. Create ten families indexed from zero, with one through ten menus respectively. Each menu has one candidate with neutral score zero and contextual score 0.1. With pooled weighting, 200 draws and the default seed, the signed and absolute sample means are constant mathematically. I obtained signed interval endpoints 0.09999999999999999 and 0.10000000000000002 with no warning. Account for rounding-scale spread or constant family-level estimands and add a regression test with unequal counts. No observed crafting interval I checked depended on that edge case.

## Direct checks on the opened population

The existing loader validates the item pack, archived shard checksums, exclusion metadata, role and prompt hashes and model qualifications. It reads the partition and game identifiers before decoding retained rows. I used the loader's permitted score arrays with a separate vector calculation of signed, positive, negative and absolute shifts and all-candidate classification events. All eight model and task comparisons reproduced. Full and equal-game selection results also matched independent calculations from the earlier [indexed menu arrays](../../structural_measurement_2026-12-23/ranking_inputs.json). Those public arrays support verification of selected-action outcomes and pairwise rankings. Reconstructing the raw score shifts required the permitted archive.

| Model | Task | Selection corruptions | Selection corrections | Change in one-step regret | Mean absolute margin ratio | Above one grid step |
|---|---|---:|---:|---:|---:|---:|
| Mistral 7B | True | 69 | 40 | −0.0217 | 2.990 | 2.349 |
| Mistral 7B | Alternative | 95 | 38 | 0.0870 | 3.352 | 2.676 |
| Qwen3-8B | True | 84 | 29 | 0.0453 | 1.387 | 1.387 |
| Qwen3-8B | Alternative | 120 | 20 | 0.2065 | 1.771 | 1.771 |
| Qwen3.5-9B | True | 56 | 27 | 0.0362 | 1.606 | 1.211 |
| Qwen3.5-9B | Alternative | 70 | 14 | 0.0996 | 1.630 | 1.247 |
| Gemma-4-31B-IT | True | 8 | 20 | −0.0072 | 0.374 | 0.319 |
| Gemma-4-31B-IT | Alternative | 25 | 5 | 0.0199 | 0.490 | 0.424 |

Every task compares with neutral exploration using a common neutral cutoff. Each selection column has 552 menus. Positive regret change means the contextual selection incurred greater one-step cost. Feasibility alone does not determine cost, as the Mistral true-task point estimates illustrate. The interval for that cost difference includes zero. This table cannot establish an episode-level effect.

The two right-hand columns use model-specific support. For 2,760 candidates per model, the numbers with neutral margins within one grid step, including exact ties, were five for Mistral, zero for Qwen3-8B, 29 for Qwen3.5-9B and two for Gemma. Seven Qwen3.5-9B margins were exactly zero. All other models had no exact ties at this cutoff. The first ratio excludes only zero denominators. The last additionally excludes absolute margins no larger than one sixty-fourth of a nat. These are descriptive stress checks of the scale. Differences between these columns caution against inferring susceptibility from their ordering.

For each model and task I reconstructed the selected-action corruption, correction, net harm, switch, regret and regret-change arrays from the earlier per-menu records. The pooled and equal-game means agreed. Using a separate per-game tabulation with 4,000 shared multinomial draws reproduced the reported nonsuppressed pointwise percentile intervals for all six quantities. Summing mixed-pair transitions from the historical three-by-three tables reproduced both strict-win flows including movements into and out of ties. All 16 historical selection counts matched. I verified the code digests embedded in the first output and both report seals.

## Independent planted checks

All 27 focused repository tests passed. I also used the following separate checks.

- One hundred random tied-score panels with unequal development family sizes agreed with SciPy's weighted isotonic regression on independently grouped data. The fitted maps reject overlapping development and evaluation family identifiers. This protection depends on consistent, truthful identifiers.
- I compared 1,001 supported inversions with known displacements between arbitrary points on a piecewise linear curve. They agreed. The fitted neutral mean is the inversion baseline. No evaluation response is used to fit it. The gate digest is caller-supplied and needs verification by the study adapter. The fixed-map intervals condition on the development fits and cannot establish robustness to uncertainty in learned maps.
- For 600 randomized menus with tied scores and unequal sizes, I checked four score and cutoff combinations under both the ordered threshold and first-maximum policies. Fallback and exact cost agreed with an independent vector choice. Explicitly repeating complete families according to 300 multinomial draws reproduced both pooled and equal-family cost intervals under each policy.
- A high-precision decimal Bernoulli calculation agreed on the tested log regrets, including matching and impossible endpoints, adjacent floats and highly unequal probabilities. Impossible forecasts retain an explicit infinity flag.

The crafting replay has neither an independent neutral probability fit nor a qualified neutral sensor curve. Its probability and equivalent-evidence scales are correctly unavailable. The review does not certify later empirical qualification, calibration transfer or numerical robustness of the stored forward passes.

## Reviewed snapshot

The following SHA-256 values refer to the first version before requested revisions. A subsequent confirmation should identify the changed files and outputs.

| File | SHA-256 |
|---|---|
| Common measurement module | `a2c65319738814de3ff9a4de6aaae82c6541d0a6b614734821b7f5c9ff65864b` |
| Measurement tests | `32f9afc5acdcc7d0558f6884bce56e1a0f6f0248177d6bd51f891483077ce48f` |
| Replay adapter | `437c192d87aeebebea03d92ed3e81aa3696738601d5387017458a895bc8623cc` |
| First replay metrics | `4651abb160df69427904c92298e460ab0027daf47f09be3031420cacc25e477e` |
