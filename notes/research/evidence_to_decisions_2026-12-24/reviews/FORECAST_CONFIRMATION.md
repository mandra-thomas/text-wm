# Confirmation of the forecast revisions

**Accepted for the CPU instrument on 24 December 2026.** The revised package addresses the six findings in `FORECAST_REVIEW.md` within that scope. I found no remaining issue that changes a programmed result. An authenticated prospective release and native qualification remain outstanding. No native score file, model, confirmation outcome or inference job was used.

## Confirmation against the independent review

1. **Expected inventory.** I independently flattened all source exploration logits. The complete fixture retained explicit failed-knot coverage for both goals. Removing a mapping, a whole profile or a family failed with recomputed input digests even in this unsupported case. With a single profile and only 24 eligible families, an independently declared 48-family design retained 120 mappings per goal. A 49-family design retained zero. Removing one unsupported family from either declared population was rejected. These are distinct predeclared designs, so deletion after scoring cannot turn the second result into the first.
2. **Prompt and release identities.** Reversing the neutral prompt order, swapping named prompt lists between the two goals, and changing the design under its old digest all failed. The bridge joins verified scorer keys and prompt hashes and applies the polarity once. The pre-score declaration binds all three task inventories, groups, exclusions and applicable policy. The software seal covers the forecast modules and imported scientific dependencies listed in the README. A custodian must still authenticate the independent pre-score declaration, original receipts, chronology, permitted inputs, training and evaluation separation, and forecast commitment. An internally consistent replacement declaration is outside the local guarantee.
3. **Mirror dependence.** Grouping the 48 public development specifications independently by unordered object pair gave 41 blocks and 12 entries in each of four folds. All three reciprocal pairs remained intact. Across 100 seeded source resamples every member of each block had equal multiplicity and each selected reciprocal dyad shared a fold. Perturbing one role on just one of the two excluded paths by two units produced a held-path role-model mean squared error of one. Individual nouns and templates still recur. This is a within-vocabulary check of single-action shifts.
4. **Residual support and dependence.** I independently screened a partly missing random residual array with explicit boundary cases. Those included 24 qualifying families and a case where each role had three valid mappings but only one in common. All 25 cell masks, family counts and counts by fold agreed. Exactly 1,423 family-mapping-cell entries survived per role in this test. In every full and matched table for all six programs, every reported gain equaled the comparator loss minus the role loss at the same assumed correlation. The three fixed controls stayed invariant. I separately reconstructed the cancellation loss from family parity, fold-specific training means, the two goals and every profile orientation, as detailed below.
5. **Selection and inference.** The evaluation declaration requires the fitted digest, comparator and selection and protocol identities, with paired development groups excluded. The planner refused rows bearing an incompatible split and the refit entry point rejected a comparator different from the evaluation policy. The fixed-fit and refit summaries remain conditional on the selection and retained cells. The one-family refit fixture had three support failures and the 24-family fixture had three valid draws. Neither yielded an interval. No empirical sizing or joint power follows.
6. **Reporting.** In a separate three-family fixture I tied all neutral decisions in one family, reversed them in one and kept the third intact. I reversed the order of all named records before joining. Neutral-correct opportunity mass was one half. Harm, rescue and neutral-correct opportunities each reached two families under the positive-mass convention. Conditional Brier loss was twice unconditional loss for every available method. Conditional calibration weights summed to one and recovered the observed conditional harm rate. Supported evidence-slice counts summed to matched counts in all six programs.

## Programmed results

I independently computed out-of-fold cancellation residual standard deviations of 1.838631 for constant naming and 1.877934 for role-specific slopes. Integrating the resulting Gaussian choice probabilities over the balanced synthetic profiles reproduced both losses at every correlation to within $10^{-14}$.

| Correlation | Constant naming Brier | Role-specific Brier |
|---|---:|---:|
| Negative one | 0.200502 | 0.200983 |
| Negative one half | 0.197598 | 0.197979 |
| Zero | 0.195062 | 0.195216 |
| Positive one half | 0.197614 | 0.197143 |
| Positive one | 0.285714 | 0.285714 |

The direction change is consistent with differing residual scales and identical mean shifts. These results cannot distinguish which real decisions will fail. In the role-specific program the matched role loss was zero and the logistic control loss was 0.007576. Shared saturation produced zero harmful switches. Both constant naming directions and the cancellation program yielded 28.57 percent harm over the full unique-optimum grid. The README table matches the regenerated values at the stated precision.

**Maintenance caveat.** In `resample.refit` the observed outcome now uses pair and goal keys. The bootstrap family label and best action still come from `rows[j % len(orig)]`. This is correct for the current `predict` traversal of every row once in order for each goal. If prediction order changes later, validate that positional association or carry a bootstrap-copy identifier. This does not affect the current results.

## Reproduction

I used the project environment, EPROC checkout `2165a7a3e4bbc18591b03fb06cfee9a9448853be` and the package root. All 19 tests passed. I captured both generator outputs in memory and compared parsed JSON objects to the saved files. Both matched exactly, including the recorded hashes.

```sh
export PYTHONPATH="/private/tmp/text-wm-eproc-extensions:$PWD"
export OPENBLAS_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider forecasts/test_forecast.py
python -B -m forecasts.controls
python -B -c 'from forecasts.controls import refit_check; refit_check()'
```

Reviewed SHA-256 prefixes are `c90a907c38d5` for transfer, `0100793f0f67` for evaluate, `65cb9cc62a42` for inventory, `f7eaae94a5ed` for inputs, `1c0dfa37b9fc` for resample, `e7bb19281654` for paths, `1211caddf2b8` for programmed results and `59bc7d2ffde2` for the refit fixture. This confirmation closes the CPU review only.
