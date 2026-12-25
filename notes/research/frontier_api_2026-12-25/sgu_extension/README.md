# Hosted poster experiment

The [prospective design](PROTOCOL.md) asks whether a model changes its forecast of the same action when a named poster goes from giving helpful information to giving reversed information. Both poster names are compared with an uninspected no-poster condition. The probability score conditions on the two candidate tokens at the first position. A generated answer records the model's whole Yes or No response. A model can qualify for one measurement and fail the other.

This directory contains only the released development materials from commit `217ac6eb306670eb0e5d4e8e489c64217c906ca2` in `notes/research/sgu_screen_2026-12-24/prompts.jsonl.gz`. The four development calibration families are indexed separately from the two technical families with overlapping numerical suffixes. Filtering on the suffix alone would select 48 calibration questions. The explicit development prefix restores the intended 32. The first 16 practice families supply 224 questions and 30 more contribute 420. There are 676 distinct messages across all stages.

## Reading the results

Only a complete calibration panel can qualify an endpoint. When both candidates have exact scores, a second calculation based on token bytes and high-precision arithmetic checks the log odds, candidate mass and conditional probability. When a candidate is missing, the top-list cutoff bounds its log probability only for a full list without an unscored sentinel. Unavailable replies and failures of the numerical audit leave the probability unresolved. Invalid generated answers likewise retain their full possible range. The behavior and score gates count only definite correct answers. They never count a tie as correct.

For each family, both polarities contribute equally after orienting the negative question toward success. The primary result, `helpful_minus_reversed`, is the target-name effect under helpful issuance minus its counterpart under reversed issuance. Its possible range is minus two through two. The neutral condition cancels from this contrast. Treating the same neutral answer twice as independent would exaggerate uncertainty. The report also retains both differences from neutral for every issuance rule. Uncertainty limits resample entire families and are pointwise. The two cumulative releases share the first 16 families.

## Offline reproduction

Place this directory beside the API `house` package. In a checkout with the archived commit available, run the following commands using Python with NumPy installed.

```sh
python3 sgu_extension/panels.py .
python3 sgu_extension/test_sgu.py
python3 sgu_extension/analyze.py path/to/sgu_pilot.jsonl path/to/sgu_primary.jsonl path/to/sgu_expansion.jsonl
```

The last command is for an authorized local copy of the private response exports. Supply only the first file for calibration and the first two files for the first tranche. The public [validation record](validation.json) reports an offline request construction and overlap check on 25 December 2026. No hosted model was called in that check. The synthetic fixtures recover 1.28 on the calibrated score, 2 on deterministic majority answers and the full interval for wholly unresolved development data. These are numerical controls. They provide no evidence of actual model performance.
