# Validation and provenance

This package contains no new model inference. Empirical inputs are completed public study records and the previously authorized 81-game crafting population. The two new input readers preserve their pinned versions and exclusion rules. Synthetic fixtures are explicitly marked and stored under `planted/`.

## Independent checks

The [campaign review](reviews/CAMPAIGN_REVIEW.md) and [follow-up](reviews/CAMPAIGN_CONFIRM.md) verify historical CSA, ADR, TRANSPLANT and CLX quantities, workload arithmetic, source contrasts, split definitions, novelty limits and inventory sizing. Both the original single-batch solver and an independent integer formulation agree for all 100 unused targets. The reviewer corrected a transposition of lengths and frequencies in an early draft; the analysis outputs did not change. Proposed native experiments still require rendered-input and implementation review.

The [measurement review](reviews/MEASUREMENT_REVIEW.md) and [confirmation](reviews/MEASUREMENT_CONFIRM.md) independently check calibration, supported inversion, complete policy replay, cost conventions, public game statistics and interval reconstruction. All 29 focused measurement tests pass. Three identified issues were corrected: small-denominator sensitivity is now reported, historical inference metadata is separated from the actual bootstrap, and roundoff-only bootstrap spread is suppressed. Every previously reported crafting estimate and interval remains unchanged.

The public `verify_replay.py` reproduces 104 pooled estimates and every available corresponding interval from the per-game sums and counts. The reviewer independently reconstructed 40 additional intervals. Reproducing raw score movements from the original shards requires archive access; reproducing these summary and uncertainty calculations does not. The grid sensitivity deliberately changes support and cannot substitute for higher-precision scoring. Calibration and equivalent-evidence transformations remain unavailable for this archival application.

The [forecast review](reviews/FORECAST_REVIEW.md) checks strict feature projection, input separation, family and history exclusions, prediction commitments, paired losses and the difference between reconstruction and prediction. The [response](reviews/FORECAST_RESPONSE.md) records corrections for impossible same-action local outcomes, directional cost events and menu-size conditioning weights. Thirty focused forecast tests pass. Ten planted panels reproduce byte for byte on the recorded platform; their losses are software checks only. The [independent final confirmation](reviews/FORECAST_CONFIRM.md) verifies all three fixes, six digests and all ten regenerated panels; no new prospective leakage path was found. External release supervision remains necessary: a checksum alone cannot establish that a prediction was committed before someone saw an outcome.

The source integrity script reproduces `source_matrix.json` byte for byte. It checks 2,112 public development records and retains the frozen analysis refusal. The synthetic two-logit normalization example is also copied under `planted/normalization/` with an explicit synthetic flag. It demonstrates possibility rather than identifying the archived cause.

## Reproduction

```sh
python -m pytest -q tests/test_conditional_measurement.py tests/test_conditional_forecast.py
python notes/research/conditional_campaign_2026-12-23/verify_replay.py notes/research/conditional_campaign_2026-12-23/crafting_replay/metrics.json
python notes/research/conditional_campaign_2026-12-23/source_audit.py > /tmp/conditional-source-replay.json
python -m wf.conditional_forecast planted /tmp/conditional-forecast-replay
```

Use fresh output destinations. The source script requires the pinned CSA and ADR Git objects in the local object store. A full clone includes the study branches; fetch them explicitly if using a restricted clone. The downstream sizing command and its source requirements are in the development specification. Each result directory carries its own checksum manifest. The top-level bundle manifest additionally binds the code, tests and documentation, using repository-relative paths.

No private instructions, manuscript, memory, scheduler credentials or execution paths are part of the public package. The historical claims register was imported from public commit `4b2a9019` without altering existing entries; the campaign update is an explicitly linked addendum. The unrelated main-checkout registry remains untouched.
