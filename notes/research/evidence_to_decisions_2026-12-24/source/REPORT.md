# Prospective matched-source supplementary implementation

The held-reliability and source-conflict analysis specified in the previous campaign is now executable. This adds implementation, tests and programmed controls; it does not repeat the CSA analysis and contains no new model result.

Only the first 16 admitted development families' isolated endpoint and midpoint contrasts enter fitting. The last 16 families supply evaluation at the two interior levels and four opposed-source conditions. The native custody exporter reuses original decision and report validation and recomputes the original checks. It exports training and evaluation separately. A trusted release must precede export; a committed forecast must precede the evaluation join. The additional evaluation receipt binds the previously hidden file independently. Admission still uses the original 32 families, so this is supplementary exploratory development, not independent confirmation.

All ten comparators are implemented, including shared and separate intercepts, shared and separate slopes, separate slopes with common curvature, role-specific curvature, piecewise interpolation and the analytic source rule. The common-curvature-with-separate-slopes comparison was absent from the earlier archival conflict fit. This implementation can test it on new interior levels. Curves fit to three known levels do not determine the model's behavior between them; the extensions are explicit hypotheses.

Outputs preserve each role, reliability, style, rule order, display order and code mapping. They show both name-specific changes from withholding, conflict reference components, predicted and observed contrasts and paired order-residual changes. Role-gap errors are separate from underlying level errors. Refit-bootstrap intervals accompany balanced error summaries and method differences; per-cell/order values are descriptive diagnostics. Original withholding decisions and numerical boundary remain visible.

Programmed controls recovered the exact Bayes contrasts to floating arithmetic and recovered a constructed separate-slope/common-curvature response with its matching predictor. These are implementation checks. Neither success establishes source-sensitive behavior, forecasting accuracy or a new empirical result. The controls used 100 refit resamples for software exercise; the native analysis default is 10,000.

Run from a directory that imports the pinned source backend at 217ac6eb. Set D to this directory. The exporter is a custodian operation, with the external release and original approved development decision. It refuses original failed gates. Do not create a release merely because files exist.

```sh
python "$D/matched_prediction.py" export "$NATIVE_ROOT" "$DECISION" "$TRUSTED_RELEASE" training.json evaluation.json export_receipt.json
python "$D/matched_prediction.py" forecast training.json forecast.json
# Independently commit/pin forecast.json before releasing evaluation.json.
python "$D/matched_prediction.py" evaluate training.json forecast.json evaluation.json "$FORECAST_SHA256" "$EVALUATION_SHA256" results.json
python -m pytest -q "$D/test_matched_prediction.py"
python "$D/controls.py"
```

The forecast digest printed by the command and the evaluation digest in the separate export receipt use canonical JSON, not raw file bytes. File checksums additionally preserve the artifacts. These are custody checks, not authentication of a human release decision. Native-file validation, admission and resource measurements await the existing source-role campaign. No scoring or job submission occurs in this module.
