# Weight equivalent posterior classes equally

The prior supplement exports all 30 within-posterior path comparisons. This helper implements the newly requested class-balanced summary without recomputing those contrasts. The seven nonsingleton classes contain 1, 3, 6, 10, 6, 3 and 1 pairs. Weighting every pair equally gives the middle class one third of the total. Equal class weighting gives it one seventh.

Within each class, average path contrasts equally, then average the seven classes equally. For unsigned distortion take absolute values before either averaging step. Keep each named task separately against neutral exploration. Average mappings within each family before pointwise Student intervals; the family is the uncertainty unit. The pairs and classes are repeated measurements, not independent samples. These descriptive intervals do not replace the original multiplicity or support rules.

The input is exactly one existing verified `equivalent` export from the earlier EPROC supplement: one model, presentation and oriented question at a time. Positional arrays cannot establish common provenance; the external custodian must preserve family/mapping order, native admission, original support and release. The helper rejects incomplete or duplicate paths, tasks other than A/B, inconsistent posteriors and nonfinite entries. It does not fit a nonlinear correction or bypass a failed original comparison. Existing paired forecast residuals remain in their original supported analysis; this extension only aggregates the observed paired contrasts.

Four tests cover the weighting difference, absolute effects hidden by cancellation and input failures. The examples are programmed, not language-model measurements. No admitted prior-panel results are currently available.

```sh
python posterior_classes.py verified_paired_export.json class_balanced_summary.json
python -m pytest -q test_posterior_classes.py
```
