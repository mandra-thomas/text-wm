# Gemma-4-31B-it numerical forecasts and direct choices

These 48 houses contribute both instructions under three assignment laws. We ask separately for a percentage and a direct choice. The 128-token limit and exact format affect coverage. A numerical decision tries above one half. Missing replies pass in the main policy. The bounds allow either action for missing cases.

Numerical forecasts produced 288 valid replies out of 288 with 848 generated tokens and 0 truncations. Under reversal reward was 0.3708, with missing-response bounds 0.3708 to 0.3708. The oracle earns 0.7 and passing earns 0.5.

Direct decisions produced 288 valid replies out of 288 with 576 generated tokens and 0 truncations. Under reversal reward was 0.5000, with missing-response bounds 0.5000 to 0.5000. The oracle earns 0.7 and passing earns 0.5.

Absolute probability error across all requests is bounded by 0.2527 and 0.2527. A numerical value is a probability, a decision value is one for try or zero for pass, and null indicates unresolved. Calibration by posterior and squared error appear in the metrics.

See [design](PLAN.md), [numerical observations](data.json) and [metrics](metrics.json). Reproduce with Python and NumPy using `python analysis.py data.json > reproduced.json`.
