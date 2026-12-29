# Qwen3.8-27B numerical forecasts and direct choices

These 48 houses contribute both instructions under three assignment laws. We ask separately for a percentage and a direct choice. The 128-token limit and exact format affect coverage. A numerical decision tries above one half. Missing replies pass in the main policy. The bounds allow either action for missing cases.

Numerical forecasts produced 142 valid replies out of 288 with 19,096 generated tokens and 146 truncations. Under reversal reward was 0.5000, with missing-response bounds 0.3625 to 0.6458. The oracle earns 0.7 and passing earns 0.5.

Direct decisions produced 278 valid replies out of 288 with 1,836 generated tokens and 10 truncations. Under reversal reward was 0.5000, with missing-response bounds 0.4667 to 0.5042. The oracle earns 0.7 and passing earns 0.5.

Absolute probability error across all requests is bounded by 0.0646 and 0.5208. A numerical value is a probability, a decision value is one for try or zero for pass, and null indicates unresolved. Calibration by posterior and squared error appear in the metrics.

See [design](PLAN.md), [numerical observations](data.json) and [metrics](metrics.json). Reproduce with Python and NumPy using `python analysis.py data.json > reproduced.json`.
