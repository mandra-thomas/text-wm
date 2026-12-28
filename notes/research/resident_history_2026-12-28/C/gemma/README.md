# Gemma-4-31B-it · Forecasting a fixed retrieval

Estimates in parentheses give 95 percent whole-family or whole-scene bootstrap intervals. Repeated prompts within a family stay together. See [metrics](metrics.json) for all conditions and [measurement diagnostics](diagnostics.json) for technical checks.

| Readout | Responses | Status or minimum candidate mass |
|---|---|
| choice | 192 | {'valid': 192} |
| score | 384 | 0.999936580657959 |
| short | 192 | {'valid': 192} |

Joint success requires correct rankings under favorable and reversed requests in the same listing order. Values average both informative policies. The blind, informed and privileged expected rewards are 0.50, 0.70 and 0.75 respectively. Missing actions default to passing.

| Readout | Joint | Expected reward | Realized reward | Regret |
|---|---|---|---|---|
| Paired logits | 0.031 (0.000 to 0.094) | 0.600 (0.600 to 0.600) | 0.609 (0.578 to 0.625) | 0.100 (0.100 to 0.100) |
| Success only | 0.000 (0.000 to 0.000) | 0.559 (0.544 to 0.575) | 0.590 (0.547 to 0.629) | 0.141 (0.125 to 0.156) |
| Failure only | 0.188 (0.062 to 0.344) | 0.562 (0.544 to 0.581) | 0.570 (0.539 to 0.598) | 0.138 (0.119 to 0.156) |
| Short answer | 0.000 (0.000 to 0.000) | 0.559 (0.544 to 0.575) | 0.590 (0.547 to 0.629) | 0.141 (0.125 to 0.156) |
| Direct action | 0.000 (0.000 to 0.000) | 0.537 (0.519 to 0.559) | 0.594 (0.504 to 0.688) | 0.163 (0.141 to 0.181) |

Expected reward integrates the verified outcomes under the known policy. Realized reward uses stratified draws from those outcomes. Its variation includes draw noise. This is a one-step simulator result. The comparison cannot establish sequential agent costs.

The projected half-width for 100 independent scenes is 0.025 and for 200 is 0.017. The pool has only 60 fresh scene IDs, so obtaining that precision would need more scenes or a design accounting for repeated scenes.
