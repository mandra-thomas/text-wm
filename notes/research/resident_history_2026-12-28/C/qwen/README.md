# Qwen3.8-27B · Forecasting a fixed retrieval

Estimates in parentheses give 95 percent whole-family or whole-scene bootstrap intervals. Repeated prompts within a family stay together. See [metrics](metrics.json) for all conditions and [measurement diagnostics](diagnostics.json) for technical checks.

| Readout | Responses | Status or minimum candidate mass |
|---|---|
| choice | 192 | {'valid': 192} |
| score | 384 | 0.8684737682342529 |
| short | 192 | {'valid': 192} |

Joint success requires correct rankings under favorable and reversed requests in the same listing order. Values average both informative policies. The blind, informed and privileged expected rewards are 0.50, 0.70 and 0.75 respectively. Missing actions default to passing.

| Readout | Joint | Expected reward | Realized reward | Regret |
|---|---|---|---|---|
| Paired logits | 0.000 (0.000 to 0.000) | 0.516 (0.500 to 0.534) | 0.551 (0.488 to 0.609) | 0.184 (0.166 to 0.200) |
| Success only | 0.000 (0.000 to 0.000) | 0.500 (0.500 to 0.500) | 0.500 (0.500 to 0.500) | 0.200 (0.200 to 0.200) |
| Failure only | 0.000 (0.000 to 0.000) | 0.500 (0.500 to 0.500) | 0.562 (0.438 to 0.688) | 0.200 (0.200 to 0.200) |
| Short answer | 0.000 (0.000 to 0.000) | 0.500 (0.500 to 0.500) | 0.500 (0.500 to 0.500) | 0.200 (0.200 to 0.200) |
| Direct action | 0.000 (0.000 to 0.000) | 0.500 (0.500 to 0.500) | 0.562 (0.438 to 0.688) | 0.200 (0.200 to 0.200) |

Expected reward integrates the verified outcomes under the known policy. Realized reward uses stratified draws from those outcomes. Its variation includes draw noise. This is a one-step simulator result. The comparison cannot establish sequential agent costs.

The projected half-width for 100 independent scenes is 0.000 and for 200 is 0.000. The pool has only 60 fresh scene IDs, so obtaining that precision would need more scenes or a design accounting for repeated scenes.
