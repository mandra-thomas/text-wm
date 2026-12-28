# Gemma-4-31B-it · Deliberation on four matched scenes

Estimates in parentheses give 95 percent whole-family or whole-scene bootstrap intervals. Repeated prompts within a family stay together. See [metrics](metrics.json) for all conditions and [measurement diagnostics](diagnostics.json) for technical checks.

| Readout | Responses | Status or minimum candidate mass |
|---|---|
| deliberate | 48 | {'valid': 48} |

Joint success requires correct rankings under favorable and reversed requests in the same listing order. Values average both informative policies. The blind, informed and privileged expected rewards are 0.50, 0.70 and 0.75 respectively. Missing actions default to passing.

| Readout | Joint | Expected reward | Realized reward | Regret |
|---|---|---|---|---|
| Native reasoning | 0.875 (0.625 to 1.000) | 0.688 (0.663 to 0.700) | 0.734 (0.703 to 0.750) | 0.013 (0.000 to 0.038) |

Expected reward integrates the verified outcomes under the known policy. Realized reward uses stratified draws from those outcomes. Its variation includes draw noise. This is a one-step simulator result. The comparison cannot establish sequential agent costs.

Only four scenes enter this descriptive comparison. Repeated views do not supply independent replications.

On identical informative requests, deliberation minus the short answer changed expected reward by 0.138 (0.100 to 0.175) and decision accuracy by 0.344 (0.250 to 0.438).
