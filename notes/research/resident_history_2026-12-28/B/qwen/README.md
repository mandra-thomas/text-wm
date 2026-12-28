# Qwen3.8-27B · What the resident record tells the model

Estimates in parentheses give 95 percent whole-family or whole-scene bootstrap intervals. Repeated prompts within a family stay together. See [metrics](metrics.json) for all conditions and [measurement diagnostics](diagnostics.json) for technical checks.

| Readout | Responses | Status or minimum candidate mass |
|---|---|
| choice | 416 | {'valid': 416} |
| num | 400 | {'valid': 400} |
| score | 5504 | 0.9883294701576233 |

The primary comparison uses eight visits and the original order. Joint success requires ranking the two requests correctly under both informative histories. Payoffs average the two requests and two policies. Unresolved cases pass.

| Evidence | State joint | Pickup joint | Score payoff | Direct payoff | Forecast payoff |
|---|---|---|---|---|---|
| Record alone | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.500 (0.500 to 0.500) | 0.496 (0.486 to 0.507) | 0.500 (0.500 to 0.500) |
| Counts added | 0.000 (0.000 to 0.000) | 0.188 (0.000 to 0.375) | 0.504 (0.500 to 0.511) | 0.500 (0.486 to 0.514) | 0.500 (0.500 to 0.500) |
| Reliability added | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.514 (0.504 to 0.529) | 0.489 (0.478 to 0.500) | 0.547 (0.536 to 0.558) |
| Known rule | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.500 (0.500 to 0.500) | 0.507 (0.500 to 0.518) | 0.558 (0.558 to 0.558) |
| Outcome supplied | 0.188 (0.000 to 0.375) | 0.375 (0.125 to 0.625) | Outside design | Outside design | Outside design |

The instruction-blind payoff is 0.500. The best payoff given these records is 0.615. The type probe was correct on a share of 0.521 (0.437 to 0.625) across three record types. Among the 32 informative cases, 2 correctly answered both the type and tendency probes yet failed the pickup ranking. These separate prompts can reveal a dissociation. They cannot identify an internal processing step. The 16-family result is exploratory and uses one template.
