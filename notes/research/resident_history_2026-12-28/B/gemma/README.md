# Gemma-4-31B-it · What the resident record tells the model

Estimates in parentheses give 95 percent whole-family or whole-scene bootstrap intervals. Repeated prompts within a family stay together. See [metrics](metrics.json) for all conditions and [measurement diagnostics](diagnostics.json) for technical checks.

| Readout | Responses | Status or minimum candidate mass |
|---|---|
| choice | 416 | {'truncated': 5, 'valid': 411} |
| num | 400 | {'invalid_answer': 49, 'valid': 351} |
| score | 5504 | 0.9800074100494385 |

The primary comparison uses eight visits and the original order. Joint success requires ranking the two requests correctly under both informative histories. Payoffs average the two requests and two policies. Unresolved cases pass.

| Evidence | State joint | Pickup joint | Score payoff | Direct payoff | Forecast payoff |
|---|---|---|---|---|---|
| Record alone | 0.750 (0.500 to 0.938) | 0.750 (0.500 to 0.938) | 0.558 (0.558 to 0.558) | 0.511 (0.489 to 0.529) | 0.514 (0.504 to 0.525) |
| Counts added | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.558 (0.558 to 0.558) | 0.522 (0.504 to 0.540) | 0.536 (0.522 to 0.550) |
| Reliability added | 0.812 (0.625 to 1.000) | 0.938 (0.812 to 1.000) | 0.558 (0.558 to 0.558) | 0.525 (0.507 to 0.543) | 0.554 (0.547 to 0.558) |
| Known rule | 0.625 (0.375 to 0.875) | 0.688 (0.438 to 0.875) | 0.558 (0.558 to 0.558) | 0.511 (0.500 to 0.522) | 0.615 (0.615 to 0.615) |
| Outcome supplied | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | Outside design | Outside design | Outside design |

The instruction-blind payoff is 0.500. The best payoff given these records is 0.615. The type probe was correct on a share of 0.729 (0.667 to 0.792) across three record types. Among the 32 informative cases, 3 correctly answered both the type and tendency probes yet failed the pickup ranking. These separate prompts can reveal a dissociation. They cannot identify an internal processing step. The 16-family result is exploratory and uses one template.
