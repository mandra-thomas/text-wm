# Matched first-token ranking and generated forecasts on Qwen3.8-27B

The 48 houses share state descriptions, actions and actual assigned instructions across the two measurements. The likelihood score combines Yes versus No log odds for separate success and failure questions. A generated forecast answers whether success is more likely than failure. Correct ranking requires ordering the cue scores in the direction implied by the rule. Correct generated forecasts require both binary answers for the same house and rule. Under both rules, all four answers must be correct.

| Rule | Generation | Correct ranking | Both measurements correct | Wrong ranking with correct forecasts | Tied ranking with correct forecasts |
|---|---|---:|---:|---:|---:|
| favorable | immediate | 48 | 45 | 0 | 0 |
| favorable | deliberative | 48 | 48 | 0 | 0 |
| reversed | immediate | 0 | 0 | 43 | 0 |
| reversed | deliberative | 0 | 0 | 47 | 0 |
| both | immediate | 0 | 0 | 41 | 0 |
| both | deliberative | 0 | 0 | 47 | 0 |

Under random assignment the mean target advantage was 0.5143 nats. Equal rates imply a normative gap of zero. Only first-token scores were collected under this rule.

The immediate configuration generated 407,137 tokens in total and the deliberative configuration generated 143,512 across 192 answers each. The native chat templates change, and a configuration with deliberation disabled can still generate long answers.

The table uses the published blinded reading. The metrics include strict-format results, polarity-specific rankings and pointwise paired family intervals conditional on the eight verbs. A wrong rank requires a strict inversion. A tie is shown separately unless another required rule is strictly wrong. The different questions and output requirements limit causal interpretation.
