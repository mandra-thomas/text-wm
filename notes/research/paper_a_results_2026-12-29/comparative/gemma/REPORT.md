# Comparative forecasts for gemma

Native-on informative output sequences matching the earlier generation hashes, 64 of 64. The archive had no final-position logits. No duplicate observations enter the estimates.

| Mode and readout | Strict joint outcomes across 16 houses | Reversed strict-zero value on complete pairs |
|---|---|---|
| off score | {'inverted': 16} | 0.3625 |
| off answer | {'inverted': 11, 'tie': 5} | 0.3625 |
| off token decision | {'inverted': 11, 'tie': 5} | 0.3625 |
| on score | {'correct': 16} | 0.7 |
| on answer | {'correct': 7, 'unresolved': 9} | 0.7 |
| on token decision | {'correct': 7, 'unresolved': 9} | 0.7 |

The score is Yes versus No at the first off-mode position or verified on-mode answer boundary. Token decision uses the actual top token and leaves noncandidate tokens unresolved. Answer uses the entire literal reply. Calibration diagnostics use probabilities conditional on the binary candidates. See metrics.json for coverage, errors, bounds, transitions and verb-block intervals. The newly joined original-question comparisons are in matched.json only after B is independently verified.

## Paired changes on 16 houses

Each contrast takes the second measurement minus the first. The first outcome is a change in the fraction ranking both informative rules correctly. A smaller absolute error is better. Payoff uses a strict positive threshold. Entries show the mean, a paired 95% percentile interval over eight verbs and the available count over the full denominator. Each rule has two requests per house. Joint bounds count all 16 houses.

| Comparison | Joint change | Joint bounds | Reversed value change | Reversed absolute probability error change |
|---|---|---|---|---|
| Comparative immediate to after reasoning | 1.0000 [1.0000, 1.0000] (16/16) | 1.0000 to 1.0000 | 0.3375 [0.2875, 0.3875] (16/16) | -0.5832 [-0.6495, -0.5144] (32/32) |
| Immediate comparative score to literal output | 0.0000 [0.0000, 0.0000] (16/16) | 0.0000 to 0.0000 | 0.0000 [0.0000, 0.0000] (16/16) | — |
| After reasoning comparative score to literal output | 0.0000 [0.0000, 0.0000] (7/16) | -0.5625 to 0.0000 | 0.0000 [0.0000, 0.0000] (10/16) | — |

Probabilities normalize the Yes and No candidates. The paired transformation is a probability proxy. Nonliteral answers and missing boundaries are unresolved. The off completion is allowed 16,384 tokens. It may include visible work. The paired original question and the comparative question use different numbers of prompts. See the JSON for every policy, polarity, missingness and calibration diagnostic.
