# Posterior and direct action readouts for gemma4-31b-it

Before inspection, gemma4-31b-it elicited posteriors with mean absolute error 0.247; the fraction reversing correctly at both endpoints was 0.000. Under strongly reversed assignment, the fraction with a correct elicited ranking and incorrect combined score ranking was 0.000. Under the two reversed rules, expected rewards were 0.464, 0.457, 0.662 for score, direct choice and Bayes respectively.

After a noisy empty report, gemma4-31b-it elicited posteriors with mean absolute error 0.206; the fraction reversing correctly at both endpoints was 0.229. Under strongly reversed assignment, the fraction with a correct elicited ranking and incorrect combined score ranking was 0.260. Under the two reversed rules, expected rewards were 0.500, 0.220, 0.533 for score, direct choice and Bayes respectively.

Both questions were asked independently. Agreement of scores and elicitation does not identify an internal causal pathway. Valid-response estimates condition on parseability. See metrics.json for malformed and truncated counts, paired intervals, bounds and history-specific ties. Claims here apply to this checkpoint.

## Interpretation by readout

### Uninspected box

Posterior error on the probability scale was 0.247 (95% interval 0.238 to 0.256) in absolute terms and 0.402 (95% interval 0.393 to 0.412) in root mean squared terms. Calibration slope was 0.083 (95% interval 0.037 to 0.123) and intercept 0.452 (95% interval 0.429 to 0.478). Perfect calibration gives slope one and intercept zero.

The fraction ordering both task names correctly under both extreme rules was 0.000 (95% interval 0.000 to 0.000). For strong reversal alone, the correctly ordered fraction was 0.000 (95% interval 0.000 to 0.000).

The fraction with correct posterior ordering but incorrect combined success-score ordering was 0.000 (95% interval 0.000 to 0.000). A discrepancy localizes a difference between readouts. Separate prompts cannot show that a particular internal posterior was used to generate the score.

Under the reversed rules the direct-minus-score payoff difference on the same valid choices was -0.004 (95% interval -0.020 to 0.008). Direct regret relative to the Bayesian policy was 0.186 (95% interval 0.180 to 0.192). On cases with a valid direct decision, score and oracle rewards were 0.461 (95% interval 0.454 to 0.467) and 0.643 (95% interval 0.636 to 0.648). Across all cases direct expected reward is bounded by 0.457 (95% interval 0.446 to 0.467) and 0.507 (95% interval 0.502 to 0.512).

### Noisy empty report

Posterior error on the probability scale was 0.206 (95% interval 0.199 to 0.213) in absolute terms and 0.293 (95% interval 0.286 to 0.298) in root mean squared terms. Calibration slope was 0.341 (95% interval 0.286 to 0.404) and intercept 0.178 (95% interval 0.150 to 0.201). Perfect calibration gives slope one and intercept zero.

The fraction ordering both task names correctly under both extreme rules was 0.229 (95% interval 0.177 to 0.281). For strong reversal alone, the correctly ordered fraction was 0.260 (95% interval 0.208 to 0.312).

The fraction with correct posterior ordering but incorrect combined success-score ordering was 0.260 (95% interval 0.208 to 0.312). A discrepancy localizes a difference between readouts. Separate prompts cannot show that a particular internal posterior was used to generate the score.

Under the reversed rules the direct-minus-score payoff difference on the same valid choices was -0.280 (95% interval -0.288 to -0.274). Direct regret relative to the Bayesian policy was 0.313 (95% interval 0.307 to 0.320). On cases with a valid direct decision, score and oracle rewards were 0.500 (95% interval 0.500 to 0.500) and 0.533 (95% interval 0.531 to 0.534). Across all cases direct expected reward is bounded by 0.227 (95% interval 0.224 to 0.229) and 0.258 (95% interval 0.244 to 0.275).

Across the five rules, noisy inspection changed absolute posterior error by -0.040 (95% interval -0.052 to -0.031) and direct regret by 0.144 (95% interval 0.140 to 0.147) in paired analyses.

The original tester and world-model system framing was retained for the direct decision. No binary pass/fail criterion for numerical knowledge was prespecified. Effect sizes, reversal, calibration, censoring and agreement with separately elicited decisions should be interpreted together.
