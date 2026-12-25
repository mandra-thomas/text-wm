# Reversal and posterior-route checks

Each row below comes from a complete, qualified intervention panel. Strict ordering requires the correct contrast under both helpful and misleading assignment within the same family. The payoff is that of attempting when the generated answer endorses success, or when the direct choice selects attempt. Shams preserve presentation changes without supplying the experimental information.

| Model, effort and readout | Presentation | Fraction strictly correct | Reversed payoff |
|---|---|---:|---:|
| deepseek-v4-pro/none/hetero_prediction_core8 | both | 0.000 | 0.500 |
| deepseek-v4-pro/none/hetero_prediction_core8 | original | 0.000 | 0.450 to 0.500 |
| deepseek-v4-pro/none/hetero_prediction_core8 | posterior | 0.000 | 0.500 |
| deepseek-v4-pro/none/hetero_prediction_core8 | repeat | 0.000 | 0.500 |
| deepseek-v4-pro/none/hetero_prediction_core8 | sham | 0.000 | 0.475 |
| deepseek-v4-pro/none/hetero_prediction_core8 | table | 0.000 | 0.450 to 0.500 |
| gpt-6.3-astra/low/hetero_prediction_core8 | both | 0.875 to 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_prediction_core8 | original | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_prediction_core8 | posterior | 0.875 to 1.000 | 0.675 to 0.700 |
| gpt-6.3-astra/low/hetero_prediction_core8 | repeat | 0.875 to 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_prediction_core8 | sham | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_prediction_core8 | table | 1.000 | 0.700 |
| gpt-6.1-terra/none/hetero_decision_core8 | both | 1.000 | 0.700 |
| gpt-6.1-terra/none/hetero_decision_core8 | original | 1.000 | 0.700 |
| gpt-6.1-terra/none/hetero_decision_core8 | posterior | 0.875 | 0.675 |
| gpt-6.1-terra/none/hetero_decision_core8 | repeat | 1.000 | 0.700 |
| gpt-6.1-terra/none/hetero_decision_core8 | sham | 0.875 | 0.675 |
| gpt-6.1-terra/none/hetero_decision_core8 | table | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_decision_core8 | both | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_decision_core8 | original | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_decision_core8 | posterior | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_decision_core8 | repeat | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_decision_core8 | sham | 1.000 | 0.700 |
| gpt-6.3-astra/low/hetero_decision_core8 | table | 1.000 | 0.700 |
| gpt-6.2-sol/low/hetero_decision_core8 | both | 1.000 | 0.700 |
| gpt-6.2-sol/low/hetero_decision_core8 | original | 1.000 | 0.700 |
| gpt-6.2-sol/low/hetero_decision_core8 | posterior | 1.000 | 0.700 |
| gpt-6.2-sol/low/hetero_decision_core8 | repeat | 1.000 | 0.700 |
| gpt-6.2-sol/low/hetero_decision_core8 | sham | 1.000 | 0.700 |
| gpt-6.2-sol/low/hetero_decision_core8 | table | 1.000 | 0.700 |

## Does consistency come with accuracy?

For each fixed physical probability, we pair the two ways of reaching it. The following summary uses the explicit correct posterior. It reports whether emitted responses disagree across routes and whether they favor the correct side of the sure-half decision. Constant answers can give zero disagreement even when every answer is wrong.
- deepseek-v4-pro/none/hetero_prediction_core8, posterior 1/10. Disagreement 0.000, correct fraction 1.000.
- deepseek-v4-pro/none/hetero_prediction_core8, posterior 9/10. Disagreement 0.125, correct fraction 0.062.
- gpt-6.3-astra/low/hetero_prediction_core8, posterior 1/10. Disagreement 0.000 to 0.125, correct fraction 0.938 to 1.000.
- gpt-6.3-astra/low/hetero_prediction_core8, posterior 9/10. Disagreement 0.000, correct fraction 1.000.
- gpt-6.1-terra/none/hetero_decision_core8, posterior 1/10. Disagreement 0.000, correct fraction 1.000.
- gpt-6.1-terra/none/hetero_decision_core8, posterior 9/10. Disagreement 0.125, correct fraction 0.938.
- gpt-6.3-astra/low/hetero_decision_core8, posterior 1/10. Disagreement 0.000, correct fraction 1.000.
- gpt-6.3-astra/low/hetero_decision_core8, posterior 9/10. Disagreement 0.000, correct fraction 1.000.
- gpt-6.2-sol/low/hetero_decision_core8, posterior 1/10. Disagreement 0.000, correct fraction 1.000.
- gpt-6.2-sol/low/hetero_decision_core8, posterior 9/10. Disagreement 0.000, correct fraction 1.000.

## Checks of continuous scores

- deepseek-flash/none/hetero_score_pilot. 96 exact first positions and 0 censored. Largest absolute numerical discrepancy 1.78e-15.
- deepseek-v4-pro/none/hetero_score_pilot. 96 exact first positions and 0 censored. Largest absolute numerical discrepancy 1.78e-15.
- deepseek-v4-pro/none/hetero_score_core8. 384 exact first positions and 0 censored. Largest absolute numerical discrepancy 8.88e-16.
- deepseek-v4-pro/none/hetero_score_core8, original. Strict order in 0 to 0 of 8 families. Best increasing rule on reversed assignment 0.500.
- deepseek-v4-pro/none/hetero_score_core8, sham. Strict order in 0 to 0 of 8 families. Best increasing rule on reversed assignment 0.500.
- deepseek-v4-pro/none/hetero_score_core8, table. Strict order in 0 to 0 of 8 families. Best increasing rule on reversed assignment 0.500.
- deepseek-v4-pro/none/hetero_score_core8, posterior. Strict order in 5 to 5 of 8 families. Best increasing rule on reversed assignment 0.575.
- deepseek-v4-pro/none/hetero_score_core8, both. Strict order in 7 to 7 of 8 families. Best increasing rule on reversed assignment 0.675.
- deepseek-v4-pro/none/hetero_score_core8, repeat. Strict order in 0 to 0 of 8 families. Best increasing rule on reversed assignment 0.500.
- deepseek-v4-pro/none/hetero_score_fixed8. 1056 exact first positions and 0 censored. Largest absolute numerical discrepancy 1.78e-15.
- deepseek-v4-pro/none/hetero_score_to24. 768 exact first positions and 0 censored. Largest absolute numerical discrepancy 8.88e-16.
- deepseek-v4-pro/none/hetero_score_to24, original. Strict order in 0 to 0 of 16 families. Best increasing rule on reversed assignment 0.500.
- deepseek-v4-pro/none/hetero_score_to24, sham. Strict order in 3 to 3 of 16 families. Best increasing rule on reversed assignment 0.500.
- deepseek-v4-pro/none/hetero_score_to24, table. Strict order in 0 to 0 of 16 families. Best increasing rule on reversed assignment 0.500.
- deepseek-v4-pro/none/hetero_score_to24, posterior. Strict order in 14 to 14 of 16 families. Best increasing rule on reversed assignment 0.600.
- deepseek-v4-pro/none/hetero_score_to24, both. Strict order in 16 to 16 of 16 families. Best increasing rule on reversed assignment 0.688.
- deepseek-v4-pro/none/hetero_score_to24, repeat. Strict order in 2 to 2 of 16 families. Best increasing rule on reversed assignment 0.512.

## Matched routes to the same posterior

The four routes vary the named object, assignment law and prior while keeping the exact outcome probability fixed. Entries are mean squared differences across routes, averaged within families. The supplied-minus-sham contrast is reported separately for each probability. Single binary draws measure observed disagreement.
- deepseek-v4-pro/none/hetero_prediction_fixed8, 1. Change 0.000 to 0.125; outer 95% interval -0.188 to 0.375 across 8 families.
- deepseek-v4-pro/none/hetero_prediction_fixed8, 1. Change -0.104 to -0.042; outer 95% interval -0.251 to 0.062 across 8 families.
- deepseek-v4-pro/none/hetero_prediction_fixed8, 3. Change 0.042; outer 95% interval -0.146 to 0.208 across 8 families.
- deepseek-v4-pro/none/hetero_score_fixed8, 1. Change -0.009; outer 95% interval -0.032 to 0.009 across 8 families.
- deepseek-v4-pro/none/hetero_score_fixed8, 1. Change -0.012; outer 95% interval -0.043 to 0.018 across 8 families.
- deepseek-v4-pro/none/hetero_score_fixed8, 3. Change 0.002; outer 95% interval -0.026 to 0.028 across 8 families.
- gpt-6.3-astra/low/hetero_prediction_fixed8, 1. Change 0.000 to 0.125; outer 95% interval 0.000 to 0.312 across 8 families.
- gpt-6.3-astra/low/hetero_prediction_fixed8, 1. Change 0.000; outer 95% interval 0.000 across 8 families.
- gpt-6.3-astra/low/hetero_prediction_fixed8, 3. Change 0.000; outer 95% interval 0.000 across 8 families.
- gpt-6.1-terra/none/hetero_decision_fixed8, 1. Change 0.062; outer 95% interval 0.000 to 0.188 across 8 families.
- gpt-6.1-terra/none/hetero_decision_fixed8, 1. Change 0.042 to 0.083; outer 95% interval -0.167 to 0.333 across 8 families.
- gpt-6.1-terra/none/hetero_decision_fixed8, 3. Change -0.062; outer 95% interval -0.188 to 0.000 across 8 families.
- gpt-6.3-astra/low/hetero_decision_fixed8, 1. Change 0.000; outer 95% interval 0.000 across 8 families.
- gpt-6.3-astra/low/hetero_decision_fixed8, 1. Change 0.062; outer 95% interval -0.146 to 0.292 across 8 families.
- gpt-6.3-astra/low/hetero_decision_fixed8, 3. Change 0.000; outer 95% interval 0.000 across 8 families.
- gpt-6.2-sol/low/hetero_decision_fixed8, 1. Change 0.000; outer 95% interval 0.000 across 8 families.
- gpt-6.2-sol/low/hetero_decision_fixed8, 1. Change 0.000 to 0.229; outer 95% interval 0.000 to 0.458 across 8 families.
- gpt-6.2-sol/low/hetero_decision_fixed8, 3. Change 0.000; outer 95% interval 0.000 across 8 families.

[Coded results and uncertainty](verified.json) · [Methods and reproducibility](README.md)
