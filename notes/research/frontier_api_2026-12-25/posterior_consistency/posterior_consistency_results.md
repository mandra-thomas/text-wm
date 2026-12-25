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

## Checks of continuous scores

- deepseek-flash/none/hetero_score_pilot. 96 exact first positions and 0 censored. Largest absolute numerical discrepancy 1.78e-15.
- deepseek-v4-pro/none/hetero_score_pilot. 96 exact first positions and 0 censored. Largest absolute numerical discrepancy 1.78e-15.

## Matched routes to the same posterior

The four routes vary the named object, assignment law and prior while keeping the exact outcome probability fixed. Entries are mean squared differences across routes, averaged within families. The supplied-minus-sham contrast is reported separately for each probability. Single binary draws measure observed disagreement.

No complete fixed-posterior panel yet.

[Coded results and uncertainty](verified.json) · [Methods and reproducibility](README.md)
