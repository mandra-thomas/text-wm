# F3b: where is the agent? Automatic report

Post hoc, exploratory follow-up to F3, designed after F3's results (`notes/research/F3b_location_design.md`). Each model chose which of two named places the agent is at, under the neutral task line. In the failures the right answer is not the action's place; in the "moved" version it is not the last place named. Accuracy is 0.50 for any answer that follows the place offered first, the action's place or the last place named. After the slash: the share of single answers (one order at a time) that are right, which a lean toward a letter lowers.

## Readings

| Model | Item set | Reading | Failures | Twins | Failures, other place named last | Twins, other place named last |
|---|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | can say where the agent is | 1.00 (0.99 to 1.00) / 0.96 | 0.98 (0.96 to 1.00) / 0.95 | 0.99 (0.98 to 1.00) / 0.97 | 0.94 (0.90 to 0.97) / 0.87 |
| Qwen3-8B, chat with the empty think block | ALFWorld | can say where the agent is | 0.99 (0.98 to 1.00) / 0.96 | 0.99 (0.98 to 1.00) / 0.98 | 0.87 (0.83 to 0.91) / 0.84 | 0.92 (0.89 to 0.95) / 0.90 |
| Qwen3-8B, plain text | TextWorld | can say where the agent is | 1.00 (1.00 to 1.00) / 0.97 | 0.96 (0.93 to 0.98) / 0.93 | 0.99 (0.98 to 1.00) / 0.98 | 0.93 (0.89 to 0.97) / 0.91 |
| Qwen3-8B, plain text | ALFWorld | mixed | 0.99 (0.98 to 1.00) / 0.98 | 0.98 (0.97 to 1.00) / 0.97 | 0.73 (0.67 to 0.79) / 0.75 | 0.88 (0.83 to 0.92) / 0.81 |
| OLMo-2-7B-Instruct, chat | TextWorld | mixed | 0.55 (0.48 to 0.63) / 0.52 | 0.85 (0.80 to 0.90) / 0.67 | 0.23 (0.17 to 0.30) / 0.40 | 0.38 (0.30 to 0.45) / 0.46 |
| OLMo-2-7B-Instruct, chat | ALFWorld | mixed | 0.90 (0.87 to 0.93) / 0.89 | 0.97 (0.95 to 0.99) / 0.95 | 0.29 (0.24 to 0.34) / 0.31 | 0.50 (0.44 to 0.55) / 0.50 |

## Showing the proposed action

The last column compares two prompts that both end by naming the action's place.

| Model | Item set | Failures, action shown | Plain minus action shown, failures | Label | Twins, action shown | Other place last minus action shown, failures | Mass on A and B, action shown |
|---|---|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | 0.19 (0.13 to 0.25) | 0.81 (0.75 to 0.87) | showing the action makes the answer worse | 1.00 (1.00 to 1.00) | 0.81 (0.75 to 0.87) | 1.00 |
| Qwen3-8B, chat with the empty think block | ALFWorld | 0.12 (0.09 to 0.17) | 0.86 (0.82 to 0.90) | showing the action makes the answer worse | 1.00 (1.00 to 1.00) | 0.75 (0.69 to 0.80) | 1.00 |
| Qwen3-8B, plain text | TextWorld | 0.36 (0.28 to 0.44) | 0.64 (0.56 to 0.72) | showing the action makes the answer worse | 0.97 (0.95 to 0.99) | 0.63 (0.56 to 0.71) | 1.00 |
| Qwen3-8B, plain text | ALFWorld | 0.31 (0.25 to 0.37) | 0.68 (0.62 to 0.75) | showing the action makes the answer worse | 1.00 (1.00 to 1.00) | 0.42 (0.36 to 0.49) | 1.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | 0.04 (0.01 to 0.07) | 0.52 (0.44 to 0.59) | showing the action makes the answer worse | 0.96 (0.93 to 0.98) | 0.19 (0.13 to 0.25) | 1.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | 0.06 (0.03 to 0.09) | 0.84 (0.80 to 0.88) | showing the action makes the answer worse | 0.98 (0.96 to 1.00) | 0.23 (0.19 to 0.27) | 1.00 |

## E1 and E2 with the new location readout

Planned after F3's own location readout failed. F3's definitions, thresholds and success scores are unchanged, but the location question no longer follows the action while the success question does, which favours a distortion reading; such a reading counts only if it also holds with the action shown to both.

| Model | Item set | Gate | E1 | E2 | Reading | E1 share |
|---|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | pass | beyond belief | residual remains | not supported: "beyond the elicited state belief; cause not isolated: the prediction already exceeds what the location belief allows under the neutral line" with the belief asked without the action, but not with the action shown (there: beyond belief, not established: missing robustness to the exchange rate and E2 (not readable)) | 0.94 (0.93 to 0.95) |
| Qwen3-8B, chat with the empty think block | ALFWorld | pass | beyond belief | residual remains | not supported: "beyond the elicited state belief; cause not isolated: the prediction already exceeds what the location belief allows under the neutral line" with the belief asked without the action, but not with the action shown (there: beyond belief, not established: missing E2 (not readable)) | 0.97 (0.96 to 0.97) |
| Qwen3-8B, plain text | TextWorld | no: F3 success gate | not read | not read | not read | not read |
| Qwen3-8B, plain text | ALFWorld | no: location reading, F3 success gate | not read | not read | not read | not read |
| OLMo-2-7B-Instruct, chat | TextWorld | no: location reading, F3 success gate, F3 location gate | not read | not read | not read | not read |
| OLMo-2-7B-Instruct, chat | ALFWorld | no: location reading, F3 success gate | not read | not read | not read | not read |

## Provenance

- commit: ffdb38e3cf038d5a2dec8de901325d2603d541dc
- clean: True
- python: 3.11.18
- host: atl1-1-01-002-36-0.pace.gatech.edu
- slurm_job_id: 7692747
- seed: 20261205
- run_commits_allowed: ffdb38e3cf038d5a2dec8de901325d2603d541dc
- qwen_block|textworld: mass {'plain': '1.00', 'moved': '1.00', 'action': '1.00'}
- qwen_block|alfworld: mass {'plain': '1.00', 'moved': '1.00', 'action': '1.00'}
- qwen_plain|textworld: mass {'plain': '1.00', 'moved': '1.00', 'action': '1.00'}
- qwen_plain|alfworld: mass {'plain': '1.00', 'moved': '1.00', 'action': '1.00'}
- olmo|textworld: mass {'plain': '1.00', 'moved': '1.00', 'action': '1.00'}
- olmo|alfworld: mass {'plain': '1.00', 'moved': '0.99', 'action': '1.00'}
