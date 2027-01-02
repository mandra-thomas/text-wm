# Does listing order matter more when the name conflicts with the evidence?

Each question asks which card provides stronger evidence that an object is in a box. The statistically better code can be listed first or second. We measure its accuracy advantage when listed first, then subtract the same advantage under unrelated definitions. Positive values indicate extra dependence on listing order during conflict. Effects and paired 95% house intervals are in percentage points. The display difference subtracts one interaction from another and can exceed 100 points.

The [analysis plan](plan.md) and [predictions](predictions.csv) were frozen after acquisition began and before the analyst examined new outcomes. The original 16 houses informed the question. Earlier Qwen materials and four-house pilots are separate.

## Independent confirmation

The 32-house OLMo confirmation met the positive lower-bound criterion.

| Code-grouped condition | Better code first | Better code second | First minus second |
|---|---:|---:|---:|
| Bare | 119/128 | 128/128 | -7.0 [-11.7, -3.1] |
| Filler | 127/128 | 128/128 | -0.8 [-2.3, 0.0] |
| Unrelated | 508/512 | 426/512 | 16.0 [11.1, 21.1] |
| Agreement | 256/256 | 250/256 | 2.3 [0.8, 4.3] |
| Conflict | 236/256 | 53/256 | 71.5 [63.7, 78.9] |

With conflict, moving the better code from first to second lost 185 correct answers and gained 2. Both were correct in 51 pairs and both wrong in 18. Incomplete pairs numbered 0. The conflict-specific difference was 55.5 [45.7, 65.0] points. It was positive in 30 of 32 houses, zero in 0 and negative in 2. House estimates ranged from -12.5 to 100.0 points.

In the 7 houses with every bare, filler and unrelated choice correct, conflict accuracy was 54/56 versus 8/56. This performance-selected subset is secondary.

Verified samples follow. A 16-house result for Gemma or Qwen is interim. Mistral has 16 planned houses.

| Checkpoint | Houses | State grouping | Code grouping | Code minus state |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 32 | -13.1 [-19.3, -7.0] | 0.0 [0.0, 0.0] | 13.1 [7.0, 19.3] |
| Mistral Small 3.2 24B | 16 | 28.9 [17.6, 39.5] | 18.4 [3.5, 35.5] | -10.5 [-25.8, 6.2] |
| OLMo 3.1 32B | 32 | -29.3 [-37.1, -21.7] | 55.5 [45.7, 65.0] | 84.8 [69.9, 99.2] |
| Qwen3.8 27B | 32 | -29.3 [-36.7, -22.5] | 0.4 [-1.6, 2.7] | 29.7 [22.5, 37.5] |

### Independent predictions

Conflict columns are mean predicted probabilities of being correct, expressed as percentages. Choice accuracy is the percentage of hard predictions matching completed choices.

| OLMo, code grouped | Log loss | Brier | Choice accuracy | Conflict first | Conflict second | Predicted interaction |
|---|---:|---:|---:|---:|---:|---:|
| Evidence | 0.4496 | 0.1349 | 87.1 | 72.2 | 72.2 | 0.0 |
| Evidence, listing and letter | 0.4172 | 0.1265 | 87.1 | 82.8 | 61.5 | 0.0 |
| Shared additive | 0.3472 | 0.1077 | 85.7 | 40.5 | 11.5 | 4.2 |
| Shared with conflict term | 0.3439 | 0.1022 | 87.8 | 45.9 | 6.6 | 17.6 |
| Display-specific additive | 0.2451 | 0.0632 | 93.0 | 85.3 | 20.9 | 58.0 |
| Display-specific with conflict term | 0.2453 | 0.0634 | 93.0 | 89.7 | 15.8 | 70.5 |
| Transfer from state grouping | 0.7840 | 0.2378 | 66.3 | 5.9 | 0.9 | -34.0 |

Adding a conflict term to the display-specific model changed mean log loss by 0.0003 [-0.0048, 0.0052] nats per choice. Negative favors the additional term. Training without conflict predicted 94.4% and 83.8% conflict accuracy with the better code first and second. Observed rates were 92.2% and 20.7%.

## Retrospective comparison on 16 houses

| Checkpoint | Houses | State grouping | Code grouping | Code minus state |
|---|---:|---:|---:|---:|
| OLMo 3.1 32B | 16 | -41.8 [-52.7, -31.2] | 69.1 [59.0, 79.3] | 110.9 [93.8, 128.1] |
| Mistral Small 3.2 24B | 16 | 25.8 [10.2, 41.8] | 22.7 [10.2, 34.8] | -3.1 [-24.2, 18.8] |
| Gemma 4 31B | 16 | -12.5 [-17.6, -7.4] | 0.0 [0.0, 0.0] | 12.5 [7.4, 17.6] |
| Qwen3.8 27B | 16 | -32.0 [-40.2, -25.0] | 9.4 [3.1, 15.6] | 41.4 [32.0, 51.2] |

| Code-grouped condition | Better code first | Better code second | First minus second |
|---|---:|---:|---:|
| Bare | 61/64 | 64/64 | -4.7 [-12.5, 0.0] |
| Filler | 64/64 | 64/64 | 0.0 [0.0, 0.0] |
| Unrelated | 256/256 | 241/256 | 5.9 [2.0, 10.2] |
| Agreement | 128/128 | 128/128 | 0.0 [0.0, 0.0] |
| Conflict | 114/128 | 18/128 | 75.0 [66.4, 83.6] |

With conflict, moving the better code from first to second lost 96 correct answers and gained 0. Both were correct in 18 pairs and both wrong in 14. Incomplete pairs numbered 0. The conflict-specific difference was 69.1 [59.0, 79.3] points. It was positive in 16 of 16 houses, zero in 0 and negative in 0. House estimates ranged from 37.5 to 100.0 points.

In the 9 houses with every bare, filler and unrelated choice correct, conflict accuracy was 66/72 versus 6/72. This performance-selected subset is secondary.

The direction reversed for OLMo. Under state grouping, unrelated accuracy depended strongly on listing order while conflict accuracy was near the floor in either position. Under code grouping, unrelated accuracy was high in both positions and conflict accuracy depended strongly on position. The display change bundled grouping, wording, length and position.

The interaction was positive in all eight combinations of statistical direction, answer assignment and dictionary order, ranging from 56.2 to 87.5 points. Each code pair belongs to one house, so code-specific and house-specific differences cannot be separated. All 1,280 prompts had distinct token hashes and valid terminated answers. Eleven first-token X/Y ties favored X, including six conflicts. Even resolving every tie to minimize the interaction leaves 64.1 points. An exact convolution of the empirical house bootstrap gives the same 59.0–79.3 interval as the seeded simulation.

## Holding out one original house and code pair at a time

The fitted models predict the probability of choosing code A. Conflict columns average predicted probabilities of answering correctly, expressed as percentages. Choice accuracy measures agreement with actual choices. Smaller log loss and Brier scores indicate better predictions.

| OLMo, code grouped | Log loss | Brier | Choice accuracy | Conflict first | Conflict second | Predicted interaction |
|---|---:|---:|---:|---:|---:|---:|
| Evidence | 0.4331 | 0.1272 | 88.9 | 72.1 | 72.1 | 0.0 |
| Evidence, listing and letter | 0.4061 | 0.1211 | 88.9 | 82.7 | 61.5 | 0.0 |
| Shared additive | 0.3039 | 0.0910 | 89.0 | 40.5 | 11.5 | 4.2 |
| Shared with conflict term | 0.2969 | 0.0848 | 90.5 | 45.9 | 6.7 | 17.6 |
| Display-specific additive | 0.1472 | 0.0370 | 96.1 | 85.2 | 21.2 | 57.6 |
| Display-specific with conflict term | 0.1447 | 0.0361 | 96.1 | 89.8 | 15.9 | 70.4 |
| Transfer from state grouping | 0.7459 | 0.2312 | 66.4 | 6.0 | 0.9 | -33.8 |

Adding a conflict term to the display-specific model changed mean log loss by -0.0025 [-0.0091, 0.0041] nats per choice. Negative favors the additional term. Training without conflict predicted 94.4% and 84.1% conflict accuracy with the better code first and second. Observed rates were 89.1% and 14.1%.

Allowing the additive weights to vary by display captured much of the observed interaction. The explicit conflict term predicted its magnitude more closely. The paired loss interval includes zero. These development comparisons do not establish that the extra term is needed or that the model internally combines cues in this way.

## Four-house transfer pilots

The grouping pilot changes the order of labeled triples within common wording. The rate pilot breaks the shortcut of choosing the larger occupied count. The rows below summarize conflict-specific positional dependence. These are exploratory treatments on reused houses.

| Model | Study | Display | Interaction |
|---|---|---|---:|
| OLMo 3.1 32B | factor | State, generic | 10.2 [0.8, 20.3] |
| OLMo 3.1 32B | factor | State, explicit | 12.5 [-7.8, 40.6] |
| OLMo 3.1 32B | factor | Code, generic | 16.4 [-1.6, 34.4] |
| OLMo 3.1 32B | factor | Code, explicit | 21.1 [-4.7, 46.9] |
| Gemma 4 31B | shortcut right | state | 3.9 [-4.7, 12.5] |
| Gemma 4 31B | shortcut right | code | 0.0 [0.0, 0.0] |
| Gemma 4 31B | shortcut wrong | state | 12.5 [-10.2, 34.4] |
| Gemma 4 31B | shortcut wrong | code | 7.8 [3.1, 12.5] |
| Gemma 4 31B | symmetric | state | -4.7 [-18.8, 7.8] |
| Gemma 4 31B | symmetric | code | 0.0 [0.0, 0.0] |
| OLMo 3.1 32B | shortcut right | state | -48.4 [-78.1, -18.8] |
| OLMo 3.1 32B | shortcut right | code | 38.3 [9.4, 62.5] |
| OLMo 3.1 32B | shortcut wrong | state | -43.0 [-70.3, -12.5] |
| OLMo 3.1 32B | shortcut wrong | code | -28.9 [-39.1, -14.1] |
| OLMo 3.1 32B | symmetric | state | -53.1 [-75.0, -34.4] |
| OLMo 3.1 32B | symmetric | code | 45.3 [26.6, 65.6] |

## Reproduction

See [methods](methods.md), [position counts and transitions](positions.csv), [interactions](interaction.csv), [display differences](display.csv), [individual houses](houses.csv), [counterbalancing](strata.csv), [tie sensitivity](ties.csv), [predictions and heuristics](prediction_scores.csv), [paired loss differences](loss_differences.csv) and [house predictions](house_predictions.csv). The tables include other available questions and formats separately.
