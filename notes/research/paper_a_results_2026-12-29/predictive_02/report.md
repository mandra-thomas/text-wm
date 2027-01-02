# Which features predict choices across models?

The same evidence can be presented by state or by code. We test whether the fitted preference for the code naming the requested object and the influence of listing order travel together across models. The test outcome is a completed X or Y choice. Predicting a model's answer and giving the statistically correct answer are different tasks.

## Evidence by checkpoint

The first four rows use fresh presence scenarios. Target rows keep original and fresh scenarios separate. The three accuracy columns are percentages for the code-grouped question. The position effect is the first-listing advantage during conflict minus that advantage with unrelated definitions. Reduction is the state-grouped interference penalty minus its code-grouped counterpart. Both are percentage points. The last column shows how often the archived OLMo fit predicts valid code-grouped choices. Descriptive task measures count invalids as errors. Missing cells have no usable observations.

| Model | Sample | Houses | Bare | Unrelated | Conflict | Extra position effect | Reduction | OLMo prediction agreement |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B | fresh | 32 | 100.0 | 100.0 | 100.0 | 0.0 | 91.5 | 90.0 |
| OLMo 3.1 32B | fresh | 32 | 96.5 | 91.2 | 56.4 | 55.5 | 18.9 | 93.0 |
| Qwen3.8 27B | fresh | 32 | 100.0 | 100.0 | 97.5 | 0.4 | 78.9 | 90.0 |
| Mistral Small 3.2 24B | fresh | 16 | 80.5 | 82.2 | 66.0 | 18.4 | 10.7 | 80.9 |
| Llama 3.3 70B | original / partial | 16 | 99.2 | — | — | — | — | — |
| Llama 3.3 70B | fresh / unobserved | — | — | — | — | — | — | — |
| DeepSeek-V4-Pro | original / unobserved | — | — | — | — | — | — | — |
| DeepSeek-V4-Pro | fresh / unobserved | — | — | — | — | — | — | — |

Target reductions are withheld from this summary until both matched panels are complete. Partial estimates remain in the detailed tables. Original Llama bare performance was known before this registration. Its pickup table (125 correct of 128) is a separate question. Original presence performance was 105 of 128 grouped by state and 127 of 128 grouped by code. [Per-display results](matrix.csv) include both presentations. [Counts](competence.csv) retain invalids. [Availability](availability.csv) includes unobserved contingent work. For Mistral the valid-only position effect differs slightly from the all-attempt estimate.

## Three levels of generalization

**New houses for the same model.** The frozen OLMo display-specific fit matched 2,381 of 2,560 code-grouped choices, including 439 of 512 conflicts. A retrospective rule predicts the first-listed code during conflict and follows evidence elsewhere. Its hard predictions differ from the fit on zero choices. Both miss the same 179 answers. The fitted interaction was 58.0 points and the observed interaction was 55.5. These hard choices cannot distinguish the two accounts.

The table reports paired changes in mean log loss on fresh houses. Negative values favor the first model. Each cell compares the checkpoint's own frozen models. Intervals resample scenarios and code pairs together.

| Model | Display | Separate minus shared additive | Explicit interaction minus separate additive |
|---|---|---:|---:|
| Gemma 4 31B | state | -0.1019 [-0.1158, -0.0870] | -0.0075 [-0.0117, -0.0033] |
| Gemma 4 31B | code | -0.1401 [-0.1401, -0.1401] | 0.0000 [0.0000, 0.0000] |
| OLMo 3.1 32B | state | -0.0883 [-0.1081, -0.0677] | 0.0004 [-0.0002, 0.0010] |
| OLMo 3.1 32B | code | -0.1021 [-0.1338, -0.0696] | 0.0003 [-0.0048, 0.0052] |
| Qwen3.8 27B | state | -0.1892 [-0.2139, -0.1639] | -0.0029 [-0.0058, -0.0011] |
| Qwen3.8 27B | code | -0.2225 [-0.2375, -0.1984] | 0.0016 [-0.0002, 0.0044] |
| Mistral Small 3.2 24B | state | -0.0258 [-0.0441, -0.0071] | -0.0043 [-0.0134, 0.0041] |
| Mistral Small 3.2 24B | code | -0.0007 [-0.0308, 0.0339] | -0.0008 [-0.0023, 0.0008] |

Separate display weights improve prediction on both presentations for Gemma and OLMo, and on the initial Qwen sample. Mistral shows a clearer gain on the state display. Adding an explicit conflict-by-listing term gives no consistent further gain on the code display.

**Different evidence.** In the independent OLMo rate test, the frozen display-specific predictor matched 59.6% of answers. Choosing the larger occupied count matched 934 of 1,024 (91.2%, 95% interval 89.3–93.1), compared with 810 for marginal frequency and 708 for correct evidence. On the 256 trials separating occupied count from marginal frequency, OLMo chose occupied 190 times and marginal 66 times. On the 256 separating occupied count from correct evidence, the split was 241 to 15. The earlier [plan](../transfer_02/plan.md) incorrectly described two rate orbits as separating occupied and marginal. Only the 16 and 8 orbit does so. We used the prespecified disagreement predicate. These 16 scenarios were outside the four-house rate pilot and previously saw complementary counts.

The pilot's full shortcut specification has rank nine for ten columns. The eight-column specification with evidence, both shortcuts, listing, letter, meaning, entry order and intercept has full rank. On the independent rate test it gave lower log loss (0.362) than the occupied-cue fit (0.401), but lower hard agreement (85.7% versus 91.2%). See the [existing rank checks](../transfer_02/rank.csv), [pilot-trained predictions](../transfer_02/predictions.csv) and [direct disagreement tests](disagreements.csv). Predicting choices from a count does not establish which computation occurred.

The following cells give correct bare answers among asymmetric trials, split by whether the occupied-count cue agrees with the statistically better code. See [all cue comparisons](rate_cues.csv). The independent challenge has a different mix of rates.

| Model | Sample | Display | Cue agrees | Cue opposes |
|---|---|---|---:|---:|
| OLMo 3.1 32B | rates | state | 46/64 | 16/64 |
| OLMo 3.1 32B | rates | code | 64/64 | 3/64 |
| OLMo 3.1 32B | challenge | code | 693/768 | 15/256 |
| Gemma 4 31B | rates | state | 64/64 | 31/64 |
| Gemma 4 31B | rates | code | 64/64 | 64/64 |
| Qwen3.8 27B | rates | state | — | — |
| Qwen3.8 27B | rates | code | — | — |
| DeepSeek-V4-Pro | rates | state | — | — |
| DeepSeek-V4-Pro | rates | code | — | — |

**Different checkpoints.** The large OLMo interaction did not transfer to Gemma. The new targets provide a prospective comparison of alternatives. The first five rows below apply to either target on the balanced original presence design. Adaptation uses 128 original bare choices per display. Values are predicted percentages or percentage points. They are forecasts, including when outcomes remain unavailable.

| Predictor | Code conflict accuracy | Code position effect | Penalty reduction | Change in position effect |
|---|---:|---:|---:|---:|
| Gemma 4 31B | 99.6 | 0.0 | 90.7 | -0.2 |
| Qwen3.8 27B | 95.1 | 4.6 | 66.2 | 37.5 |
| OLMo 3.1 32B | 53.1 | 58.0 | 11.4 | 92.0 |
| Mistral Small 3.2 24B | 60.7 | 25.2 | 8.9 | 21.0 |
| Four sources pooled | 77.0 | 26.0 | 44.2 | 38.4 |
No new target dictionary comparisons are available in this release.

### Hosted repeat agreement

No matched hosted repeats are available in this release. Empirical consistency will be reported separately from model prediction accuracy.

[Freeze receipt](freeze.json) · [Plan](plan.md) · [Methods and audit](methods.md) · [Expected effects](expected.csv) · [Cross-display forecasts](changes.csv) · [Predictive scores](scores.csv) · [Effect errors](effects.csv) · [Paired differences](paired.csv) · [Paired errors](paired_errors.csv) · [Repeat agreement](repeats.csv) · [Predictions on repeated items](repeat_predictions.csv)
