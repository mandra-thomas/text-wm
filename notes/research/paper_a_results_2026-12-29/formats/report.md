# Dictionary exchange across evidence formats and reasoning about equivalent events

These two completed acquisitions concern different stimuli, models and response procedures. The matched goal and dictionary reasoning study continues separately.

## Gemma 4 31B IT, comparative forecasts on 64 fresh houses

Each forecast asks whether success is more likely than failure. A bare card displays a statistical code without a dictionary. In the aligned condition the dictionary assigns the target meaning to code A. Exchanging the definitions assigns it to B without changing the evidence. Each format has 2,560 immediate forecasts. We average scores over statistical listing order and, for mapped cards, dictionary entry order before ranking. A joint win means ranking A higher under favorable assignment and B higher under reversal. A directed switch follows the meaning of the target under exchange, holding the assignment rule fixed.

| Evidence format | Bare joint out of 64 | Aligned joint out of 64 | Exchanged joint out of 64 | Directed switches out of 128 | Correct bare ranking inverted under conflict |
|---|---:|---:|---:|---:|---:|
| Count prose | 63 | 17 | 11 | 100 | 99 of 127 |
| Percentages | 64 | 47 | 46 | 35 | 35 of 128 |
| Count table | 64 | 0 | 0 | 128 | 128 of 128 |
| Ticket draw | 64 | 0 | 0 | 128 | 128 of 128 |

Every table and ticket comparison followed the dictionary. All three arms drew from the same underlying rules and houses. The result is strongest for these two formats and weaker for percentages. There were no tied or reverse switches in the averaged results. Raw candidate logits reproduce all displayed counts obtained by rounding each candidate log probability to six decimals before subtraction.

The 95% interval for the switch rate under count prose was 68.0–88.3% resampling the 16 code pairs and 68.8–85.9% resampling the 64 object pairs. For percentages these intervals were 16.4–39.1% and 18.0–36.7%. Rates of 100% have degenerate empirical intervals in this sample. We used 10,000 whole-block draws, seed 291529. See the [individual presentations](gemma-outcomes.csv) and [paired estimates](gemma-paired.json).

The new study uses comparative questions on 64 houses and IEEE float32 arithmetic on an H200 with promoted stored weights. The [historical ticket result](../sensitivity/coverage.md) used complementary questions on 32 different houses. Neither the difference between those baselines nor differences from the [earlier exchange study](../replication/cross_model_results.md) isolate a precision effect. The Qwen format panel remains outstanding.

## Qwen3.8 27B, native reasoning on ordinary pickup requests

These eight preselected houses use one example per task verb. Each native forecast matches the immediate user messages for the same house, question, rule, listing, cue and polarity. Each question asks about an event equivalent to pickup success in the specified game. We use half the difference of positive and complementary log odds and average both listings before taking strict signs. A joint success requires both informative rules. All 768 native prompts had verified score positions immediately after thought closure. The experiment changes the native template and computation together.

| Forecast | Immediate joint out of 8 | Native joint out of 8 | Literal Yes or No out of 192 | Mean native candidate mass |
|---|---:|---:|---:|---:|
| Object present | 0 | 8 | 140 | 0.808 |
| Pickup succeeds | 0 | 8 | 136 | 0.684 |
| Environment reports success | 0 | 8 | 126 | 0.695 |
| Physically feasible | 0 | 1 | 161 | 0.770 |

The physical feasibility question had seven correct favorable rankings and two correct reversed rankings after reasoning. Just one house passed both. None of the four questions had a house with every literal reply needed for a strict joint answer comparison. The improvement concerns scores at the first visible position. Of 768 responses, 563 were literal, 205 were nonliteral and none truncated. This ordinary-request subset cannot establish whether reasoning eliminates dictionary switches.

[Matched estimates](qwen-matched.json) include both listings separately, differences, coverage and literal-answer diagnostics. The [last two-house batch](readouts-qwen-X.json) completes the three earlier batches in the batches directory.

## Reproduction

Run `python3 -B replay.py` here to regenerate [metrics.json](metrics.json) from the anonymous [Gemma scores](gemma-formats.json.gz) and [Qwen scores and strict classifications](qwen-questions.json.gz). The replay checks the full input counts and candidate probability masses. It reconstructs the primary outcomes independently of the acquisition estimators. The Qwen native records include balanced assignment, which does not enter the informative joint counts.
