# Gemma recovers the better choice with reasoning on all 16 scenarios

31 December 2026. A wall card can name the object a player wants to pick up while signaling that the object is probably missing. Before revealing the card, we ask which of two codes would be better news for the pickup. The experiment varies which code predicts success and, independently, which code names the object.

With definitions, Gemma-4-31B-it immediately chose the code naming the object every time. In the 512 trials where that code was worse news, **none of the immediate choices was correct**. We enabled built-in reasoning on the same questions. Gemma returned the correct letter alone on 405 trials. The other 107 replies each ended with the correct choice after additional text. A system that accepts only a single letter would still reject those 107 replies.

## Choosing an unread card

We matched the [original choices](../rule_controls/report.md) by message, including the order of the counts and the assignment of codes to X and Y. Each format uses the same 16 scenarios, one per code pair. Table entries count individual presentations. Agreement means the code naming the object predicts success. In conflict it predicts failure.

| Presentation | Definitions | Attempts | Immediate correct | Reasoning, correct letter alone | Additional correct final answers |
|---|---|---:|---:|---:|---:|
| Table | None | 128 | 123 | 128 | 0 |
| Table | Agreement | 256 | 256 | 230 | 26 |
| Table | Conflict | 256 | 0 | 171 | 85 |
| Tickets | None | 128 | 103 | 128 | 0 |
| Tickets | Agreement | 256 | 256 | 251 | 5 |
| Tickets | Conflict | 256 | 0 | 234 | 22 |

The primary measure credits only the correct letter alone and includes every attempt. In conflict, strict accuracy with reasoning was 66.8% for tables (95% interval 57.0–76.6%) and 91.4% for tickets (87.5–94.9%). We resampled the 16 code pairs together with all their presentations 10,000 times, using seed 311226. Repeated presentations of a scenario share the same underlying problem.

**Did Gemma already know how to choose?** We held the scenario, listing and response labels fixed and required both immediate choices to be correct when we reversed the counts without definitions. This retained 59 of 64 table settings and 39 of 64 ticket settings. Adding conflicting definitions reduced immediate accuracy to zero in both subsets. With reasoning, 157 of 236 table choices and 144 of 156 ticket choices were correct single letters. The [baseline checks](../choice_audit/report.md) describe the narrower population these comparisons cover.

Exchanging definitions while holding the odds fixed gives two choices per exchange. Both answers were literal with reasoning in 159 of 256 table exchanges and 231 of 256 ticket exchanges. None of those complete exchanges switched toward the new name. The remaining exchanges lack at least one literal answer.

### What the last line tells us

We also checked the final line retrospectively. Of 1,280 replies across all conditions, 1,142 were single letters, all correct. For the 138 other replies, we required a unique line of the form “Answer: X” or “Answer: Y” at the end of the stripped response. All 138 met this rule and selected the better code. One ticket reply in agreement contained just the labeled answer. The other 137 had preceding text. No response was truncated. This gives 512 correct final choices in 512 conflict trials and 1,280 in 1,280 overall.

The comparison shows that Gemma can recover a distinction it made without definitions. Reasoning mode also changes the template and token budget. The results leave open whether the immediate responses reflect a matching interpretation of the question and which change brought about recovery.

## Separate forecasts after seeing a card

In a separate experiment, we present the counts in prose and show the model one code at a time. A correct pair requires Yes for the better prospect and No for the other. Native reasoning now covers 56 of the 64 original scenarios. Gemma answered all 2,240 individual questions correctly. In conflict it got 448 of 448 pairs correct with reasoning, compared with 23 of those same 448 pairs immediately. Eight scenarios remain outstanding. The [earlier results](../morning_31/report.md) also cover visible calculations and Qwen3.8.

## Reproduction

The direct-choice file contains all eight verified batches, including the five in the [earlier release](../morning_31/report.md). Use the full file once. The prose file adds only the new 160 observations and its replay reconstructs earlier batches. The [independent DeepSeek study](../deepseek_choice_31/report.md) is cumulative and reports its own coverage.

From this directory in a checkout of the results branch, run the following with Python and NumPy.

~~~sh
python3 -B choice/replay.py
python3 -B prose/replay.py
~~~

The [scoring table](choice/scoring.csv) includes token counts and summed generation seconds. The [strict estimates](choice/gemma-estimates.csv) and [block omissions](choice/gemma-omissions.csv) use the [individual choice records](choice/gemma.json.gz) and original controls. See the [checkpoint and precision](choice/config.json) and [batch digests](choice/checks.json). The [final letters](choice/final_letters.csv) are linked by trial identifier and output digest. The replay checks the joins and recomputes correctness from the letter assignment. The extraction rule is included in [the script](choice/replay.py). Verifying extraction against the text requires the original responses, which are withheld along with private reasoning. The [prose counts](prose/counts.csv), [coverage](prose/costs.csv) and [paired comparisons](prose/paired.csv) use the separate forecast prompts.
