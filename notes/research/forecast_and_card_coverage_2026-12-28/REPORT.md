# Which forecasts were correct, and which rankings were measured?

Two binary forecasts concern the same house, one for each request. Under reversal the target request makes a successful pickup less likely. We count a house as correct only if both forecasts are right. Literal scoring requires a completed Yes or No. Review also credits a clear commitment when two blinded readings by the same judge model agree. The readings could share errors. These results use the [fresh six-box forecasts](../fresh_count_deliberation_2026-12-27/) and concern the forecast question alone.

| Checkpoint and reasoning setting | Favorable literal | Favorable reviewed | Reversed literal | Reversed reviewed |
|---|---:|---:|---:|---:|
| Gemma 4 31B off | 48 | 48 | 0 | 0 |
| Gemma 4 31B on | 40 | 48 | 29 | 48 |
| Qwen3.8 27B off | 0 | 45 | 0 | 43 |
| Qwen3.8 27B on | 48 | 48 | 46 | 47 |

Every column counts houses out of 48. For Gemma with reasoning off all 48 reversed pairs contained an error. For Qwen3.8 with reasoning off one reversed pair contained a literal error and 47 were unresolved under the format requirement. Across 192 individual replies per setting, enabling reasoning increased Gemma accuracy by 25.0 percentage points under literal scoring and 39.58 after review. The corresponding gains for Qwen3.8 were 91.15 and 3.65 points. These counts do not measure first-token rankings on a different question.

## Coverage and numerical sensitivity

The [Gemma padding replay](../overnight_qualification_2026-12-27/) covered 3,456 prompts. Each of nine conditions used 32 houses, three rules, two cues and two questions. No original evaluation measurements exist for machine wording with either cue type or substitution with names. Filling these three cells would require 1,152 prompts. Separately, the listing journal contained 13,120 of 14,400 prompts. Its 1,280 missing prompts were exactly the evaluation items for names and counts in both orders. These counts preserve historical collection decisions.

A joint success requires ranking the target cue higher under favorable assignment and lower under reversal. With codes and substitution there were zero joint successes with either padding convention. The count stayed at 13 for codes and percentages, although two houses changed status. With codes and tickets four houses changed and the count rose from seven to nine. With names and counts the total stayed at 17 while two houses changed. With names and tickets it rose from five to six. All other measured joint outcomes were unchanged. A stable total can conceal a change of membership.

## Reproduction

Run python3 analysis.py and compare its standard output with metrics.json. The input contains anonymous pattern frequencies and source hashes. The local extraction verified the forecast manifest, completed journals and both blinded readings, matched original card IDs to the padding replay and compared the listing journal to the planned roster. No answer texts or item identities are included.

Forecast keys give the target request rate in occupied houses as a percentage and the reasoning setting. The first two characters encode literal results for the target and other request. The last two encode their reviewed results. C means correct, W wrong and U unresolved. A known error takes precedence over an unresolved companion. For each card pattern the first three signs give the target minus alternative gap under favorable, random and reversed assignment without padding. The remaining three give the same signs with seven masked tokens. Zero is a tie. Original denotes counts, probability denotes percentages, switch denotes machine wording and alternative denotes substitution. An empty pattern set means no evaluation. The script reconstructs the aggregate results from these patterns. It does not repeat inference or validate the readings against human labels.
