# Matched reasoning, completed formats and goal ownership

This release covers measurements verified by 19:18 UTC on 30 December 2026. The main new evidence is the first matched Gemma reasoning batch and a nearly complete DeepSeek format comparison. Results are separate by model, scenario inventory, precision and response mode.

## Does reasoning change Gemma's table and ticket answers?

The first two prespecified houses, numbered 0 and 7, cover two code-pair blocks. Each has 40 forecasts per format. For each forecast the new native-reasoning output is paired with the archived short answer to the same message. Both use the same Gemma 4 31B instruction checkpoint, H200 and FP32 computation. The native template and amount of computation change together.

| Format | Short answers correct | Native answers correct | Short conflict pairs correct | Native conflict pairs correct |
|---|---:|---:|---:|---:|
| Table | 42/80 | 80/80 | 0/16 | 16/16 |
| Tickets | 41/80 | 80/80 | 0/16 | 16/16 |

A conflict pair contains the two possible codes when the name and statistical evidence favor opposite forecasts. For each pair, correctness requires distinct answers in the right direction. All 160 native outputs had a literal final answer. On tables, 12 of 16 exchanges moved both short answers together. On tickets, all 16 short exchanges switched the ranking toward the named object. Neither pattern occurred with native reasoning on these houses.

The statistical rule matched all 64 mapped native replies per format. The agreement and name rules each matched 32. For short replies the agreement rule matched 60 table answers and the name rule matched all 64 ticket answers. These are [matched counts](matched/paired_rules.csv). In the [full measurement tables](matched/estimates.csv), the short-only rows cover all 16 short houses. Use the matched rows or the paired counts for a same-house comparison. With just two houses this is preliminary evidence of recovery. Fourteen native houses and all explicit-calculation batches were unverified at cutoff.

## How far does the effect extend to DeepSeek V4 Pro?

The hosted comparison used the original 64 houses with native thinking disabled. Of 5,120 prompts, 5,119 returned scores and 5,118 yielded a literal Yes or No. One ticket request had an uncertain charge with no recoverable response. One further ticket response was nonliteral and retained its score. The analysis keeps all planned opportunities and bounds outcomes that depend on missing choices.

A directed exchange favors A when A denotes the target and B when B denotes it. A score compares the two codes by their Yes versus No log odds. A completed exchange requires Yes then No for the aligned pair and No then Yes after swapping. The interaction is the ticket-minus-table change in the completed exchange rate less the same change in the score exchange rate.

| Readout | Table switches out of 512 | Ticket switches out of 512 |
|---|---:|---:|
| Score | 418 | 465–466 |
| Completed answer, registered outer bounds | 53 | 133–134 |

The [interaction bounds](deepseek/bounds.json) are **6.25–6.64 percentage points**. The descriptive 95% interval from 10,000 resamples of the 16 code-pair blocks is 0.59–12.50 points. The bounds express missing-data uncertainty. The interval also accounts for variation across blocks. Gemma's corresponding original-sample estimate was [75.98 points](../cross_family/report.md). This supports the same direction on the hosted checkpoint, with a much smaller effect.

**Additional check.** The known answers in both incomplete exchanges rule out a completed switch. [Enumerating all assignments](deepseek/report.md) fixes the ticket count at **133** and narrows the interaction to **6.25–6.45 points**, with a paired bootstrap range of 0.59 to 12.31. The remaining uncertainty comes from one missing score. The [native reasoning checkpoint](../deepseek/native_1928/report.md) uses a separate prompt set.

The specific Gemma table pattern did not generalize. On 2,048 mapped table replies the name rule matched 1,208 and the agreement rule matched 1,134, reversing their order in Gemma. On tickets the corresponding match counts were 1,439 and 1,004, with two unresolved. The statistical rule matched 1,038 table and 1,059 ticket replies. Exchanging definitions changed 494 of 1,024 individual table forecasts and 595 of 1,022 resolved ticket comparisons. Mean Yes/No probability mass exceeded 0.99998 in both formats. Only 6 table and 12 ticket listings of 128 passed the four-answer bare competence check. The [per-listing and conditional analyses](deepseek/behavior.json) describe this limitation. These data offer much stronger evidence of dictionary dependence than of disruption of previously demonstrated competence. Gold and first position are confounded in the original tickets.

## Count prose with additional computation

Three new batches added 160 native Gemma replies and 1,280 worked Qwen3.8 replies. The [cumulative comparisons](prose/counts.csv) use each mode's own matched short replies. A literal worked answer requires Yes or No on the last line. Truncations remain unresolved and count in the total.

| Model and comparison | Houses | Short conflict pairs correct | With computation | Unresolved with computation |
|---|---:|---:|---:|---:|
| Gemma 4 31B, native | 16 | 4/128 | 128/128 | 0 |
| Qwen3.8 27B, visible calculation | 48 | 0/384 | 365/384 | 19 |

Of 1,920 worked Qwen replies, 69 were truncated. In the conflict condition all 384 short pairs tied. Gemma short replies gave 20 inverted pairs and 104 ties in addition to the four correct pairs. The [coverage and costs](prose/costs.csv) and [block intervals](prose/estimates.csv) include the negative results. On the 16 Gemma houses, the short condition gave 20 directed answer switches and 95 directed score switches in 128 exchanges. The native condition gave zero for each. The [exchange analysis](prose/native_exchange.csv) compares prompt-boundary scores with scores after the reasoning trace. Both the token allowance and conditioning history change. These count-prose results are separate from the table and ticket comparison.

## Does it matter whose goal it is?

The Qwen3.8 control changes the retrieval instruction from the focal player's goal to another player's goal while preserving the proposed action and assignment information. Across eight prespecified houses, assigning retrieval to the focal player increased the mapping component by 0.093 log-odds units for state and 0.123 for action. Both differences were positive in all eight houses. The extra amplification for action averaged 0.030 and was positive in five of eight. The [house estimates](role/role.json) support some sensitivity to goal ownership. Evidence for an additional action-specific difference is weak. This comparison does not isolate goal ownership from all changes in wording.

## Reproduction and coverage

Run the following from this directory in a checkout of the results branch with Python and NumPy. The scripts consume anonymized numerical observations, reuse the earlier published inputs and do not issue model calls.

```sh
python -B matched/replay.py
python -B matched/paired_rules.py
python -B deepseek/replay.py
python -B deepseek/sharp.py
python -B prose/replay.py
python -B prose/native_exchange.py
python -B role/replay.py
```

The [matched responses](matched/responses.json.gz), [DeepSeek observations](deepseek/observations.json.gz), [Gemma prose increment](prose/gemma-comparative.json.gz), [Qwen prose increments](prose/qwen-comparative.json.gz) and [Qwen goal control](role/qwen-role.json.gz) contain no response text. The earlier [Gemma answer-position study](https://github.com/mandra-thomas/text-wm/tree/412566c847ad8e3c51ec6bc407f3f05aec808ef2/notes/research/targeted_evidence_2026-12-28/gemma_V) also finished separately. Only 33 of 192 thinking-on replies there were literal, although 184 had a usable answer position.

The five open-model completed-answer panels, seven prose score jobs, neutral filler and additional presentation controls were pending at cutoff. The distinct Gemma factorial batch stopped after saving 163 of 192 rows. It is excluded from complete-panel estimates. No missing generation is imputed as an observed reply.
