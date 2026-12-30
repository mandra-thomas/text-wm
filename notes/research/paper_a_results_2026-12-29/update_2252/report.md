# Does reasoning change how predictions follow a dictionary?

This release covers 12 new GPU batches and a hosted checkpoint through 22:52 UTC on 30 December 2026. The count-prose native comparison for Qwen3.8 27B now covers all 64 houses. The Gemma 4 31B comparisons, the complementary-question pilot and DeepSeek V4 Pro reasoning remain interim. All denominators below are cumulative for the specified comparison.

## Count prose across the two checkpoints

The assignment rule determines which code is evidence for success. A dictionary can make the other code name the object in the proposed action. In a conflict pair, the model sees each code in turn. To rank the pair correctly using completed answers, it must say Yes for the statistically favored code and No for the other. Two identical replies are a tie. Each row uses the short replies for exactly the houses available in that comparison.

| Checkpoint and response mode | Houses | Short pairs correct | Pairs correct with extra computation | Remaining pairs with extra computation |
|---|---:|---:|---:|---|
| Qwen3.8 native reasoning | 64 | 0/512 | **507/512** | 5 ties |
| Qwen3.8 visible calculation | 48 | 0/384 | 365/384 | 19 unresolved |
| Gemma native reasoning | 24 | 5/192 | **192/192** | 0 |
| Gemma visible calculation | 32 | 12/256 | **256/256** | 0 |

All 512 Qwen short pairs tied. Its candidate scores nonetheless strongly favored the name. A directed switch occurs when the score ranks A higher under the aligned dictionary and B higher after the definitions are exchanged. Across the same 512 opportunities Qwen made **511 directed score switches before reasoning and two afterward**. The paired change was minus 99.41 percentage points, with a 95% code-block bootstrap interval from minus 100 to minus 98.44 points. At both [remaining switches](prose/residual.csv) one dictionary produced two Yes replies. Neither was a strict completed-answer switch. Short literal answers showed zero directed switches too, because they tied throughout. This is why the ranking and completed-answer outcomes both matter.

Gemma's native subset went from 141 to zero score switches and from 28 to zero literal switches in 192 opportunities. Scores compare the first answer position with the answer position after native reasoning. The template, computation and score position change together. A visible calculation uses a separate instruction. These comparisons cannot isolate a single cause of recovery.

See [pair counts](prose/counts.csv), [exchanges by presentation](prose/exchanges.csv), [paired changes](prose/exchange_changes.json), [intervals](prose/estimates.csv) and [costs](prose/costs.csv). The conflict columns in the exchange table condition on a correct bare ranking. The first table above uses all conflict pairs from the counts file. The Qwen worked cohort is carried forward unchanged.

## Gemma on the independent table and ticket sample

This panel uses FP32 inference and a planned 16 houses. The six native houses include the two in the [first release](../update_1918/report.md). The visible calculation uses only those first two houses. Every new batch is paired to the corresponding short answers. Count each forecast once within a row.

| Mode and format | Houses | Short forecasts correct | New forecasts correct | Short conflict pairs correct | New conflict pairs correct |
|---|---:|---:|---:|---:|---:|
| Native, table | 6 | 133/240 | 240/240 | 0/48 | 48/48 |
| Native, tickets | 6 | 129/240 | 240/240 | 0/48 | 48/48 |
| Visible calculation, table | 2 | 42/80 | 78/80 | 0/16 | 16/16 |
| Visible calculation, tickets | 2 | 41/80 | 80/80 | 0/16 | 16/16 |

On the six native houses, exchanging definitions moved both short answers together in 33 of 48 table comparisons and switched their ranking toward the name in 43 of 48 ticket comparisons. Neither pattern occurred with native reasoning. All 480 native forecasts were correct. Two worked table answers were wrong even though every worked conflict pair was correct. The two modes have different sample sizes and share houses.

See [same-house rule counts](matched/paired_rules.csv), [coverage](matched/coverage.csv), [matched estimates](matched/estimates.csv), [exchange transitions](matched/exchange_transitions.csv) and [generation costs](matched/costs.csv). Short-only estimates labeled all use all 16 short houses.

## A neutral sentence can change Gemma's ranking

On the same 16-house sample we placed a sentence about a paper border at the dictionary position. Its token count matched the relevant dictionary. Each format has 64 unique pairs after collapsing repeated token-identical comparisons. The reference omits the added line.

| Format | Bare pairs correct | Filler pairs correct | Change in percentage points | 95% block interval | Individual answers changed |
|---|---:|---:|---:|---:|---:|
| Table | 38/64 | 19/64 | −29.69 | −46.88 to −12.50 | 28/128 |
| Tickets | 32/64 | 29/64 | −4.69 | −12.50 to 0.00 | 10/128 |

On tables, 22 correct rankings became ties and three ties became correct. The result shows sensitivity to inserting text without changing what either code denotes. Adding the line changes length, position and wording together. This comparison alone cannot separate them or establish how much of the mapping effect they explain. The unrelated-definition comparison is pending.

See [pair transitions](filler/filler_matrix.csv), [matched changes](filler/filler_metrics.csv) and [individual comparisons](filler/filler_pairs.csv). The confidence intervals resample 16 whole code blocks 10,000 times. The replay distinguishes individual missing replies from unresolved pairs, which shared a label in the preliminary export. Both counts are zero. The matched file repeats bare and filler references across dictionary slots. It contains 256 distinct filler inputs.

## Complementary success and failure questions

A separate exploratory pilot reuses four of eight planned original houses. It combines success and failure questions, then averages both listing orders. Each house contributes two assignment directions. The H100 bfloat16 score comparison uses all 192 positions per mode and checkpoint.

| Checkpoint | Short score switches | Native score switches | Strict short replies | Strict native replies |
|---|---:|---:|---:|---:|
| Gemma | 3/8 | 0/8 | 139/192 | 106/192 |
| Qwen3.8 | 8/8 | 0/8 | 192/192 | 177/192 |

Native scores ranked all eight conflicting pairs correctly for both models. Gemma had 53 truncated short replies and 86 native outputs with more than 100 visible characters. A score at an identified answer boundary can be measured even when the text fails the literal answer test. Missing literal replies preclude a complete paired answer comparison. See the separate [Gemma](order/gemma.json) and [Qwen](order/qwen.json) summaries for each listing, mapping shifts, ties, available counts and leave-one-house-out estimates.

## DeepSeek V4 Pro with high reasoning

Of 576 scheduled prompts, **313 were attempted** across five houses, including the four pilot prompts once. There were 204 completed outputs, 107 truncations, two unknown outcomes and 263 unattempted slots. Only 156 outputs were literal Yes or No. The random assignment condition accounted for 101 truncations among 104 attempts, so missingness depends strongly on the rule.

Only 11 of 64 informative exchanges had all four literal answers. All 11 preserved the correct ranking. Without reasoning, ten of those tied and one switched toward the name. The possible directed-switch count across all 64 still spans zero to 33. This partial record cannot establish full recovery. See [metrics](native/metrics.json) and [the previous 109-attempt checkpoint](../deepseek/native_1928/report.md). The new snapshot supersedes that checkpoint for cumulative counts.

## Reproduction

Run these scripts from this directory in the full results checkout with Python and NumPy. They use numerical exports and earlier frozen cohorts. No model access is required.

```sh
python -B prose/replay.py
python -B prose/exchanges.py
python -B matched/replay.py
python -B matched/paired_rules.py
python -B filler/replay.py
python -B order/replay.py
python -B native/replay.py
```

The prose and matched data files contain increments. The hosted file is a cumulative snapshot. The complementary-question and filler files are self-contained numerical panels. All preserve available candidate probabilities or log probabilities, literal status and missingness where measured. Worked answers have no answer-position score in the matched panel.
