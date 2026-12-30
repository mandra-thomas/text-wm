# When a model stops following the dictionary, does it use the evidence?

This paired analysis uses the [30 December 2026 checkpoint through 22:52 UTC](../update_2252/report.md). It adds no model calls. It tracks what happened to each comparison when reasoning was enabled. A model can avoid switching by giving identical answers for both codes. To demonstrate that it used the statistical evidence, we ask whether it ranked the codes correctly under **both** dictionaries.

## What counts as one exchange?

Each house is a scenario with two possible codes. The assignment counts favor one code for success. The dictionary first gives code A the name of the object in the proposed action, then gives that name to B. The statistical evidence stays fixed. Each exchange needs four readings, one per code under each dictionary.

A directed switch ranks A higher and then B higher. A correct exchange ranks the statistically favored code higher both times. A tie in either dictionary prevents a correct exchange. A missing reading leaves the exchange unresolved. We measure preferences from the difference between the Yes and No log probabilities, and separately from the actual Yes or No replies. A reply of Yes for both codes gives a tie even when one Yes was much more probable.

## Qwen3.8 27B and Gemma 4 31B on counts written in prose

Each house contributes two assignment rules, two listing orders and two dictionary orders. The table follows the same exchanges from short answers to native reasoning. The short and reasoning columns each require the correct ranking under both dictionaries.

| Model and reading | Houses | Correct before | Correct after | Remaining outcomes after |
|---|---:|---:|---:|---|
| Qwen, candidate scores | 64 of 64 | 0/512 | 508/512 | 2 directed switches, 2 ties |
| Qwen, literal answers | 64 of 64 | 0/512 | 507/512 | 5 ties |
| Gemma, candidate scores | 24 of 64 | 51/192 | 192/192 | None |
| Gemma, literal answers | 24 of 64 | 5/192 | 192/192 | None |

**Qwen** made zero directed switches in literal answers in both modes. All 512 short exchanges tied. Reasoning resolved 507 correctly. Of the 511 short score switches, 507 became correct, two remained switches and two tied. Keeping the full stored precision instead of rounding each log probability to six decimals resolves both score ties correctly. The same two switches remain. See [transitions](qwen_transitions.csv) and [the two cases](../update_2252/prose/residual.csv).

**Gemma** initially made 141 directed switches by score. All 141 became correct. Its short literal answers produced 28 switches and 159 ties, all of which became correct. [Gemma transitions](gemma_transitions.csv) cover only the available houses for each mode.

### Sensitivity to code choice and presentation

We measured the change in directed score switches within each house. Resampling the 16 groups of houses that share code pairs gives a 95% bootstrap interval for the reduction. We also dropped each group in turn to check whether a single code pair drove the result.

| Model | Reduction in percentage points | 95% interval | Range omitting one group |
|---|---:|---:|---:|
| Qwen | 99.41 | 98.44 to 100 | 99.38 to 99.79 |
| Gemma | 73.44 | 67.13 to 79.17 | 72.16 to 75.00 |

A separate check averages across presentation orders and requires a house to rank **both assignment rules** correctly. Qwen's short scores passed in 59 of 64 houses without a dictionary, zero with the first dictionary and zero with the exchanged dictionary. With reasoning all 64 passed in each condition. Gemma's corresponding short counts were 23, four and four of 24. All 24 passed with reasoning. Averaging can conceal individual errors, as the two Qwen switches illustrate.

The separate instruction to show a calculation yielded 339 correct Qwen exchanges out of 384 across 48 houses, with 45 unresolved. Gemma had 256 correct out of 256 across 32 houses. The [checkpoint table](../update_2252/report.md) counts the conflict dictionary alone, so it needs only two readings. The calculation instruction changes the wording. Native reasoning changes the template, computation and position where we measure scores. These comparisons cannot isolate the contribution of reasoning time.

## DeepSeek V4 Pro remains incomplete

The hosted study includes questions about success and failure. We reverse the ranking for failure questions so that both ask which code predicts more success. Of 576 scheduled prompts, 384 have informative assignment counts. The other 192 are neutral and have no favored code. Of the 313 attempts so far, 107 hit the length limit, including 101 of the 104 neutral attempts. Two more attempts have unknown outcomes. The available cases are highly selected.

The first two columns compare accuracy on exactly the same informative prompts. The last column counts complete exchanges with correct rankings under both mappings. There are 64 planned informative exchanges. Literal answers require a plain Yes or No. The relaxed reading also accepts a recoverable answer in additional text.

| Reading | Thinking disabled | High reasoning | Correct exchanges with high reasoning |
|---|---:|---:|---:|
| Sign of the candidate score | 103/202 | 202/202 | 27 of 27 available |
| Literal answer | 74/154 | 154/154 | 11 of 11 available |
| Relaxed answer | 100/195 | 195/195 | 23 of 23 available |

Of those 27 score exchanges, 21 previously followed the dictionary, four were already correct and two ranked the wrong code higher both times. Of the 11 literal exchanges, ten previously tied and one followed the dictionary. With 53 literal exchanges still unresolved, the [bounds using every available reply](../update_2252/native/metrics.json) allow zero to 33 directed switches overall.

Giving each of the five reporting houses equal weight, accuracy improved by 48.76 percentage points on available scores and 53.65 points on literal answers. Omitting one house at a time gives ranges of 48.18 to 49.54 and 51.16 to 54.57 points respectively. These descriptive checks cannot account for missing replies or the three unobserved houses. The evidence supports improvement on the observed subset. The full replication remains open.

## Reproduction and data

Run `python -B replay.py` here with Python and NumPy in the full results checkout. The script checks the shared inputs, reconstructs exchanges and verifies the earlier hosted observations against the cumulative snapshot. It uses 10,000 bootstrap draws with seed 291529 for the prose comparisons and 291229 for the conditional hosted estimates.

- [Qwen rankings](qwen_rankings.csv) and [Gemma rankings](gemma_rankings.csv) include individual orders and averages. The conflict columns condition on a correct ranking without the dictionary in the same mode.
- [Qwen paired changes](qwen_paired.json) and [Gemma paired changes](gemma_paired.json) report the later rate minus the short rate as a fraction on resolved pairs. The omission files for [Qwen](qwen_omissions.csv) and [Gemma](gemma_omissions.csv) use the same sign convention.
- [DeepSeek delivery](deepseek_delivery.csv) splits each house by question and assignment. [Transitions](deepseek_transitions.csv) preserve ties and missing readings. The rows marked s and f separate success and failure. The combined rows cover those same observations. [Conditional estimates](deepseek_conditional.json) give house counts, paired changes, resampling intervals and omissions.
