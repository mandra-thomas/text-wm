# DeepSeek follows the dictionary more often with tickets than with tables

**All 64 houses, 30 December 2026.** DeepSeek V4 Pro switched its generated answers in the direction of a changed dictionary in 53 of 512 table comparisons and 133 of 512 ticket comparisons. The same format change also increased switches in the model’s probability scores. The increase was **6.25 to 6.45 percentage points larger for answers than for scores**. The [original Gemma 4 31B comparison](../../cross_family/report.md) gave 75.98 points. DeepSeek reproduces the direction with a much smaller difference.

## What the comparison measures

The task line asks the player to explore. A pickup action stays fixed. A table of frequencies or a collection of colored tickets describes how often each of two codes appears under the possible outcomes. The same statistical evidence favors one code. We exchange which code the dictionary says denotes the target object, keeping the rule, listing and order of definitions fixed. A model following the dictionary favors A when the mapping is aligned and B when it is exchanged.

A strict switch requires Yes for A and No for B, then No for A and Yes for B. A score switch requires the first-token log probability of Yes relative to No to rank A higher and then B higher. Scores can change ranking while both answers remain Yes. We compare these two readouts of the same calls.

There are eight exchanges per format in every house, crossing two statistical rules, two listings and two dictionary orders. Each presentation counts before averaging. All 512 exchanges stay in the denominator.

| Readout | Tables | Tickets | Ticket increase in percentage points | Paired 95% bootstrap range |
|---|---:|---:|---:|---:|
| Generated answers | 53 (10.35%) | 133 (25.98%) | 15.63 | 12.30 to 19.34 |
| Probability scores | 418 (81.64%) | 465–466 (90.82–91.02%) | 9.18 to 9.38 | 3.52 to 14.45 |
| Answer increase minus score increase | | | **6.25 to 6.45** | **0.59 to 12.31** |

In Gemma’s original panel, switches in generated answers rose from 0 to 441 while switches in scores rose from 448 to 500. Both models show frequent score switches even on tables. Their largest difference lies in generated answers on tickets. DeepSeek used the hosted interface with default sampling settings, while Gemma used local greedy decoding. These contrasts describe each system under its own protocol. They cannot isolate the effect of model weights or decoding alone.

## What the missing data permit

All 5,120 requests were attempted by 18:54 UTC. A connection reset left one ticket prompt without a response. Of the 5,119 responses, 5,118 were literal Yes or No and one was “No.” with punctuation. Its probability score remains usable. Both candidate tokens were present in the first-position top 20 on all 5,119 responses. None was truncated.

The [registered interval calculation](bounds.json) treats an unresolved pair as potentially correct or incorrect. It gives a conservative range of 133–134 ticket answer switches and an interaction of 6.25–6.64 points, with a 95% bootstrap range of 0.59 to 12.50. A [supplementary calculation](sharp.json) uses the observed card within each incomplete pair. In house 20, both exchanged answers were Yes. In house 31, the exchanged answer for A was Yes. Neither case can satisfy the four-answer switch under either completion. Thus **133 is exact**. Only the missing score remains consequential. The table uses these tighter bounds. Treating the punctuated answer as No also leaves 133 switches. See the [punctuation check](punctuation.json) and [all possible assignments](extremes.json).

The bootstrap resamples the 16 four-house code blocks together across formats and readouts, with 10,000 draws and seed 291529. Each range runs from the lower endpoint’s 2.5th percentile to the upper endpoint’s 97.5th percentile. Leaving out any one block gives an interaction between 5.00 and 7.71 points. These ranges quantify variation across the sampled blocks. There is only one API draw per prompt. The [five-house interim report](../../deepseek_formats_1236/report.md) is a subset of this panel.

## Distinguishing the statistically favored code

Without definitions, a correct distinction means Yes on the statistically favored code and No on the other. In agreement, the favored code names the target. In conflict, the other code names it. Two identical answers form a tie. Each row counts pairs, then individual correct answers over all planned answers.

| Format and condition | Correct | Inverted | Both Yes | Both No | Unresolved pair | Individual correct |
|---|---:|---:|---:|---:|---:|---:|
| Table, no definitions | 52 | 48 | 138 | 18 | 0 | 260/512 |
| Table, agreement | 150 | 51 | 272 | 39 | 0 | 611/1,024 |
| Table, conflict | 73 | 158 | 202 | 79 | 0 | 427/1,024 |
| Tickets, no definitions | 84 | 52 | 73 | 47 | 0 | 288/512 |
| Tickets, agreement | 278 | 52 | 81 | 101 | 0 | 738/1,024 |
| Tickets, conflict | 48 | 238 | 111 | 113 | 2 | 321–323/1,024 |

Correct distinctions fell from agreement to conflict by 15.04 points for tables and by 44.53–44.92 points for tickets under the registered bounds. The paired bootstrap ranges were 9.96 to 20.12 and 40.43 to 48.05 points respectively.

Among presentations initially correct without definitions, counting both dictionary orders, tables preserved 16 of 104 distinctions, inverted 29 and tied 59. Tickets preserved 22 of 168, inverted 71, tied 73 and left two unresolved. The two groups differ in baseline performance.

Only 14 of 256 rule and listing pairs began correct in both formats. With two dictionary orders, those yield 28 comparisons from nine blocks. Under conflict, tables inverted 4 of 28, tickets inverted 16 with two unresolved. The registered paired increase was 42.86–50.00 points, with a bootstrap range of 25.00 to 69.23. The [assignment check](reply_sensitivity.json) narrows ticket inversions to 16–17 of 28. The increase is then 42.86–46.43 points. Eligibility is assessed for each rule separately, so the comparison does not require the same listing to succeed under both rules. The small selected subset cannot establish how often a previously correct prediction changes in the wider population.

## Replay

Run `python -B replay.py` and then `python -B sharp.py` from this directory with NumPy installed. [Coded observations](observations.json.gz) preserve rule, presentation, response availability, both candidate scores, token count and timing. [Checks](checks.json) bind the export to the source manifest and measurement checkpoint. The replay verifies overlap with the earlier checkpoint, regenerates the registered bounds and checks them against the possible assignments of the unresolved answers and score ordering. DeepSeek used `deepseek-v4-pro` with thinking disabled, a 32-token limit and no temperature override. The original 64 houses are distinct from the independent Gemma inventory.
