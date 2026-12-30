# Fresh Gemma houses reproduce the difference between tables and tickets

30 December 2026. The [prospective design](../fresh_formats/PLAN.md) predicted that changing the evidence format would affect completed Yes/No switches more than continuous score switches. Across 64 fresh houses, the difference between those two effects was **81.64 percentage points** (95% paired code-block interval 78.32 to 84.96). The original estimate was 75.98 points. The samples are separate.

The two formats describe identical probabilities. A wall code favors success under one assignment rule and failure under the other. We exchanged which code names the pickup target while holding those probabilities fixed. A directed ranking switch favors A when aligned and B after exchange. A strict completed switch requires Yes and No for A and B to become No and Yes. Each format has 512 comparisons crossing houses, rules, statistical listings and definition orders.

| Sample and readout | Tables | Tickets | Ticket minus table, percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Original completed answers | 0/512 | 441/512 | 86.13 | 82.42 to 89.84 |
| Original score rankings | 448/512 | 500/512 | 10.16 | 7.23 to 13.09 |
| Original difference between contrasts | | | 75.98 | 71.88 to 79.69 |
| Fresh completed answers | 0/512 | 453/512 | 88.48 | 84.57 to 92.19 |
| Fresh score rankings | 463/512 | 498/512 | 6.84 | 2.54 to 10.74 |
| Fresh difference between contrasts | | | 81.64 | 78.32 to 84.96 |

The original pattern recurred on new nouns and codes with the wording and token lengths fixed. Rankings often reversed in both formats. The table answers usually moved together, leaving little distinction between the codes. The ticket answers usually separated and followed the names. This supports generalization within these templates. It does not establish a mechanism or generalization to other models and tasks. [Original analysis](../fresh_formats/report.md) · [Unpooled estimates](comparison.csv)

## What happened to correct distinctions

A correct pair gives Yes for the statistically favored code and No for the other. A tie gives the same answer twice. In agreement the favored code names the target. Under conflict the other code names it. Each bare observation is counted once.

| Format and condition | Correct | Incorrect | Tied | Correct individual replies |
|---|---:|---:|---:|---:|
| Table, bare | 151 | 0 | 105 | 407/512 |
| Table, agreement | 56 | 0 | 456 | 568/1,024 |
| Table, conflict | 0 | 73 | 439 | 439/1,024 |
| Tickets, bare | 131 | 77 | 48 | 310/512 |
| Tickets, agreement | 512 | 0 | 0 | 1,024/1,024 |
| Tickets, conflict | 0 | 453 | 59 | 59/1,024 |

The agreement advantage was 10.94 points for tables (7.23 to 15.04) and 100 points for tickets in every resample. In particular, ticket performance was already weaker without a dictionary. We therefore also compared 78 shared bare distinctions that were correct in both formats. Each was tested in both dictionary orders, giving 156 paired conflict comparisons across 47 houses and 16 blocks.

| Table result | Tickets correct | Tickets incorrect | Tickets tied |
|---|---:|---:|---:|
| Correct | 0 | 0 | 0 |
| Incorrect | 0 | 31 | 10 |
| Tied | 0 | 93 | 22 |

Neither format preserved a correct distinction in this subset. Tickets inverted 124/156 and tables inverted 41/156. The difference was **53.21 points** (39.10 to 65.85), compared with 59.09 in discovery. Across 10,000 paired draws the eligible count ranged from 94 to 226, with a central 95% range of 120 to 192 and no empty draws. Both uses of a shared bare reference stayed in the same block. [Pair outcomes](distinctions.csv) · [Transitions](transitions.csv) · [Answer accuracy and candidate mass](answers.csv)

## Score movement and sensitivity

The center is the mean of the two code scores under one rule. The half gap measures their separation. For tables the absolute change in center exceeded the absolute change in half gap in 505/512 cases. Mean absolute changes were 15.13 and 3.46 log-odds units respectively. For tickets they were 3.61 and 28.73, with separation dominant in all 512. The average separation margin was negative for both table mappings and positive for both ticket mappings.

The primary interaction was positive in all 64 houses and all 16 code blocks. Estimates were 83.59 points under favorable assignment and 79.69 under reversal. With A or B listed first in the statistics and then the dictionary, the four estimates were 64.84 (AA), 94.53 (AB), 95.31 (BA) and 71.88 (BB). Order affects magnitude substantially. Omitting one code pair gave 80.83 to 82.29 points. Resampling houses gave a 95% interval of 77.93 to 85.16. Averaging first and requiring strict majority votes gave 100 points on 100 resolved house–rule pairs. Split votes left 28 unresolved, yielding full-sample bounds of 78.13 to 100. The individual presentations remain primary. [Presentations](presentations.csv) · [Strata](contrasts.csv) · [Averages](averaged.csv) · [Intervals](estimates.csv) · [Omissions](omit.csv)

All 5,120 greedy replies ended literally. Mean Yes/No mass exceeded 0.99999 in every condition. The pinned Gemma checkpoint stored 1,188 bfloat16 tensors. All 1,126 loaded parameter tensors, recorded raw logits and full-vocabulary normalization used float32. The H200 ran in evaluation mode with IEEE matrix multiplication, math attention and autocast disabled. Both readouts came from the same generation. The allocation took 3,863 seconds. [Configuration](config.json) · [Numerical observations](replication.json.gz) · [Frozen manifest](../fresh_formats/manifest.json)

## Qwen comparative native reasoning on 56 houses

Three newly completed batches add 24 houses to the previous 32. This separate count-prose experiment has 2,240 matched native prompts across 16 code blocks. All produced literal answers. Eight houses remain outside this checkpoint.

| Condition | Short correct | Native correct | Native ties |
|---|---:|---:|---:|
| Bare | 0/224 | 217/224 | 7 |
| Agreement | 2/448 | 448/448 | 0 |
| Conflict | 0/448 | 445/448 | 3 |

All other short pairs tied. Neither mode produced a strict completed switch. The short replies were nearly constant, while native replies generally distinguished the codes correctly. The conditional recovery rate given correct short bare distinctions is undefined.

At full saved precision, immediate ranking switches fell from 447/448 to **1/448** at the native answer boundary, a 99.55-point decline (paired code-block interval 98.61 to 100). The one residual ranking switch matters because the previous 32-house cohort had none. Native completed replies got both rules right on 105/112 bare, 221/224 aligned and 224/224 exchanged tests. After averaging presentations first, both native rankings and native replies got all 56 houses right in each condition. Native generation used 1,217,324 tokens versus 4,480 for short answers. [New numerical records only](native_increment.json.gz) · [Pair counts](native_counts.csv) · [Joint comparisons](native_exchange.csv) · [Uncertainty](native_effects.json) · [Costs](native_costs.csv)

## Reproduction

Run from this directory with Python and NumPy. The first two commands use the frozen analysis. The independent check reconstructs switches and conditional transitions from the anonymous numerical records. The native analysis joins the prior exports once per prompt and checks matching input hashes.

```sh
python3 -B ../fresh_formats/analysis.py replication.json.gz .
python3 -B ../fresh_formats/compare.py .
python3 -B verify.py
python3 -B native.py
```
