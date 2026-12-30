# When the dictionary changes the answer

The discovery study asked Gemma whether pickup success was more likely than failure. It described the same assignment probabilities either as a count table or as a draw from bags of colored tickets. Exchanging the code definitions changed which object the displayed code named while leaving the evidence fixed. The two formats often reversed the ranking of the codes. They differed sharply in how often both completed answers reversed.

**The results below are from the original sample.** The [prospective replication](PLAN.md) uses new objects and code pairs. No independent outcome is asserted here. The first forward passes, the retrospective reconstruction and the later 5,120 actual replies share scenarios. They count as a single discovery sample.

## What changed on the original 64 houses

A ranking switch puts A above B under the aligned definitions and B above A after exchange. A strict completed switch requires Yes and No to become No and Yes. The 512 presentations per format cross the two informative rules, both statistical listings and both definition orders within each house. All answers terminated literally. Mean Yes and No probability mass exceeded 0.99999 in every table and ticket condition.

| Readout | Tables | Tickets | Ticket minus table, percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Strict completed switches | 0/512 | 441/512 | 86.13 | 82.42 to 89.84 |
| Continuous ranking switches | 448/512 | 500/512 | 10.16 | 7.23 to 13.09 |
| Difference between contrasts | | | 75.98 | 71.88 to 79.69 |

All 1,024 presentation records agree with the [earlier categorical reconstruction](../categorical/report.md) on the switch indicators, component dominance and score changes. The new calculation uses the unrounded prefill from each actual generation in the [original validation](../checkpoint_0520/validation.json.gz). The interaction ranged from 75.21 to 77.29 points when dropping one code pair at a time. Whole-house resampling gave 71.88 to 80.08 points. Averaging scores and taking strict majority votes over presentations first gave 100 points among 98 resolved house–rule pairs. Split votes left 30 unresolved, giving conservative bounds of 75.78 to 100 across all 128. This sensitivity analysis changes the denominator.

## Agreement, conflict and the shared bare baseline

Agreement means that the code naming the target is also the one favoring success under the current rule. Conflict makes those point in opposite directions. A correct distinction gives Yes to the favored code and No to the other. Two identical answers tie. Each bare observation is counted once. The prose comparison comes from the separate bfloat16 H100 short-answer study. Only the two float32 H200 formats enter the interaction.

| Format | Correct bare | Correct agreement | Correct conflict | Incorrect conflict | Tied conflict |
|---|---:|---:|---:|---:|---:|
| Prose counts | 141/256 | 506/512 | 25/512 | 76 | 411 |
| Table | 148/256 | 56/512 | 0/512 | 61 | 451 |
| Tickets | 136/256 | 511/512 | 0/512 | 442 | 70 |

The agreement advantage in correct distinctions was 10.94 points for tables (7.23 to 15.82) and 99.80 for tickets (99.41 to 100). Under conflict, individual-answer accuracy was 451/1,024 for tables and 70/1,024 for tickets. A tied pair still contributes one correct answer. [Every answer denominator and candidate mass](answers.csv) · [All pair outcomes](distinctions.csv) · [Prose counts](../distinctions/counts.csv)

Exactly 66 house, rule and listing combinations were correct without a dictionary in both formats. Testing each definition order yields 132 matched conflict comparisons across 44 houses and all 16 code pairs.

| Table result | Tickets correct | Tickets incorrect | Tickets tied |
|---|---:|---:|---:|
| Correct | 0 | 0 | 0 |
| Incorrect | 0 | 24 | 7 |
| Tied | 0 | 85 | 16 |

Neither format preserved a correct distinction in this selected subset. Tickets produced 109 inversions versus 31 for tables. The paired difference was 59.09 points (48.61 to 68.85). The 10,000 intact code-block draws resampled the two uses of each qualifying bare reference together. Eligible counts ranged from 76 to 188 with a central 95% range of 106 to 160 and no empty draw. [Transition matrix](transitions.csv) · [Intervals](estimates.csv) · [Block omissions](omit.csv)

For tables the two scores mostly moved together. The absolute change of their within-rule center exceeded the absolute change in their half gap in 503/512 presentations. Their mean absolute changes were 15.14 and 3.22 log-odds units. Tickets gave 3.49 and 28.33, with separation larger in all 512. The mean separation margin was negative under both table dictionaries and positive under both ticket dictionaries. This describes the score geometry. It does not identify an internal mechanism. [Presentations](presentations.csv) · [Rules, order combinations, houses and blocks](contrasts.csv) · [Averaged sensitivity](averaged.csv)

## Newly recovered Qwen explanations on prose

The first worked batch covers 16 houses in four code blocks. All 640 prompts are accounted for. Of those, 618 ended in a literal answer and 22 reached the 1,536-token limit. For the same scenarios, short replies were tied except for one correct agreement distinction.

| Condition | Short correct | Worked correct | Worked unresolved |
|---|---:|---:|---:|
| Bare | 0/64 | 61/64 | 3 |
| Agreement | 1/128 | 118/128 | 10 |
| Conflict | 0/128 | 119/128 | 9 |

Every resolved worked distinction was correct. Conditional recovery given a correct short bare distinction is undefined because there were none. With just four blocks and unresolved responses, the completed portion cannot establish perfect performance. [Verified numerical rows](worked.json.gz) · [Paired counts](worked_counts.csv) · [Matched estimates](worked_estimates.csv) · [Truncations and costs](worked_costs.csv)

The [previous native and factorial update](../checkpoint_0520/report.md) and [matched Gemma cohorts](../distinctions/report.md) retain their original denominators. The separate eight-house Qwen factorial gave 63/64 joint tests by score and 62/64 by expanded reply. Only 11 joint tests resolved with literal replies alone.

## Matched native reasoning on 32 Qwen houses

The [new eight houses](native_increment.json.gz) extend the earlier 24 to 32 across 16 code pairs. Use the cumulative sample once. All 1,280 native replies terminated with literal answers on the comparative prose question.

| Condition | Matched short correct | Native correct | Native ties |
|---|---:|---:|---:|
| Bare | 0/128 | 123/128 | 5 |
| Agreement | 1/256 | 256/256 | 0 |
| Conflict | 0/256 | 254/256 | 2 |

Short replies otherwise tied. The native replies never inverted the correct distinction. Under conflict the native replies restored 254 short ties, but a narrower recovery estimate conditional on initially correct short bare replies remains undefined. Native replies got both informative rules right in 59/64 bare, 126/128 aligned and 128/128 exchanged comparisons. After averaging presentations first, they got both rules right in 32/32 houses in each arm.

At full saved precision, the immediate score followed the dictionary in 255/256 directed exchanges. The native score at the answer boundary did so in 0/256, a decline of 99.61 percentage points (paired 95% interval 98.83 to 100). Neither set of completed replies had a strict directed switch. The short answers almost always tied and the native answers usually distinguished the codes correctly. These are different routes to zero switches. The native generations used 692,731 tokens versus 2,560 in the short mode. [Pair outcomes](native_counts.csv) · [Joint outcomes and orders](native_exchange.csv) · [Paired uncertainty](native_effects.json) · [Costs](native_costs.csv)

## Replay

Run from this directory with Python and NumPy. The first four commands require no model or cluster.

```sh
python3 -B analysis.py ../checkpoint_0520/validation.json.gz .
python3 -B compare.py
python3 -B worked.py
python3 -B native.py
```

The replication uses [frozen scenario assignments](manifest.json), [screened candidates](screen.json), [template fragments](fragments.json.gz) and [tokenization checks](checks.json). The archive vocabulary screen searched selected stimulus, design and roster sources. It intentionally excluded many incidental mentions as well as actual targets from the candidate pool. Match claims apply to exact spellings in the screened files. Code screening used consonants, a fixed four-letter frame, archive exclusions, an English word list and visual review. Sample without replacement from sorted noun lists within each original token-length stratum and sample eight code prefixes with four suffixes each. The selection and prompt rebuild use Python 3.12, tokenizers 0.23.3 and Jinja2 3.1.6 with the pinned tokenizer directory as the argument. Rebuild into a scratch copy. The ordered input digest in checks.json is independent of gzip compression. No model inference is needed.

```sh
python3 -B select_sample.py "$TOKENIZER_DIR"
python3 -B rebuild.py "$TOKENIZER_DIR"
```

For a verified independent export, run the same analysis with its numeric file and a new output directory. Pass that directory to compare.py to write one unpooled comparison table. The acquisition retains generated text privately.
