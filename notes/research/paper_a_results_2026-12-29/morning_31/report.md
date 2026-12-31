# Paper A · Matched calculations, direct choices and independent pilots

Verified batches through 09:48 UTC on 31 December 2026. The question is whether changing what a code denotes changes a forecast when the evidence stays fixed. In agreement trials, the name and evidence favor the same option. In conflict trials they favor opposite options. Bare trials omit the dictionary. The experiments below use different response formats and units of analysis.

## Does Gemma recover on a direct choice?

In each trial the model chooses between two forecasts labeled X and Y. We reused the short choice on the identical item, including the assignment of forecasts to letters. The first five complete native reasoning batches cover 10 of 16 houses. All 800 requested choices in those houses count in the denominators. Only a literal correct letter earns credit.

| Evidence | Condition | Short correct | Native correct | Native nonliteral |
|---|---|---:|---:|---:|
| Table | Bare | 79/80 | 80/80 | 0 |
| Table | Agreement | 160/160 | 142/160 | 18 |
| Table | Conflict | 0/160 | 103/160 | 57 |
| Tickets | Bare | 61/80 | 80/80 | 0 |
| Tickets | Agreement | 160/160 | 156/160 | 4 |
| Tickets | Conflict | 0/160 | 141/160 | 19 |

Every literal native choice was correct. The 98 nonliteral replies make the completion rate part of the result. The 95% block bootstrap intervals for conflict accuracy are 51.3–76.3% with tables and 83.0–92.9% with tickets. Requiring both short bare directions correct at fixed house, listing and letter assignment leaves 100/156 versus 0/156 for tables and 74/84 versus 0/84 for tickets, native versus short. This conditions on the baseline and changes the population. Only 97/160 table and 139/160 ticket exchanges had two literal native choices. None of those resolved exchanges switched toward the name.

[Counts](choice/summary.json) · [Matched estimates and intervals](choice/gemma-estimates.csv) · [Leave-one-block-out checks](choice/gemma-omissions.csv) · [Replay](choice/replay.py)

## Does working through the calculation help on separate Yes/No questions?

All 16 houses are complete in all three modes. Each pair asks about both possible codes at a fixed house, evidence direction, listing and dictionary order. A correct conflict pair requires both answers to follow the evidence. Each mode has 640 individual answers per format, including bare and agreement trials. All were literal.

| Mode | Table conflict pairs | Ticket conflict pairs | All table answers | All ticket answers |
|---|---:|---:|---:|---:|
| Short | 0/128 | 0/128 | 348/640 | 345/640 |
| Visible calculation | 117/128 | 128/128 | 617/640 | 639/640 |
| Native reasoning | 128/128 | 128/128 | 639/640 | 640/640 |

Visible calculation repaired most table errors and all ticket conflict pairs. The literal response problem in direct choices did not occur here. The [paired counts](matched/paired_rules.csv) reuse the earlier short and native observations. Only 960 additional visible calculations were needed to complete the public record. [Replay](matched/replay.py) · [Pair construction](matched/paired_rules.py)

## Independent short-answer pilots

Each model completed 1,280 literal Yes/No replies on the same 16 houses. For each house, listing and format, the strict bare check requires all four combinations of observed code and evidence direction to be correct. Every pilot scored 0/64. Individual bare accuracy was 143/256 for Mistral and 128/256 each for Llama and OLMo. Under the prespecified bare-only ranking, Mistral and Llama were selected for expansion, with Llama ahead of OLMo by the alphabetical tie break. These pilots cannot demonstrate that a dictionary overrode reliable bare performance. They do not test independent models on X/Y choices.

[Selection receipt](pilots/selection.json) · [Bare accuracy](pilots/bare.csv) · [Mapped outcomes](pilots/pair_accuracy.csv) · [Intervals](pilots/intervals.csv) · [Replay](pilots/replay.py)

## Count prose and complementary questions

In count prose, Gemma gave correct literal answers for both codes in 512/512 conflict pairs with visible calculation versus 25/512 short. Native reasoning covered 52 of 64 houses and gave 416/416 versus 21/416 on those same houses. Qwen covered all 64 houses. It scored 487/512 with visible calculation, 507/512 with native reasoning and 0/512 short. The other 25 Qwen calculation pairs were unresolved. Across all conditions 90 of its 2,560 calculation replies reached the length limit. [Counts](prose/counts.csv) · [Coverage](prose/costs.csv) · [Replay](prose/replay.py)

A separate eight-house pilot combines complementary success and failure questions before ranking the two codes, averaging over listings. Correct conflict rankings rose from 10/16 to 16/16 for Gemma and from 0/16 to 16/16 for Qwen with native reasoning. These are scores at the answer position. Strict final answers were available on 276/384 and 216/384 Gemma prompts with reasoning off and on, respectively, and 384/384 and 359/384 for Qwen. The eight houses include six already reported. [Gemma](order/gemma.json) · [Qwen](order/qwen.json) · [Replay](order/replay.py)

## Reproduction

From this directory run each linked replay with Python and NumPy, then run matched/paired_rules.py. Keep the surrounding results tree intact for earlier observations and shared analysis code. The pilot replay rebuilds the bare selection input and verifies its digest before computing mapped outcomes. The direct-choice intervals use 10,000 resamples of the original code blocks, retaining all linked observations within each block. Interim estimates may change when further batches arrive. Numerical records omit generated text and private reasoning.
