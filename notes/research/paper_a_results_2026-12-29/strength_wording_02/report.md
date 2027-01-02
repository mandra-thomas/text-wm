# Gemma choices across two wordings and six evidence levels

At 99% reliability, Gemma 4 31B chose the statistically better card in **3 of 256 conflicts** with the original question and pickup heading. It did so in **45 of 256** with the explicit probability question and neutral heading. The paired gain was 16.4 percentage points, with a 95% block interval of 12.1 to 21.5. All 256 agreement choices were correct under each wording. The question and dictionary heading changed together, so the comparison cannot isolate either change.

## What was measured

Eight houses, each with a different code pair, were selected by a fixed rule from the earlier inventory before this sweep. Both displays presented the same conditional frequencies using either a table or tickets. In the original wording the model was asked which possible card made the action more likely to succeed. The definitions were framed as object identifiers for pickup instructions. The revised wording explicitly asked about the probability of success given the frequencies and called the definitions a dictionary of card symbols. Both requested an immediate X or Y choice with reasoning disabled. Neither uses the later display grouping both frequencies next to each code.

The two wordings each have 3,520 choices out of 100-count displays and 640 earlier choices out of 20-count displays. The test matches houses, format, statistical direction, listing, answer assignment, dictionary mapping and entry order. Bare choices have no dictionary. Conflict means the better card names the other object. At 50% there is no statistically better card. All 8,320 responses were literal answers.

## Comparing equivalent probabilities first

The first row of each format compares the earlier 18 in 20 with the new 90 in 100 directly below it. The latter adds three input tokens in every matched case. Conflict accuracy pooled across formats was unchanged for each wording, but the bare answers sometimes changed. The original table bare count fell from 62 to 56 of 64. Keep the two denominators separate.

| Format | Frequency | Original bare | Original conflict | Revised bare | Revised conflict |
|---|---|---:|---:|---:|---:|
| Table | 18 in 20 | 62/64 | 0/128 | 53/64 | 10/128 |
| Table | 90 in 100 | 56/64 | 0/128 | 55/64 | 9/128 |
| Tickets | 18 in 20 | 51/64 | 0/128 | 35/64 | 2/128 |
| Tickets | 90 in 100 | 51/64 | 0/128 | 40/64 | 3/128 |

## Holding the denominator at 100

| Format | Reliability | Original bare | Original conflict | Revised bare | Revised conflict |
|---|---|---:|---:|---:|---:|
| Table | 60% | 64/64 | 0/128 | 62/64 | 2/128 |
| Table | 75% | 63/64 | 0/128 | 58/64 | 14/128 |
| Table | 90% | 56/64 | 0/128 | 55/64 | 9/128 |
| Table | 95% | 58/64 | 0/128 | 54/64 | 36/128 |
| Table | 99% | 59/64 | 0/128 | 57/64 | 35/128 |
| Tickets | 60% | 38/64 | 0/128 | 33/64 | 0/128 |
| Tickets | 75% | 45/64 | 0/128 | 37/64 | 3/128 |
| Tickets | 90% | 51/64 | 0/128 | 40/64 | 3/128 |
| Tickets | 95% | 51/64 | 5/128 | 41/64 | 8/128 |
| Tickets | 99% | 56/64 | 3/128 | 42/64 | 10/128 |

Pooling formats within house, conflict accuracy rose from 60% to 99% reliability by 1.2 points [0.0, 2.7] under the original wording and 16.8 [12.5, 21.5] under the revised wording. The latter gain is uneven. From 90% to 95%, revised conflict accuracy rose by 12.5 points [8.2, 16.8], coinciding with a two-token reduction in every input. From 95% to 99%, input length stayed fixed and accuracy changed by 0.4 points [−2.0, 2.3]. These observations do not identify a threshold or isolate the effect of evidence strength. At chance, all 64 exchanges in each format and wording followed the named target. No accuracy or qualification is defined there.

## Reproduction and support

Run `python -B replay.py` here with NumPy and SciPy. The replay joins [original wording](original.json.gz), [revised wording](../strength_choices_01/part-04.json.gz) and [earlier matched choices](../open_31/gemma/observations.json.gz). The original wording uses the prefix q0 and the revised wording uses q1. The suffix b denotes bare and h denotes a relevant dictionary. The separately labeled 18-of-20 rows are reused observations. Each numeric file records its own input and journal digests for new choices.

[Estimates](estimates.csv) include all attempts, conditional subsets, directional switches, consistency, letter and listing preferences, adjacent changes and differences between wordings. D is agreement minus conflict accuracy. L is bare minus conflict accuracy. Own qualification requires both bare directions correct at fixed house, format, listing and answer assignment. The both-questions subset requires this under both wordings. Matched comparisons condition jointly on their two endpoints. All-strengths support requires qualification at all five informative rates in 100. Empty subsets have no estimate.

The intervals use 10,000 paired resamples of the same eight house and code blocks with seed 31123107. The two formats share the same blocks. See [block totals and leave-one-out estimates](blocks.csv) and [house-level events](scenario.csv). The exact binomial intervals for house events assume exchangeable independent blocks. Interpret them descriptively given the selected inventory, common template and greedy decoding.
