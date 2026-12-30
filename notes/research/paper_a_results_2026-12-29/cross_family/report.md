# Does the completed-answer pattern extend beyond Gemma?

**Evidence through 30 December 2026, 15:25 UTC.** Only Gemma has two complete open-model samples of generated table and ticket answers. Its result replicates across inventories. The new independent-family runs have entered the queue. There is no cross-family completed-answer conclusion yet.

## What changed when the dictionary changed?

Each house has two possible card codes. The experiment holds the proposed pickup and statistical assignment fixed while exchanging which code denotes the object. A *directed switch* requires preferring A before the exchange and B afterwards. For generated answers that means Yes then No across the two codes, followed by No then Yes. A score compares the two codes by their Yes versus No log odds. The unrestricted first token is also recorded separately. Only a generated, terminated reply can supply a completed choice.

The primary interaction subtracts the ticket-minus-table change in score switches from the ticket-minus-table change in completed switches. Counts below use matched exchanges, with both listing and dictionary orders retained.

| Checkpoint and inventory | Exchanges per format | Score switches, table | Score switches, tickets | Completed switches, table | Completed switches, tickets | Interaction in percentage points, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Gemma 4 31B original | 512 | 448 | 500 | 0 | 441 | 75.98 [71.88, 79.69] |
| Gemma 4 31B independent | 512 | 463 | 498 | 0 | 453 | 81.64 [78.52, 84.96] |
| Gemma 4 31B common 16, part of independent | 128 | 119 | 125 | 0 | 115 | 85.16 [77.34, 92.19] |
| Qwen3.8 27B original, score pass only | 512 | 512 | 510 | unobserved | unobserved | unavailable |

All 10,240 Gemma completions were literal. The archived original Gemma score run reproduced the same switch counts as the generation pass and is excluded from the sample size. The independent code-block bootstrap here uses its own seed, so percentile endpoints can differ slightly from the earlier release. Both full point estimates agree exactly.

**Qwen3.8 demonstrates a limit of score-based interpretation.** The unrestricted winner was Yes for all 1,024 bare prompts and every mapped table prompt. It was No for only 44 of 2,048 mapped ticket prompts. No winner pair switched in the strict direction, although 44 individual ticket winners changed. Yes and No together carried mean probability 0.912 on tables and 0.883 on tickets. Every bare winner pair tied. This provides no basis for claiming loss of demonstrated completed-answer competence. The archive has no generated replies for these Qwen3.8 cells.

## What the Gemma answers follow

The statistical rule predicts Yes when the observed code favors success. The name rule predicts Yes when that code denotes the object. The agreement rule predicts Yes when the code denoting the object is also the statistically favorable code, regardless of which card is observed. Each row below has 2,048 mapped replies. Advantage compares agreement against name for tables and name against agreement for tickets.

| Sample | Format | Statistical | Name | Agreement | Advantage in percentage points |
|---|---|---:|---:|---:|---:|
| Original | Table | 1,019 | 1,141 | 1,877 | 35.94 |
| Original | Tickets | 1,093 | 1,977 | 965 | 49.41 |
| Independent | Table | 1,007 | 1,153 | 1,881 | 35.55 |
| Independent | Tickets | 1,083 | 1,989 | 967 | 49.90 |

The advantage has the same sign in every code block. The two alternatives disagree only when the statistically correct choice is No. On that half of the independent sample, the advantages are 71.09 and 99.80 points. On independent tables, favoring the first statistical code matched 907 replies and favoring the first definition matched 993. For tickets those counts were 1,081 and 1,067. First-listed and gold are confounded. The color control remains outstanding. These are retrospective descriptions of Gemma behavior. They are fixed prospective predictions for the newly queued models.

Zero table switches masks substantial movement. Both answers changed together in 368 original and 364 independent table exchanges. Exactly one changed in 117 and 129. Neither changed in 27 and 19. That gives 853 and 857 changed individual answers out of 1,024. For tickets, all remaining exchanges after the directed switches were one-answer changes, 71 and 59. See the [full matrices](transitions.csv) and [alternative rules](rules.csv).

## What survives a bare competence check?

A listing qualifies when all four bare replies are correct under both assignments and both observed codes. In the independent sample, Gemma got 407 of 512 individual bare table answers right and 310 of 512 ticket answers right. Of 256 bare pairs per format, tables had 151 correct, zero inverted and 105 tied. Tickets had 131 correct, 77 inverted and 48 tied.

Only 48 of 128 table listings qualified, spanning 35 houses and 15 blocks. On the 192 corresponding dictionary conflicts, 30 pairs inverted and 162 tied. For tickets, eight listings qualified across six houses and five blocks. Of 32 conflicts, 30 inverted and two tied. No conflict pair remained correct in either subset. Conditioning on both listing orders leaves 13 table houses and two ticket houses. Repeated presentations do not create more eligible houses.

Only four listings qualified in **both formats** in the independent inventory, spanning three houses and two blocks. The original sample has two such listings in two blocks. Requiring both orders as well leaves one independent house and no original house. The unconditional interaction is well measured within these samples. The jointly conditioned comparison has too little independent coverage for a broad claim.

## Newly verified reasoning result on count prose

An additional four houses contributed 160 native replies. The combined 12 houses now have 480 literal native replies and their exact short counterparts. When definitions conflict with the statistical rule, short replies gave 4 correct, 17 inverted and 75 tied pairs of 96. Native reasoning gave 96 correct. For agreeing definitions, correct pairs rose from 95 to 96 of 96. For bare codes they rose from 24 to 48 of 48. Strict directed reply switches fell from 17 to zero of 96, and score switches from 76 to zero. The [paired numerical results](native_exchange.csv) and [uncertainty estimates](native_estimates.csv) cover this interim sample. This is evidence of recovery under count prose. The matched table and ticket reasoning experiment is still pending.

## Acquisition status

| Checkpoint or control | Current evidence and remaining work |
|---|---|
| Llama 3.1 8B Instruct | 1,280 replies queued on ICE, no verified outputs |
| Mistral 7B Instruct v0.3 | 1,280 queued on ICE, no verified outputs |
| OLMo 2 1124 7B Instruct | 1,280 queued on ICE, no verified outputs |
| Qwen3 8B and Qwen3.5 9B | 1,280 per checkpoint staged behind the three independent pilots |
| Expansion | Two independent families to receive 3,840 additional replies each, selected from bare outcomes only |
| Matched Gemma deliberation | First native and explicit-calculation batches queued on Futurama. Each mode calls for 1,280 replies |
| Matched Gemma filler | 256 unique neutral prompts staged on Futurama, matching all 1,024 dictionary presentations in token length |
| Other Gemma controls | 1,024 unrelated definitions, 640 blue-first tickets, 640 reversed-state tables, 640 transposed tables, 1,280 direct comparisons and 2,560 fresh prose prompts staged behind deliberation |

The prior seven-checkpoint ordinary-request experiment uses a different intervention. All seven common-protocol prose dictionary score jobs are pending separately on ICE. Two Qwen worked-prose batches and a separate Gemma answer-position batch were running. The earlier [second Gemma answer-position tranche](https://github.com/mandra-thomas/text-wm/tree/d4271f8fdc5084c34670d07d2731a93f975fb8a5/notes/research/targeted_evidence_2026-12-28/gemma_U) has been released separately. The hosted [DeepSeek interim series](../deepseek_formats_1236/report.md) has 428 verified completions, with a further uncertain request excluded. No additional hosted calls were commissioned here.

The five pinned small models had complete weight shards available. The cache checks found no verified independent 20–40B instruction checkpoint suitable for this run. A tokenizer alone was insufficient. Each small checkpoint uses its native template, BF16 weights on H100, greedy decoding with a 128-token cap, one prompt at a time, and FP32 log normalization. Qwen thinking is disabled in the template. The Gemma reference and filler use FP32 computation on H200. Native settings alone cannot establish absence of visible reasoning. Raw texts remain private. The analysis records extra text and simple reasoning cues for review. They do not prove deliberation.

## CPU reproduction

From this directory, run `python -B analysis.py` and `python -B native.py` with NumPy and the sibling results folders present. The first rebuilds the common tables from the [original replies](../checkpoint_0520/validation.json.gz), [independent replies](../replication_2026-12-30/replication.json.gz) and archived score runs. The second combines the [new batch](native_increment.json.gz) with earlier count-prose results. The [design](design.md), [selection code](select_panel.py), [parser](parser_cf.py), [checkpoint revisions and candidate tokens](models.json) and [input commitments](plan.json) identify the prospective protocol. The [filler comparisons](filler.py) await actual measurements.

The [block estimates](blocks.csv) and [intervals](intervals.csv) preserve all presentations in 10,000 paired resamples of code-pair blocks. All intervals are descriptive. The [bare counts](bare.csv), [eligibility](eligible.csv), [pair classifications](pair_accuracy.csv), [switches](switches.csv), [interaction](interaction.csv) and [coverage](coverage.csv) keep listings, conditions and readouts separate. The score readout uses the original log probabilities. A second analysis rounds each to six decimal places. Both yield the same Gemma interactions. The winner denotes the unrestricted top token. Literal and explicit readouts require a completed generation. Empty estimates indicate missing support. The 16-house Gemma panel is a subset, and each model remains a separate analysis.
