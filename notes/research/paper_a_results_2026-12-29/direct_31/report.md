# Matched direct choices and the evidential wording study

We asked which of two possible unread cards would make a fixed pickup more likely to succeed. In conflict trials, the dictionary names the pickup target under the less favorable card. A letter selects a code, and the code assigned to each letter is counterbalanced. We paired every native response to the earlier short response on the identical messages. This is the original question and original dictionary heading.

**Gemma gave the correct code on 405 of 512 conflict trials under the original one-letter rule, compared with zero immediately.** All 107 remaining responses ended with a unique, explicit line selecting the correct code. Counting those lines retrospectively yields 512 of 512. The distinction matters because a system requiring a literal letter would still reject those replies.

The first six fixed batches covered 12 houses. On their 384 conflict trials the immediate response was correct zero times, native literal scoring gave 299 correct, and 85 other responses ended with an explicit correct line. The final two batches added 128 conflict trials, with 106 correct literal replies and 22 further correct endings. These are nested observations. The complete panel supersedes the interim one.

| Evidence and condition | Short correct | Native literal correct | Native correct including explicit final lines |
|---|---:|---:|---:|
| Tables without definitions | 123/128 | 128/128 | 128/128 |
| Tables in agreement | 256/256 | 230/256 | 256/256 |
| Tables in conflict | 0/256 | 171/256 | 256/256 |
| Tickets without definitions | 103/128 | 128/128 | 128/128 |
| Tickets in agreement | 256/256 | 251/256 | 256/256 |
| Tickets in conflict | 0/256 | 234/256 | 256/256 |

The 95% paired block interval for the change in literal conflict accuracy was 57.0 to 76.6 percentage points for tables and 87.5 to 94.9 points for tickets. Combined, the gain was 79.1 points with an interval of 73.4 to 84.6. The two formats share houses. Resampling uses 10,000 draws over the same 16 code blocks with seed 311226. A perfect observed rate has no empirical bootstrap variation and does not guarantee performance on new houses.

## What happens after a correct bare choice?

Holding house, format, listing and letter assignment fixed, the short answer selected the statistically favored code under both opposing rules in 59 of 64 table settings and 39 of 64 ticket settings without definitions. On those same settings with conflicting definitions, short responses got 0/236 and 0/156 correct. Native literal responses got 157/236 and 144/156. Counting unique explicit final lines recovered all 392. This subset selects on immediate baseline performance. Unconditional results remain primary.

## Answer extraction, cost and collection

The original literal endpoint requires a terminated visible answer consisting of X or Y after trimming whitespace. The separate [retrospective extractor](extract_rule.py) accepts a longer terminated response only when its last line has the exact form `Answer: X` or `Answer: Y` and there is just one explicit letter-answer marker. Repeated markers, ambiguous endings and length stops remain unresolved. All 1,280 native responses ended normally. There were 1,142 literal replies and 138 longer replies with unique final lines. Total generated tokens were 1,355,348 native and 2,560 immediate. Conflict trials alone used 623,228 native tokens. Native reasoning changes the chat template and response behavior, so these data alone cannot isolate the causal role of additional computation.

The fixed inventory assigned two houses to each of eight batches before native collection. The first batch allowed concurrent dispatch after the first four technically verified rows. The controller used available slots, input checks, saved progress and exit status. It did not inspect accuracy to release further work. All eight original batches completed once, without continuations.

## Audit and reproduction

We checked message identity, prompt hashes, model and precision receipts, decoding and journal digests. An independent extraction from the journals agreed with all 1,280 records and all 138 explicit endings in the [complete release](../complete_choice_31/report.md). The [batch receipts](checks.json) record the house assignments and hashes. The stop counts use the verified normal endings for this fixed panel. Run [replay.py](replay.py) with NumPy in this checkout to rebuild [counts and costs](counts.csv), [paired intervals](intervals.csv) and [block contributions and omissions](blocks.csv) from the earlier numerical exports. Reapplying the text extractor requires the private journals. An explanation may precede a correct ending. This audit does not assess the reasoning in that explanation.

## Prospective follow-up, frozen before the new open-model responses

An instruction about pickup and a question about which card makes pickup more likely could jointly suggest a request to name the object. To test this reading, we cross the original and explicitly evidential questions with the original and neutral headings. [Exact wording and inventory](design.json) specify the two manipulations. Everything after the heading's colon stays fixed. The same two possible cards, action, tables and tickets, statistical directions, statistical listings and letter assignments appear throughout. Dictionaries cross both mappings and both entry orders. Without definitions each question needs one baseline, shared across its two headings. Gemma reuses 1,280 known responses and needs 3,328 new immediate choices. Qwen3.8 receives all 4,608 choices. Both use greedy FP32 inference with native reasoning disabled.

The primary outcome is conflict accuracy for the explicit question with the neutral heading and its change from that question's bare accuracy. Report agreement and conflict separately, their difference, and how that difference changes under each manipulation and their interaction. The interaction subtracts the heading effect under the original question from the heading effect under the evidential question. Count unsuccessful or unresolved outputs against the planned denominator. Report validity, label and listing consistency, directed changes following the named object, and statistical accuracy preserved across both mappings. Retain all models. Also report the settings passing both bare directions for each question and their common subset. Use 10,000 paired bootstrap draws of 16 house and code blocks with seed 291529, plus single-block omissions. These uncertainty summaries describe variation among the sampled blocks.

Llama 3.1 8B, Mistral 7B v0.3 and OLMo 2 7B each receive 512 bare choices in BF16. Before inspecting mapped responses, rank by settings correct under both directions, individual successes, valid answers, shorter elapsed allocation time and finally model key. The leading model receives the 4,096 mapped trials. The earlier score-based selection remains separate. If it chooses another model, that model receives the 1,024 original mapped trials. Family selection limits generalization.

For both original and fully neutral comparisons, Gemma's unrelated definitions and neutral filler match every corresponding dictionary's rendered token count. All 2,048 differences for each control were zero. There are 512 distinct filler prompts, reused through matched links. Neither unrelated permutation denotes the target. Compare changes from bare accuracy and the frequency of code changes under exchange. Standalone comprehension probes for Gemma and Qwen cross headings, mappings, entry orders and object labels. Require both symbols identified correctly at the matched setting, and show coverage and conflict performance where both bare directions also pass. Three further Gemma questions use a neutral heading. The question about physical presence is a distinct target formulation even though success is deterministic. None of these planned follow-ups contributes to the native results above.
