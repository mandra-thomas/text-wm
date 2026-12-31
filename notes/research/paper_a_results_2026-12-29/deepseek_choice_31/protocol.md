# DeepSeek V4 Pro direct card choices

Frozen on 31 December 2026 before any hosted direct choices. This is a prospective replication of the [Gemma finding](../rule_controls/report.md) at commit `c20ccd5306b8d53ae7b649c23159c24038fac6b0`. Its selection followed the Gemma result. The [strict baseline analysis](../choice_audit/report.md) was also known before collection.

## Primary behavioral test

The proposed pickup stays fixed. The card has not been read. The question asks which possible code would make the pickup more likely to succeed. The model must select X or Y. A separate earlier question asks whether one observation is more favorable than another using Yes or No. Another uses X and Y for success and failure. Neither supplies an answer to this question.

Use exactly the 1,280 Gemma system and user message pairs, bound to the [original identifiers and message hashes](../behavioral_rules/bindings.jsonl.gz). Sixteen scenarios represent 16 code blocks. Each scenario crosses tables and tickets, the two informative assignment directions, both code listings and both assignments of the response labels. Each combination has one bare presentation and two dictionary mappings in both entry orders. There is no neutral assignment in this study. Use the hosted chat interface, thinking disabled, 32 output tokens, no temperature override, and up to 20 candidates at the first visible position. Local chat templates differ by model.

The positive sign denotes code A. The sign of the favored code follows the statistical assignment. The sign of the named code follows the dictionary, with zero reserved for the bare condition. The X assignment records which code X selects. For the literal endpoint decode only completed replies exactly equal to X or Y. For the relaxed endpoint allow surrounding whitespace, letter case and terminal periods. Keep empty, malformed, ambiguous, truncated, invalid, unavailable and unattempted responses separate. The candidate endpoint uses the sign of the difference in visible log probabilities for X and Y after label decoding. Both candidates must be in a valid visible list. Equal scores remain tied. Yes and No scores are never used as X and Y scores.

Report statistical correctness, name following, first listing and label preference. Separate agreement from conflict. Under a directed switch the selected code changes from A to B when the target definition moves from A to B. A reverse switch goes the other way. Invariance compares decoded code identity after interchanging X and Y with everything else fixed. Each format has 128 bare choices, 256 agreement choices, 256 conflict choices and 256 dictionary exchanges.

A strict setting requires two correct bare choices, one in each statistical direction, at fixed scenario, format, listing and X assignment. Score mapped choices on those same settings. The stricter house filter requires all eight bare answers in a format to be correct. No filter changes collection. The primary comparison includes every prespecified setting. Eligibility and response availability are separate in [the estimates](estimates.csv). Missing observations contribute to the eligible denominator but not the resolved estimate. For a binary success rate its lower bound counts only observed successes among eligible trials. The upper bound also counts unresolved trials as possible successes.

## Matched reasoning

The hosted high reasoning setting allows 8,192 output tokens. It uses the identical messages. The initial complete scenario is 52. The subsequent resource-dependent order is 33, 21, 13, 39 and 27. These are the first six distinct blocks in the [frozen shuffle](design.json.gz), with one scenario per block. Each contributes all 80 cells. The initial decision uses existing informative reasoning costs. Estimate subsequent cost from measured token usage including truncations after each complete scenario. Require capacity for the full next block and a forecast with a 25 percent allowance. Reconsider a resource deferral once if the original accounting reconciliation releases capacity. No accuracy, format or sign determines continuation. An incomplete block stays visible.

Compare matched changes in bare, agreement and conflict accuracy, both mappings correct and directed switching. Also require correct choices under both mappings together with both bare directions on settings that passed the short bare test. The two modes differ in compute, token allowance and the point at which scores are measured.

## Binary relevance control

The completed 64-house hosted study used different object and code inventories from the fresh Gemma choice study. For this control take the same 16 scenario indices on the **hosted binary inventory**. Reuse all 1,280 corresponding short replies. Replace only the two dictionary nouns for 1,024 mapped prompts. Match each replacement in isolation and in its definition context and verify unchanged full user-message length with the pinned public DeepSeek V4 Pro tokenizer. The permutation of unrelated names has no privileged target direction.

Compare individual Yes or No changes under each exchange. Report the paired difference, distinctions between the two observed codes, ties and inverted rankings alongside bare performance. Candidate distinctions compare the two Yes minus No log-probability differences. An individual candidate change uses a change of sign. This control addresses relevance and cannot separate lexical overlap from reference.

## Uncertainty and replay

Each interval is a percentile interval from 10,000 paired resamples of complete code blocks with seed 291529. Each resample carries all conditions and eligibility indicators for its blocks. Recompute ratios after summing counts. An empty denominator stays undefined. Report empty draws and suppress intervals with fewer than two contributing blocks. See [single-block omissions](omissions.csv). Interpret early subsets as descriptive.

Run `python -B replay.py` in this directory with NumPy and the full results checkout. It joins the [coded observations](observations.json.gz) to the design, verifies the frozen Gemma bindings and uses the earlier hosted analysis for the cumulative binary reasoning snapshot. In the coded file a positive answer means X for direct choices and Yes for binary replies. The replay decodes X and Y before estimation. The score is the unrounded visible log-probability difference in label order. No model access is needed.
