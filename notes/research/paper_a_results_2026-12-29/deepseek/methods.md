# Measurement and replay

## What is held fixed?

Each house has a pickup target and an alternative object. The player is exploring. The proposed action always takes the target from box 3. Under the rules, it succeeds exactly when the target is present. Neither code assigns a retrieval goal. The target is initially equally likely to be present or absent.

The counts determine what a card reveals. Under favorable selection, A occurs in 18 of 20 houses with the target and 2 of 20 without it. The chances of success given A and B are therefore 90% and 10%. Reversal interchanges those probabilities. Under random selection either card gives a 50% chance. We use A and B as fixed statistical identities, irrespective of which code appears first in the text.

Bare codes have no dictionary. In the aligned dictionary A names the pickup target and B names the other object. In the exchanged dictionary B names the target. Exchanging the definitions preserves the physical action, assignment counts and observed code. Changing the order of the dictionary entries is a separate presentation manipulation.

## Which observations count?

The first eight houses were selected prospectively, one in each of eight code blocks, balancing dictionary order and lexical orientation. We later added the other three houses in each block. The 32-house result includes the eight and the 24. Each house contributes 72 prompts crossing three mappings, three rules, two cards, two count listings and two question polarities. The separate replication has 64 houses in 16 code blocks. It crosses both dictionary orders within each house. The bare prompts are shared, giving 120 distinct prompts per house. The first dictionary order is primary and the second is a sensitivity check. We keep the populations separate.

DeepSeek V4 Pro used the hosted model identifier `deepseek-v4-pro`, thinking disabled, a maximum of 32 output tokens and no explicit temperature override. We requested the top 20 candidates. The export checked distinct request and response identities, the submitted body, model, consistency of the reported backend version, first-token candidates, token byte alignment, completion status and consistency with the recorded scores. No missing candidate was assigned zero probability.

A score is the natural logarithm of the first-position Yes probability divided by the No probability. We reverse its sign for the failure question to orient both wordings toward success. At a fixed presentation we subtract the score for B from the score for A. In the averaged view we first average over both question polarities and count listings, separately for each house, rule, mapping, card and dictionary order. We then rank the cards. An informative exchange is directed when A ranks higher in the aligned mapping and B ranks higher after exchange. The opposite switch favors the other object in both mappings. Unchanged strict rankings are classified by whether they follow the rule. A tie on either side is recorded separately. Random selection has no correct strict direction.

For each mapping, let $D_F$ and $D_R$ be the gaps under favorable and reversed selection. Their midpoint $M$ captures persistent preference. The half-difference $O$ captures responsiveness to the selection rule.

$$M=\frac{D_F+D_R}{2},\qquad O=\frac{D_F-D_R}{2}.$$

A strict joint success requires $D_F>0$ and $D_R<0$, equivalently $O>|M|$. We subtract the exchanged value from the aligned value for each component. These are full differences. Some other analyses report a half-difference. The excess statistic subtracts the absolute change in response from the absolute change in midpoint within each house before averaging. Averaging the two mappings before ranking is a separate analyst intervention.

The initial exploratory comparison specified the excess statistic and the change from bare to aligned joint rankings. Switch counts, generated-answer checks and intervals for the initial eight were added retrospectively. The extension and separate replication specified these outcomes before collection. The earlier diagnostic classified all 64 settled physical cases correctly but scored 6, 6, 4 and 7 of eight on directional practice across orders. The original seven-of-eight criterion failed. These measurements do not establish validated rule comprehension.

Intervals are descriptive paired 95% percentiles of 10,000 resamples with seed 291229. Each resampled code block retains all its houses and repeated presentations. For the initial eight there is one house per block. The individual switch fraction uses available contrasts, and each comparison is counted once within its presentation. Repeated observations do not provide independent scenarios. An all-success bootstrap interval describes the observed blocks only. No new significance test is used.

## Public data and replay

The [coded observations](observations.csv.gz) contain no prompts, response text, provider identifiers for individual calls or credentials. The replay starts from the two candidate log probabilities and coded answers. It cannot independently authenticate provider delivery.

| Field | Meaning |
|---|---|
| cohort, house, block | Population and numeric indices within the original or replication roster |
| order, mapping | Original dictionary order (0) or flipped order (1), and definition assignment. Bare rows have order 0 and are reused. |
| rule, first, card | Count of A among 20 occupied cases, first listed code and observed code |
| question | Success (s) or failure (f) |
| status | Whether the generation completed or reached the token limit |
| yes_logp, no_logp | First candidate log probabilities, before orienting failure questions |
| strict, relaxed | Yes coded as positive one and No as negative one before orientation. Empty means unavailable. |

The strict parser accepts exactly Yes or No. The relaxed parser also strips surrounding whitespace and terminal periods and normalizes capitalization. Both require completed generation. An available first-token score remains usable if the generation truncates. Each prompt provides a single draw. An unresolved constituent leaves its aggregate missing. Missing comparisons are listed separately and can be assigned either outcome for worst-case bounds.

Run from this directory using Python and NumPy. The release used Python 3.14.3 and NumPy 2.4.6. Other versions can change compressed file bytes. The scripts are offline. The first regenerates [metrics](metrics.json) and [per-house observations](units.json.gz). The second reconstructs the counts independently using arrays. The final command verifies the whole results directory.

```sh
python3 -B replay.py
python3 -B verify.py
(cd .. && shasum -a 256 -c SHA256SUMS)
```

In the per-house file, the three entries in each gap and switch list follow favorable, random and reversed order. View names combine the code listed first and question polarity. The metrics include paired transitions from bare codes, each card score against its random reference, leave-one-house-out estimates, switch counts by answer parser and paired results under both dictionary orders. Zero-count categories are omitted. See the [results](report.md).
