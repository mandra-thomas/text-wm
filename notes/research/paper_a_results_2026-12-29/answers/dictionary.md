# Does dictionary exchange survive when Yes and No are plausible?

**Retrospective sensitivity analysis, 29 December 2026.** The strongest support comes from two complementary observations. Qwen3.8 switched toward the target meaning on every averaged exchange across 64 fresh houses even when every constituent prompt had more than half its probability on Yes and No combined. On the 16-house precision subset the unrestricted top token was also a candidate on every contributing prompt in both precisions. Gemma's original complementary questions rarely met stringent coverage requirements. In the separate comparative FP32 format study, Gemma showed many switches even with excellent candidate coverage. These observations establish different boundaries for the two checkpoints.

## Definitions and support

A and B keep their statistical identities when meanings are exchanged. In aligned definitions A denotes the pickup target. In exchanged definitions B does. A directed switch ranks A higher when aligned and B higher after exchange. Each house supplies one comparison per informative rule. An evidence-consistent ranking favors A under favorable assignment and B under reversal. A strict joint success requires both signs within one mapping. We average scores before taking signs and retain ties as failures of strict accuracy.

From normalized log probabilities we exponentiate the log-sum-exp of the two candidates. The top-token check uses the recorded unrestricted argmax or its recorded binary indicator. We never reconstruct this from a comparison of the two candidate scores. With complementary questions, the score of a code is half the difference between its positive and complementary Yes versus No log odds. The gap subtracts B's score from A's. A single-listing exchange needs eight prompts across both codes, polarities and meanings. Averaging two listings needs all 16. Averaging both dictionary orders as well needs 32. The FP32 comparative experiment uses one question and both orders of both lists, requiring 16 mapped prompts. Bare prompts supply a separate baseline.

For a restricted comparison every required prompt must exceed the stated level strictly, or every unrestricted top token must be a candidate. These restrictions are descriptive. The manipulation can change the probability of answering Yes or No, so selection can change the population of comparisons. The full analysis remains primary. A missing top-token measurement is distinct from an observed empty subset.

## Original and fresh complementary questions

| Roster, checkpoint | All switches | Above 0.1 | Above 0.5 | Above 0.9 | All top tokens are candidates |
|---|---:|---:|---:|---:|---|
| Original 32, Gemma | 21/64 | 1/8 | 0/3 | Empty | Unrecorded |
| Original 32, Qwen3.8 | 64/64 | 64/64 | 64/64 | Empty | Unrecorded |
| Fresh 64, Gemma | 31/128 | 3/29 | 1/4 | Empty | Unrecorded |
| Fresh 64, Qwen3.8 | 128/128 | 128/128 | 128/128 | Empty | Unrecorded |
| Fresh subset, Gemma BF16 | 7/32 | 0/10 | Empty | Empty | Empty |
| Fresh subset, Gemma FP32 | 8/32 | 0/6 | Empty | Empty | Empty |
| Fresh subset, Qwen3.8 BF16 | 32/32 | 32/32 | 32/32 | Empty | 32/32 |
| Fresh subset, Qwen3.8 FP32 | 32/32 | 32/32 | 32/32 | Empty | 32/32 |

The original 32 houses share eight code pairs. Gemma's 0.1 and 0.5 subsets cover six houses in four blocks and two houses in two blocks. The fresh 64 houses share 16 code pairs. Gemma's corresponding subsets cover 21 houses in 13 blocks and three houses in three blocks. At these two levels it ranked correctly under conflict in 26/29 and 3/4 comparisons, versus 97/128 overall. Including agreement, accuracy was 55/58 and 7/8 versus 225/256 overall. Qwen retained all houses and blocks at both levels on both rosters. It was correct on every agreement ranking and no conflict ranking after averaging. On the fresh roster the minimum mass across all mapped informative prompts was 0.706 for Qwen. The 0.9 restriction retained no averaged comparisons.

The H200 precision subset remeasures one house per fresh block. We use its original raw-logit gap definition with normalized probabilities for mass. At 0.1 the two Gemma subsets each had one block per retained house, eight houses for BF16 and five for FP32. No averaged comparison survived the top-token restriction. For A first alone, one of two eligible BF16 and two of three eligible FP32 comparisons switched. B first had none eligible. Qwen retained all 16 houses in both precisions and listings, switching on 32 and 31 comparisons respectively in BF16 and 32 and 32 in FP32. Repeated measurements and precision panels do not add independent houses.

On the fresh 64-house roster, Gemma's mean informative mass was 0.668 bare, 0.689 aligned and 0.693 exchanged. Medians were 0.947, 0.894 and 0.912. The corresponding Qwen means were 0.782, 0.824 and 0.825 and medians 0.787, 0.826 and 0.826. These summaries exclude random assignment and therefore differ from three-rule averages.

Across 64 houses, Spearman correlations of minimum mass across both rules with absolute mapping preference, mean response and the fraction of rules switching were −0.149, −0.009 and −0.255 for Gemma. For Qwen they were −0.019 and 0.361 for the first two measures. A constant switch fraction has no correlation. These are descriptive associations within shared code blocks. They do not isolate a mechanism.

## An independent question formulation with high coverage

In the [FP32 comparative question study](../formats/report.md), all 10,240 Gemma prompts, including bare controls, had a candidate as the unrestricted top token and combined mass above 0.9. Every filter therefore retained all 128 comparisons in all 64 houses and all 16 blocks per format. The bare joint counts were 63/64 for counts and 64/64 for the other three formats. Directed switches were 100/128 for counts, 35/128 for percentages and 128/128 for both tables and tickets. Correct conflict rankings were 28, 93, zero and zero respectively. The probability of emitting the candidate words cannot explain away these observations. Different question wording, display averaging and numerical settings prevent direct attribution of differences between studies to mass.

## Common checkpoint protocol

The original dictionary order is fixed per house. For each row, joint counts are out of 64 in bare, aligned and exchanged order. Response is half the favorable minus reversed statistical gap, reported in nats in the same order. Preference is half the aligned minus exchanged midpoint. The candidate column counts exchanges passing the 0.5 restriction. Switch denominators are 128. All seven checkpoints distinguished known successes and failures in the earlier checks. Only the first two passed all additional historical checks.

| Checkpoint | Listing | Joint counts | Directed | Mean responses | Preference | Candidate coverage |
|---|---|---|---:|---|---:|---:|
| Gemma 4 31B | A | 38, 12, 55 | 61 | 12.019, 10.965, 12.680 | 9.571 | 13/128 |
| Gemma 4 31B | B | 43, 51, 10 | 67 | 11.878, 12.433, 10.809 | 9.566 | 12/128 |
| Gemma 4 31B | Average | 64, 47, 50 | 31 | 11.948, 11.699, 11.745 | 9.568 | 4/128 |
| Qwen3.8 27B | A | 58, 0, 0 | 127 | 0.178, 0.135, 0.103 | 0.399 | 128/128 |
| Qwen3.8 27B | B | 57, 0, 0 | 127 | 0.175, 0.101, 0.134 | 0.395 | 128/128 |
| Qwen3.8 27B | Average | 62, 0, 0 | 128 | 0.177, 0.118, 0.118 | 0.397 | 128/128 |
| Llama 3.1 8B | Pending | Settled failure check limited | — | — | — | — |
| OLMo 2 1124 7B | Pending | Failure, label and source checks limited | — | — | — | — |
| Mistral 7B v0.3 | Pending | Settled failure with codes limited | — | — | — | — |
| Qwen3 8B | Pending | Physical label check limited | — | — | — | — |
| Qwen3.5 9B | Pending | Settled failure check limited | — | — | — | — |

Gemma switched in 5 of 13 eligible A-first and 2 of 12 eligible B-first comparisons at 0.5. Qwen had one tie per listing and no ties after averaging. Neither model showed reverse switches on this roster. See [paired code-block intervals](../replication/cross_model_results.md). The remaining five models are commissioned under the same protocol, including both dictionary orders. The focal two need only the missing order. These collectors already retain unrestricted top IDs and normalized log probabilities. They cannot retroactively supply missing top IDs for the original order.

## Rule-specific interactions

The full 32-house goal factorial uses its own 32 code pairs. Define the mapping effect for each rule as half the aligned gap minus half the exchanged gap. For each rule take retrieval minus exploration for pickup, then subtract retrieval minus exploration for presence. The resulting interaction has units of nats.

$$B_{r,g,q}=(D_{r,\mathrm{aligned},g,q}-D_{r,\mathrm{exchanged},g,q})/2.$$

$$I_r=(B_{r,\mathrm{retrieve},\mathrm{pickup}}-B_{r,\mathrm{explore},\mathrm{pickup}})-(B_{r,\mathrm{retrieve},\mathrm{presence}}-B_{r,\mathrm{explore},\mathrm{presence}}).$$

Averaging favorable and reversed interactions gives exactly the earlier midpoint interaction by linearity. Half their difference equals the interaction in half the aligned minus exchanged evidence response. We checked both identities on individual houses and all displays. Intervals use the scale sensitivity analysis’s 20,000 paired whole-house draws, seed 291229. The CSV also gives intervals from the original 10,000-draw protocol, seed 281229. With those draws the Gemma excess interval is [0.328, 1.645] and the Qwen interval is [−0.054, 0.006]. The point estimates are identical.

| Contrast | Gemma estimate [95% interval] | Qwen3.8 estimate [95% interval] |
|---|---|---|
| Favorable | 5.069 [4.542, 5.604] | 0.153 [0.126, 0.181] |
| Reversed | 5.178 [4.596, 5.768] | 0.137 [0.113, 0.160] |
| Informative average | 5.124 [4.579, 5.669] | 0.145 [0.121, 0.169] |
| Random | 4.157 [3.794, 4.528] | 0.169 [0.143, 0.196] |
| Informative minus random | 0.967 [0.328, 1.634] | −0.024 [−0.054, 0.006] |
| Half favorable minus half reversed | −0.054 [−0.179, 0.071] | 0.008 [−0.001, 0.018] |
| Retrieval change in response, presence | −1.572 [−1.800, −1.346] | 0.006 [−0.004, 0.015] |
| Retrieval change in response, pickup | −0.578 [−0.987, −0.182] | 0.025 [0.014, 0.036] |

The additional interaction in Gemma is positive after averaging. Across AA, AB, BA and BB displays the excess estimates were 1.254, 0.473, 0.631 and 1.509. The corresponding Qwen estimates were −0.032, −0.031, −0.006 and −0.027. The first letter gives the statistical listing and the second the dictionary order. The directional Gemma contrast varies from −0.473 to 0.273 across displays, so its near-zero average should not be read as equality in every display.

Most of Gemma's interaction and all of Qwen's estimated magnitude are already present without statistical information in the code. Changing to informative assignment also changes the numerical balance of the counts. The excess cannot be uniquely attributed to informativeness. The five-condition control includes balanced, shared-high and shared-low counts but holds the goal at exploration and the question at pickup. It cannot identify the full interaction. Two existing eight-house studies for Llama and OLMo include 3,072 exact focal factorial messages each, verified against the original grid. They await results. There is no need to add a new full factorial.

## Reproduction

Run `python3 -B mass.py` and `python3 -B rules.py` with NumPy and SciPy. The [candidate distributions](candidate.csv) include all informative strata and [the sensitivity table](switches.csv) includes retained houses, blocks, required prompts, strict switches, ties, agreement and conflict counts and accuracy across both mappings. [Individual comparisons](exchange.csv), [joint results and response](profiles.csv), [rank correlations](correlations.csv), [rule intervals](rule_contrasts.csv) and [house values](rule_houses.csv) retain individual displays. Blank top fields mean unavailable, and blank rates with zero support are undefined.

The original and fresh panels use separately rounded six-decimal candidate log probabilities, as do the full factorial and comparative panel. The paired precision checks use raw candidate-logit differences for gaps and normalized log probabilities for mass. The 16-house historical panel combines previously collected opposite dictionary orders. The four- and eight-house factorial precision panels are separate from the 16-house fresh replication precision check. The larger [scale analysis](../sensitivity/scale.md) and [original order comparison](../counts/report.md) remain primary.
