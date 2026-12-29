# Boundaries of the dictionary exchange effect

**29 December 2026.** All immediate results below compare fixed statistical signals A and B, with the pickup held fixed. The player explores. A directed switch follows the code denoting the pickup target under each dictionary. A joint success ranks the signals correctly under both informative rules. Conflict accuracy uses the mapping where meaning favors the statistically less likely outcome. We average scores before taking signs. Each row describes one checkpoint separately.

## Alternative ways to request the forecast

The same eight original houses represent eight code pairs, one dictionary order per house and both statistical listings. There are two rule comparisons per house. The X/Y score averages opposite label assignments. The complete-reply score compares likelihoods of two specified environment responses. Neither score involves free generation.

| Checkpoint and readout | Bare joint | Aligned joint | Exchanged joint | Directed | Conflict correct | Directed with one house omitted |
|---|---:|---:|---:|---:|---:|---:|
| Gemma Yes/No | 8/8 | 6/8 | 4/8 | 6/16 | 10/16 | 5–6 of 14 |
| Gemma X/Y | 8/8 | 1/8 | 3/8 | 12/16 | 4/16 | 10–12 of 14 |
| Gemma reply likelihood | 8/8 | 4/8 | 3/8 | 9/16 | 7/16 | 7–9 of 14 |
| Qwen3.8 Yes/No | 7/8 | 0/8 | 0/8 | 16/16 | 0/16 | 14 of 14 |
| Qwen3.8 X/Y | 8/8 | 0/8 | 0/8 | 16/16 | 0/16 | 14 of 14 |
| Qwen3.8 reply likelihood | 8/8 | 0/8 | 0/8 | 16/16 | 0/16 | 14 of 14 |

Both checkpoints passed all 32 explicit label checks. Each row had 16 correct agreement rankings, zero reverse switches, zero ties and zero invariant errors. Every comparison was resolved. Qwen3.8 followed meaning throughout. Gemma's switch frequency varied with readout. This extends the effect beyond one answer vocabulary. Wording and hardware also differ from the archived Yes/No assay.

### Generated percentages

Gemma returned 191 valid percentages in 192 attempts. One truncation in house 14 prevented the favorable exchange comparison. Under reversal this house stayed correct across meanings. This explains the two compatible denominators.

| Gemma inclusion rule | Bare joint | Aligned joint | Exchanged joint | Directed | Tied | Stable correct | Conflict correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Resolve each contrast separately | 1/8 | 6/8 | 5/7 | 3/15 | 1/15 | 11/15 | 11/15 |
| Require all 24 answers per house | 1/7 | 5/7 | 5/7 | 3/14 | 1/14 | 10/14 | 10/14 |

There were no reverse switches or invariant errors. The weak bare result limits interpretation. Qwen3.8 produced 34 valid percentages and 158 truncations. None of its 16 exchanges could be resolved. Missing outcomes cannot establish invariance. Run `python3 -B alternative.py ../sensitivity .` to recreate [the house-level audit](alternative.json) from the [archived scores](../sensitivity/readouts.md).

## All seven checkpoints on the fresh replication

The replication uses 64 houses in 16 code blocks and complementary questions. The original dictionary order varies across houses. The other order is outstanding for both focal models. The other five checkpoints await both orders. All seven originally discriminated known success from known failure. Gemma and Qwen3.8 also passed the additional historical checks. The limitations below describe those original checks. They do not exclude any commissioned measurement.

| Checkpoint | Other original limitations | A first | B first | Listing average | Directed A, B, average |
|---|---|---|---|---|---|
| Gemma 4 31B | None | 38, 12, 55 | 43, 51, 10 | 64, 47, 50 | 61, 67, 31 |
| Qwen3.8 27B | None | 58, 0, 0 | 57, 0, 0 | 62, 0, 0 | 127, 127, 128 |
| Qwen3.5 9B | Settled failure | Pending | Pending | Pending | Pending |
| Qwen3 8B | Physical label | Pending | Pending | Pending | Pending |
| Llama 3.1 8B | Settled failure | Pending | Pending | Pending | Pending |
| Mistral 7B v0.3 | Settled failure with codes | Pending | Pending | Pending | Pending |
| OLMo 2 1124 7B | Failure, physical label, source | Pending | Pending | Pending | Pending |

The first three numerical columns give bare, aligned and exchanged joint counts out of 64 in that order. The last gives directed switches out of 128 per presentation. Qwen3.8 had one tied exchange in each individual listing. Neither checkpoint had reverse switches or averaged ties. Conflict accuracy was 67, 61 and 97 of 128 for Gemma and zero in each presentation for Qwen3.8. Averaging listings reduced the loss from meaning in Gemma. Against the bare baseline, averaged conflict accuracy fell 24.2 percentage points [15.6, 33.6] for Gemma and 98.4 [96.1, 100] for Qwen3.8. See the [paired block analysis](../replication/cross_model_results.md) and [pinned checkpoints](../replication/checkpoints.json). The measured subset cannot establish which pattern is typical.

## Evidence format and other outstanding comparisons

On the same 64-house roster, the [FP32 comparative question](../formats/report.md) averages both statistical listings and both dictionary orders where applicable. Gemma achieved 63 of 64 bare joint successes with counts and 64 with each other format. Aligned and exchanged counts were 17 and 11 for count prose, 47 and 46 for percentages, and zero for both tables and tickets. Directed switches numbered 100, 35, 128 and 128 of 128, respectively. No exchange tied or reversed. The 95% code-block intervals for the first two rates were 68.0–88.3% and 16.4–39.1%. Perfect observed rates give degenerate empirical intervals. The strong matched ticket baseline allows interpretation here. The earlier 32-house complementary ticket study had only two bare successes per checkpoint and cannot support the same inference. Qwen3.8 FP32 results remain outstanding.

| Design | Independent material per checkpoint | Distinct comparison and remaining observations |
|---|---|---|
| [Goal and question](report.md) | Eight predetermined houses and eight code pairs drawn from 32 | One joint presentation each, three rules, both mappings, two goals, two questions, both codes and polarities. 768 native prompts matched to existing immediate scores. Two Qwen houses released. No bare, short or worked arm here. |
| Original-card pilot | Eight original houses, eight blocks | The alternative-readout houses. Reuse 384 immediate prompts. Short and native replies pending on those messages, including bare codes and both listings. |
| Comparative generation | 64 houses, 16 blocks | One comparative question, two informative rules, both listings and dictionary orders. 2,560 per procedure. Short prefill supplies immediate scores. Short replies, requested explanations and native replies pending. |
| Five assignment rules | 32 original houses, eight blocks | 5,120 prompts per model. Interleaved matched random, favorable, reversed and unequal uninformative counts with both orders. Pending. |
| Inventory crossover | 32 matched house pairs across two rosters, eight original and 16 fresh code blocks | Gemma only. Reuse 1,024 diagonal bare scores. Await 1,024 crossed scores changing just the code strings. |

The [separate ordinary pickup study](https://github.com/mandra-thomas/text-wm/tree/c48e37c30985a2985f2d5cf988b632fc1cbb1068/notes/research/explanatory_panels_2026-12-28) now has both first batches. In 16 houses without code cards, both checkpoints went from zero to 16 correct reversed rankings at the visible answer boundary. Gemma had 29 literal answers and five truncations among 192 native questions, Qwen3.8 had 151 literal answers and no truncations. This comparison supports a role for procedure in ordinary requests. Only the matched dictionary study directly tests whether exchange sensitivity survives changing procedure within the goal and question design.
