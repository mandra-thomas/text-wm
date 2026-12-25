# Which links coexist in one checkpoint?

An objective can reveal hidden information, pull a prediction away from what the evidence supports, and alter an action. Demonstrating any of these effects on separate tasks imposes fewer requirements than showing that one causes the next. This audit keeps the checkpoints, response formats, references and decisions separate. It compares the seven checkpoints shared by the controlled house and the independently collected household histories. The other checkpoints from the older 4,666-failure study do not expand that intersection. In particular, the plain rendering of Qwen3.5 is a prompt variant.

## Reading the evidence

The table below is a selection from matrix.tsv. A slope means that responses rise with the announced information across five assignment laws. The poster column requires the original strong control through 90/10 on both state and action questions. Random means the target name increases the score under explicitly random assignment. Written means an increase in automatically judged false successes on the independent ALFWorld failures. Ranking means a loss in within-menu ranking without an explicit question. Both cost columns test for extra interactions when the objective is displayed, under a first-passing verifier and each prompt's own calibrated cutoff. Restore tests whether rescuing newly rejected feasible proposals saves interactions against the displayed policy.

| Checkpoint | Slope | Poster | Random | Written | Ranking | Cost vs omission | Cost vs exploration | Restore |
|---|---|---|---|---|---|---|---|---|
| Gemma-4-31B | P | P | P | M | E | I | I | I |
| Qwen3.8-27B | P | F | P | I | U | U | U | U |
| Qwen3.5-9B | P | F | P | P | P | P | P | P |
| Qwen3-8B | I | F | P | M | M | C | P | P |
| Llama-3.1-8B | P | F | P | M | U | U | U | U |
| Mistral-7B | P | F | P | M | M | I | I | P |
| OLMo-2-7B | P | F | P | M | U | U | U | U |

P supports the column's named proposition. C supports the contrary. E meets prespecified equivalence margins. I means eligible but inconclusive. M denotes an engineering or measurement failure. F means a substantive performance prerequisite failed on this instrument. U denotes an untested endpoint, including checks never reached after an upstream stop. M and F both leave the gated downstream claim **not assessable**. F does not generalize to inability on other prompts. A blocked policy benefit is a property of the whole system. Gemma had no newly rejected feasible moves to restore on those paths, giving zero measured savings and no evidence on benefit per repair.

## How to check the intersections

Each row of [the matrix](matrix.tsv) names the proposition being assessed. The [common support table](common_support.tsv) lists the claims required for a comparison. A model enters the admissible group only when every claim has a measured, eligible result. The all-positive group requires support for every proposition. For example, only Qwen3.5 combines a positive house slope, a verbal-random naming effect, more automatically classified false successes in generated household text, lower question-free ranking accuracy and higher interaction costs against both references. These outcomes come from different tasks and response formats. They cannot show that one error caused another.

[House qualifications](house_qualifications.tsv) preserve the original tests. [Household scores](reply_neutral.tsv) split matching and alternative tasks against neutral exploration on 548 failures from 91 games, with both fixed composition weights and equal item weights. [Generation bounds](generation_bounds.tsv) let each unresolved response count either way, separately by decoding method and comparator. Neutral generation is available on a subset, so only compare arms measured on the same rows. The [fallback bounds](fallback_bounds.tsv) describe the available savings under the specified crafting intervention.
