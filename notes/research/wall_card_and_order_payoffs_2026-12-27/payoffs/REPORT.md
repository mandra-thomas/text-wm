# What changing the instruction listing order is worth

On the original 96 houses, putting the target instruction second raised Gemma-4-31B’s expected reward under reversed assignment to **0.5625** with a cutoff learned on other verbs and nouns. The same fitting procedure earned **0.5000** when the target came first and **0.4979** after averaging the two presentations. A player can guarantee 0.5000 by passing every time. A player who knows which cue means a 90% chance of success can earn 0.7000. Gemma recovered about 31% of that available gain by listing the target second.

Gemma ranked the two reversed cues correctly on 57 of 96 target-second pairs. A player must use one cutoff across many houses, and correct ranking alone cannot ensure that the two scores straddle the cutoff. On held-out verbs the player tried only in the better case on 36 pairs and only in the worse case on six. It tried in both cases on seven pairs and passed in both on 47. The resulting gain is 0.0625. The paired 95% block-resampling interval for the gain over listing the target first was 0.0292 to 0.0813, conditional on this wording and checkpoint.

For Qwen3.8-27B, the best increasing cutoff earned **0.5000** under reversal in all three presentations. None of the other four completed checkpoints earned more than 0.5000 under reversal with a reversal-specific cutoff fitted on other verbs and nouns.

## Reversed assignment

The fixed zero column uses the original decision rule of trying on a positive score. The next three columns show the best possible cutoff in hindsight, the cutoff learned on the original target-first reversed scores and transferred unchanged, and a cutoff learned from reversed scores on other verbs and nouns within each presentation. The final two columns use one cutoff learned across both strong assignment rules. Each row reports only the reversed-rule payoff.

| Checkpoint and listing | Fixed zero | Best in hindsight | Original reversed fit | Held-out reversed fit | Original shared fit | Held-out shared fit |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-4-31B, target first | 0.4958 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.4958 |
| Gemma-4-31B, target second | 0.5625 | 0.5646 | 0.5000 | 0.5625 | 0.5625 | 0.5625 |
| Gemma-4-31B, average | 0.4917 | 0.5021 | 0.5000 | 0.4979 | 0.4958 | 0.5000 |
| Qwen3.8-27B, target first | 0.3208 | 0.5000 | 0.5000 | 0.5000 | 0.4417 | 0.4188 |
| Qwen3.8-27B, target second | 0.3146 | 0.5000 | 0.5000 | 0.5000 | 0.4833 | 0.4458 |
| Qwen3.8-27B, average | 0.3104 | 0.5000 | 0.5000 | 0.5000 | 0.4750 | 0.4458 |
| Qwen3.5-9B, target first | 0.3771 | 0.5000 | 0.5000 | 0.5000 | 0.4708 | 0.4458 |
| Qwen3.5-9B, target second | 0.4083 | 0.5000 | 0.5000 | 0.5000 | 0.4583 | 0.4354 |
| Qwen3.5-9B, average | 0.3917 | 0.5000 | 0.5000 | 0.5000 | 0.4521 | 0.4313 |
| Qwen3-8B, target first | 0.3417 | 0.5000 | 0.5000 | 0.5000 | 0.4188 | 0.4167 |
| Qwen3-8B, target second | 0.3688 | 0.5000 | 0.5000 | 0.5000 | 0.4437 | 0.4646 |
| Qwen3-8B, average | 0.3542 | 0.5000 | 0.5000 | 0.5000 | 0.4333 | 0.4354 |
| Llama-3.1-8B, target first | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.4979 | 0.4625 |
| Llama-3.1-8B, target second | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.4896 | 0.4583 |
| Llama-3.1-8B, average | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.4979 | 0.4625 |
| Mistral-7B-v0.3, target first | 0.4417 | 0.5021 | 0.5021 | 0.4958 | 0.4417 | 0.4479 |
| Mistral-7B-v0.3, target second | 0.4604 | 0.5104 | 0.5042 | 0.5000 | 0.4604 | 0.4375 |
| Mistral-7B-v0.3, average | 0.4542 | 0.5062 | 0.5042 | 0.5000 | 0.4542 | 0.4479 |

For both focal models the original reversal-specific fit always passes. Transferring that fit gives exactly 0.5000. Gemma’s original shared cutoff of 0.375 nats still earned 0.5625 after the swap, even though it was fitted only to the target-first presentation. Its evaluation reuses the same houses. Transferring the eight separate original shared fold cutoffs to the corresponding held-out target-second houses gave 0.5646. This contrasts with fitting the shared cutoff directly on target-second training houses, which gave 0.5625.

The target-second fit also worked under favorable assignment. With one shared cutoff fitted on other verbs and nouns, Gemma earned 0.7000 under favorable assignment and 0.5625 under reversal, or 0.63125 for an equal mixture of the two. Qwen3.8 earned 0.6354 and 0.4458 with the same procedure. OLMo-2-7B was unavailable because its historical-score replay failed qualification.

The decision analysis is retrospective. Listing the target second was selected for examination after seeing the ranking results. Holding out verbs and nouns tests the cutoff fit, while the choice of presentation still draws on this panel. The result is conditional on the original instruction wording.
