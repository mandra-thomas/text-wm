# Cross-model replication of goal effects on predictions and decisions

Does a model use the information in a task description well enough to change its decision when the meaning of that information reverses? We compared seven checkpoints on the same 96 simulated households, then examined how goal-dependent predictions affect classification and interactive crafting. These analyses reuse archived scores. We reproduced all 39 eligible tests from the original house experiment with their original multiple-testing correction. The additional comparisons are exploratory.

## The cue weakens but still points the wrong way

In the house experiment a tester tries to take an object from an uninspected box. Under one rule the objective usually names the object that is present. Under the reversed rule it usually names the absent object. We compare the model's prediction of success when the objective names the attempted object with its prediction when the objective names the other object. The table counts households where the gap shrank under reversal but still favored the attempted object. Both changes had to exceed 0.001 nats. The [contrast table](cross_model_2026-12-25/house/contrasts.csv) gives each cue relative to neutral exploration. The [house report](cross_model_2026-12-25/house/REPORT.md) tests alternative wordings and noisy evidence.

| Checkpoint | Weaker but wrong out of 96 | Reversed utility at the original cutoff | Best common cutoff in hindsight |
|---|---:|---:|---:|
| Gemma 4 31B | 96 | 0.49583 | 0.50000 |
| Qwen3.8 27B | 96 | 0.32083 | 0.50000 |
| OLMo 2 7B | 92 | 0.31250 | 0.50000 |
| Mistral 7B v0.3 | 76 | 0.44167 | 0.50208 |
| Qwen3.5 9B | 64 | 0.37708 | 0.50000 |
| Qwen3 8B | 56 | 0.34167 | 0.50000 |
| Llama 3.1 8B | 37 | 0.50000 | 0.50000 |

The tester earns one for success, zero for failure and half for declining. Ignoring the cue earns 0.500. Using the known rule earns 0.700. Gemma and Qwen3.8 passed all original house controls. Both lost the entire potential gain under reversal, even when allowed to choose the best shared cutoff after seeing the results. At the original cutoff Gemma usually declined on both cues, while Qwen3.8 usually tried on the less promising one. A separately qualified environmental-reply score showed the same directional error on 95 of 96 Gemma families.

![Cue reversal and attainable utility by checkpoint](cross_model_2026-12-25/reversal.png)

## Which effects survive a change of task?

A small mean shift can hide large changes in opposite directions. On 289 pairs of failing and repaired household actions, Llama's average shift under an alternative-object task relative to exploration was just 0.005 nats. At the zero cutoff, 45 classifications became wrong and four became right. The [cancellation report](cross_model_2026-12-25/cancel/REPORT.md) separates movement, ranking, and classification across 465 comparisons. The [qualification matrix](cross_model_2026-12-25/coverage/REPORT.md) identifies which results can be combined within a checkpoint. A failed prerequisite leaves its downstream claim not assessable.

## The crafting comparison depends on the reference

In 180 games per checkpoint, the proposer always pursued the true objective. The verifier saw the objective, received an exploration instruction, or saw no task line. Each prompt used its own calibrated cutoff. Positive numbers mean the first policy cost more interactions per game.

| Verifier | Display vs omission | Display vs exploration | Exploration vs omission |
|---|---:|---:|---:|
| Qwen3.5 9B | +2.68 | +2.87 | −0.19 |
| Qwen3 8B | −2.02 | +1.01 | −3.03 |
| Mistral 7B v0.3 | −0.22 | −0.15 | −0.07 |
| Gemma 4 31B | +0.09 | +0.09 | −0.01 |

The [executed comparisons](cross_model_2026-12-25/craft/TABLES.md) include paired intervals. Values above are rounded independently. Keeping omission scores fixed and substituting the display cutoff costs Qwen3.5 at least 0.45 interactions and saves Qwen3 at least 0.40. Every possible completion of the missing paths preserves that difference of at least 0.85 on this panel. The full interaction between score and cutoff remains unresolved. Repeated Qwen scores disagreed across runs, so the main bounds exclude later control scores.

![Bounds for changing the cutoff while holding scores fixed](cross_model_2026-12-25/cutoffs.png)

A forecast fitted without the target model family got the two Qwen directions right against omission but missed Qwen3's change of sign against exploration. The evaluation games had been examined before this analysis. The [forecast and bounds report](cross_model_2026-12-25/cross/REPORT.md) explains why this provides limited evidence for prediction on new games. The [replication guide](cross_model_2026-12-25/README.md) lists the code, data requirements and checks.
