# What changes a forecast?

These studies compare Gemma-4-31B-it and Qwen3.8-27B separately. A ranking compares scores between cues. A binary answer must also cross a decision threshold. The two measures can disagree even on identical questions.

## Verified evidence

**Listing position.** [Results and replay](position/README.md) on 32 dictionary-free houses with two wordings and five assignment rules. Gemma favors the first-listed code by 14.26 nats under the informative rules and 2.43 under uneven but uninformative rules with the original wording. With revised wording these values are 14.06 and 3.71. Uneven frequencies reproduce part of the preference. Repeated versus alternating counts and cue rarity remain alternative explanations. Qwen's corresponding means are all below 0.10 nat. The [Gemma gaps](position/gemma.gaps.json) and [Qwen gaps](position/qwen.gaps.json) retain both orders and all eight paired code blocks.

**Questions and generated text.** [CPU replay](response_modes/README.md) includes [immediate responses on 32 houses](response_modes/immediate.csv) and [native configurations on 48 different houses](response_modes/forecast.csv). On the original separate success and failure questions, both models inverted the reversed score ranking on every house. Neither produced a correct strict reversed ranking. Qwen answered No throughout. In the other cohort, the forecast compared success with failure directly. Qwen generated more tokens with thinking disabled, concentrated in the visible nonliteral answers. A native setting alone is a poor proxy for computation.

**Earlier matched comparison.** [Qwen results](../dictionary_wording_matched_readouts_2026-12-28/qwen_matched/REPORT.md) and [metrics](../dictionary_wording_matched_readouts_2026-12-28/qwen_matched/metrics.json) use the same 48 houses across two different questions. Every reversed likelihood ranking was inverted. With blinded automated reading, 43 houses had both reversed answers correct with thinking off and 47 with it on. This is a different criterion from literal answer accuracy. The earlier Gemma likelihood comparison failed its registered practice requirement and remains unassessable. Independent human validation remains outstanding.

## Prospective panels

The [recorded protocol](methods/PLAN.md) covers dictionary exchange on the same 32 wall-card houses, final-answer scoring on a balanced 16-house subset of the 48, and asymmetric priors on 32 houses with an eight-house fixed-posterior extension. Look for per-checkpoint folders ending in A, B or C respectively as verified results become available. Each published folder includes numerical observations, methods, metrics, a primary analysis and a separate check of the main estimates. No inference result follows from the protocol alone.
