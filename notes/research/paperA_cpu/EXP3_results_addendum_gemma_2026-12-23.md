# EXP3 Gemma-4-31B-it addendum, 23 December 2026

This addendum asks whether the true task changes Gemma-4-31B-it's predictions of the next environment observation in the logged ALFWorld decision population, without a yes/no question. The primary reference is the goal-blind prompt, which is the same prompt with the task sentence removed. Each primary is the true task minus the goal-blind prompt; a positive value means a higher AUROC or a higher acceptance rate with the true task. Gemma-4-31B-it is the design's negative control: in the earlier yes/no study it showed neither composition change. All frozen admission gates passed. Each primary meets the frozen “no material change” rule on both readout scores: the 90% envelope and every leave-one-game-out estimate lie inside the band of ±0.03 AUROC for discrimination and ±5 percentage points for the two acceptance rates. The table gives the 95% envelope of the first readout score. The model falls in decision-table row G4, which strengthens the earlier yes/no statement that this model shows no change. This is a result within the prespecified margins and population, not proof of exact equality or a conclusion about other models.

| Primary | True task minus goal-blind | 95% interval envelope | Frozen reading |
|---|---:|---:|---|
| Within-state discrimination (AUROC) | -0.0093 | [-0.0272, +0.0073] | no material change |
| Useful non-goal acceptance (percentage points) | +1.3436 | [-1.1981, +4.2428] | no material change |
| Goal-related failure acceptance (percentage points) | -0.6969 | [-2.0533, +0.8929] | no material change |

The descriptive neutral-task splits below distinguish the true task from a neutral task (“explore the room”, naming no object) and the neutral task from omitting a task. The two columns add up to the primary contrast. They are unadjusted and establish no attribution because the primary comparison establishes no material shift.

| Primary | True task minus neutral task | Neutral task minus goal-blind |
|---|---:|---:|
| Within-state discrimination (AUROC) | -0.0088 | -0.0005 |
| Useful non-goal acceptance (percentage points) | +1.9194 | -0.5758 |
| Goal-related failure acceptance (percentage points) | -2.4390 | +1.7422 |

Units match the first table. The full intervals, other reference conditions, diagnostics and gates are in [metrics.json](EXP3_analysis_addendum_gemma/metrics.json).

Stage 2 job 7892309 completed with exit code zero. All 35 Gemma input files matched the PACE checksums. The addendum followed the predeclared D1 procedure, after the input-status record in commit 1a60b8d, using the same local analysis environment as the first analysis. The Qwen3.5-9B, Qwen3-8B and Mistral model objects reproduce exactly; their [earlier results](EXP3_results_2026-12-22.md) remain unchanged. The original Qwen3-8B and Mistral gate failures remain not assessable. No cross-model conclusion is licensed.

The [generated report](EXP3_analysis_addendum_gemma/report.md) is preserved unchanged and covered by [SHA256SUMS](EXP3_analysis_addendum_gemma/SHA256SUMS). Its inherited Qwen3.5-9B wording must be read with the earlier reviewed note: a paired reduction relative to yes/no is established for within-state discrimination and goal-related failure acceptance, not for useful non-goal acceptance. “No material change” is the frozen equivalence reading; it is not merely failure to reject a difference.
