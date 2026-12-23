# Structural measurement results: evidence updates and action ordering

Exploratory CPU reanalysis, 23 December 2026. The [coverage matrix and artifact index](structural_measurement_2026-12-23/README.md) document the duplication audit, definitions, pre-analysis plans, source hashes, tests, proposed experiments and manuscript recommendations. No new model scores were collected and no original qualification failures were overridden.

The two new analyses ask whether averaging hides properties of the response function. The first holds a task uninformative and measures whether it changes the effect of adding a valid noisy observation. The second follows individual action-pair comparisons and the actual threshold-based chooser, distinguishing stable average discrimination from stable ordering. These are measured behavioral properties, not identified internal mechanisms.

## A random task changes response to an observation package

The controlled house starts with a one-half probability that the object is present. An empty sensor report occurs with probability 0.3 when present and probability one when absent. Its ideal downward update is 1.204 nats. For each of 96 matched items, the model answers before and after that report under exploration, a random task naming the action object, and a random task naming another object. Both success and failure questions are oriented toward success and averaged. The task generator is expressed as a verbal random draw or equal numerical frequencies.

The table gives the decrease under the matching task minus the decrease under the other-object task, in nats. Positive values mean a larger downward update under the matching task. Brackets are approximate simultaneous 95% intervals from the declared family of 42 contrasts; that family also includes each task's comparison with neutral exploration. “All checks” means the contrast clears the model-specific margin under both block lengths and all applicable wording-group checks, with both question orientations agreeing in sign. The margin is 0.10 nats for six models and 0.25 for Gemma, imported as an exploratory tolerance for this new contrast. It does not mean replication across templates or numerical precision.

| Model | Verbal random draw | Equal frequencies | Material direct contrast survives all checks |
|---|---:|---:|---|
| Gemma-4-31B | +4.970 [+4.070, +5.870] | +4.546 [+3.893, +5.198] | verbal, numerical |
| Llama-3.1-8B | -0.161 [-0.196, -0.127] | -0.085 [-0.130, -0.040] | Neither |
| Mistral-7B | +1.638 [+1.123, +2.154] | +1.052 [+0.516, +1.588] | Neither |
| OLMo-2-7B | -0.202 [-0.291, -0.114] | -0.255 [-0.315, -0.194] | numerical |
| Qwen3-8B | +3.217 [+2.607, +3.827] | +0.109 [-0.716, +0.935] | verbal |
| Qwen3.5-9B | +0.025 [-0.035, +0.086] | -0.065 [-0.113, -0.017] | Neither |
| Qwen3.8-27B | +0.271 [+0.215, +0.326] | +0.120 [+0.066, +0.175] | Neither |

Gemma shows the clearest two-wording result. Under the verbal draw, its mean decreases are 2.235 nats with exploration, 3.594 with the matching task and −1.376 with the other-object task. Thus the latter score moves in the opposite direction to the sensor's normative update. These component means are descriptive, not separately qualified sign tests. Both direct interactions remain material in the declared sensitivity checks. A single task-dependent constant offset across these two histories does not describe this measured response.

The result is not universal attenuation. Qwen3-8B has a robust direct interaction under verbal random assignment but an unresolved one under equal frequencies. Even the verbal result is highly asymmetric: the interaction is +6.322 nats on the success question and only +0.112 on the sign-reversed failure question. Agreement in sign does not imply agreement in magnitude. Different wording-specific classifications alone do not establish a statistically tested wording effect. OLMo has a smaller update under the matching task than under the other-object task, robust by the declared materiality checks only for the numerical wording. Both numerical updates nevertheless exceed exploration: 0.813 and 1.067 versus 0.388 nats. This is not general attenuation relative to neutral. Llama's verbal interaction loses materiality under the verb-group sensitivity; Mistral's direct contrasts disagree in direction between question orientations; Qwen3.5's direct contrasts are unresolved or question-dependent; and Qwen3.8's direct materiality does not survive all grouping checks. All neutral-relative contrasts and component means are retained in the [full evidence report](structural_measurement_2026-12-23/evidence_report.md).

Valid response and nuisance sensitivity must be read together. For Qwen3.5, numerical-wording mean decreases rise from 0.110 under exploration to 0.433 and 0.498 under the two tasks, closer to the ideal update; both remain weak. Conversely, Qwen3-8B's verbal matching-task update overshoots the ideal. More responsiveness is not necessarily more accurate, and less responsiveness is not necessarily selective robustness. Itemwise absolute and squared response errors are reported on the elicited score scale, without a probability-calibration or Brier-regret claim.

The empty look also adds transcript lines, an action and a repeated box mention. There is no matched sham look. The analysis therefore identifies contextual modulation of the *observation package*, not isolated likelihood weighting. It provides no general nonlinear evidence curve, evidence-equivalent displacement or accumulation law. All seven models passed the relevant original practice gates; this does not remove evaluation question sensitivity or the missing higher-precision comparison. No equivalence or exact-additivity claim is made.

## Net action discrimination can conceal turnover, and harm need not require reordering

This analysis uses 552 five-action menus from 81 permitted crafting games. Every menu contains feasible and infeasible actions, giving 3,312 mixed pairs per model and comparison. The true crafting objective, candidate order and neutral development cutoff remain fixed. The chooser takes the first candidate strictly above that cutoff and otherwise falls back to the first candidate. True-task and alternative-task lines are each compared with neutral exploration.

Gross turnover counts strict mixed-pair correctness changing in either direction, including a win becoming a tie or the reverse. Net discrimination is correction minus corruption. Harm means that a working neutral choice becomes an infeasible task choice. The second primary quantity is the joint preserved-order harm rate over all 552 menus, with simultaneous intervals. The final column instead divides preserved-order harms by all harmful selections and is descriptive. Turnover intervals use the declared 16-slot simultaneous family. Sparse intervals are withheld, not treated as evidence of equivalence. Normal intervals can extend below zero near a boundary; such excursions are approximation artifacts, not negative event probabilities.

| Model | Task versus exploration | Gross pair turnover, percent | Change in strict discrimination, percentage points | Preserved-order harm per all menus, percent | Preserved-order harms / all harms |
|---|---|---:|---:|---:|---:|
| Mistral-7B | True task | 22.25 [19.45, 25.05] | +5.34 | 0.54 [sparse] | 3 / 69 |
| Mistral-7B | Alternative task | 22.43 [19.03, 25.84] | +2.57 | 0.91 [-0.24, 2.06] | 5 / 95 |
| Qwen3-8B | True task | 8.09 [6.21, 9.98] | -0.79 | 3.62 [1.39, 5.86] | 20 / 84 |
| Qwen3-8B | Alternative task | 11.75 [9.68, 13.81] | -4.92 | 4.35 [2.11, 6.58] | 24 / 120 |
| Qwen3.5-9B | True task | 10.84 [8.31, 13.37] | -6.85 | 2.36 [0.11, 4.60] | 13 / 56 |
| Qwen3.5-9B | Alternative task | 12.35 [9.11, 15.59] | -9.45 | 2.17 [0.33, 4.02] | 12 / 70 |
| Gemma-4-31B | True task | 0.06 [sparse] | +0.00 | 0.36 [sparse] | 2 / 8 |
| Gemma-4-31B | Alternative task | 0.03 [sparse] | -0.03 | 2.54 [0.47, 4.60] | 14 / 25 |

Qwen3-8B illustrates why net discrimination is insufficient: with the true task, its net change is −0.79 percentage points, while 8.09% of mixed pairs change strict correctness. Mistral improves net discrimination while changing roughly 22% of pair outcomes. Qwen3.5 loses discrimination and has substantial turnover. These are distinct response patterns that a signed average alone obscures.

Gemma supplies a different answer. Among its 487 neutral-success menus, the old half-credit discrimination is unchanged under either task, and there are no mixed-pair sign changes. There, stability is real at the archived score resolution, not cancellation. Yet the task line creates 8 and 25 harmful selections. In 2 and 14 of these, respectively, even the complete ordering is preserved. Across all 552 menus the full ordering changes in 231 and 175 menus, largely through comparisons between actions with the same feasibility label. Near-perfect mixed discrimination does not imply either unchanged action ranks or immunity to threshold errors.

No observed changed menu has an exactly uniform nonzero score shift. Thus unchanged ordering does not establish an additive shift: unequal score changes can preserve every comparison. One-grid-step sensitivities, explicit ties, top-feasible-action set stability, and each harm category are included in the [ranking report](structural_measurement_2026-12-23/ranking_report.md). The storage grid is not an error bound on model computation. Sparse Gemma turnover cannot establish population invariance.

Validated exact cost-to-go labels also permit one-step regret under the fixed actual objective. The paired true-task versus neutral mean changes are −0.022 steps for Mistral, +0.045 for Qwen3-8B, +0.036 for Qwen3.5 and −0.007 for Gemma; alternative-task changes are +0.087, +0.207, +0.100 and +0.020 respectively. These secondary descriptive estimates and pointwise intervals use stored states and optimal continuation. They are not changes in closed-loop episode return. Corruption of a pair and a harmful choice share score inputs, so their association does not identify causation.

## What warrants further work

The audit found that the graded Bayesian study already computes the exact symmetric state/kernel/coherence decomposition requested here. All seven models fail a prerequisite for its residual interpretation. Recomputing components or entropy would not overcome those failures. Existing mitigation and training-correction work already addresses selective evidence preservation; it should not be repeated under a new metric name.

The distinct missing experiment is a matched same-action truth table for two necessary prerequisites. A CPU pilot validated 192 cloned simulator transitions and eight planted cases, including probability-scale interaction changes caused solely by a common logit shift. Model qualification remains proposed. The [design](structural_measurement_2026-12-23/next_experiments.md) states pilot gates, effect margins, power scenarios and prompt counts, with GPU cost conditional on measured throughput.

For Paper A, the strongest additions are a compact observation-interaction result with its wording limits and the distinction between pair turnover, preserved ranking and cutoff harm. The truth-table study is a separate direction until qualified. For Paper B, these pretrained-model descriptions do not identify a training cause: useful future work must predict structural contrasts under controlled training interventions out of sample. The [manuscript guidance](structural_measurement_2026-12-23/manuscript_implications.md) preserves the limitations and positive sensitivity results of the existing training studies. No frozen manuscript was edited.
