# What the expanded measurements identify

This audit concerns the behavior of a model under controlled changes to its textual context. The recorded score may be a two-string likelihood ratio, a polarity-averaged yes/no score, a declared probability, or an action-selection outcome. Those are distinct objects. A larger battery of summaries does not turn a response score into a latent belief or establish a particular internal mechanism.

For a fixed item and readout, define the intervention-minus-reference score difference:

$$
\delta_i=s_i(\text{intervention})-s_i(\text{reference}).
$$

The signed mean describes direction. The mean absolute movement describes sensitivity without allowing opposing signs to cancel. Their positive and negative contributions satisfy exact identities:

$$
B=\mathbb E[\delta],\quad M=\mathbb E[|\delta|],\quad
P=\mathbb E[\max(\delta,0)],\quad N=\mathbb E[\max(-\delta,0)],
\qquad B=P-N,\quad M=P+N.
$$

These quantities describe the same observations, not independent replications. Absolute movement can remain substantial when the signed mean is near zero. Conversely, a small signed mean need not conceal movement: the Gemma crafting analysis found many menus with genuinely stable recorded pair orders. Neither interpretation should be presumed.

Cancellation must be measured at the level where it occurs. Averaging opposite question polarities before taking an absolute value can conceal response-format differences. Averaging success and failure histories can conceal changes in discrimination. Averaging items can conceal heterogeneous contextual responses. These are different operations:

$$
\left|\mathbb E_q[\delta_{iq}]\right|\ \leq\ \mathbb E_q[|\delta_{iq}|].
$$

The difference is question-level cancellation, not automatically a failure of a semantic latent representation. Orienting the failure question toward success makes signs comparable; it does not prove that both questions measure the same calibrated event probability. Report both questions alongside any combined readout.

Reference choice is part of the estimand. An aligned-minus-alternative task contrast cannot establish aligned-task harm against neutral, much less against task omission. A method that deletes the task produces zero task dependence by construction. That is a useful engineering control, but it cannot establish selective preservation of legitimate task information. When method-specific neutral conditions were never scored, baseline competence under that method is unidentified from those archives.

A contextual response is unwarranted only relative to a justified target. In a controlled random-task experiment, the exact environmental conditional can make the task uninformative. In a partially observed environment, a task correlated with the hidden state can legitimately change predictions. In a success-judging task, the task defines the success criterion. Changing that criterion changes the target, so nuisance tests must hold it fixed.

When exact probabilities and an appropriate probability readout exist, response error compares the model's update with the normative update:

$$
e_i=\bigl[s_i(E_1)-s_i(E_0)\bigr]-\bigl[s_i^*(E_1)-s_i^*(E_0)\bigr].
$$

Report its signed, absolute and squared summaries. Calibration is not a prerequisite for applying a proper scoring rule to a genuinely declared probability forecast: the loss measures how good that forecast is. The limitation for candidate-string scores is their missing demonstrated correspondence to the environmental event, not merely that their probabilities are uncalibrated. Historical readout Brier losses remain historical readout losses; the audit does not erase them or upgrade them to validated environmental probabilities.

Corruption and correction distinguish prediction stability from net accuracy. They require an oracle and a specified decision rule. Gross turnover counts both directions; net error subtracts corrections from corruptions. At exact or near numerical ties, a displayed score crossing is not automatically a robust semantic change. Ranking turnover similarly differs from loss of discrimination, and preserved ranking can coexist with harmful threshold crossings. Use the original first-acceptable menu policy where that was deployed; an argmax analysis would answer a different question.

Inference follows the intervention and sampling units. Repeated prompts from a game, world, training seed or reused template are dependent. A game bootstrap supports uncertainty over the sampled game population, not over all possible prompts, models or environments. Fixed template/block sensitivities expose some dependence assumptions but do not create new independent worlds. Model-specific conclusions remain separate; raw nats do not supply a universal cross-model effect scale.

Finally, these are archival exploratory analyses. Frozen gates and historical verdicts remain unchanged. A failed prerequisite is not a negative effect, nonrejection is not equivalence, and repeated deterministic low-precision scores do not bound the discrepancy from higher-precision computation. Strong positive effects deserve the same precision, polarity and competence scrutiny as small effects.
