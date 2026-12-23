# Measurement framework: appropriate response to information

This is a proposed measurement design under feasibility evaluation, not a validated decomposition of intelligence. Its unit is a prediction about a named event in an executable environment, under a precisely specified information set and action. A context change may alter the event, change what is known about it, or do neither. These cases require separate reference calculations that may coincide, even when their visible wording is similar.

## Targets before scores

Let the hidden state be drawn from a stated distribution, the observation from a stated observation channel, and the next state from a stated transition kernel. A candidate action is externally fixed unless the task explicitly specifies that observing an agent's chosen action is evidence about state. With observation history and known rules collected in the information set, the reference probability is

$$
q(x,a)=\sum_s P(s\mid x)\sum_{s'}P(s'\mid s,\operatorname{do}(a),x)\mathbf{1}\{s'\in E\}.
$$

The information set includes only evidence available under the intended regime, with positive support. The outcome kernel includes all relevant state variables or marginalizes the remaining disturbances. An externally imposed action is not evidence of state. For an observed chosen action, instead condition the state distribution on the stated selection policy.

An observation update changes the posterior over states. A physical intervention changes a transition or sets an input. A tag independent conditional on all other displayed evidence changes neither. An authorization bit changes a transition only if authorization is part of the stated environment rule. Preferences change utility; they do not automatically change physical dynamics. An agent's goal can be evidence about hidden state only under an explicit goal-selection mechanism. Otherwise conversational assumptions make the target ambiguous.

Ground truth is identifiable in a fully specified finite generator because its prior, observation mechanism, transition rule and event are known and executable. This does not identify an internal belief, causal representation, or mental process in a language model. Several internal strategies can produce the same output. If two contexts happen to imply the same probability, a correct output cannot establish that a model distinguished their roles. Additional state queries, counterbalanced actions and probability reversals improve behavioral identification, not access to internals.

## Paired response and endpoint competence

For each matched pair, let the two reference probabilities be the true probabilities of the same event under the two specified contexts. Model probabilities must be elicited through a named interface, not assumed to equal normalized logits. Define

$$
\Delta_i^*=q_{i1}-q_{i0},\qquad \widehat\Delta_i=p_{i1}-p_{i0},\qquad r_i=\widehat\Delta_i-\Delta_i^*.
$$

The proposed mean squared response error is

$$
E_{\mathrm{response}}=\frac1N\sum_i r_i^2.
$$

This is an effect-estimation loss, not a new mathematical scoring principle. Squared error in individual effects is established in causal inference; see equation 1 of [Shalit, Johansson and Sontag (2017)](https://proceedings.mlr.press/v70/shalit17a/shalit17a.pdf). Here both reference endpoints are computable, so observational identification assumptions and counterfactual imputation are unnecessary. The same formula can evaluate epistemic updates, but those should not be mislabeled physical treatment effects.

Let endpoint errors be prediction minus reference, and let their mean be the common offset:

$$
e_{ij}=p_{ij}-q_{ij},\qquad b_i=\frac{e_{i0}+e_{i1}}2.
$$

A direct algebraic identity gives

$$
\frac{e_{i0}^2+e_{i1}^2}{2}=b_i^2+\frac{r_i^2}{4}.
$$

Thus response error reorganizes endpoint error; it does not create information beyond the paired predictions. A constant shared bias can have perfect response error while being wrong at both endpoints. Conversely, always predicting one-half is perfectly invariant to irrelevant changes but fails relevant changes. Squared response error identifies a difference, not both forecasts: admissible common offsets leave it unchanged. As a loss against known references it is not strictly proper for the endpoint pair. The mean endpoint Brier loss is strictly proper for the two marginal forecasts; neither score specifies their joint law. The decomposition survives averaging only over the same complete pairs with the same pair weights. Report common-offset error, response error and endpoint error together. Their possible behavioral dissociation is an empirical question; the identity rules out interpreting them as unconstrained independent abilities.

For a Bernoulli outcome, the expected Brier loss decomposes into posterior error and irreducible uncertainty:

$$
\mathbb E[(p-Y)^2\mid x]=(p-q)^2+q(1-q).
$$

We call the first term Brier regret. It permits comparisons against an exact oracle without sampling outcomes. Expected classification accuracy and threshold agreement with the Bayes label answer different questions; neither replaces probability accuracy. Predict one only above one-half and zero at a forecast tie. Omit exact reference ties only from majority-label agreement and report their count. All contexts enter expected accuracy and probability scores. For the illustrative bet abstain at equality with cost; either choice has zero regret when true probability equals cost. Strictly proper scores reward truthful distributions in expectation; this is standard forecasting methodology, not a new contribution ([Gneiting and Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)). Log loss is another option but requires explicit handling of genuine zero probabilities rather than silent clipping.

Signed average response errors can cancel across reversals. Report squared and absolute error, signed error by direction, and the number of true nulls separately. On non-null pairs, distinguish opposite-sign responses, too-small magnitude and too-large magnitude; zero response is an omission rather than a direction reversal. Direction and magnitude are separate partitions, including equality; a reversed response may also be too small or too large. Avoid ratios with a near-zero true effect. Plot predicted against true response over several channel strengths, stratified by role, not only a fitted pooled slope.

For mutually exclusive outcomes, replace probabilities by normalized vectors and squared error by a squared Euclidean norm. The offset identity still holds componentwise, and multinomial Brier regret is the squared Euclidean norm under the unscaled multiclass convention. Its two-component form doubles scalar binary regret. A secondary half-L1 norm of the signed response residual ranges from zero to two; it is not the usual distance between two probability distributions. Event projections can hide redistribution between other outcomes, so report the full distribution when feasible. Verify nonnegative entries and total mass; reject malformed distributions rather than renormalizing after seeing outcomes.

## What each capability would require

| Capability | Controlled measurement | Important unresolved alternative |
|---|---|---|
| State inference | Ask for hidden-state probabilities with known observation channel, before an action | Arithmetic, reading or output-format failure |
| Transition fidelity | Supply state explicitly; vary action and rule with an executable reference | Familiar-rule substitution or question polarity |
| Relevant sensitivity | Pair nonzero reference responses under physical and evidential changes separately | Good endpoint calibration can account for the result |
| Irrelevant invariance | Pair exact-null changes, including independent metadata and redundant observations | Constant or context-blind forecasts can pass |
| Epistemic calibration | Proper losses, reliability curves and conditional strata with exact probabilities | Pooled calibration hides systematic conditional errors |
| Temporal consistency | Compare direct multistep forecast with a jointly specified composed transition | Marginal forecasts alone cannot identify joint dependence |
| Decision utility | Use a fixed planner and utility on independent environments | Planner quality, action support and error location confound aggregates |

The CPU prototype implements three generative roles, hidden and exactly revealed state views, and exact transition composition, not a complete measurement of all seven capabilities. Independent output and sensor disturbances ensure disclosure removes the informational path; a shared disturbance could invalidate that control. It does not estimate a psychometric latent-factor model. To claim independent dimensions, a larger study must establish reliable differences after measurement noise, difficulty and readout are controlled, and compare one-factor versus multifactor predictions on held-out models and worlds.

## Interfaces, artifacts and validation

A generated numeric probability, a forced-choice answer-token share and a distribution over whole completions are different measurements. Publish each separately; record the chat template, reasoning budget, precision, tokenizer, candidate normalization and invalid-output rate. Raw logit changes have no common calibrated scale across models. Fit any probability calibration only on development worlds, lock it, then evaluate untouched worlds. Report uncalibrated and calibrated results; a post hoc map chosen on test data invalidates comparisons.

Counterbalance labels, complements, answer order, rule order and action descriptions. Compare a formal specification with a prose renderer of the same world. Use paired families as uncertainty units, not multiple renderings as independent samples. Human semantic checks should verify that the printed generative process defines the intended probability. An independent parser or executable reconstruction is preferable to two functions sharing a mistaken transition helper. The present prototype uses exact enumeration and a separately written closed form, but its heuristic baselines consume structured data and therefore do not validate language understanding.

Publish coverage, failures and only descriptive forecasts permitted by the applicable gate; mark barred analyses not assessable. Restrict specified behavioral interpretations to preregistered competent strata and publish the denominator. Passing competence cannot establish an internal mechanism. Do not drop hard cases until a desired dissociation appears. Established project gates remain binding for reused datasets; a failed gate is not evidence of absence.

Calibration plots estimate average outcome frequency conditional on a forecast. Exact references remove outcome sampling noise but not finite-world representativeness or elicitation error. Fixed-bin expected calibration error is descriptive and bin dependent. Two models can have identical calibration or accuracy while differing by error location; that fact alone is not novel. The benchmark must show a consequential, reproducible diagnosis unavailable from simpler stratified proper losses.

## Utility and external validity

For a supplied policy that chooses an action using predicted probabilities, evaluate regret under the true environment distribution. The small prototype's betting decision is computed on the same predictions; it illustrates loss geometry and cannot validate a planning claim. Independent downstream validity requires diagnostics on one set of worlds and planning outcomes on different worlds, with model families held out when fitting predictive relationships. Compare against endpoint Brier loss, accuracy, calibration, task difficulty, inference cost and simple decision-weighted losses. Do not regress three archived models and call the result generalization.

[LIBERTy](https://arxiv.org/html/2601.10700v1), sections 3.2–3.3, already uses structural counterfactuals and effect-distance measures for explanation faithfulness. Its target is the explained model's response, rather than normative environment probabilities. This distinction limits direct equivalence, but defeats any broad claim that structural text counterfactuals or response-distance metrics are new.
