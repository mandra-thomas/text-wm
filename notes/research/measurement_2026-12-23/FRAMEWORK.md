# Measuring contextual effects on a world model

A world model predicts what an environment will do after an action. A task line can change that prediction without changing the physical transition. Four questions then need separate answers: did the prediction move, in which direction, did it become less accurate, and did a decision based on it become worse? None of the four answers determines the others.

The observational unit is an explicitly identified transition, with its history, action, known outcome, model and response format fixed. A context intervention changes only the stated context allowed by the study. The baseline must be named: another object's task, a neutral exploration instruction and an omitted task line are different conditions. In this reanalysis each substantive task line is compared separately with neutral exploration. The original aligned-versus-swapped contrast remains a bridge to earlier work.

Let the two success-oriented scores be the baseline and intervention values. Their difference is

$$\Delta_i=s_i^1-s_i^0.$$

A score can be a log likelihood ratio between two response strings. Such a score is a useful operational readout, but normalizing the two strings' likelihoods does not establish a calibrated probability of environmental success. Conclusions therefore name the readout. The anchored yes/no question may itself elicit a judgment about task progress, whereas a complete response-string ratio includes wording and length preferences.

## Direction, magnitude and cancellation

The signed mean measures direction; mean absolute and root mean squared changes measure sensitivity to the intervention. The latter puts more weight on large changes.

$$B=\mathbb E[\Delta],\qquad I=\mathbb E[|\Delta|],\qquad R_{\mathrm{rms}}=\sqrt{\mathbb E[\Delta^2]}.$$

The positive and negative contributions show what a small mean hides.

$$P=\mathbb E[\max(\Delta,0)],\qquad N=\mathbb E[\max(-\Delta,0)],$$

$$B=P-N,\qquad I=P+N,\qquad |B|\leq I\leq R_{\mathrm{rms}}.$$

Provided the absolute effect is numerically reliable and not effectively zero, directional consistency is

$$C=\frac{B}{I}.$$

A value near zero is compatible with substantial changes of opposing signs. It is not evidence of invariance. Cancellation magnitude has an especially direct meaning:

$$K=I-|B|=2\min(P,N).$$

These are a compact decomposition, not six independent discoveries. Report the signed and absolute means with the two directional contributions; use the ratio and RMS as diagnostics. The empirical distribution, including tails and proportions crossing declared positive and negative thresholds, prevents a mean from hiding a small influential subset.

Numerical reliability comes first. Same-input repeats test repeatability only under their actual model, prompt, precision, kernel and hardware. They cannot detect deterministic rounding shared by both executions. A finite repeated subset cannot establish a universal upper bound on error. Deadband sensitivities must be distinguished from estimated noise floors:

$$I_\epsilon=\mathbb E[\max(|\Delta|-\epsilon,0)].$$

If the result disappears under a plausible numerical tolerance, its substantive interpretation remains unresolved. An exact repeat on a few games does not license a claim about arbitrarily small changes on every item.

## Common shifts and separation of outcomes

With genuinely paired successful and unsuccessful transitions, estimate the two shifts separately.

$$\delta_+=\mathbb E[\Delta\mid Y=1],\qquad\delta_-=\mathbb E[\Delta\mid Y=0],$$

$$G=\frac{\delta_++\delta_-}{2},\qquad D=\delta_+-\delta_-.$$

The common shift is general success promotion or suppression on a class-balanced population. The separation change asks whether the success and failure means move apart. It is the change in their mean score gap; it is not a separate measure of rank discrimination. Under equal outcome weights the common shift is exactly the pooled signed mean, so they should not be counted as independent findings.

The sign of the new separation change is opposite to the earlier X1 raw failure-minus-success difference. Earlier standardized values also divide by a different scale and cannot be converted merely by reversing their sign.

Global ROC-AUC compares every successful item with every failed item; matched concordance compares each success with its own failed twin. Both award half credit for equal scores. Global AUC answers a ranking question, not a calibration or threshold-error question. Mean separation, ranking and decision error can change in different directions.

Repairing a failed action's history produces a meaningful matched transition but changes the evidence and often its length or recency. A resulting difference in contextual shifts is an interaction with this matched evidence intervention. It does not isolate a causal effect of outcome polarity independent of the changed history. Unmatched natural successes and failures do not identify even that controlled interaction.

## Corruption, correction and thresholds

For a declared threshold, predict success only above the threshold. Exact ties are recorded separately, including their outcome class. The original asymmetry and balanced accuracy answer different questions:

$$A(t)=\operatorname{FPR}(t)-\operatorname{FNR}(t),\qquad
\operatorname{BA}(t)=1-\frac{\operatorname{FPR}(t)+\operatorname{FNR}(t)}2.$$

A high asymmetry means errors are tilted toward false success; it does not give their total frequency. Evaluate both over a declared threshold grid rather than choosing a favorable threshold after inspecting outcomes.

Let corruption be the fraction of all items that were correct at baseline and become wrong; let correction be the fraction that were wrong and become correct. Use a different symbol for correction from the RMS measure.

$$H=\Pr(\widehat Y^0=Y,\widehat Y^1\ne Y),\qquad
Q=\Pr(\widehat Y^0\ne Y,\widehat Y^1=Y).$$

Then the error change is an exact accounting identity:

$$\Delta\operatorname{Err}=H-Q.$$

A small net change can conceal large turnover. Report both unconditional fractions and, separately, the conditional risks among initially correct or initially wrong predictions. Give the denominators. On an equal-class population, error is one minus balanced accuracy; in a natural deployment population the relation depends on outcome prevalence. Neither balanced classification error nor a diagnostic threshold is itself an observed policy cost.

## Margins connect score changes to decision changes

At a fixed threshold the signed correctness margin and signed movement toward the correct answer are

$$m_i=(2Y_i-1)(s_i^0-t),\qquad u_i=(2Y_i-1)\Delta_i.$$

Away from ties, corruption requires

$$m_i>0,\qquad m_i+u_i<0.$$

Large shifts far from the decision boundary can leave decisions unchanged. Small shifts near it can matter. Thus differences between models can reflect their shift distributions, baseline margins or dependence between the two. A correlation between a baseline and its subsequent difference also contains mathematical coupling from baseline subtraction; it is not a mechanism by itself.

Descriptive standardization compares models on a shared distribution of baseline-margin bins. Its target population and retained support must be explicit. Report full-population, overlap-only and reweighted rates so that dropping difficult items is not mistaken for an effect of weighting. If there is no common positive-margin support, a comparison of corruption vulnerability is not assessable. Negative-margin items cannot undergo strict corruption because they start wrong. Broad bins equalize bin frequencies, not every within-bin margin difference. This operation is not causal mediation.

## Scale, heterogeneity and accuracy

For within-model comparisons across interventions, use one fixed baseline reference population and denominator, with robust alternatives:

$$\widetilde\Delta_i=\frac{\Delta_i}{\sigma_{\rm ref}}.$$

The reference standard deviation, scaled interquartile range and scaled median absolute deviation are reported with the population that defines them. An intervention's own shift SD is inappropriate for measuring mitigation magnitude: uniform attenuation would shrink its numerator and denominator together. Reference normalization removes one scale choice; it does not make different response formats psychologically or probabilistically equivalent.

For a prespecified partition with item shares, dispersion decomposes as

$$\operatorname{Var}(\Delta)=\operatorname{Var}_k(B_k)+\mathbb E_k[\operatorname{Var}(\Delta\mid k)].$$

Cancellation has a distinct exact decomposition:

$$K=\sum_k w_k(I_k-|B_k|)+\left(\sum_k w_k|B_k|-|B|\right).$$

The first term is cancellation remaining within groups; the second is cancellation between group means. A large within-group remainder does not prove stochastic behavior. A single prediction per intervention cannot establish whether an item's susceptibility would repeat. Contributions from different overlapping partitions must not be added.

When predictions are genuine event probabilities and binary outcomes are observed, proper scoring loss is available:

$$\Delta\mathrm{BS}_i=(p_i^1-Y_i)^2-(p_i^0-Y_i)^2
=(p_i^1-p_i^0)(p_i^1+p_i^0-2Y_i).$$

If a simulator supplies the exact event probability rather than a realized outcome, squared forecast error is excess expected Brier loss:

$$\mathbb E[(p-Y)^2]=(p-q)^2+q(1-q).$$

If the intervention legitimately changes the conditional target, changes in squared error to the target and changes in total expected Brier loss differ by the target's uncertainty term. Do not impose invariance where the task supplies legitimate evidence. Fitted calibration requires an independent calibration split and out-of-sample assessment; none is fitted in the X1 reanalysis.

## From candidate predictions to policy cost

A policy uses a menu of candidates, an ordering or objective, thresholds and possibly a fallback. A harmful candidate flip need not be selected. A policy can also choose a failing fallback after previously acceptable successful actions are suppressed. Therefore observed decision harm must be linked to the actual compatible menu and selection rule. Candidate-level descriptive measurements and state-level failed selections have different units. Closed-loop costs additionally depend on which states the changed policy visits. A fixed logged-state replay cannot identify those occupancy effects.

Cross-model correlations based on four checkpoints do not establish a general ranking of harm predictors. Within-model, game-grouped held-out prediction can test whether an association transports across episodes, but a contemporaneous harmful-flip measure uses intervention scores and labels and is an explanation diagnostic, not a predeployment predictor. Ongoing forecasting studies must keep their held-out games sealed.

## Predicate-level extension

Binary success is only one feature of a transition. A minimal extension predicts independently audited state fields: ingredient availability before the action, intended consumption and production, and unrelated fields that should not change. Preconditions and next-state effects are different time points and must be scored separately. Goal relevance is a second annotation axis, not an exclusive alternative to being an intended effect or invariant.

For a known binary predicate, probability movement and forecast error are

$$I_{ij}=|p_{ij}^1-p_{ij}^0|,\qquad E_{ij}^c=(p_{ij}^c-v_{ij})^2.$$

Categorical count predictions use field-level changes, correctness, corruption and correction instead. Missing or unparsable predictions are not false values. Unknown state variables are not known negatives. The pilot should first establish gold simulator transitions, extraction coverage, numerical repeatability and whether this richer readout reveals errors beyond mechanically applying the predicted success bit to the true state. Only that additional information justifies scaling the experiment.
