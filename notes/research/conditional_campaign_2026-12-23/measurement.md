# Measuring contextual changes from a score to a decision

A contextual change can be large yet have no effect on the action. An apparently unchanged average can conceal frequent mistakes in both directions. The [module](../../../wf/conditional_measurement.py) therefore carries the paired predictions, their position in an ordered menu, the actual decision rule and the consequences of each selection through the same calculation.

The [programmed examples](planted/measurement/report.md) and [machine-readable results](planted/measurement/metrics.json) exercise these distinctions. They supply no empirical model comparisons. The implementation follows the earlier [first-acceptable replay](../measurement_2026-12-23/downstream.py) and [strict ranking convention](../structural_measurement_2026-12-23/ranking_plan.md). This extension leaves those analyses and the [frozen sensor protocol](../evidence_processing_2026-12-23/DESIGN.md) intact.

## What is paired

Run one model, instrument, context, reference, split, weighting scheme and policy at a time. The instrument identifier must specify the domain, channel, prior, score definition, question orientation, prompt version and numerical path where these affect comparability. Use a stable family identifier for the highest independent unit, shared across all data splits. A state identifier must distinguish repeated menus or question forms within that family. Keep candidate identity, order, type, world, evidence, target action and actual planner objective fixed across scores. Align the same actions before constructing the paired records. The module cannot discover a false pairing, a renamed development family or undocumented selection of a favorable evaluation subset.

An explicit neutral exploration instruction and an omitted instruction are separate reference conditions. Run each comparison separately, including matching versus neutral and alternative versus neutral. The module treats each change as contextual. Calling it inappropriate requires a condition in which the contextual cue carries no legitimate additional information for that outcome. Evaluate informative and reversed goals against their own exact updates.

For candidate $i$, let $x_i$ be the success-oriented reference score and $y_i$ the corresponding contextual score. Define

$$
d_i=y_i-x_i,\qquad
D=E[d_i],\qquad A=E[|d_i|],\qquad
P=E[\max(d_i,0)],\qquad N=E[\min(d_i,0)].
$$

The negative component is signed, so $D=P+N$ and $A=P-N$. Cancellation is $1-|D|/A$ when $A>0$ and undefined otherwise. Take absolute values before averaging across items. Recompute within feasible and infeasible candidates. Discrimination is the mean success score minus the mean failure score for each condition. The change is the difference between the two outcome-conditioned mean shifts. Missing outcomes leave those diagnostics undefined.

The pooled estimand weights each eligible candidate, mixed pair or menu equally within its own analysis. The family estimand first averages eligible records within each family and then weights the contributing families equally. A family missing a class contributes only to the class it has. Consequently, outcome-specific estimates can cover different families. Conditional estimands use the support of the requested quantity. Inspect the retained counts, family counts and underlying records. Comparisons across models require an explicit common population.

## Which decisions changed

For the ordered threshold policy the reference margin is $m_i=x_i-\tau_0$. The contextual acceptance rule is

$$
d_i^{\rm accept}=\mathbf{1}\{m_i+d_i-(\tau_1-\tau_0)>0\}.
$$

Compare the original scores and cutoff, contextual scores only, changed cutoff only and both changes together. Recompute from the original float64 scores by strict comparison to avoid numerical cancellation in the rearranged expression. Equality fails. The first acceptable candidate wins. With no accepted candidate, choose the first proposal. Preserve the examined prefix even when the chosen action coincides with the fallback. The alternative ranking policy selects the first maximum and has no cutoff. Other policies require an explicit adapter checked against their original logged selections. A threshold or ranking replay cannot stand in for a generative planner that also rewrites its menu.

| Unit | Denominator | Corruption | Correction |
|---|---|---|---|
| Candidate classification | All candidates with feasibility labels, including unexamined proposals | Correct accept or reject becomes wrong | Wrong becomes correct |
| Pair discrimination | Within-menu pairs containing one feasible and one infeasible action | Feasible action loses a strict win, including a new tie | Feasible action gains a strict win, including from a tie |
| Selected action | Menus with feasibility labels | Feasible choice becomes infeasible | Infeasible choice becomes feasible |

Gross flows use the full eligible denominator in each row. Net harm is corruption minus correction. The change in strict pair accuracy has the opposite sign. Pair gaps use earlier minus later scores. Each pair retains the old gap, new gap and their difference. The latter equals the difference between the two candidate perturbations in exact arithmetic. All-pair order changes, strict reversals and changes into or out of ties have all within-menu pairs as denominator. Candidate crossing rates also appear on the union of the two examined prefixes. Crossing alone says nothing about correctness. Selection changes can alter cost even if both choices remain feasible.

Use costs only with a verified common cost-to-go table for the same state, environment, goal and continuation convention. Supply the global optimum over available environmental actions, including those outside the menu. A zero benchmark is valid when costs are already expressed in regret units. The module rejects costs below the supplied optimum and incomplete cost menus. It cannot verify the underlying planner or environment. Under cost minimization,

$$
R(s,a)=Q^*(s,a)-V^*(s),\qquad
\Delta R=Q^*(s,a_{\rm context})-Q^*(s,a_{\rm ref}).
$$

Positive change is worse. This is a local counterfactual at the same state. A closed-loop effect additionally depends on later choices and changed state visitation.

## Alternatives to comparing raw score units

**Neutral calibration.** Fit one monotone probability map per model and instrument with `fit_calibration` on independent neutral development scores and binary outcomes. Give each development family equal total weight. Pool tied scores before applying weighted isotonic least squares. Interpolate between fitted score knots and decline values outside the observed score range. The immutable fit records input identities, development family IDs, input digest and knots. Save the fit before opening evaluation outcomes. Reuse that exact object for every evaluation condition. The API checks split, reference, model, instrument and family overlap. These checks depend on truthful provenance. A new map chosen after seeing the comparison would break the design.

Report matched-support probability shifts, both Brier losses and coverage. A flat map can suppress all movement and have poor predictive value. Inspect its number of distinct outputs, neutral held-out loss, calibration reliability and discrimination against a development-rate baseline before proposing it as a useful scale. Score interpolation is a modeling assumption, especially across sparsely observed regions. A calibrated score in one environment need not remain calibrated after a goal or distribution change. In the sensor environment an uncertain posterior alone does not supply an observed binary outcome.

When an exact conditional probability is available, pass the prediction and exact target to `proper_regret`. The expected binary Brier loss includes outcome noise. Its excess over the exact forecast is squared probability error. The expected excess log loss is the Bernoulli relative entropy from the exact law to the prediction, in nats. A prediction assigning zero probability to any event with positive probability under the exact law gives an infinite log regret, represented by a null value and an explicit infinity flag. Retain this failure in aggregates. No clipping is applied. These expectations differ from realized losses against a sampled binary label and from environmental action costs.

**Neutral margins and separation.** For a neutral threshold policy, scale the shift by absolute reference margin where the margin is nonzero. Zero-margin items still contribute to actual decisions. Divide by neutral success–failure separation only when it is positive and both classes exist. There is no additive denominator constant. Very small denominators can dominate. Report the unscaled results, absolute denominator distribution, numerical sensitivity and coverage beside every ratio. The separation denominator uses the full labeled evaluation panel, so this statistic is a descriptive diagnostic. It cannot enter an outcome-blind forecast. Its positive sign alone does not establish reliable discrimination. The bootstrap recomputes the denominator and suppresses unstable ratios. Omitted-reference comparisons have neither neutral ratio.

**Equivalent evidence.** Hold fixed the physical observation channel, starting prior and readout. Use only a qualified independent neutral development grid of known environmental log likelihood ratios with balanced cells. Average mappings at each grid point within each family, then average families. `fit_evidence` requires a prior study qualification and its recorded digest. The digest is provenance supplied by the study adapter, which must verify the actual gate bytes and numerical scope. A development gate alone cannot waive a failed evaluation qualification.

The additional diagnostic requires a prespecified positive slope floor in score units per evidence nat. For each adjacent segment compute the paired slope per family. Require every one-sided Student lower bound to exceed the floor, splitting the error allowance across segments by Bonferroni. This is an approximate development screen. For constant slopes the numerical bound equals the observed slope, which suffices for deterministic fixture checks and supplies no population guarantee. In empirical use, an unresolved or degenerate qualification requires review before interpretation. The floor and error allowance must be chosen before evaluating a model. A failing segment blocks the whole diagnostic. This separate fixed-prior map does not replace the frozen multiple-prior comparison or its own thresholds.

For an exact initial evidence value $e$ and paired contextual shift $d$, the change in evidence units is

$$
e_{\rm equiv}=F_m^{-1}(F_m(e)+d)-e .
$$

Use piecewise linear interpolation only inside the observed grid and score range. The starting point is the fitted neutral mean at the specified evidence, which differs from inverting an individual noisy score. This quantity depends on evidence level. A compressed but increasing response can turn a small score change into a large equivalent evidence shift. A failed qualification, mismatched physical channel, missing evidence value or unsupported endpoint precludes interpretation. No evidence scale can be transferred from the sensor to arbitrary household or crafting actions without validation.

**Shared support.** `common_support` intersects the family, state and candidate keys across compatible model reports and checks position, type, truth and evidence. It returns union size, shared count, the number supported on every model, a digest of retained keys and per-model raw and transformed summaries on that intersection. The separation denominator remains the model’s original full-panel denominator. This function does not fit new maps, select models or repair failed qualifications. Inspect the excluded population, especially when context itself drives scores outside the fitted range. Selection on the shifted endpoint can attenuate the retained effects. Compare predictive utility with common targets and untouched outcomes according to the downstream protocol.

## Sampling and numerical uncertainty

`bootstrap` resamples complete families with replacement using one matrix of multinomial counts over sorted family identifiers. The same seed on the same family set pairs comparisons across conditions. Pooled summaries use the resampled sums divided by resampled counts. Family weighting gives each contributing family its within-family mean before averaging. Cancellation and separation ratios are recomputed per draw. The function returns pointwise percentile 95 percent intervals with 4,000 draws by default. It suppresses intervals with fewer than five contributing families, less than 95 percent valid draws, undefined point estimates or zero resampled variation. Constant source values are carried through exactly. Resampled ranges no larger than eight floating-point steps at the largest absolute replicate are also suppressed as numerically unresolved. This relative diagnostic has no absolute cutoff for small shifts. Binary event rates require at least five families containing events and five containing complements. Net harm and cost changes require five families with at least one nonzero observation. These are descriptive safeguards, without simultaneous error control or an assurance of adequate precision. Preserve the frozen inference rules of each actual study. Synthetic reports explicitly disallow bootstrap intervals.

Intervals condition on the development fits. To quantify fit uncertainty in confirmations, independently resample development families, refit calibration or evidence maps, resample evaluation families jointly across arms and rerun the complete support calculation. Retain the proportion of unstable fits and unsupported endpoints. A conditional interval alone cannot resolve uncertainty about a learned map. No new confirmation rule is assigned by this library.

For numerically material conclusions, compare independently repeated and higher-precision model forwards using identical rendered prompts, tokens and model source. `numerical_audit` checks alignment and reports changes in score contrasts, choices, transformed values and support. It accepts a study-specific tolerance for the raw contrast. It neither performs inference nor declares a gate passed. Even unchanged paired shifts can hide decision changes if the two paths have a common score offset. Use the study’s predeclared gates and recheck near-cutoff cases and small denominators. Inputs already rounded by a low-precision scorer cannot be repaired by later float64 calculations.

## Reproduction

From the repository root, use the project Python environment and a fresh output directory.

```sh
python -m pytest -q tests/test_conditional_measurement.py
python -m wf.conditional_measurement --out /tmp/conditional-measurement-example
```

See the [tests](../../../tests/test_conditional_measurement.py) for construction of the immutable records, qualification failures, neutral calibration, common support, family resampling and cutoff examples. The [checksums](planted/measurement/SHA256SUMS) cover the programmed report and data.
