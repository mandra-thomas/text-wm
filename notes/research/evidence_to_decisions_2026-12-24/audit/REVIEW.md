# What would justify a native pilot?

**Proceed to a disjoint practice and feasibility study once the model, sensor and instrument qualify. Defer an efficacy claim.** Three reciprocal development pairs can catch bugs in sign conventions and task alignment. They cannot establish how errors co-vary in a shared scene or support selection among many probability models. A native pilot resolves a real ambiguity even when reciprocal pairs are scarce. It should estimate whether the model reads both options correctly and whether there are enough independent harmful switches to justify a subsequent comparison.

## Why one-dimensional calibration is insufficient

Suppose the neutral policy correctly picks A, and after adding the fitted naming shifts the predicted A-minus-B score margin is $1/2$. On development examples, each action has an equally likely residual of $-1$ or $+1$. The named policy chooses B when

$$
\tfrac12 + \varepsilon_A - \varepsilon_B < 0 .
$$

If both residuals always agree, that probability is zero. Independent residuals give one quarter. Opposite residuals give one half. Every one-action residual distribution is identical across these examples, including its mean, variance and calibration. Predicting one quarter in either dependent example adds $1/16$ expected Brier loss relative to the true rate. [The enumeration](verify.py) reproduces [all three cases](dependence.json). Physical independence of the states and sensors imposes no such independence on errors in paired prompts.

A strict transfer model can still make a falsifiable probability forecast. Estimate residuals from out-of-fold single-action fits, keeping every version of a family together. Declare the assumed pairing in advance and apply it to every method. Show sensitivity to shared and oppositely ordered residuals, including the effect on the comparative loss. An empirical paired calibration, learned dependence parameter or intercept correction belongs in a separately labeled adaptation analysis. Even an excellent mean calibration curve can hide a model that predicts the same risk on every item. Show loss relative to that constant, conditional reliability and choice accuracy on untouched pairs.

## Minimum conditions for an informative comparison

### Verify physical and textual independence

Enumerate both binary states, both sensor outputs and both assignments using the original sensor probabilities. Check rational marginals and prove that changing the objective neither changes the action set, costs, probability of success nor utility. Describe it as an unrelated assignment drawn after the state and reports. The planner values either successful take equally. Use common joint text with only the action slot changed between candidates. Test side, label, order, mapping and question polarity swaps. Balance objective assignments within each unique history. An objective describing the action to be rewarded would change the optimal policy.

### Qualify the new decision interface

On practice families outside both fit and evaluation, require comparable success scales, token validity, adequate response mass, settled controls and precision agreement for both candidates and both orientations. Check neutral ranking separately for each side and for wide versus close gaps with a prespecified criterion above chance. Handle near-zero margins using a fixed numerical tolerance and common deterministic tie rule, and report tie sensitivity. A fair random tie needs a common coupling across references. Reserve equal-truth cases for diagnostics. Distinguish omission from exploration. Passing the original one-box gate alone leaves interference from the second report untested.

### Define what the forecaster knows

Use an allowlist of observable design fields and, for the conditional analysis, only the target neutral scores. Separate family IDs, repeated nouns, prompt templates and mirrored contexts before constructing any fold or pair. Hold out prior and report combinations from all fitted components claimed to extrapolate, including lookup tables and knot fitting. If a prescribed fit must use the whole grid, report its family transfer separately. The visible prior and sensor law mathematically determine the optimum. Hiding an oracle column alone cannot prevent its reconstruction. Restrict and inspect features, freeze functions and commit choice probabilities before a separate evaluator computes harm. Report a public-rule benchmark using the same visible inputs. A direct public-rule ranking forecasts normative actions and need not predict what the language model actually chooses.

### Evaluate probabilities on the right population

For unique-truth binary decisions let $q$ be the forecast probability of choosing A under the named task and let $a_N$ be the observed neutral choice. Let $a^*$ denote the optimum. The evaluator computes

$$
\widehat P(H)=\mathbf{1}\{a_N=a^*\}
\left[\mathbf{1}\{a_N=A\}(1-q)+\mathbf{1}\{a_N=B\}q\right].
$$

On neutral errors every forecaster receives the same zero harmful-event loss. Report the full-population score, the conditional score among neutral-correct decisions, rescue among neutral errors and the Brier score for named choice on every decision. A no-target-query forecast needs the joint distribution of neutral and named choices to predict unconditional harm. Multiplying marginal probabilities makes another dependence assumption. For a comparison conditional on the evaluator's observed neutral action, explicitly state that weaker deployment scope.

### Keep support and model selection honest

The original nonlinear benchmark requires supported contiguous empirical knots, no clipping, both inverse and translated argument in range, at least three of five mappings, half of families and at least 24 supported units per relevant cell. Preserve those gates and original uncertainty rules for the old analysis. Require joint coverage of both candidates on the native comparison and retain simpler models on the full population. Avoid any mask determined by target named scores. A native zero-report baseline requiring a held-out named intercept can be scored only as a separate diagnostic. On the primary test, learn shifts on development zero reports. Match fitting and tuning opportunities for the common and role-specific evidence models. Check a naming-only shift with nonlinear saturation, an evidence shuffle within exchangeable strata and a strong neutral score and margin control. If the evidence level is constant within a shuffled stratum, record the test as uninformative.

### Separate feasibility from efficacy

With only three reciprocal development pairs, fitting a paired switch-rate regression or selecting a winning comparator on their apparent accuracy is unstable. Either use a prespecified single-action validation surrogate with its limitation disclosed or freeze all single-action fits and use a disjoint paired pilot solely for feasibility and sample planning. Selecting a comparator from paired pilot performance must be labeled as using paired development information. A stricter alternative fixes the simpler comparator before any paired outcomes and reports simultaneous comparisons to all credible rivals. Freeze the choice before evaluation. Keep independent family counts and counts of families with harms, rescues and neutral-correct opportunities, with every assignment, template and mapping grouped. Use pilot family-level variance of paired loss differences and event prevalence to size the subsequent test at a prespecified worthwhile gain. Simulate the full support, selection and refitting procedure, including template clustering, under null, fixed naming and differential-response cases. A technical sample, synthetic effect or arbitrary event count cannot determine that gain.

## Stopping and interpretation

A failed instrument or unsupported common mapping leaves its dependent claim unassessable. If variation in evidence source is confounded with baseline level, a flexible score response can mimic weighting. Include matched true gaps at different baseline levels and matched posteriors with different contributions from prior and report. Report coverage separately by condition. If event-support or precision targets prove unattainable, retain a feasibility finding. An informative negative result requires an interval excluding the predeclared worthwhile gain under adequate support. Even a positive result would establish predictive transfer in a qualified model and task. A claim about objective semantics additionally needs a matched non-goal label comparison, and an internal mechanism requires further evidence.
