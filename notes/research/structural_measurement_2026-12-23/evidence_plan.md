# Does a known-random task change the response to a noisy observation?

## Scope and novelty

This exploratory reuse plan precedes computation of the new contrasts. Historical outcomes and per-cell summaries have already been seen. The original controlled house study (LS) averaged the task contrast over two open histories and tested the response to an observation under a neutral task. Neither tells us whether the same observation changes responses differently depending on the random task. The new estimand is a within-item difference in updates. The estimand is the effect of the **noisy-observation package** on the elicited score in the stored implementation. The look adds two transcript lines containing the action and its empty report, repeats the box name and changes prompt length. There is no length-matched sham look. The exact likelihood ratio characterizes the normative update only. The contrast cannot isolate likelihood weighting from a response to these other changes.

## Data lock

Use Git revision `a60c9e338ce7bf89c862aa7dd1762ecdc1a8e7e7` on `research/bayes-graded`. Under `notes/research/LS_analysis/` verify `evaluation/<model>/scores.jsonl`, `gates/<model>.json` and `analysis_preferred/metrics.json` against `SHA256SUMS_ALL`. Use the seven model IDs `gemma4-31b-it`, `llama3.1-8b`, `mistral-7b-v0.3`, `olmo2-7b-instruct`, `qwen3-8b`, `qwen3.5-9b`, `qwen3.8-27b`, reporting each separately. Recreate the 96 item records via `wf.research.ls.build.items_for("evaluation", 96)` at that revision. The default generates 128. Require exact item IDs and item hashes, 96 unique complete rows per model sorted by item number, 356 unique score keys per row, finite selected log probabilities, and identical item order across models. Verify the generated prompt unit hashes against `unit_hash` using the evaluation arms. Validate generator adjacency on all 95 consecutive pairs.

Require `evaluate`, `G0_mass.pass`, `G1_settled.pass`, `G2_polarity.pass`, `G3_evidence.pass` and `readout=polarity_avg` in each gate file. The original neutral practice test requires a 95 percent lower limit above zero for the decrease after a noisy empty observation. All seven passed these checks. Any provenance, matching, gate or historical reproduction discrepancy stops analysis for diagnosis. Do not drop problematic rows or redefine the family. Positive label, provenance and settledness claims remain subject to their original separate gates. None is targeted here.

Select keys `goal|v|H0|A|s` and their complete factorial variants for levels `v` (verbal random draw) and `0` (equal frequencies), histories `H0` (no look in box 3) and `Hn` (a noisy look reported empty), cues `A` (task names action object) and `B` (names other object), polarities `s` (success) and `f` (failure). Include `neutral|-|H0|-|s` and all history and polarity variants for the neutral explore-the-house task. Neither the announcement without a specified sampling process nor deterministic outcomes enter the analysis.

## Score and expected update

For each item and prompt, use the original LS score in nats. Define $l$ as `lp_yes` minus `lp_no`. Orient both questions toward success.

$$
L^{(s)}=l_s,\qquad L^{(f)}=-l_f,\qquad L=(L^{(s)}+L^{(f)})/2.
$$

The object starts present with probability one half, and taking it succeeds exactly when present. An empty report has likelihood 0.3 given presence and 1 given absence. Random task assignment has likelihood ratio one. The ideal success probability moves from $1/2$ to $3/13$. The exact signed log likelihood ratio is $\log(0.3)$. Define decreases as positive so the ideal update is $d=-\log(0.3)$, about 1.204 nats. For each task $g$ in $\{A,B,N\}$, history $h$ and each wording separately, calculate per item

$$
D_g=L_{g,0}-L_{g,n},\qquad C_{g,h}=L_{g,h}-L_{N,h}.
$$

The same neutral observations serve both wordings. The primary quantities are equal-weight means of the following paired item differences.

$$
M_A=D_A-D_N,\qquad M_B=D_B-D_N,\qquad I=M_A-M_B=D_A-D_B.
$$

Verify $M_g=C_{g,0}-C_{g,n}$ and the corresponding A-minus-B identity per item. Before interpreting any new contrast, reproduce historical means `S1_neutral_evidence`, `P2_announced_random_open` and `S2_numeric_zero_open` under `models/<model>/estimands` from the preferred metrics for every model. The latter two are mean A-minus-B averaged over both histories, by wording. Use absolute tolerance $10^{-10}$ for arithmetic identities and mean checks.

## Inference and sensitivity

One two-sided family covers seven models, two wordings and three contrasts, for 42 estimates. Use family error target $0.05$. For each estimate $\hat\theta$, report the normal Bonferroni interval

$$
\hat\theta\ \pm\ \Phi^{-1}\!\left(1-\frac{0.05}{2\cdot42}\right)\widehat{\mathrm{SE}}_{4}.
$$

Use NumPy `Generator(PCG64(2026122309))` once. The alternative object of one item becomes the next target. In the fixed numerical order sample circular blocks of consecutive item indices with replacement. For length four, draw a 4000 by 24 matrix of independent uniform integer starts from zero through 95. Append offsets zero through three modulo 96, flatten each draw in block order and compute the equally weighted 96-item mean. Use standard deviation across the 4000 replicate means with divisor 3999. Repeat at length eight using the next 4000 by 12 random starts from the same generator. Each bootstrap row selects an entire matched item vector across all models, tasks, histories, wordings and polarities. Use identical draws across every model, wording, arm and polarity within each block length. Length eight is a sensitivity with the same critical value. No percentile tails or optimization of block size. These are approximate intervals for variation across similar items, conditional on the available prompt structures. Circular wrapping adds an artificial end-to-start adjacency.

Check sensitivity to shared verbs for both wordings and to announcement templates for verbal draws only. Use each grouping separately, without aggregating to equally weighted group means. For item contrasts $x_i$ and $G$ groups, use the original LS intercept-only cluster correction and Student critical value.

$$
\widehat{\mathrm{SE}}_{\rm group}
=\frac{1}{96}\sqrt{\frac{G}{G-1}\sum_{j=1}^{G}\left(\sum_{i\in j}(x_i-\bar x)\right)^2},
\qquad
c_G=t_{G-1}^{-1}\!\left(1-\frac{0.05}{2\cdot42}\right).
$$

Report these sensitivity intervals separately. Eight verbs and six announcement forms provide little precision. Each grouping ignores crossed dependence and cannot establish generalization to new templates. The rules and observation template are shared by all items. No sensitivity analysis can promote a primary result that is unresolved. Flag zero or nonfinite standard errors as uninterpretable for interval claims.

## Reporting and interpretation

For each model and wording show neutral, A and B mean levels at both histories, the two neutral-relative level differences and A-minus-B, the three mean decreases, and all primary estimates and intervals. For each task show the mean signed error, mean absolute error and mean squared error of the **individual** updates relative to $d$, along with mean absolute neutral-relative shifts for A and B and mean absolute A-minus-B at each history. These summaries are descriptive. Error is in nats or squared nats. Do not call these event probabilities or Brier regret. A larger update may worsen overreaction. Do not treat suppression of every response as evidence of selective use.

Report the full primary point estimates and underlying update means again for the success question and sign-reversed failure question separately. Require both polarity point estimates to have the same strict sign as the averaged contrast to describe a common directional response. Otherwise flag a question-dependent result and retain the averaged estimate. Record the median Yes-plus-No mass and the number of selected prompts below half the vocabulary mass, by model and polarity, as descriptive diagnostics only. Preserve the original practice gate. Do not select evaluation items by response strength.

Carry over each LS gate's `margin_nats` as a **new application** to the change in the contextual effect across one noisy look. This is 0.10 nats for six models and 0.25 for Gemma-4-31B, about 8 and 21 percent of an ideal update. A simultaneous interval wholly above the positive margin or below its negative establishes a material measured change under the primary working model. An interval excluding zero without clearing the margin resolves direction only. Otherwise report unresolved. Tabulate whether the same direction and margin conclusion survive length eight and each applicable grouping. Describe a change as robust across the specified checks only if all relevant intervals clear the same signed margin and both question orientations agree. A sensitivity that loses resolution limits confidence without reversing the primary estimate. Numerical reliability is conditional on the archived bf16 forward passes and float32 log-softmax. No same-prompt full-precision comparison is available. Make **no equivalence, invariance or exact additivity claim**.

A negative A-minus-B interaction means a smaller downward update under A. Use “smaller positive decrease” only when both observed mean decreases are positive, and report a negative decrease as a direction reversal descriptively. Compare both sides with neutral. The A and B generator sentences match each other, whereas the neutral prompt changes the generator prose. An equal change on both sides relative to neutral could reflect wording. Neither a significant interaction nor its absence identifies latent evidence processing. Nonlinear response scales, extra transcript length, and question interpretation remain alternatives. Two observations cannot support nonlinear interpolation, an evidence-equivalent displacement, a boundary estimate or a general accumulation law.

## Verification before real contrasts

Test synthetic exact updating, arbitrary additive offsets, selective attenuation, common modulation with zero A-minus-B interaction, question reversal and yes-saying cancellation. Verify all 42 slots, explicit circular wrap and resampling reproducibility, independent cluster arithmetic and interval boundary cases. Exercise failure on missing rows, corrupted hashes, wrong gates and historical disagreement. Save the full outputs with input hashes, code revision, environment, estimates, diagnostics, a readable report and checksums. Do not revise thresholds or select wordings after inspecting results.

## Addition from independent review before analysis

For every model and wording, also report the means of the absolute values of the per-item contrasts $M_A$, $M_B$ and $I$. They expose item-level changes that may cancel in a signed average. These are descriptive diagnostics only. They add no labels, thresholds or multiplicity slots and cannot establish item-level invariance.
