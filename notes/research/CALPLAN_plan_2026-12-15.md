# Plan: do practical corrections of a world model's probabilities reduce planning loss? (fixed before any cross-validated result)

**Status: exploratory.** Data: goal-free gate scores of CL2 (`R/CL2/runs/r1/gate/<model>/`), 240 house states and 168 two-stage states asked in two
families (tool, direct). One model has arrived (Qwen3-8B); the script takes a model name. No gate or threshold is changed, and no model is
declared competent by this analysis.

**What has been seen already (`QUAL_failures_2026-12-15.md`, section 3).** On the 120 judge states of the house: the frozen map removes 32% of the history-blind
planner's loss; setting settled takes to 0 gives 45%, scaling takes to sum to 0.9 gives 24%; removing the error common to a class of question, with exact
probabilities as the reference, leaves a plan that removes 64%. So the direction of the main comparison below is not a blind guess. The fit half's regret has not been looked at.
Cross-validation protects each state from its own label, not the analyst from having seen half of the states.

**Metric.** Regret of the planner's first action against the exact optimum (return units), and the share of the history-blind planner's regret removed. Planner unchanged.

**Evaluation.** Ten folds by hidden layout, balanced over history length, five random partitions; every map, class mean, residual pool and method choice uses only the
other nine folds. Tool and direct share layouts, so they share folds and, as in the gate, maps. A state's regret is averaged over partitions; intervals come
from 10,000 resamples of states (they do not include the variation from refitting; the spread over partitions is printed). No pooling over families or models.

**Calibration labels.** (a) exact probabilities; (b) one sampled yes/no outcome per question, drawn jointly from the exact posterior; (c) one outcome for one
random question per state, the cheapest realistic log. (a) is available only in simulators whose rules are known.

**Observable situation of a question** (transcript only). Take: failed before / known locked / seen elsewhere / seen here / looked, not seen / not looked, the last
three split by "known unlocked". Look: seen here / seen elsewhere / looked, not seen / not looked. Lock: known locked / known unlocked / take failed before / unknown. Final step: not carrying.

**Methods that use the model's scores.**
1. `raw`; 2. `temperature` (one divisor); 3. `frozen` (one logistic map per kind, the gate's form, refitted in each fold: the reference); 4. `isotonic` per kind.
5. `frozen+rules`: known failures 0, known locks 0 or 1, a look where the object was seen elsewhere 0, final step before carrying 0; then, with no sighting,
   takes are projected onto sum at most 0.9 and looks onto sum at most 0.63 (Bernoulli information projection: one common log-odds shift, only when the limit is broken).
6. `open+rules`: the same rules, with the map fitted only on questions the rules leave open. 7. `isotonic+rules`.
8. `situation`: one slope per kind and one offset per situation (ridge 0.1 on offsets). 9. `situation_slopes`: also a slope per situation.
10. **`situation+rules`**. 11. `structure`: one location probability per box, the Bernoulli projection of take and look predictions (from 6) onto the stated rules
   (look = 0.7 location; take = location times unlocked; sum at most 0.9; 1 where seen), locks from 6.
12. `frozen|avg_cal`: planner's action values averaged over 40 bootstrap refits; 13. `frozen|avg_res`: over 40 draws of calibration residuals; 14. `frozen|risk`: mean minus one
   standard deviation over the same draws; 15. `situation+rules|avg_res`; 16. `situation+rules|risk`.
17. `nested`: the method among 2 to 16 with the lowest regret in an inner five-fold split of the calibration states.

**Baselines without a language model.** Each of 6, 8, 10 and 11 with every slope fixed at 0 (same labels, same estimator; constants replace the scores): `open+rules|noLM`,
`situation|noLM`, `situation+rules|noLM`, `structure|noLM`. `simple_rule`, no planner and no labels: object seen: check the lock if unknown and two steps are left, take
if unlocked or unknown with one step left, quit if locked or failed; not seen: look into the least-looked-into box not known locked or failed while two steps are left, else quit. Also history-blind, and exact.

**The one primary comparison.** `situation+rules` minus `frozen`, house, labels (a), paired regret per state, 95% interval.
**Key secondary.** `situation+rules` minus `situation+rules|noLM`, same setting. "The model adds" if the interval is below 0; "practically the same" if it lies within
plus or minus 0.01 (CL2's margin for a decision's regret); otherwise "not determined". Everything else is descriptive; all differences to `frozen` are counted and Holm-adjusted together.

**Also reported.** Errors against exact probabilities (mean absolute, excess cross-entropy); calibration sets of 10 to all states; transfer of maps between house and
two-stage states; oracle substitutions in a separate table; a simulated closed loop on new layouts with scores drawn from held-out states, after checking that the same drawing
reproduces the real first-decision regret at the gate.

**Limit known in advance.** In this house the situation nearly determines the exact probability, so calibrating by situation writes most of the answer into the map. An improvement
by 8 to 11 is therefore evidence about the model only as far as it exceeds the same method without the model.
