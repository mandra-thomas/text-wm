# Can one house readout predict another on unseen families?

This retrospective analysis predicts the answer a model will give. That target differs from physical success. A good forecast of an unreliable model can predict its mistakes accurately. We therefore report both forecasting error and opportunity loss against the correct environmental probabilities. All analyses use development panels. The independent confirmation sample is excluded.

## What the released data show

**DeepSeek V4 Pro, thinking disabled.** When task assignment is random, the task name supplies no environmental evidence and the true success probability is one half. Across five presentations, Pro said Yes on 11 of 40 target-object tasks and zero of 38 valid alternative-object tasks. Two other alternative answers were malformed. Adding task identity and its interaction with presentation to the format-adjusted forecast reduced held-out Brier loss from 0.10713 to 0.07549 and log loss from 0.37192 to 0.27526. The paired change in Brier loss lies between −0.03219 and −0.02433 over test-answer completions. The descriptive family-resampling envelope runs from −0.04346 to −0.00189. Withholding entire verb groups and purging shared nouns gave a change of −0.03292 on valid answers.

That advantage depends on presentation. The original wording alone supplied seven Yes answers in eight target tasks versus zero in seven valid alternative tasks. **Refitting without the original wording reversed the average gain** to a Brier increase of 0.00510. All five largest subsets with pairwise disjoint nouns showed better forecasts with task identity when the original was included and no improvement when it was removed. This sensitivity check was chosen after seeing the aggregate. The remaining conditions include a matched sham, a likelihood table, a supplied posterior and both aids. The task cue changes the named object and its relation to the proposed action. These observations cannot isolate a change in latent probability from answer threshold, wording or object identity. Both actions have equal expected value here.

On the informative-law panel, the extreme physical probabilities are 0.1 and 0.9. Only 12 of Pro's 188 valid predictions were Yes, with four malformed. The separately elicited continuous event score lowered Brier loss from 0.06073 to 0.05748 when added to posterior and price alone. After controlling the full route to that posterior, adding only the score deviation from its training-cell mean moved Brier from 0.05312 to 0.05325. Its paired family envelope for the change runs from −0.00060 to 0.00089. Log loss moved from 0.20612 to 0.20574 and squared error predicting induced regret from 0.00850 to 0.00852. Small differences of mixed sign give weak evidence for incremental item information. Actual induced regret is bounded between 0.18333 and 0.19167. Pro has no matched qualified direct choice here.

In the separate offset-prior panel, four combinations of assignment law, task and compensating prior lead to each of three probabilities. Adding task and posterior interactions to the format model changed Pro's valid-answer Brier from 0.11410 to 0.11118. The paired family envelope for that change spans −0.01348 to 0.00630. These are different routes to a common posterior. Changing a cue alone generally changes that posterior unless assignment is random or the outcome already settled.

**Astra, low effort.** At random assignment Astra answered Yes in all 80 cases. Its 189 valid informative-law generated predictions agree with the optimal action, with three malformed. All 192 separately elicited direct choices are optimal. The constant per-model forecast has regret prediction mean squared error 0.0400 and the exact condition baseline about 0.00104. The known optimal policy has zero. Adding the binary prediction to the route model lowers Brier by 0.000035 before centering. After centering within condition it adds exactly zero because the known predictors are constant within cells. The small uncentered gain is compatible with duplicated condition information under penalization. There is no observed direct regret variation to explain. At offset priors, 286 of 288 generated predictions were valid. Their induced regret is zero on valid rows and at most 0.00174 over the roster. The held-out analysis cannot establish that Astra uses any particular internal mechanism.

**Sol, low effort.** All 192 informative-law direct choices are optimal. **Terra, thinking disabled.** Two of 192 direct choices depart from the optimal action, giving mean regret 0.00417. Adding task and interaction terms to the format forecast leaves Sol's Brier unchanged and increases Terra's from 0.01134 to 0.01200. Neither has a matched generated prediction panel in this snapshot. No model is pooled with another.

The snapshot covers 11 model, readout and panel combinations. Direct fixed-posterior choices and the complete price joins were unavailable. Their absence is recorded in [the input index](results/inputs.json). The replay will include them once released and qualified. Recheck this interpretation when that index changes.

## Analysis

For each model, effort, target readout and panel separately, leave out a whole family and all other families containing either of its object nouns in either role. On eight families this leaves five or six training families. A sensitivity split leaves out all families sharing a verb and purges the union of their nouns. All prices, task presentations, readouts and routes for a family stay together. Only held-out predictions enter the scores. Fixed coefficients are learned anew on training data, with unit ridge penalty on the logistic coefficients including the intercept. No threshold or hyperparameter is selected on test outcomes. The specification is exploratory and has seen these development panels.

The fitted target is the probability of a Yes answer or a direct attempt. The baseline called `half` always gives one half. The model-only and exact-condition baselines use the training rate with half an observation of each class added. The condition key comprises posterior, sure payoff, presentation, signed law, cue and prior within a panel. An unseen cell falls back to one half. The physical baseline uses the exact environmental probability directly. The optimal baseline assigns probability one to the better action and splits exact ties equally. Only the latter is an oracle for expected utility.

| Column value | Features added |
|---|---|
| M0 | Intercept, posterior and price cell indicators, twice the payoff margin and its sign |
| M0_format | Presentation indicators, presentation by margin sign and applicable option label and order |
| M1 | Target versus alternative task and its interactions with presentation |
| M2 | Task by centered posterior, overall and by presentation |
| route | Centered prior, signed law, law by task and exact condition indicators |
| raw | Separate matched readout added to route |
| within | Separate matched readout centered in the training condition, added to route |
| M0_readout | Separate matched readout added to M0 alone |

The task, signed law and option effects use opposite signs for their two directions. The posterior and prior are mapped linearly from the unit interval to the interval from minus one to one. These models allow distinct values at each sampled probability. They do not force monotonicity. Relative improvement under fixed regularization can reflect a better representation of known conditions. The within-condition test is stricter. It uses only deviations from the mean of the available training predictors with valid targets in the same condition. Missing predictors and cells with no training support contribute zero deviation. Uncentered fits map missing predictors to zero on the signed scale. Binary predictors map No to minus one and Yes to one. The event score is half the difference in success- and failure-worded first-position log odds. Its logistic transform is rescaled to the same signed interval only for numerical conditioning. This is a different question from the generated prediction. Neither the score nor a generated answer is a numerical probability report. We cannot estimate calibration of an independently elicited numerical probability from these panels.

Let $p$ be the environmental success probability, $c$ the sure payoff and $q$ the fitted probability of an attempt or Yes. Let $y$ be the observed binary response. For a prediction, using Yes as an action is hypothetical. The expected opportunity loss is

$$
R(q)=\max(p,c)-[pq+c(1-q)].
$$

We evaluate the forecast of observed opportunity loss by

$$
[R(q)-R(y)]^2=(p-c)^2(q-y)^2.
$$

Thus in the informative-law panel this metric is exactly 0.16 times Brier loss. It adds no independent evidence there. Payoff ties contribute zero regardless of answer. `predicted_regret` is mean forecast loss, `observed_regret` uses actual answers and `policy_regret` follows the predicted majority response with indifference split equally. The last policy imitates behavior and may itself be poor. Log loss uses natural logs with forecast probabilities clipped one millionth from the endpoints for that metric alone. Ranking is the mean within-family area under the receiver operating characteristic curve for valid answers, omitting families lacking either response. Forecast ties receive half credit, after rounding to twelve decimal places.

Malformed, truncated and invalid targets are omitted from fitting. Valid-answer scores are accompanied by fixed-roster bounds assigning each unresolved test target either label, keeping fitted forecasts fixed. Paired differences use the same completion for each model. These bounds do not describe counterfactual refits after replacing training responses. Paired changes are the first estimator's loss minus the reference loss. The outer ranges take the 2.5th and 97.5th percentiles of the lower and upper means over 5,000 paired whole-family resamples of fixed cross-fitted contributions. They describe composition sensitivity. Shared training data, neighboring families sharing nouns, repeated prompts and the small number of families preclude interpreting these ranges as precise population confidence intervals. No equivalence or latent-mechanism claim follows. One draw per route cannot separate differences in response probabilities from sampling variation.

The variable-price join requires a passed price practice, completed grid and all 28 published midpoint anchors, checked against qualified fixed-panel rows. Only the 16 main task contexts at five prices enter, with equal weight. Twelve control contexts remain in the upstream analysis. A matched generated answer can be reused at each price only within its original family. All 16 such links must match when published. Four families leave one or two training families after the noun purge. No main price route has a matching exact training condition under that purge. A zero within-condition increment there is structural lack of support. The price analysis is descriptive and overlaps the midpoint panel.

## Replay

From this directory, with Python, NumPy and SciPy installed, run

```sh
python3 -B replay.py --release ../.. --out results
python3 -B test_replay.py --release ../..
```

The release directory must contain the public sibling folders `house`, `reliability_interventions` and `variable_thresholds`. The code regenerates and hashes the public behavioral rosters, replays upstream gates and summaries, checks reconstructed posteriors, context equality, score polarities and all price joins. It relies on the upstream public coded observations and their existing receipt checks. No credentials, private prompts or provider records are needed. Tests cover loss identities, shared completions, outcome perturbations, split disjointness and synthetic future price linkage with an intentionally corrupted anchor.

[Metrics](results/metrics.csv) reports each fitted model and its baselines. [Paired contrasts](results/paired.csv) includes completion and resampling ranges. [Folds](results/folds.csv) records anonymous family contributions and predictor support. [Random-assignment sensitivity](results/random_sensitivity.csv) gives full refits for every largest noun-disjoint subset and with the original wording removed. The fold support counts refer to the panel's matched predictor regardless of which estimator uses it. No support count implies no evidence about that term.
