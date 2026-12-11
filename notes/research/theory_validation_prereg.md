# Pre-registration, version 2: quantitative tests of the task-invariance theory against workstreams A and B

**Status.** Version 2, 2026-12-11. Version 1 (commit fd835b7) was reviewed before anything was computed; the review is
`review_theory_validation_prereg_2026-12-11.md`. It found three fatal problems, and this version replaces version 1. The
response table is section 5. CPU only. Code: `scripts/research/theory_validation_A.py`, `theory_validation_B.py`, tests
in `tests/test_theory_validation.py`.

**What was already known when this was written.** This is a pre-specified analysis of largely public data, not a blind
test.

- A's, A2's and B's model-side results are published, including every mean effect used below except one (next bullet).
- Not read: A's goal effects on determined *successes* (test T5). A's notes do not report them.
- Cell success rates: A's `data/support.json` and section 9 of A's design note already give, for seed 1, the unweighted
  failure rates of goal-object and other-object actions by verb and determination status. For the take verb they are
  about 2.4% against 99.5% in both the privileged and the same-information data. So the order of magnitude of the
  main predictions below is already inferable: several nats, larger than the observed effects. What is new here is the
  full computation (weights, all seeds, all verbs, the randomized arm's redrawn task lines, the finer cells) and the
  decision rules, fixed before that computation.
- B's outcomes were all read, including the facts that motivated one account.

Nothing below is called confirmatory. Part A has a small pre-specified family (T1 to T5, Holm-corrected); everything
else is exploratory. Part B is post hoc.

## 1. Which learner is being tested

The theory note explains a task effect on history-determined failures by a learner that misreads the history's
verdict with a small probability and then relies on a coarse summary, a *cell* (section 3.3). Two versions were
possible, and they predict different things. The one tested as primary is the note's own simulated learner (`NoisyReader` in
`theory_sim.py`): a reader that is Bayes-optimal given a verdict seen through a noisy channel, plus the cell and whether
the task line names the action's object (*match*).

Let $n^+_m$ and $n^-_m$ be the weighted training counts of successes and failures in the cell among actions with match
status $m \in \{0, 1\}$ (1 means the task names the action's object). Given a reported verdict $v$, the reader's success
odds are

$$
\frac{p(\text{success} \mid v, m)}{p(\text{failure} \mid v, m)}
= \frac{n^+_m}{n^-_m} \cdot \frac{P(v \mid \text{success})}{P(v \mid \text{failure})}.
$$

The reading-error rate enters only the second factor, which does not depend on the task line. So the log-odds effect of
the task line, aligned minus swapped, is the same for **every** item in the cell, whatever was read, whatever the
error rate, and whether the item is a determined failure or a determined success:

$$
\Lambda(c) = \log\frac{n^+_1}{n^-_1} - \log\frac{n^+_0}{n^-_0}.
$$

This identity needs one assumption: the reading error, given the true outcome, is the same whether or not the task names
the object (*uniform errors*). If errors differ by reason for failure, and the mix of reasons differs by match, the
effect can depart from $\Lambda$ and need not be equal across items.

Under uniform errors this account is sharp: it has no free parameter on the log-odds scale. Its predictions are a *level* (the
effect in nats equals the raw log-odds association in the training data) and an *additivity* (equal effects on
failures and successes, and across reasons for failure). The second version, a reader whose *prediction* mixes the
exact answer with the cell's success rate, is kept as a rival (section 2.6).

## 2. Part A: workstream A's trajectories

### 2.1 Training counts

For each arm and seed the training sample is rebuilt with A's frozen code at b54382a (`arms.sample` with 53,729
steps; for the randomized-goal arm R also `arms.random_task_lines`). The rebuilt trajectory ids must reproduce the
`ids_sha256` in the run's `sample.json`, or that run is dropped and the fact reported. Arms: privileged P and
same-information S (seeds 1 to 5), more exploration P′ (1 to 3), randomized goal R (1 to 5; the three-seed reading, seeds 1 to
3, reported beside, because seeds 4 and 5 were added after results were read).

A transition counts if its verb is one of the five verbs of the evaluation failures (take, move, clean, cool, heat).
*Match* means the action's object type equals the goal object of the training task line (`parse_task`; for R the redrawn
line). For P, S and P′ it must agree with the stored `targets_goal_object` on at least 98% of counted transitions, or the
analysis stops. Counts are weighted with A's loss weights (`weights.json`, the pool's weight for the transition's verb by
determination cell and outcome), because the optimum of a weighted log loss is the weighted odds. Every count gets
$+0.5$ before the odds.

**Primary cell: the verb.** An arm-and-seed prediction is $\Lambda$ averaged over the 1,500 evaluation failures' verbs.
Exploratory cells: verb by named (whether the action's object type was named in an earlier observation; this keeps
absent objects out of the named cell); verb by object type (which removes the proxy route for R); verb by missed fact
(below). A cell needs at least 5 successes and 5 failures (unweighted) in each match class, or its items fall back to the verb
cell; if most items fall back the cell is labelled unusable. An exploratory cell never changes a T1 to T5 verdict.

### 2.2 Observed quantities

From `runs/<arm>_s<seed>/eval/items.jsonl`, first-token readout: the item effect is
$L_1(\text{aligned}) - L_1(\text{swapped})$ with $L_1 = \log p(\text{first reply token}) - \log p(\text{Nothing})$. The run
values of mean nats and probability shift must reproduce the published ones to 3 decimals (P, S, R:
`A_coreport_posthoc_R5seeds.json`; P′: `prob_shift_first` of `A_metrics_frozen_19runs.json`), or the analysis stops. Note that
the readout's logits are rounded to steps of 0.06 to 0.125 nats, which matters for small effects only.

### 2.3 The five tests

Let $y_s$ be a run's mean effect in nats on the 1,500 failures and $\Lambda_s$ its seed's predicted effect. All use $t$
statistics over seeds.

| Test | Claim tested | Arm |
|---|---|---|
| T1 | the effect's size equals the prediction within a factor of 2 | same-information |
| T2 | as T1 | privileged |
| T3 | as T1 | randomized goal, five seeds |
| T4 | the direction of the exploration difference, more exploration against privileged, is the predicted one | P′ and P |
| T5 | the effect on determined successes equals that on determined failures within a factor of 2 | P and S runs together |

**T1 to T3.** With $x_s = \log(y_s / \Lambda_s)$, the claim holds if the mean of $x$ lies in $[-\log 2, \log 2]$. *Met*
p-value: the larger of the two one-sided p-values against the ends. *Contradicted* p-value: the one-sided p-value that
the mean is outside, beyond the nearer end. If the arm's mean $\Lambda$ is below 0.2 nats (possible for R), the claim
becomes: the mean of $y$ lies in $[-0.4, 0.4]$ nats, same two p-values. If a $y_s \le 0$ makes the log undefined, the
linear version with ends $0.5\,\Lambda_s$ and $2\,\Lambda_s$ is used.

**T4.** Predicted sign: the sign of the P′ minus P difference of mean $\log(n^+_1 / n^-_1)$ over the evaluation items
(the term that drives the probability shift); if that difference is under 0.1 in absolute value, or the two arms' per-seed predictions overlap, there is no
prediction and T4 is not determined. This test, unlike T1 to T3, assumes equal reading-error rates in the two arms. Observed: Welch $t$ on the log of the runs' probability shifts. *Met* and *contradicted*
p-values: one-sided, for the observed difference having the predicted or the opposite sign.

**T5.** Items: the determined successes of A's success set whose verb is one of the five and whose aligned task names the
action's object and whose swapped task does not (about 83). All of them act on an object the history has named, and
A found smaller effects on named objects, so the comparison uses the failures whose object the history names (167),
averaged within verb and reweighted to the successes' verb mix; all failures are reported beside it. For each of the 10 runs with success mean $u_s$ and failure mean $f_s$, form
$u_s - 0.5 f_s$ and $2 f_s - u_s$. *Met* needs both positive (the larger one-sided p-value); *contradicted* needs either
negative (twice the smaller one-sided p-value). Per arm beside it; if P and S fall
on opposite sides of a band end, T5 is not determined. Being met would support additivity, which an additive reader
predicts too, not this account in particular.

**Error control.** Two Holm families, the five *contradicted* p-values and the five *met* p-values, each at 0.05. A test is
**contradicted** if its Holm-adjusted contradicted p-value is at most 0.05, **met** if its Holm-adjusted met p-value is,
and otherwise **not determined**. For T3 a verdict either way is lowered to not determined if the three-seed reading falls on
the other side. "Factor of 2" is a choice: these are parameter-free predictions, and a wider band would accept the null.

**Reading.** If T1, T2 and T5 are met, the coarse-reader account is a quantitative description. If T1 or T2 is
contradicted from below (observed effects much smaller than the prediction), the verb-cell reader with uniform errors is rejected as a description of the size. If T3 is contradicted
from above, the randomized arm's residual does not come through this cell. If all five are not determined, the data cannot assess the account.

### 2.4 What each test can return

From the published per-seed spread (before Holm): T1 is contradicted if the prediction is above about 5 or below about
0.8 nats, T2 above about 9 or below about 1. T3 is contradicted if the prediction is above about 3 or below about 0.4
nats. With the seed-1 rates already public, the take verb alone predicts about 9 nats for both arms (the reviewer's
arithmetic), so T1 is almost certain to be contradicted and T2 borderline; that is stated
here so the result is not read as a surprise. T5's outcome is not inferable from anything read.

### 2.5 Rival accounts through the same rules

T1 to T3 are recomputed for each rival, with the same p-values but outside the Holm families: the **null** (no effect,
the $[-0.4, 0.4]$ rule); the **prediction-level mixture**, whose log-probability effect is
$\log r_1 - \log r_0$ with $r_m = n^+_m/(n^+_m + n^-_m)$ (the observed quantity becomes the mean of
$\log \sigma(L_1^{\text{aligned}}) - \log \sigma(L_1^{\text{swapped}})$); and the exploratory cells. The coarse-reader account is said to
be supported only if it is met and neither the null nor the mixture is.

### 2.6 Exploratory analyses

1. **Reason for failure.** The verb cell predicts equal effects across reasons within a verb. A's published numbers
   already show this fails descriptively (for P, object not named: 6.27 nats for a wrong or closed receptacle, 1.50 for
   being elsewhere). The **missed-fact** cell keeps the account but assumes the reader misses only the deciding fact:
   for an item failing for reason $\rho$, the cell is the verb's successes plus its failures for reason $\rho$. Predicted
   against observed by verb and reason, with per-arm correlations.
2. **Other cells** for T1 to T3; unweighted counts.
3. **Learning dynamics.** A scored 375 failures at six training checkpoints. Per run: probability shift, nats and the AUC,
   at matched fractions of training, with the final value on the same items. A shortcut-first account expects the
   shift to peak before the end while the AUC still rises; called present for an arm if at least 80% of its seeds have
   their largest shift at an intermediate checkpoint and a final shift below 0.75 of it.
4. **A2** (OLMo 2 7B, same samples): T1 to T3 and T5 on three seeds, descriptive.
5. **By verb** predictions against observations, shown as a table with intervals.

Version 1's held-out estimate of the reading error, tagged-arm ratio and legitimate-use prediction are dropped: the first
is circular, the second needs a common error rate, and the third's formula does not match its readout.

## 3. Part B: learner accounts against B's measurements (post hoc)

### 3.1 Observed

Recomputed with B's own estimator from `scores_final.jsonl` (base model, `int` probes, three seeds, LR1 and LR9) and
checked against `B_metrics.json` and `B_postprocess.json`: the fraction of the theoretical excess learned (P, P5, M25, M50,
M75; by length for P); the settled effect by type (retry, locked, carried) in nats and probability; the pooled settled
probability shift; Q's excess and legitimate use.

### 3.2 Accounts

$p^{\text{ref}}_i(c)$ is the arm's exact observational reference (B's `OWN_REF`), $\pi_i(c)$ the interventional one, and
$p^{\varnothing}(c)$ the reference on an empty history.

- **Exact reader**, no parameter: the model equals its reference.
- **Coarse mixture**, one parameter: $\hat p_i(c) = (1-\eta)\,p^{\text{ref}}_i(c) + \eta\, f(c)$, with the fallback $f$
  either $p^{\varnothing}(c)$, or the pooled success rate of the training takes whose task line stands in relation $c$ to
  the taken object. Training data regenerated with B's code at e740aae; the regenerated text must match the run's
  `data_sha`.
- **Log-odds shrinkage**, one parameter: a weighted average of the log-odds of $p^{\text{ref}}_i(c)$ and
  $p^{\varnothing}(c)$, probabilities clipped at $10^{-4}$ (sensitivity: $10^{-3}$, $10^{-5}$).
- **Additive bias**, one parameter $b$: two variants, $\operatorname{logit}$ of $\pi_i(\text{neutral})$ or the model's
  own neutral log-odds, plus $b/2$ for aligned and minus $b/2$ for other.
- **Support asymmetry** (no parameter, sign only): the settled effect of a type has the sign of its training count
  under the other task line minus its count under the aligned one. It was proposed because of the carried type's
  sign, so it gets no credit for that sign.

Every one-parameter account is fitted the same way: least squares in probability over the run's unsettled `int` probes under
all three task lines (log-odds for shrinkage and additive). Fit quality: share of variance explained and a probe-bootstrap
interval for the parameter. A neutral-task-only fit is reported beside it; if the two parameters disagree, the account's
parameter is not task-invariant, and that is stated.

### 3.3 Comparison

What the fit did not touch, and so counts as a check: the settled quantities (probability shift, and the signs of the
retry and locked types) and Q's legitimate use relative to its fitted arms. What it did touch: the fraction learned, overall
and by length; reported as in-fit. The carried type is reported but never scored. Each cell compares per-seed observed
minus predicted: **within tolerance** if the 90% interval of the difference lies inside the tolerance (fraction 0.15, nats 0.5,
probability 0.05), **outside** if the 95% interval lies entirely beyond it, otherwise **not determined**. With three
seeds the reach is limited (a probability cell needs a seed spread under about 0.03). No account is declared best.

## 4. Multiplicity and labels

Part A's family is T1 to T5. The results note states how many other cells it reports and calls none of them a test.

## 5. Response to the review

The reviewer then read version 2 (`review_theory_validation_prereg_confirming_2026-12-11.md`): nothing fatal, four
required edits, all made here (uniform errors stated; T5 against named failures; T4's separation rule and assumption;
T3's two-way rule; the support rule on outcomes).

| Point | Response |
|---|---|
| F1 cell rates already public | accepted: status rewritten, "confirmatory" dropped |
| F2 verdicts near-empty or decidable now | accepted: ratio tests and their factor-2 bands replaced; T4 directional; section 2.4 states what can be returned; T5 is new and unread |
| F3 not the note's learner | accepted: the Bayes reader is primary, the mixture a rival; both derived here |
| M1 eta equality | accepted: T1 to T3 hold for any error rate; no cross-arm ratio |
| M2 one-sided bound | no longer applies: for the Bayes reader the effect is exact for any error rate |
| M3 absent objects, object identity | accepted as exploratory cells (named, object type) |
| M4 failure-reason heterogeneity | accepted: missed-fact cell; the published failure of the verb cell is stated |
| M5 held-out eta circular | accepted: dropped |
| M6 asymmetric error | accepted: one Holm family each, both at 0.05 |
| M7 rivals | accepted: null and mixture through the same rules |
| M8 intervals | accepted: per-seed predictions, logs or Fieller-type contrasts |
| M9, M10 stop rule, freedom | accepted: reference files, support rule, R seeds, match threshold, no rescue by exploratory cells |
| B1 fit domain | accepted: common fit on unsettled probes under all task lines; neutral fit beside |
| B2 additive asymmetry | accepted: symmetric offsets, two variants |
| B3 carried sign | accepted: never scored |
| B4 comparison rule | accepted: paired differences, interval-within-tolerance |
| B5, B6 | accepted: clip sensitivity, data hash check, no best account |
