# Pre-registration: quantitative tests of the task-invariance theory on workstream A's trajectories and against workstream B's measurements

**Status.** Written 2026-12-11 and committed before any quantity was computed from A's training trajectories, and before
any learner-account prediction was computed for B. CPU only, no GPU. Branch `research/theory-validation` (from
`research/theory-invariance` at 8d2bb8e, the tag `research-theory-B-predictions-2026-12-09`). Code:
`scripts/research/theory_validation_A.py` (part A) and `scripts/research/theory_validation_B.py` (part B), each with a
planted-effect test in `tests/test_theory_validation.py`. Results go to `notes/research/theory_validation_results.md`.

**What is and is not blind.** The model-side outcomes are already known and published. A's probability shifts, nats,
legitimate-use values and object-named split are in `A_results.md` (sections 4, 5, 11); A2's in `A2_results.md`; B's in
`B_results.md`. What is not yet known, and what this note fixes in advance, is every quantity the theory computes from
the training data (the cell success rates of section 3.3 of `theory_task_invariance.md`, below "cell quantities"), and
every learner-account prediction for B. The tests therefore ask whether quantities computed from the data, by formulas
and rules fixed here, reproduce known model behaviour. That guards against tuning the formulas to the outcome. It does
not make the tests blind to the outcome in the way a fresh experiment would be, and the results note will say so.

Part A is labelled **confirmatory within this note** for the five primary verdicts V1 to V5 (pre-specified formulas,
tolerances and decision rules); everything else is **exploratory**. Part B is **post hoc**: B's outcomes, including
the facts that motivated some accounts (the opposite-signed "carried" type), were read before this note was written.

## 1. The question

The theory note (`theory_task_invariance.md`, section 3.3) explains a task effect on history-determined failures by a
learner that cannot split a "cell" of histories. Inside such a cell its population optimum is the logged success rate
given the cell, the task line and the action, so the task contrast it shows equals the difference between the logged
success rates of actions on the task's object (match) and on another object (no match) in that cell. Section 9 of the
note asks for this to be measured on A's real training data and tested against A's measured effects, "including the
unexplained exploration result" (the more-exploration privileged arm P′ had a larger effect than the privileged arm P,
while every simulated learner predicted the opposite). Part A does that. Part B compares B's measured quantities with
the predictions of each idealized learner account in B's own world, where every reference probability is exact.

## 2. Part A: quantities

### 2.1 Training data

For arm $x$ and seed $s$ the training sample is rebuilt with A's own frozen code (`wf/research/arms.py` at
`research/A-natural` b54382a: `sample(pool, arm, seed, B)` with $B$ = 53,729 environment steps from
`data/budget.json`), from the archived trajectories `text-wm-runs-archive/research_2026-12/A/traj/train`. The rebuilt
sample must reproduce `ids_sha256` in the run's `sample.json`; a mismatch stops the analysis for that run. The arm R
uses P's sample of the same seed with the task lines of `random_task_lines(trajs, pool, seed)`. Arms and seeds: P 1–5,
S 1–5, P′ 1–3, R 1–5 (all five, as in A's section 11; the frozen three-seed version is reported beside), T 1–3
(secondary only). A2 (OLMo 2 7B) used the same samples for P, S and R seeds 1–3; its runs are a secondary replication.

**Per transition** (every logged step of every trajectory in the sample): the verb (`action_type`), whether it
succeeded (`not fail`), the chooser (informed or exploratory), and **match**: whether the action's object type equals
the goal object type of the task line the arm trains on (`parse_task(line).obj`; for R the redrawn line). For P and S
the computed match is checked against the stored `targets_goal_object` and the agreement rate is reported. Only the
five verbs of the evaluation failures count: take, move, clean, cool, heat.

**Loss weights.** A trained with outcome reweighting within cells of verb by determination status
(`data/weights.json`, pool-specific; R and T use P's pool). The population optimum of a weighted log loss is the
weighted success rate, so the primary rates are weighted: a success counts $w_{\text{succ}}$ and a failure
$w_{\text{fail}}$ of its verb-by-determination cell. Unweighted rates are reported beside them.

### 2.2 Cells (coarsenings)

A coarsening $\psi$ is the information the learner is assumed to keep when it falls back to the cell. Three are fixed
here; none will be chosen by fit.

- **Verb only** (primary). The learner keeps the verb and whether the task names the action's object, and nothing
  about the history. This is the one-cell formula taken literally: "takes on the task's object against takes on
  another object", all histories pooled.
- **Verb by named** (secondary). The verb, and whether the action's object type has already appeared by name in an
  earlier observation of the episode (the definition of `named_in_history` in `scripts/research/A2_coreport.py`,
  applied to the training history; for evaluation items it is that function itself). Motivated by A's section 11.3.
- **Verb by history length** (secondary). The verb and the number of earlier steps in four bands: 0, 1–3, 4–7, 8 or
  more (A's strata).

### 2.3 Cell quantities and predictions

In a cell $c$ of arm $x$, seed $s$, let $r_1$ be the weighted success rate of the match transitions and $r_0$ that of
the no-match transitions. Both are smoothed by adding half a success and half a failure (in weight units of 1) so that
neither is 0 or 1. The two cell quantities are

$$G_{x,s}(c) = r_1(c) - r_0(c), \qquad \Lambda_{x,s}(c) = \log r_1(c) - \log r_0(c).$$

**Why these.** Suppose the model reads the history correctly with probability $1-\eta$ and otherwise falls back to the
cell (the theory note's noisy reader). On a determined failure its success probability under the aligned task is then
$\eta\, r_1$ and under the swapped task $\eta\, r_0$. So the probability shift is $\eta\, G$, and when $\eta\, r_1$ is
small the log-odds effect is $\Lambda$, whatever $\eta$ is (A's doubting-reader formula, with the cell in place of a
success-compatible state). These are the two predictions tested.

For an evaluation item $i$ (A's 1,500 determined failures, `items/items_fail.jsonl`) with cell $c(i)$, the arm-level
predictions are item means, averaged over the arm's seeds:

$$\bar G_x = \frac{1}{|S_x|}\sum_{s \in S_x} \frac{1}{1500}\sum_i G_{x,s}(c(i)), \qquad
\bar\Lambda_x = \frac{1}{|S_x|}\sum_{s \in S_x} \frac{1}{1500}\sum_i \Lambda_{x,s}(c(i)).$$

A cell with fewer than 20 match or 20 no-match transitions (unweighted) in a seed sample is "unsupported"; its items
take the verb-only value for that seed, and the number of such items is reported.

### 2.4 Observed quantities (A's model outputs, recomputed)

For each run, from `runs/<arm>_s<seed>/eval/items.jsonl` (untagged rows; T with the queried action tagged as the
study did), with $L_1 = \log p(\text{first token of the success reply}) - \log p(\text{Nothing})$ and $\sigma$ the
logistic function, the run's probability shift and nats are the item means of
$\sigma(L_1^{\text{aligned}}) - \sigma(L_1^{\text{swapped}})$ and $L_1^{\text{aligned}} - L_1^{\text{swapped}}$.
These must reproduce A's co-report (`A_coreport_posthoc_R5seeds.json`) to 3 decimals; otherwise the analysis stops.

### 2.5 Interval and decision rules

Seeds are the replication unit. For a ratio of two arms' mean observed values, the interval is for the log ratio, by the
delta method, with Welch–Satterthwaite degrees of freedom:

$$\log\frac{\bar y_x}{\bar y_y} \pm t_{\nu}\sqrt{\frac{s_x^2}{n_x \bar y_x^2} + \frac{s_y^2}{n_y \bar y_y^2}}.$$

For a single arm's level the interval is the $t$ interval of the seed values (log scale for positive quantities when
the prediction is a ratio band, linear otherwise; stated per verdict).

**Tolerance band.** A prediction $\hat\theta > 0$ is quantitatively met if the truth lies within a factor of 2 of it:
the band is $[\hat\theta/2,\ 2\hat\theta]$, i.e. $\pm \log 2$ on the log scale. The factor 2 is chosen because the
theory is parameter-free here and the seed precision (about $\pm 0.6$ on the log ratio with five seeds, from A's seed
spread) cannot resolve a tighter band; it is fixed before any cell quantity is computed.

**Verdicts** (equivalence logic, as in the project's other notes):

- **met**: the 90% interval lies entirely inside the band (two one-sided tests at 5%);
- **contradicted**: the 99% interval lies entirely outside the band (99% = Bonferroni over the five primary verdicts);
- **not determined**: anything else.

If a prediction is at or below a floor (probability 0.005; nats 0.10; ratio 0.05), the band is absolute instead:
$[-\text{floor}, \text{floor}]$ around zero for the level, and the same rules apply. For a ratio prediction below
0.05, "contradicted" means the 99% interval of the observed ratio lies entirely above 0.10.

### 2.6 Primary verdicts (verb-only cell, weighted rates)

| Verdict | Prediction tested | Observed quantity |
|---|---|---|
| V1 | the ratio of probability shifts, privileged over same-information, equals the ratio of their mean cell gaps | ratio of arm-mean probability shifts, P over S |
| V2 | the ratio, more-exploration over privileged, equals the ratio of their mean cell gaps (this is the exploration result) | P′ over P |
| V3 | the ratio, randomized-goal over same-information, equals the ratio of their mean cell gaps | R over S |
| V4 | the same-information arm's log-odds effect equals its mean cell log ratio | S's arm-mean nats |
| V5 | the privileged arm's log-odds effect equals its mean cell log ratio | P's arm-mean nats |

V1 to V3 hold the reading-error rate equal across arms, so it cancels. V2 also carries a directional statement
written into the theory note: the one-cell formula predicts P′ below P because a smaller share of P′'s goal-object
actions are informed. If $\bar G_{P'} < \bar G_P$ and V2 is contradicted, the account cannot produce A's exploration
result even with the real cell quantities. If $\bar G_{P'} > \bar G_P$, the real data reverse the simulation's
assumption, and V2's band says whether the size follows.

### 2.7 Secondary and exploratory analyses (no verdict enters the primary count)

1. **Other cells.** V1 to V5 recomputed under the verb-by-named and verb-by-length cells, and with unweighted rates.
   Reported in full; none is selected.
2. **Absolute shift with a separately estimated reading error.** For each run, an outcome-independent estimate of
   $\eta$ from held-out trajectories (`eval/heldout_steps.jsonl`): over held-out steps that are determined failures on
   the goal object (`determined`, `fail`, `goal_obj`, one of the five verbs), the mean predicted success probability
   $1 - e^{\ell_{\text{Nothing}}}$ divided by the run's verb-only $r_1$ for that step's verb, averaged. The predicted
   shift of the run is then $\hat\eta\,\bar G$, compared per arm with the observed shift under the band rules
   (verdict labelled secondary). The held-out readout ($1 - p(\text{Nothing})$) differs slightly from the two-token
   readout; this is stated, not corrected.
3. **Named against not named.** Under the verb-by-named cell, the predicted sign of (not-named minus named) mean
   $G$ per arm against the observed per-seed difference in mean probability shift (and in nats, against $\Lambda$),
   $t$ interval over seeds: met if the 95% interval excludes 0 in the predicted direction, contradicted if it excludes 0
   in the other, otherwise not determined.
4. **By verb.** Predicted $G$ and $\Lambda$ by verb against the observed by-verb means; Spearman correlation over the
   five verbs, per arm; descriptive.
5. **Tagged arm.** For T queried with the exploratory tag, a tag-reading learner's cell contains only exploratory
   actions, so its predicted shift is $\eta(\beta_1 - \beta_0)$, the exploratory match minus no-match success rates
   (the "legitimate leakage" term of the one-cell formula). Ratio T(explore) over S against $(\beta_1-\beta_0)/\bar G_S$.
6. **A2 (OLMo 2 7B)** replication of V1, V3, V4 and V5 on its P, S, R seeds 1–3, same rules, labelled secondary.
7. **Legitimate-use readout.** On A's legitimate-use items (go to / open whose observation does or does not reveal the
   goal object), a blind learner of the verb cell predicts
   $\log[\rho_1/\rho_0]$ on revealing items and $\log[(1-\rho_1)/(1-\rho_0)]$ on non-revealing ones, where $\rho_1$ is
   the weighted share of logged go-to (open) steps whose observation names an instance of the task's object type and
   $\rho_0$ the same share for object types present in the episode's layout other than the task's (averaged over
   types). The predicted estimand (revealing minus non-revealing) is compared with A's values per arm under the band
   rules; secondary.
8. **Learning dynamics (exploratory).** A scored 375 items (`curve_fail`) at six intermediate checkpoints. Per run, the
   probability shift, nats and the success-against-failure AUC are traced over training steps, with the final value
   from the final evaluation on the same items. A "shortcut first" account (the match feature is learned before the
   history is read) expects the probability shift to peak at an intermediate checkpoint while AUC still rises. Its
   pattern is called present for an arm if, in at least 80% of the arm's seeds, the largest shift is at an
   intermediate checkpoint and the final shift is below 0.75 times that peak. Descriptive.

### 2.8 Checks that stop the analysis

The sample hash (2.1), the recomputed observed values (2.4), and a planted-effect test: on synthetic trajectories
where match transitions succeed with a known rate, the code must recover $G$ and $\Lambda$ to 1e-9 and return every
verdict branch (met, contradicted, not determined) from constructed seed values.

## 3. Part B (post hoc): learner accounts against B's measurements

### 3.1 Observed quantities (B base model, `int` probes, three seeds, both generators)

Recomputed from the archived `scores_final.jsonl` with B's own estimator (`run_metrics` in
`scripts/research/B_analysis.py`, imported unchanged), and checked against `B_metrics.json` and `B_postprocess.json`:

- **Fraction of the theoretical excess learned**: the slope, over unsettled probes, of the model's excess on its own
  arm's theoretical excess (P, P5, M25, M50, M75), overall and by history-length band.
- **Settled goal effect by type** (retry, locked, carried; probability-0 settled probes), in nats and as a probability
  shift, every arm.
- **Settled probability shift**, pooled over types.
- **Q's legitimate use** (LR9 minus LR1 mean goal effect on unsettled probes) and Q's excess.

### 3.2 Accounts and their free parameters

Write $p^{\text{ref}}_i(c)$ for the arm's own exact observational reference on probe $i$ under task line $c$ (the
`OWN_REF` map of `B_analysis.py`) and $p^{\varnothing}(c)$ for the same reference on the empty history (the value on
any length-0 `int` probe for that role; it does not depend on the box).

- **Exact reader** (no parameter): the model equals $p^{\text{ref}}$.
- **Mixture reader, empty-history fallback** (one parameter $\eta$ per run):

$$\hat p_i(c) = (1-\eta)\, p^{\text{ref}}_i(c) + \eta\, p^{\varnothing}(c).$$

- **Mixture reader, pooled-cell fallback** (one parameter per run): as above with $p^{\varnothing}(c)$ replaced by the
  success rate of all training takes in the arm's (regenerated) data whose task line stands in the same relation to
  the taken object (names it, names the other, names none). The training data are regenerated with B's frozen
  `episodes_for_seed` / `build_sequences` (commit e740aae); Q's soft targets and C's copies are included as trained.
- **Log-space shrinkage** (one parameter $\lambda$ per run), with probabilities clipped to $[10^{-4}, 1-10^{-4}]$:

$$\hat\ell_i(c) = (1-\lambda)\,\operatorname{logit} p^{\text{ref}}_i(c) + \lambda\,\operatorname{logit} p^{\varnothing}(c).$$

- **Additive goal bias** (one parameter per run, the task offset $b$): the model's own neutral log-odds plus a constant,
  $\hat\ell_i(\text{aligned}) - \hat\ell_i(\text{other}) = b$ on every probe, with
  $\hat\ell_i(c) = \ell^{\text{model}}_i(\text{neutral}) + b_c$, $b_{\text{aligned}} - b_{\text{other}} = b$ set to the
  run's mean unsettled goal effect, and $b_{\text{other}} = 0$ (fixed convention; reported).
- **Support asymmetry** (post hoc, generated by the "carried" sign; sign prediction only, no parameter): a settled
  failure is predicted with more confidence the more training examples of its type the model saw, so the settled
  log-odds effect of type $\tau$ has the sign of $n_{\tau}(\text{other}) - n_{\tau}(\text{aligned})$, the training
  counts (regenerated data) of settled takes of type $\tau$ whose task line names the other object or the taken one.

**Fitting rule.** Every one-parameter mixture or shrinkage account is fitted on the **neutral** task line only, by
least squares in probability (mixtures) or log-odds (shrinkage) over all `int` probes of the run. The aligned-versus-
other quantities are then predictions, not fits. The additive account is fitted on the mean unsettled goal effect, so
its fraction-learned and settled predictions are tests and its mean unsettled effect is not. Fit quality: the share of
variance of the neutral predictions explained ($R^2$) and the fitted parameter with a probe-bootstrap 95% interval.
Identifiability: the results note states, for each account, which observed quantities the parameter is pinned by and
whether two accounts make the same prediction for a quantity.

### 3.3 Comparison rules

For each account, quantity, arm and generator: the account's prediction (mean over the three seeds' predictions)
against the observed seed mean with its 95% $t$ interval (2 degrees of freedom). Tolerances: fraction learned 0.15;
log-odds 0.5 nats; probability 0.05. **Consistent** if the prediction lies inside the observed interval and the
interval's half-width is at most the tolerance; **inconsistent** if the prediction lies outside the interval by more
than the tolerance; otherwise **not determined**. For settled-type signs: the predicted sign against the observed
sign where the observed interval excludes 0; cells whose interval includes 0 are "not determined". These are
descriptive labels on a post hoc comparison, not tests.

## 4. What would change the reading

- If the cell quantities reproduce V1 to V5 within a factor of 2, the noisy-reader-plus-coarse-cell account is a
  quantitative description of A, not only a qualitative one.
- If V1 or V2 is contradicted, equal reading quality across arms plus a history-blind cell cannot explain A's arm
  ratios; the secondary absolute test (2.7.2) then says whether arm-specific reading quality can.
- If V4 and V5 are contradicted with predictions far above the observed nats, the doubting-reader limit overstates the
  log-odds effect; the models are not in the small-$\eta$ regime or do not fall back to a history-blind cell.
- Nothing in part A tests learning dynamics or pretrained tendencies; 2.7.8 is descriptive only.
