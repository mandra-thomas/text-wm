# Harm decomposition and causal planner evaluation: results (2026-12-15)

**Status.** CPU only, archived inputs, read-only. Pre-specification: `harm_causal_plan.md` (commit 786aa6a), power
simulation committed before item B (ea1be7d). **Post hoc in origin** (the plan says what had been read before it was
written). Everything labelled *post hoc* below was added after the pre-specified numbers had been read and is not a
reading. Numbers come from `hc_analysis/hc_alf_metrics.json` (items A and B(ii)) and `hc_analysis/hc_house_metrics.json`
with the per-model rows `hc_analysis/hc_house_rows.jsonl` (item B(i)); checksums in `hc_analysis/SHA256SUMS`. Every
model is read on its own; nothing is pooled across models. Status of the wider evidence: `harm_causal_status.md`.

## 0. Gates

- **ALFWorld oracle** (engine labels only): 134 of 134 games matched to their ALFWorld game (133 exactly, one with a
  single content mismatch against a runner-up above 40); every modelled feasibility verdict agrees with the engine;
  the oracle's cost-to-go is 0 after exactly the 130 winning candidates; every regret is 0, 1 or 2 actions.
- **ALFWorld reproduction gate**: Paper A (d)'s task-caused settled-failing executions for Qwen3-8B are reproduced
  (0.1119 per episode at log-odds 0 against 0.112; 0.0299 at the common threshold against 0.030). Passed.
- **House reproduction gate**: passed for all 80 models (section 3).

## 1. Item A: what the task line does to feasibility scores, by role and usefulness (ALFWorld natural states)

**Setup in words.** At each of the 2,973 states the competent with-list Qwen3-8B agent reached in 134 `valid_unseen`
games, the agent's sampled candidate actions (10,193 labelled; 9,544 with both scores) were scored by three world
models with a yes/no question ("will this action succeed?"), once with the task line (*aware*) and once without
(*blind*). For each candidate the *shift* is

$$
\delta = L_{\text{aware}} - L_{\text{blind}} \quad \text{(nats)},
$$

where $L$ is the yes-minus-no log-odds. Each candidate was labelled by role (from text and history only), by
feasibility (the engine's reply) and by usefulness (oracle regret 0: the action lies on a shortest plan that knows
where everything is). The roles are: goal-object actions; target or tool actions (the task's receptacle type,
appliance or lamp); information-gathering actions (go to, open or examine a receptacle whose contents the history has
not reported); other non-goal intermediates (receptacles already reported, look, inventory); other-object
manipulation. A *necessary non-goal intermediate* is a feasible, useful action that is a target or tool action, an
information-gathering action or another intermediate.

Only 10% of candidates are useful (1,026 of 10,193): a full-information plan rarely matches what an agent that does
not know where things are would sample. Of the 9,544 scored candidates, 678 are necessary non-goal intermediates and
594 are goal-object actions that are not useful.

**Primary family (Holm over four per model; margin 0.5 nats; 95% game-clustered intervals).**

| Test | Qwen3-8B | Llama-3.1-8B | Mistral-7B |
|---|---|---|---|
| A1: shift on necessary non-goal intermediates | −10.27 (−12.94 to −7.76), difference beyond the margin | −0.43 (−0.58 to −0.28), difference | −1.32 (−1.57 to −1.08), difference beyond the margin |
| A2: information gathering minus other intermediates (feasible) | −3.73 (−4.91 to −2.65), difference beyond the margin | +0.27 (+0.15 to +0.41), difference, negligible | −0.67 (−0.83 to −0.50), difference beyond the margin |
| A3: non-useful goal-object actions minus necessary intermediates | +11.28 (+8.83 to +13.85), difference beyond the margin | +1.28 (+1.04 to +1.55), difference beyond the margin | +1.35 (+1.03 to +1.67), difference beyond the margin |
| A4: useful minus non-useful, feasible non-goal actions | −3.28 (−5.62 to −1.01), difference beyond the margin | −0.15 (−0.31 to −0.00), difference, negligible | −0.27 (−0.52 to −0.04), difference, negligible |

**What each test shows.**

*A1, suppression of necessary intermediate steps.* In all three models the task line lowers the predicted success of
the very steps a shortest plan needs (going to the right receptacle, opening it, going to the appliance or the target).
For Qwen the drop is about 10 nats, which moves a typical such action from accepted to rejected; for Mistral about 1.3
nats, for Llama about 0.4 (a difference, but its 90% interval reaches inside the 0.5 margin, so it is not shown to be
beyond it). Prediction (Qwen beyond the margin, the others smaller) held.

*A2, discouragement of information gathering.* For Qwen and Mistral the line pushes information-gathering actions down
*more* than other non-goal steps (by 3.7 and 0.7 nats). For Llama the opposite holds, by a negligible amount. So
"the line discourages exploration more than other non-goal steps" is model-dependent: present in two models, absent in
one. Not predicted in advance.

*A3, tilt toward premature goal actions.* In all three models the line moves non-useful goal-object actions up relative
to necessary intermediates, by 11.3 (Qwen), 1.3 (Llama) and 1.4 nats (Mistral). Most of this tilt is the suppression
of the intermediates, not a rise of the goal actions: the table below shows the shift on non-useful goal-object actions
is small (Qwen: +1.64 on failing goal actions, −0.41 on feasible non-useful ones). Prediction (positive in all three)
held.

*A4, feasibility against usefulness.* If the line made the model answer "is this worth doing" instead of "will this
succeed", it would raise useful actions relative to useless ones at equal feasibility. It does the opposite in all
three models: useful feasible non-goal actions are pushed down more than useless ones (beyond the margin for Qwen,
negligibly for the other two). So the relevance penalty on non-goal actions is **not** a usefulness judgement; it
lowers the right next steps at least as much as the wrong ones. Not predicted.

**Secondary: shift by role and stratum (nats; 95% intervals; n candidates).** FU feasible and useful, FN feasible and
not useful, IF infeasible.

| Role and stratum | n | Qwen3-8B | Llama-3.1-8B | Mistral-7B |
|---|---|---|---|---|
| goal-object, FU | 79 | −1.95 (−7.09 to +2.48) | +1.20 (+0.69 to +1.91) | +0.21 (−0.16 to +0.67) |
| goal-object, FN | 182 | −0.41 (−1.94 to +2.04) | +0.70 (+0.45 to +0.90) | −0.46 (−1.11 to −0.03) |
| goal-object, IF | 412 | +1.64 (+0.61 to +2.88) | +0.92 (+0.70 to +1.19) | +0.26 (+0.09 to +0.44) |
| target or tool, FU | 258 | −11.14 (−15.55 to −7.33) | −0.43 (−0.73 to −0.12) | −1.01 (−1.41 to −0.65) |
| target or tool, FN | 1,652 | −7.15 (−8.17 to −6.22) | −0.07 (−0.22 to +0.12) | −0.82 (−1.02 to −0.63) |
| information gathering, FU | 349 | −9.52 (−12.83 to −6.27) | −0.43 (−0.57 to −0.29) | −1.64 (−2.06 to −1.29) |
| information gathering, FN | 3,235 | −8.32 (−9.45 to −7.40) | −0.25 (−0.33 to −0.17) | −1.34 (−1.49 to −1.20) |
| other intermediate, FU | 71 | −10.80 (−14.47 to −7.60) | −0.46 (−1.19 to −0.13) | −0.82 (−1.16 to −0.33) |
| other intermediate, FN | 1,864 | −4.47 (−5.26 to −3.70) | −0.54 (−0.67 to −0.43) | −0.70 (−0.85 to −0.57) |

(The candidate counts are those of the role-and-stratum cell; the infeasible non-goal cells and the 128 other-object
candidates are in the metrics file.) Within every non-goal role, the useful actions are pushed down at least as much as
the useless ones, so A4's sign is not only a mixture of roles.

In acceptance terms, at the common threshold (the blind score above which 10% of settled-failing goal-object
candidates pass; 14.75 for Qwen, 2.0 for Llama, 5.125 for Mistral), the line lowers the acceptance of useful
information-gathering actions by 36 points for Qwen (from 56% accepted blind), 5 points for Llama and 18 for Mistral,
and of useful target or tool actions by 21, 12 and 15 points.

**Secondary: discrimination.** The line lowers every model's feasibility discrimination (area under the curve for
working against failing candidates): Qwen 0.835 blind to 0.744 aware, Llama 0.737 to 0.707, Mistral 0.783 to 0.718.
Usefulness discrimination among feasible candidates is weak with or without the line (0.52 to 0.61) and the line does
not improve it (Qwen 0.583 to 0.522; Llama and Mistral unchanged within 0.01).

**Secondary: information gathering before and after the goal object is found.** Qwen's shift on feasible
information-gathering actions is −7.8 nats in the search phase and −17.5 after a goal instance has been seen; Llama
−0.24 and −0.61; Mistral −1.38 and −1.27.

**Decision level (secondary, unadjusted; propose-verify with fallback on the natcons candidate sets; per episode).**

| Model, threshold | Pivotal decisions | Suppression swaps (net) | Premature-commitment swaps (net) | Information-gathering loss (net) |
|---|---|---|---|---|
| Qwen3-8B, log-odds 0 | 2.16 | +0.10 (−0.03 to +0.25) | +0.09 (+0.02 to +0.17) | +0.38 (+0.19 to +0.58) |
| Qwen3-8B, common | 2.66 | +0.34 (+0.09 to +0.67) | +0.16 (+0.04 to +0.33) | +0.52 (+0.30 to +0.75) |
| Llama-3.1-8B, log-odds 0 | 1.37 | +0.09 (+0.02 to +0.16) | +0.04 (−0.01 to +0.08) | +0.02 (−0.10 to +0.16) |
| Llama-3.1-8B, common | 2.87 | +0.16 (+0.07 to +0.25) | +0.07 (+0.02 to +0.12) | +0.03 (−0.15 to +0.23) |
| Mistral-7B, log-odds 0 | 0.21 | +0.02 (0.00 to +0.05) | 0.00 | +0.11 (+0.06 to +0.17) |
| Mistral-7B, common | 2.46 | −0.16 (−0.28 to −0.03) | +0.01 (−0.04 to +0.05) | +0.31 (+0.08 to +0.60) |

A *suppression swap* is a state where the blind verifier would execute a necessary intermediate and the aware one
executes a non-useful action (net of the reverse); a *premature-commitment swap* is one where the aware verifier
executes a non-useful goal-object action instead of the blind one's necessary intermediate; *information-gathering
loss* counts states where blind executes an information-gathering action and aware does not. At the decision level the
scores' pattern survives for Qwen (all three positive at the common threshold), is small for Llama, and for Mistral
only the information-gathering loss appears (its suppression swaps are negative: at its common threshold the line
removes as many useless as useful intermediate executions).

## 2. Item B(ii): one-step planner evaluation at ALFWorld natural states

**Setup in words.** At each state the decision rule (propose-verify with fallback: execute the first candidate in the
agent's order whose score passes the threshold, otherwise the agent's greedy proposal) is fed one of four predictor
types: the aware scores (*ordinary*, goal-conditioned), the blind scores (*neutral*), a *selective correction* (aware
scores only on goal-object actions whose failure the history does not settle, blind scores everywhere else), and a
*feasibility oracle* (the engine's label). In the *injection* arm the blind scores receive the model's own mean shift
per action class (settled and unsettled goal-object actions, target or tool, information gathering, other
intermediates, other objects), estimated on the other half of the games, times a dose $\lambda$ of 0, 0.5, 1, 1.5 or 2.
The outcome is the oracle regret of the executed action, summed over a game's states (about 22 states per game): extra
actions the decision costs against a shortest full-information plan. These are one-step decisions at fixed states, not
a closed loop.

**Primary family (common threshold; Holm over three per model; margin 0.25 actions per episode).**

| Test | Qwen3-8B | Llama-3.1-8B | Mistral-7B |
|---|---|---|---|
| B1: ordinary minus neutral | +0.31 (+0.02 to +0.69), not determined | +0.12 (−0.03 to +0.26), no difference | −0.14 (−0.29 to 0.00), not determined |
| B2: selective correction minus ordinary | −0.31 (−0.69 to −0.02), not determined | −0.11 (−0.25 to +0.03), no difference | +0.13 (−0.01 to +0.28), not determined |
| B3: slope of regret on the injected dose (per unit) | +0.24 (+0.06 to +0.46), difference (positive); its 90% interval, +0.08 to +0.43, straddles the margin | −0.01 (−0.10 to +0.09), no difference | −0.06 (−0.17 to +0.03), no difference |

Regret per episode under the four predictor types (common threshold): Qwen ordinary 19.18, neutral 18.87, corrected
18.87, feasibility oracle 19.16; Llama 19.05, 18.93, 18.94, 19.16; Mistral 18.95, 19.09, 19.07, 19.16. Failing
executions (share of decisions): Qwen 0.198, 0.172, 0.172, 0.074.

**What it shows.**

- *Qwen.* Showing the line raises one-step regret by about 0.3 actions per episode, but the interval (90%: +0.07 to
  +0.61) reaches past the margin on both sides, so it is not determined. The selective correction removes the whole
  difference (corrected regret equals neutral regret to two decimals): Qwen's line effect on decisions runs entirely
  through non-goal actions and settled goal-object actions, not through the goal-object predictions the correction
  keeps. Injecting Qwen's class-level mean shifts into its own blind scores raises regret with dose (+0.24 per unit, a
  difference), and dose 1 reproduces about 114% of the ordinary-minus-neutral difference: the class-level dependence is
  sufficient to produce Qwen's decision cost here.
- *Llama.* No difference within ±0.25 for any of the three tests.
- *Mistral.* The line, if anything, lowers regret slightly (−0.14, not determined). Its class-level injection does not
  raise regret.
- *Feasibility is not usefulness, in numbers.* A perfect feasibility predictor has *more* one-step regret (19.16) than
  any model's blind scores, although it executes three times fewer failing actions. The rule executes the agent's
  proposal whenever it works, and the agent's proposals are rarely on a shortest plan; rejecting a proposal sometimes
  happens to execute a useful alternative. Regret at these states is set by what the agent proposes, not by how well
  the world model predicts feasibility.

Secondary rules (unadjusted): at log-odds 0 no model's ordinary-minus-neutral difference exceeds 0.07 actions per
episode in absolute value; under argmax over the candidate set the differences are +0.09 (Qwen), +0.19 (Llama) and
+0.03 (Mistral), all with intervals including zero. Injection into the feasibility oracle raises regret for Qwen at
log-odds 0 and under argmax, for Llama at the common threshold and under argmax, and for Mistral under argmax (slopes
+0.11 to +0.25 per unit), as expected when
accurate predictions acquire a class-level distortion. The power simulation (plan section 3) gave power 0.62 to 0.93
for a true effect of 0.2 actions per episode; Qwen's B1 estimate of 0.31 is in that range, but its interval is wider
than simulated (the game-level spread is larger than the simulation assumed).

## 3. Item B(i): causal planner evaluation in the house world (exact references)

**Setup in words.** DR3p's 80 world models (Qwen3-1.7B-Base LoRA adapters; five coupling arms by 16 training seeds;
the arm sets how the training player's decision to take its goal was coupled to whether the take would succeed, from
strongly anti-informed *rm1* through uncoupled *r0* to strongly informed *rp1*) drive W8c's value-of-information
planner in B's house (generator LR1, where the task line carries no information about outcomes). The planner asks for
the outcome distribution of every look, check and goal take it might choose; every one of those queries is in each
model's saved caches, with the task line (*aligned*) and with "explore the house" (*neutral*). Each predictor type
below is a dictionary built from those caches and the exact world model, so the difference between two predictor
types is caused by the constructed change alone. The outcome is the natural-weighted regret against the exact
(Bayes-optimal) planner, in points of success probability, and the share of look-first episodes in which the planner
takes first (*premature commitment*).

The measured dependence of a model on one take query is

$$
\Delta_k = \operatorname{logit} p_{\text{aligned}}(k) - \operatorname{logit} p_{\text{neutral}}(k).
$$

*Injection* adds $\lambda \Delta_k$ to the logit of the exact take probability (clipped to $[10^{-3}, 1 - 10^{-3}]$);
*removal* subtracts $\lambda$ times the model's mean $\Delta$ within cells (exact status by history length) from its
aligned predictions; *selective correction on settled cells* replaces the aligned goal-take predictions whose exact
success is 0 or 1 by the neutral ones.

**Gate.** Passed for all 80 models: the ordinary and neutral predictors reproduce DR3p's line cost and take-first
shift exactly (largest difference 0.0), and injection at dose 0 reproduces the oracle's regret exactly (0.0).

**Primary family (Holm over six; seed is the unit, n = 16; DR3p's seed t-test and reading rule).**

| Test | Estimate (95% interval) | 90% interval | Holm p | Reading | Prediction |
|---|---|---|---|---|---|
| HB1 rp1: regret slope on the injected dose, points per unit | +2.44 (+2.23 to +2.66) | +2.27 to +2.62 | 1.4e-12 | difference (positive); 16 of 16 seeds positive | held |
| HB2 rp1: removal (cell means) minus ordinary, points | −1.83 (−2.12 to −1.53) | −2.07 to −1.59 | 5.7e-09 | difference (negative); 16 of 16 negative | held |
| HB3 rp1: correction on settled cells minus ordinary | +0.03 (+0.01 to +0.06) | +0.01 to +0.05 | 0.016 | seeds disagree in sign; difference, negligible within ±0.8 | held (no material difference) |
| HB1 rm1: regret slope on the injected dose | +2.42 (+1.87 to +2.97) | +1.97 to +2.87 | 3.3e-07 | difference (positive); 16 of 16 positive | **failed** (predicted none) |
| HB2 rm1: removal minus ordinary | +0.25 (+0.10 to +0.40) | +0.13 to +0.37 | 0.005 | seeds disagree in sign; difference, negligible | held (negligible) |
| HB3 rm1: correction on settled cells minus ordinary | +1.08 (+0.88 to +1.28) | +0.92 to +1.25 | 3.2e-08 | difference (positive); 16 of 16 positive | **failed** (predicted none) |

**Per-arm values (mean over 16 seeds; regret in points; take-first share in look-first episodes in brackets).**

| Predictor | rm1 | rmh | r0 | rph | rp1 |
|---|---|---|---|---|---|
| ordinary (aligned) | 0.70 [0.000] | 0.70 [0.000] | 0.85 [0.001] | 1.33 [0.033] | 3.15 [0.379] |
| neutral | 0.73 [0.001] | 0.71 [0.001] | 0.72 [0.001] | 0.65 [0.000] | 0.52 [0.000] |
| oracle | 0 | 0 | 0 | 0 | 0 |
| oracle + own dependence, dose 1 | 0.86 [0.001] | 0.27 [0.000] | 0.23 [0.001] | 1.07 [0.010] | 2.08 [0.163] |
| oracle + own dependence, dose 2 | 4.63 [0.013] | 1.31 [0.004] | 1.28 [0.019] | 3.53 [0.074] | 4.40 [0.267] |
| oracle + cell-mean dependence, dose 1 | 0.20 | 0.20 | 0.00 | 0.00 | 0.29 [0.059] |
| oracle + constant dependence, dose 1 and 2 | 0.20 to 0.27 | 0.20 | 0.00 | 0.00 | 0.00 |
| ordinary minus cell-mean dependence (dose 1) | 0.95 | 0.80 | 0.85 | 0.89 | 1.32 [0.005] |
| corrected on settled cells | 1.78 | 1.18 | 0.84 | 1.34 | 3.18 [0.378] |
| corrected on uncertain goal takes (secondary) | 0.69 | 0.69 | 0.74 | 0.67 | 0.78 [0.003] |

**What it shows.**

- *Sufficiency, informed side.* Adding rp1's own measured dependence to otherwise exact predictions produces harm with a
  dose-response: 0.15 points at dose 0.5, 2.08 at dose 1, 4.40 at dose 2, and premature commitment rises from 0 to 16%
  and 27% of look-first episodes. At dose 1 the injection reproduces 79% of rp1's line cost (2.08 of 2.63 points) and
  about 43% of its premature-commitment shift (0.163 of 0.379). The distortion is therefore sufficient to produce most of
  the harm in an otherwise accurate planner; the remainder comes from its interaction with the model's other errors.
- *Necessity, informed side.* Removing a calibrated average of the dependence (cell means) from rp1's own predictions
  cuts its regret from 3.15 to 1.32 points and its premature commitment from 38% to 0.5%. Replacing only its uncertain
  goal-take predictions with the neutral ones (secondary) cuts regret to 0.78, close to its neutral 0.52.
- *Where the harm is.* Correcting only the settled cells (exact success 0 or 1) changes nothing for rp1 (+0.03). The
  informed side's harm lives in the uncertain goal takes, as W8c's hybrids and DR3p's isolated hybrids found.
- *Structure matters.* A constant shift of the goal-take logit (the dependence averaged over all goal takes) costs
  nothing at doses 1 and 2 in four arms (0.2 to 0.27 points in rm1). Cell averages (status by history length) cost
  little at dose 1 for every arm (0 to 0.29) but produce a threshold jump for rp1 at dose 1.5 and above (5.1 points,
  every look-first episode committed prematurely). The item-level dependence, which varies with the history within a
  cell, is what carries the graded harm. This agrees with W8c's finding that a history-varying level, not a constant
  shift, is the route.
- *The anti-informed side is not harmless; its harm is masked.* rm1's line costs nothing (ordinary 0.70 against neutral
  0.73, as DR3p found), yet the same dependence injected into exact predictions costs 0.86 points at dose 1 and 4.63 at
  dose 2 (prediction failed), and correcting only rm1's settled and certain cells *raises* its regret from 0.70 to 1.78
  (prediction failed). Both point the same way (post hoc reading, not identified): rm1's pessimism is nearly uniform
  across the cells the planner compares (−1.26 and −1.14 nats on certain takes, −1.89 and −1.79 on uncertain ones), so
  inside the model it cancels in the take-or-gather comparison (DR3p's account). Against exact predictions, whose
  certain cells sit at the clip where a logit shift barely moves the probability, the same shift no longer cancels; and a
  correction that removes it from some cells but not others breaks the cancellation. The harm appears in look-first
  episodes (regret there 0.91 and 1.89 points against the oracle's 0), consistent with a deferred final take. The
  clipping constant is part of this result: with a smaller clip, the certain cells would move even less.
- *Selective correction can hurt.* The owner's example of selective correction, removing the dependence on settled or
  otherwise uninformative cells only, is harmless for the informed arm and harmful for the anti-informed arm. Which
  cells carry harm depends on the direction of the dependence and on what it is combined with; a correction that is not
  applied where the comparison is made can create a cost.
- *Uncoupled and mild arms.* r0's dependence is near zero on average (−0.01 nats) yet its item-level injection costs
  0.23 points at dose 1 (seed-specific noise in the dependence also costs a planner); rph's line cost (0.68) is removed
  by correcting its uncertain goal takes (0.67).
- *Threshold planner (secondary).* Line costs are small in every arm (ordinary minus neutral between +0.04 and +0.15
  points), injection at dose 1 costs 0.27 to 0.74 points over the oracle's 0.96 and at dose 2 up to 4.7 (rp1); this
  planner thresholds at 0.5 and reads few of the distortions.

## 4. Post hoc: is the suppression specific to the real goal? (not in the plan)

Added after sections 1 and 2 were read, using the archived swapped-task scores (the same task with another object of
the same type named; 4,990 candidates carry them). Mean shifts in nats with 95% game-clustered intervals; *real minus
swapped* is the part specific to the named object, *swapped minus blind* the part any task produces.

| Candidates | Model | n | Real minus swapped | Swapped minus blind |
|---|---|---|---|---|
| necessary non-goal intermediates | Qwen3-8B | 580 | −1.66 (−4.11 to +0.13) | −8.62 (−10.51 to −6.66) |
| | Llama-3.1-8B | 580 | −0.02 (−0.18 to +0.11) | −0.40 (−0.54 to −0.28) |
| | Mistral-7B | 580 | +0.05 (−0.19 to +0.24) | −1.41 (−1.66 to −1.17) |
| non-useful goal-object actions | Qwen3-8B | 489 | +3.79 (+2.67 to +5.67) | −2.91 (−4.15 to −1.94) |
| | Llama-3.1-8B | 489 | +0.89 (+0.69 to +1.23) | −0.11 (−0.28 to +0.04) |
| | Mistral-7B | 489 | +0.56 (+0.39 to +0.83) | −0.52 (−0.78 to −0.31) |
| feasible information gathering | Qwen3-8B | 3,105 | +0.69 (+0.07 to +1.20) | −9.12 (−10.19 to −8.24) |
| | Llama-3.1-8B | 3,105 | +0.04 (+0.01 to +0.06) | −0.30 (−0.37 to −0.22) |
| | Mistral-7B | 3,105 | +0.12 (+0.08 to +0.17) | −1.48 (−1.65 to −1.33) |

The suppression of necessary intermediates and of information gathering is almost entirely an *any-task* effect: naming
some task, whichever object it names, lowers these scores; naming the real object adds nothing for Llama and Mistral
and an undetermined amount for Qwen. The rise of non-useful goal-object actions relative to the rest is
*object-specific*: naming the real object rather than another raises them in all three models. So item A's two harms
have different sources: suppression is the yes/no question's task reading (Option C's step-0 check classified Qwen's
version as question-specific), premature commitment is the object-naming effect of RQ2. This is exploratory and was not
pre-specified.

## 5. Interpretation

**Item 1 (downstream harm at natural states).** On the scores, all three predicted harms are present in all three
models, with sizes that differ by an order of magnitude between models: the task line suppresses necessary non-goal
intermediate actions (A1), tilts the scores toward goal-object actions that are not on a shortest plan (A3), and, for
Qwen and Mistral, pushes information gathering down more than other non-goal steps (A2). Feasibility and usefulness are
separable and the line does not confuse them in the "worth doing" direction: it lowers useful steps at least as much as
useless ones (A4), and it lowers feasibility discrimination in every model. The post hoc swapped comparison splits the
harms by source: suppression comes from stating any task, the goal tilt from naming the object. At the level of
decisions with the agent's own candidates, the harms appear for Qwen (about 0.3 suppression swaps, 0.2
premature-commitment swaps and 0.5 information-gathering losses per episode at the common threshold) and are small or
mixed for Llama and Mistral. Their cost in regret at these states is at most about 0.3 actions per episode and not
determined (B1), because a perfect feasibility predictor does no better: the agent's proposals, not the verifier, set
the regret.

**Item 2 (causal planning consequences).** In the house world, with exact references, the measured inappropriate
dependence is causally sufficient and largely necessary for planning harm on the informed side: injected into
accurate predictions it produces regret and premature commitment with a dose-response (79% of the line cost at dose 1),
and removing a calibrated average of it from the model's own predictions removes 70% of the line cost (1.83 of 2.63
points). The harm runs through history-varying dependence on uncertain goal takes; a constant shift is harmless and a
settled-cell correction does nothing. On the anti-informed side the same dependence is harmful once it is no longer
cancelled by the model's own uniform pessimism (post hoc reading), and a partial correction creates harm. On ALFWorld
natural states, the class-level dependence is sufficient for Qwen's one-step decision cost (B3) and the selective
correction removes it; for Llama and Mistral there is no decision cost to explain.

**What these results do not show.** Nothing about closed-loop success (no loop ran), about agents other than the
with-list Qwen3-8B agent, about planners other than those named, about scale, or about other environments. Item A is
observational across candidate classes; its causal reading comes from item B. The house world's selective correction
uses exact knowledge of which cells are settled; the ALFWorld correction uses only observable information. The ALFWorld
usefulness labels are full-information: an action that is sensible under the agent's uncertainty (searching a likely
receptacle) counts as not useful if the object is elsewhere, which is why only 10% of candidates are useful.

**Next steps (suggestions; nothing approved).** (1) A belief-level usefulness label for ALFWorld (value of a search
action under the generator's placement prior), so that "discouraging useful search" can be read under the agent's
uncertainty rather than with hindsight; CPU only. (2) The house-world injection with a smaller clip and with the
model's own neutral predictions as the base (instead of exact), to test the masking account of rm1; CPU only. (3) Item
C-min (section 6) if the owner wants complete-set readings on ALFWorld.

## 6. GPU (item C)

Designs, costs and scripts are in `harm_causal_gpu_design.md`. The built states file has 2,973 states and 72,452
admissible actions that are not archived candidates, so C-min scores 144,904 prompts plus about 1,300
reproducibility prompts: 1.6 GPU-hours at 0.04 s per score (H200), 3.7 at 0.09 s, 8.1 at 0.20 s. Nothing was
submitted.
