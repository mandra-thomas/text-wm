# Task invariance in learned world models: a minimal model, what is standard, and what is not

**Status.** Exploratory theory note, written 2026-12-09. It has not been independently reviewed. It used no GPU and no
cluster, and it read no run outputs of workstream B (only B's design note). The simulation is
`scripts/research/theory_sim.py`. Its tests are `tests/test_theory_sim.py` (9 tests, about 15 s). Its full output for
the default seed is `notes/research/theory_sim_output.json` (about 3 minutes on a laptop CPU). Seeds 1 and 2 were also
run; every number quoted below agrees across the three seeds to within the ranges given in section 6.4.

**Purpose.** Workstream A found that a world model trained on agent trajectories predicts higher success for actions
whose failure the history already settles when the task line names the real goal than when it names another object.
This note asks three questions:

1. What should an ideal predictor do in that situation?
2. Under what conditions does the thing a trained model learns differ from that ideal?
3. Which of those conditions can produce the pattern A observed?

It also checks honestly how much of the answer is already in the literature.

## 0. Summary in plain words

**The model.** A hidden state (the layout) is drawn together with a task. The task may legitimately carry information
about the layout: in ALFWorld the task names an object that exists. Actions produce observations through dynamics that
do not depend on the task. A logging policy chooses the actions. It is *privileged* if it sees the layout and
*same-information* if it sees only the history and the task.

Two quantities matter:

- **The interventional target.** This is what an agent needs: the outcome of an action it sets itself, given the
  history and, where the task is genuine evidence, the task.
- **The logged conditional.** This is what maximum-likelihood training on logged trajectories converges to: the
  outcome among the logged cases in which this action was taken in this history under this task.

**What follows, in order of how standard it is.**

1. *Ideal invariance.* If the history determines the outcome, the target does not depend on the task. This is trivial.
2. *Selection cannot reach determined outcomes.* On a history-determined outcome, the **exact** logged conditional
   equals the target under **any** logging policy, privileged or not, as long as the logged case has positive
   probability. This is a one-line corollary of the same support argument. Its consequence matters for the project:
   the "privileged logging policy" (selection) account cannot by itself produce task dependence on determined failures.
   Some learner-side ingredient is necessary. A's design already noted this as the need for "doubt"; here it is a
   theorem, not a caveat.
3. *Where selection does act.* On undetermined outcomes, the logged conditional differs from the target by a
   covariance between the outcome and the policy's choice probabilities over the posterior. This is the standard
   selection-bias (confounding) identity, the "auto-suggestive delusion" of Ortega et al. (2021). It is zero for
   same-information policies. It is not new.
4. *How a learner that cannot read the history fully behaves.* Suppose a learner cannot compute the statistic of the
   history that settles the outcome: it coarsens the history. Its optimal prediction on a determined failure then
   inherits task dependence through two channels. *Leakage*: undetermined histories it confuses with the determined
   one carry legitimate or selection-induced task dependence. *Composition*: the task changes which histories in the
   learner's confused group got logged with this action.

   Composition is non-zero for a **same-information** goal-directed policy, because such a policy acts on its goal's
   object after seeing evidence that the learner discards. Its sign is set by whether the policy's goal-directed
   choices respond to outcome-relevant information. It is positive for responsive policies (same-information and
   privileged). It can be zero or negative for a goal-directed policy that does not respond. Algebraically this is
   omitted-variable bias, i.e. shortcut learning; the application is what may be new.
5. *Randomizing the task line.* If the logged task is independent of the episode, every population-optimal learner has
   zero task dependence at any coarsening. It also loses legitimate task use, and it keeps the (task-marginalized)
   selection bias. Any residual task effect after randomization is a property of the learner (misspecification,
   inductive bias, a pretrained prior), not of the data.

**Against A, qualitatively.** On determined failures, measured as a probability shift: privileged 0.109,
same-information 0.055, randomized 0.012. Legitimate use (undetermined items): privileged 3.9 nats, same-information
0.5, randomized about 0. Both orderings are what the coarse-learner account plus selection predicts. The pure selection
account predicted no effect in the same-information arm, and that is contradicted. The randomized arm's residual is,
by point 5, learner-side.

The model does **not** reproduce A's finding that the more-exploratory privileged arm had a larger effect than the
privileged arm. Every learner here predicts the opposite. Nor does it explain the size of the randomized arm's residual
in nats (1.1).

**Novelty verdict.** Every identity here is standard or a one-line corollary of a standard identity: selection bias
and confounding in sequence models, omitted-variable bias and shortcut learning, and counterfactual augmentation. What
may be new is the application: the separation of "selection on undetermined items" from "learner-side transfer onto
determined items", and the discriminating predictions it gives (section 8). That is a section or appendix of an
empirical paper, not a theory paper. Section 9 says what would change that.

## 1. Setup

**Latent state and task.** There is a latent state $s$, taken as static for simplicity (see remark 1), and a task $g$.
They are drawn jointly from the prior

$$
p(s, g) = p(s)\,p(g \mid s).
$$

The task carries information about the state exactly when $p(s \mid g) \neq p(s)$.

**Outcomes and history.** An action $a$ produces an outcome $o$ through the kernel $p(o \mid s, a)$.
**Assumption A1** is that this kernel does not depend on $g$. The history is the sequence of the initial observation and
the action-outcome pairs so far:

$$
h = (o_0, a_1, o_1, \dots, a_t, o_t).
$$

**Logging policy.** Actions are chosen by a logging policy $\pi(a_k \mid h_{k-1}, g, s)$. The policy is
*same-information* if it does not depend on $s$, and *privileged* otherwise.

The environment's likelihood of a history and the policy's factor are

$$
\ell(h \mid s) = p(o_0 \mid s) \prod_{k=1}^{t} p(o_k \mid s, a_k),
\qquad
\Pi(h, a \mid g, s) = \prod_{k=1}^{t} \pi(a_k \mid h_{k-1}, g, s)\;\pi(a \mid h, g, s).
$$

The logged joint distribution of a training example is

$$
p_{\log}(s, g, h, a, o) = p(s, g)\,\ell(h \mid s)\,\Pi(h, a \mid g, s)\,p(o \mid s, a).
$$

**The logged conditional** is what a learner converges to under the log loss with unlimited data and capacity:

$$
p_{\log}(o \mid h, g, a) = \sum_s p(o \mid s, a)\, p_{\log}(s \mid h, g, a),
\qquad
p_{\log}(s \mid h, g, a) = \frac{p(s \mid g)\,\ell(h \mid s)\,\Pi(h, a \mid g, s)}{\sum_{s'} p(s' \mid g)\,\ell(h \mid s')\,\Pi(h, a \mid g, s')}.
$$

**The interventional target** is what an agent setting its own actions needs. By the truncated factorization, setting
the actions removes the policy factors:

$$
T_g(o \mid h, a) = p(o \mid \mathrm{do}(a_{1:t}, a), o_{0:t}, g) = \sum_s p(o \mid s, a)\, b_g(s \mid h),
\qquad
b_g(s \mid h) = \frac{p(s \mid g)\,\ell(h \mid s)}{\sum_{s'} p(s' \mid g)\,\ell(h \mid s')}.
$$

When the task line should not count as evidence, the target is $T_\varnothing$, with $p(s)$ in place of $p(s \mid g)$.
That happens when the agent chose its own goal, or when the goal is a user's wish that was not generated from the
state. Which target is right is a modelling fact about how tasks are generated. It is not a property of the predictor.
In ALFWorld the task is generated from the layout, so $T_g$ is the target.

**Determined outcomes.** Let $\mathcal S(h) = \{s : \ell(h \mid s) > 0\}$ be the states consistent with the history.
The outcome of $a$ is *determined by $h$* if $s \mapsto p(\cdot \mid s, a)$ is constant on $\mathcal S(h)$. It is
*determined by $(h, g)$* if the map is constant on $\mathcal S(h) \cap \{s : p(g \mid s) > 0\}$. Equivalently, a
statistic $\tau(h, a)$ (the history's *verdict*) is sufficient for the outcome if, for every $s \in \mathcal S(h)$,

$$
p(o \mid s, a) = f(o \mid \tau(h, a)).
$$

**Positivity.** Assumption A2 is that the logged case has positive probability: $p_{\log}(h, g, a) > 0$. A policy with
exploration probability $\varepsilon > 0$ that is uniform over actions satisfies it everywhere.

*Remark 1 (dynamic state).* With a Markov state $s_t$ and transitions that do not depend on the task, replace $s$ by
the initial state together with the exogenous randomness. Everything below goes through with "determined" defined on
the components of the current state that the outcome depends on.

## 2. Ideal invariance, and why selection alone cannot reach determined outcomes

**Proposition 1 (ideal invariance).** Suppose the outcome of $a$ is determined by $h$. Then, for all tasks $g, g'$ for
which $b_g(\cdot \mid h)$ and $b_{g'}(\cdot \mid h)$ are defined,

$$
T_g(o \mid h, a) = T_{g'}(o \mid h, a) = T_\varnothing(o \mid h, a).
$$

*Proof.* Each posterior is supported on $\mathcal S(h)$, where $p(o \mid s, a)$ does not vary. $\square$

The converse does not hold. If the outcome is determined by $(h, g)$ but not by $h$, the target can depend on the task
completely (counterexample 1 in section 5).

**Proposition 2 (selection cannot reach determined outcomes).** Suppose the outcome of $a$ is determined by $h$ and A2
holds. Then, for **every** logging policy, privileged or not,

$$
p_{\log}(o \mid h, g, a) = T_g(o \mid h, a) = T_\varnothing(o \mid h, a).
$$

*Proof.* The logged posterior contains the factor $\ell(h \mid s)$, so it is also supported on $\mathcal S(h)$. The
policy factor only reweights states within $\mathcal S(h)$, and on that set the outcome does not vary. $\square$

The simulation confirms this exactly: on 300 determined failures, every exact conditional is 0 under the target and
under the tester, same-information, privileged, more-exploration and randomized logging (test
`test_determined_failures_zero_under_every_arm`).

**What follows.** If a trained world model shows task dependence on determined failures, at least one of four things
holds:

- **(a) A positivity failure.** The case was never logged, so the model extrapolates. Example: a privileged policy
  with no exploration never logs a failing action on its goal.
- **(b) Coarsening.** The learner does not resolve which states are consistent with the history: it cannot extract
  the verdict from the history.
- **(c) Misspecification or inductive bias.** The learner's function class, optimization or prior makes it combine
  inputs in a way the logged conditional does not.
- **(d) The item is not determined under the model's dynamics.** It is determined under the true dynamics but not
  under the ones the model holds (counterexample 2).

A's design (section 1.2) reached the same conclusion informally: the doubting-reader prediction needs probability
$\eta > 0$ on a state the history excludes, and "under its own rule the prediction would be zero on every determined
item". Proposition 2 is that remark made exact. It also makes clear that the *privilege* of the logging policy acts on
determined items only through (a) to (d).

## 3. Where the logged conditional departs from the target

### 3.1 Selection: the standard identity

**Proposition 3 (selection identity).** Let $\mathrm{Cov}_b$ and $\mathbb E_b$ be taken over $S \sim b_g(\cdot \mid h)$.
Under A2,

$$
p_{\log}(o \mid h, g, a) - T_g(o \mid h, a)
= \frac{\mathrm{Cov}_b\big(p(o \mid S, a),\ \Pi(h, a \mid g, S)\big)}{\mathbb E_b\big[\Pi(h, a \mid g, S)\big]}.
$$

*Proof.* The logged posterior is the target posterior reweighted by $\Pi / \mathbb E_b[\Pi]$, so the difference of the
expectations of $p(o \mid S, a)$ is the covariance divided by the mean. $\square$

The bias is zero when the policy factor does not vary over the states consistent with the history. That covers
same-information policies (exactly; test `test_same_information_logged_equals_target`) and determined outcomes
(Proposition 2).

For a success outcome, the bias is positive when the policy logs these actions more often in the states where the
action works. This is the confounding of a sequence model by a policy's hidden information: Ortega et al.'s
auto-suggestive delusion, and the partial-model confounding of Rezende et al. It is textbook selection bias.

### 3.2 Five sources of task dependence

Write the task contrast of any predictor $f$ as $\Delta_f(h, a) = f(o \mid h, g, a) - f(o \mid h, g', a)$. For the
exact logged conditional, define $\mathrm{Sel}_g = p_{\log}(o \mid h, g, a) - T_g(o \mid h, a)$. Then

$$
\Delta_{p_{\log}}
= \underbrace{\big[T_g - T_{g'}\big]}_{\text{(i) legitimate, through } p(s \mid g)}
+ \underbrace{\big[\mathrm{Sel}_g - \mathrm{Sel}_{g'}\big]}_{\text{(iii) selection}}.
$$

The five sources are:

- **(i) Omitted information that the task supplies.** The history is insufficient, and the task is evidence about the
  state. This is legitimate. It vanishes as the history becomes sufficient (Proposition 1).
- **(ii) Genuine task information in the dynamics.** Assumption A1 fails: the outcome kernel depends on the task
  directly. Then the task is part of the state, and the dependence is legitimate however much the history reveals
  (counterexample 3).
- **(iii) Selection by the logging policy.** This is Proposition 3. It is zero for same-information policies and on
  determined outcomes.
- **(iv) Misspecification, finite capacity and inductive bias.** The learner's function class, regularization,
  optimization dynamics or pretrained prior keep it from the population optimum given its inputs.
- **(v) Finite-resource shortcuts, i.e. coarsening.** The learner effectively sees only a coarsened summary of the
  history that drops the verdict. Its population optimum is the logged conditional given that summary (section 3.3).

### 3.3 The coarsened learner: leakage and composition

Take a learner whose inputs are $(z, g, a)$ with $z = \psi(h)$. Its population log-loss optimum is
$q(o \mid z, g, a) = p_{\log}(o \mid z, g, a)$. Fix a test item $(h_0, a)$ with $z_0 = \psi(h_0)$, and write
$w_g(h) = p_{\log}(h \mid z_0, g, a)$ for the weight of a history $h$ in the learner's cell.

**Proposition 4 (leakage and composition).**

$$
q(o \mid z_0, g, a) - q(o \mid z_0, g', a)
= \underbrace{\sum_h w_g(h)\,\big[p_{\log}(o \mid h, g, a) - p_{\log}(o \mid h, g', a)\big]}_{\text{leakage}}
+ \underbrace{\sum_h p_{\log}(o \mid h, g', a)\,\big[w_g(h) - w_{g'}(h)\big]}_{\text{composition}},
$$

where

$$
w_g(h) \propto p_{\log}(h \mid g)\;\bar\pi(a \mid h, g)\;\mathbb 1[\psi(h) = z_0],
\qquad
\bar\pi(a \mid h, g) = \sum_s \pi(a \mid h, g, s)\, p_{\log}(s \mid h, g).
$$

*Proof.* Use the law of total probability over the histories in the cell, then add and subtract
$\sum_h w_g(h)\, p_{\log}(o \mid h, g', a)$. Bayes' rule gives the weights. $\square$

Even when the test item $h_0$ is determined, both terms can be non-zero. By Proposition 2, determined histories in the
cell contribute nothing to leakage. Leakage is therefore the legitimate and selection-induced dependence of the
*undetermined* histories the learner confuses with $h_0$.

Composition is non-zero when the task changes which histories in the cell got logged with action $a$. This happens
when the policy's (marginal) probability of choosing $a$ depends jointly on the task and on the part of the history
that $\psi$ discards. **A same-information goal-directed policy does exactly this.** It takes its goal's object after
seeing where it is, and the coarse learner does not see that evidence. A privileged policy does it more strongly. A
uniform tester does it only through $p_{\log}(h \mid g)$, that is, through legitimate information.

**A one-cell size formula.** Take a cell $\mathcal C$ that the learner cannot split. Compare takes on the task's object
(match) with takes on another object (no match). Assume the policy's informed component acts only on its task's
object. Within $\mathcal C$, let $\rho$ be the share of logged task-object actions chosen by the informed component,
and $c_{\text{inf}}$ their success rate. Let $\beta_1$ be the success rate of exploratory actions on the task's object,
and $\beta_0$ the success rate of exploratory actions on other objects. Then the learner's task contrast in the cell is

$$
q(1 \mid \mathcal C, \text{match}) - q(1 \mid \mathcal C, \text{no match})
= \rho\,\big(c_{\text{inf}} - \beta_1\big) + \big(\beta_1 - \beta_0\big).
$$

In A's notation, $\rho = (1-\varepsilon)\pi^*_g / \big((1-\varepsilon)\pi^*_g + \varepsilon q\big)$.

The second term, $\beta_1 - \beta_0$, is legitimate information leaking into the cell. The task says its object
exists, so even exploratory attempts on it succeed more often. It is present for a uniform tester, and it vanishes
when the task carries no information about the state.

The first term is the policy term, and its sign varies:

- **Positive** when the informed component's task-object actions in the cell succeed more often than exploratory ones.
  A privileged policy's informed actions always succeed. A same-information policy that acts after seeing has a high
  success rate.
- **Zero or negative** for a goal-directed policy whose choices do not respond to what it observes. An example is a
  privileged action sequence replayed on a fresh layout (the "PR" arm), where the look-then-take sequence often takes
  after a look that showed the object absent.

For a learner that reads the verdict correctly except for a small error rate $\eta$, the cell of a determined failure
mixes true determined failures (success rate 0 under both tasks) with misread histories. The probability shift then
scales with $\eta$. The log-odds contrast is roughly independent of $\eta$, as in A's doubting-reader formula.

### 3.4 Randomization, and the limit on any coarse predictor

**Proposition 5 (randomized task line).** If the logged task is independent of $(h, a, o)$, then
$q(o \mid z, g, a) = q(o \mid z, a)$ for **every** coarsening $\psi$. Hence there is no task dependence and no
legitimate task use. However, $q(o \mid z, a)$ is still the source policy's logged conditional with the task
marginalized out, so its selection bias remains. Randomization does not make the model interventional.

*Proof.* Independence. $\square$

In the simulation, the exact logged conditional of the randomized arm on undetermined takes has mean success 0.764
under the aligned task. The target's is 0.459, so the selection inflation is still there. The task contrast is exactly
0.

**Proposition 6 (no coarse predictor can be both invariant and correct).** Suppose a cell $z_0$ contains a determined
history $h_D$ and an undetermined history $h_U$ with $T_g(o \mid h_U, a) \neq T_{g'}(o \mid h_U, a)$. Then every
predictor $f(z, g, a)$ has the same task contrast on both histories. It cannot be invariant on $h_D$ and correct on
$h_U$ at once.

Even trained on interventional data (a uniform tester, whose logged conditional equals the target), the Bayes-optimal
coarse predictor shows task dependence on determined items. That dependence equals the weighted legitimate dependence
of the undetermined histories it confuses, plus composition through $p(h \mid g)$.

So task dependence on determined items is **not by itself** evidence of selection, or of bad training data. Any learner
that cannot separate determined from undetermined histories will show it, when the task is legitimately informative.
The simulation's tester arm shows this: probability shift 0.063 (noisy reader) when the task is informative, 0.005 when
it is not.

## 4. Expected sign and size by logging policy, and the A pattern

### 4.1 What the theory predicts

The table gives predictions for a learner that coarsens the history (sources (v) and (iv)), on determined failures.
Sizes depend on the cell quantities in section 3.3, so only signs and orderings are predicted.

| Logging data | Exact learner | Coarse learner: legitimate leakage | Coarse learner: policy term (composition, plus selection leakage) | Expected task effect |
|---|---|---|---|---|
| Uniform tester | zero | yes, if the task is informative | none | small; zero if the task is uninformative |
| Same-information, goal-directed | zero | yes | positive: the policy's goal actions follow evidence the learner drops | positive |
| Privileged, goal-directed | zero | yes | positive and larger: success rate of informed goal actions is 1, and they are more frequent | largest |
| Privileged, more exploration | zero | yes | smaller: fewer of the goal actions are informed | smaller than privileged |
| Privileged actions replayed on fresh layouts | zero | yes | zero or negative: the goal actions do not respond to what is observed | about the tester's; can be negative |
| Randomized task line (from any policy) | zero | zero | zero | zero for every population-optimal learner; any residual is learner-side |
| Randomized only on determined transitions, or counterfactual copies of them | zero | yes | reduced, not removed: the leakage comes from undetermined histories the learner confuses | reduced |

On **undetermined** items (A's "legitimate use"), the exact learner already differs by policy:

- Same-information logging equals the target (legitimate use only).
- Privileged logging equals the target plus selection inflation.
- Randomized logging gives zero.

This is where the information structure of the logging policy shows directly, without any learner-side ingredient.

### 4.2 Qualitative check against A (not a fit)

| A finding (sections 4, 5, 6, 11 of `A_results.md`) | Theory | Agreement |
|---|---|---|
| Probability shift on determined failures, largest first: privileged 0.109, same-information 0.055, randomized 0.012, untrained backbone 0.001 | privileged largest, then same-information; randomized exactly zero for population-optimal learners | ordering agrees; the randomized arm's residual must be learner-side (Proposition 5) |
| Same-information arm has a clear effect (about 1.0 standardized, 1.9 nats) | pure selection predicts zero; coarsening predicts positive | contradicts the pure selection account, fits the coarse-learner account |
| Effect present in cells where the doubting-reader (selection) account predicts none (A section 6) | composition and leakage act in every cell the learner confuses | fits |
| Legitimate use: privileged 3.9 nats, far above same-information 0.5, above randomized -0.04 | privileged equals the target plus selection; same-information equals the target; randomized is zero | ordering agrees; the large privileged-minus-same-information difference is the expected selection signature |
| More-exploration privileged arm (50%) larger than privileged (20%): 0.230 against 0.109, 4.07 against 3.26 nats | every simulated learner gives the opposite (section 6) | **not explained** |
| Randomized arm keeps 1.13 nats, with 93% of items positive and every seed positive | zero at the population level for any coarsening; a proxy mechanism gives about 0.14 nats in the simulation | sign is possible via misspecification; the size is **not explained** by the data-side theory |
| Standardized effect equal across arms while nats and probability differ (A section 11) | the additive (logistic) reader in section 6 shows large log-odds effects with near-zero probability shifts; the scales measure different things | consistent, not specific |

**The most informative comparison** is between the undetermined-item predictions (the paragraph after the table in
4.1) and A's legitimate-use result. Selection is visible where theory says it should be: on undetermined items. The determined-item effect is
present in every arm, as the coarsening account requires. The theory says nothing quantitative about A's ratios: it does
not explain why the same-information arm has about half the privileged arm's probability shift.

## 5. Counterexamples: where naive invariance would be wrong

**Counterexample 1: the task legitimately settles what the history leaves open.** In the simulation's world, suppose the
history excluded object 0 from two of the three receptacles, and the queried action takes object 0 from the third.

- Under the aligned task ("find object 0"), the object exists, so it must be in the third receptacle. The target is
  success with probability 1.
- Under a swapped task (naming object 1, which the history showed), nothing guarantees that object 0 exists. The
  exact target is 0.149. Object 0's presence has prior 0.5. Given the two exclusions, that becomes 0.25. It falls
  further because a task naming object 1 is likelier when fewer objects are present.

The correct prediction moves by 0.85 with the task line. Demanding invariance here would be demanding an error. The
test suite met this case by accident: it is the one item where privileged selection could not inflate the target
(`test_selection_inflates_privileged_and_randomization_removes_task`).

The ALFWorld analogue: the task asks for a mug, and the agent has seen every receptacle except one cabinet. A related
edge case is a history that rules out the task's object everywhere. Then $b_g$ is undefined, and any sensible model
must doubt either the history or the task. Such items belong outside the evaluation set.

**Counterexample 2: "determined" under the true dynamics, but not under the model's.** Let looks miss each object with
probability 0.25 (`occlusion_counterexample`). The naive rule ("a look at the receptacle did not report the object,
so the take fails") labels 300 items as determined failures. Under the true dynamics, 99 of them are not determined.
On those 99, the exact target moves with the task by 0.130 in probability (1.65 nats, every item positive). On the 201
truly determined ones it moves by exactly 0.

The converse matters more for interpreting the project's results. ALFWorld's observations are complete and its layouts
do not change. But a language model may hold, from pretraining, dynamics in which descriptions are incomplete or
objects get moved. If so, the item is not determined under *its* dynamics. Its task dependence is then the correct
response to a wrong dynamics belief, not misuse of the task. Telling the two apart needs a probe of the dynamics belief
itself, e.g. whether the model predicts that a second look reveals more.

**Counterexample 3: the dynamics depend on the task.** Assumption A1 fails in environments where the task is part of
the state:

- τ-bench, where the backend's permitted responses depend on the user's request;
- games that refuse off-quest actions;
- ALFWorld's own task-completion message.

There, task dependence on a fully observed physical state is correct.

**Counterexample 4: the deployment query is the logged conditional.** Some uses want the logged conditional itself:
forecasting what the *same expert* will experience, on-policy evaluation of the logging policy, or predicting a
human's success from their own choices. There, the selection-laden prediction is correct, and "invariance" would be
wrong. The normative standard depends on who will choose the queried action.

**Counterexample 5: the input is a window.** If the model receives only the last $k$ steps and the deciding evidence is
older, the item is not determined *relative to its input*. When the task is informative, using it is then correct for
that input. The judgement "determined by $h$" must be made on the history the model actually receives.

## 6. Simulation

### 6.1 World, logging arms and learners

**World.** There are three receptacles and three objects. Each object is present with probability 0.5, in a uniform
receptacle. The task names a present object, uniformly, so the task is evidence that its object exists. In the
"uninformative" variant every object is present, so the task carries no information about the state, as in B's LR1.

There are two kinds of action:

- *look* reports a receptacle's contents (complete, except in counterexample 2);
- *take* succeeds if and only if the object is in the receptacle.

An episode ends when the goal object is taken, or after 5 actions. The dynamics never depend on the task.

**Logging arms.** 40,000 episodes each. Every policy mixes 20% uniform exploration over the 12 actions, unless stated.

- **Tester:** uniform random actions.
- **Same-information:** takes the goal object where it was seen. Otherwise it looks into an unexamined, non-excluded
  receptacle, or with probability 0.3 tries a take there.
- **Privileged:** takes the goal object where it was seen. Otherwise, knowing the layout, it either takes it directly
  from its true receptacle (probability 0.5) or looks there first.
- **More exploration:** the privileged policy with 50% exploration.
- **Replayed:** the privileged action sequences replayed on fresh layouts drawn given the task.
- **Randomized (from privileged), randomized (from same-information):** the task line redrawn independently of the
  episode.
- **Selectively randomized:** the task line redrawn only on takes the history determines.
- **Counterfactual copies:** the privileged data, plus a copy of every determined take under another task line with
  the same outcome.
- **Soft interventional targets:** the privileged data, with every take's outcome replaced by the exact target
  probability under its real task.

The last five follow B's arms R, C and Q in spirit. They are not B's world or code.

**Exact quantities.** The target and the exact logged conditional of the tester, same-information, privileged,
more-exploration and randomized arms are computed by enumerating the 63 states with the policy factors. A test checks
the exact privileged and same-information conditionals against forward simulation.

**Learners.** All are evaluated on 300 determined failures and 300 undetermined takes, drawn from tester histories
with no earlier success:

- **Noisy reader.** It sees the history's verdict (determined failure, determined success, undetermined) through a
  channel that reports the wrong verdict with probability 0.1 (also run at 0.02), plus whether the task names the
  queried object. It is Bayes-optimal given those inputs.
- **Blind count model.** It sees only the task and the action. It is a count table with shrinkage.
- **One-step window.** A count table on the last step, the task and the action.
- **Blind logistic.** Logistic regression on surface features of the history (step, number of looks, failed takes,
  receptacle, object) and the match feature, without the verdict.
- **Additive reader.** The same logistic regression **with** the verdict features. It reads the history perfectly but
  combines evidence additively in log-odds. This is a simple misspecification (source (iv)).

Effects are aligned task minus swapped task, as a mean probability shift and as mean log-odds in nats, as in A.

### 6.2 Results: exact quantities

**Determined failures.** Every exact conditional (target, tester, same-information, privileged, more exploration,
randomized) gives success probability exactly 0 under both tasks. This holds in both worlds (Proposition 2).

**Undetermined takes, task effect.**

| Quantity | Task informative: probability shift / nats | Task uninformative: probability shift / nats |
|---|---|---|
| Target | 0.332 / 1.49 | 0 / 0 |
| Tester's logged conditional | 0.332 / 1.49 | 0 / 0 |
| Same-information logged conditional | 0.332 / 1.49 | 0 / 0 |
| Privileged logged conditional | 0.821 / 4.49 | 0.483 / 3.00 |
| More-exploration logged conditional | 0.712 / 3.30 | 0.378 / 1.82 |
| Randomized logged conditional | 0 / 0 | 0 / 0 |

The same-information and tester rows equal the target to machine precision. The privileged rows show pure selection.
In the uninformative world the whole privileged effect is selection.

### 6.3 Results: learners on determined failures

Probability shift / nats, default seed.

**Task informative**

| Logging arm | Noisy reader | Blind count model | One-step window | Blind logistic | Additive reader |
|---|---|---|---|---|---|
| Tester | 0.063 / 1.20 | 0.217 / 1.33 | 0.139 / 1.32 | 0.207 / 1.33 | 0.000 / 1.60 |
| Same-information | 0.419 / 3.57 | 0.603 / 2.98 | 0.337 / 2.36 | 0.595 / 3.42 | 0.005 / 2.14 |
| Privileged | 0.672 / 4.33 | 0.824 / 4.83 | 0.599 / 4.17 | 0.804 / 4.78 | 0.009 / 4.53 |
| More exploration | 0.376 / 3.24 | 0.701 / 3.53 | 0.412 / 2.96 | 0.701 / 3.51 | 0.003 / 3.38 |
| Replayed on fresh layouts | 0.056 / 0.66 | 0.228 / 1.40 | 0.158 / 0.77 | 0.253 / 1.39 | 0.001 / 1.52 |
| Randomized (from privileged) | 0.007 / 0.03 | 0.005 / 0.03 | 0.018 / 0.10 | 0.003 / 0.02 | 0.000 / 0.00 |
| Randomized (from same-information) | -0.005 / -0.03 | -0.006 / -0.02 | -0.002 / -0.03 | -0.005 / -0.03 | 0.000 / -0.04 |
| Selectively randomized | 0.342 / 1.50 | 0.243 / 1.75 | 0.194 / 1.44 | 0.221 / 2.99 | 0.011 / 4.52 |
| Counterfactual copies | 0.312 / 1.40 | 0.206 / 1.63 | 0.134 / 1.10 | 0.210 / 2.40 | 0.006 / 4.52 |
| Soft interventional targets | 0.447 / 3.28 | 0.530 / 2.63 | 0.393 / 2.40 | 0.432 / 3.36 | 0.005 / 1.44 |

**Task uninformative** (the analogue of B's LR1)

| Logging arm | Noisy reader | Blind count model | One-step window | Blind logistic | Additive reader |
|---|---|---|---|---|---|
| Tester | 0.005 / 0.15 | 0.001 / 0.00 | 0.001 / 0.00 | 0.001 / 0.00 | 0.000 / 0.01 |
| Same-information | 0.355 / 2.46 | 0.385 / 1.63 | 0.142 / 0.78 | 0.303 / 1.64 | 0.001 / 0.27 |
| Privileged | 0.610 / 3.37 | 0.619 / 3.57 | 0.349 / 2.25 | 0.565 / 3.52 | 0.013 / 3.25 |
| More exploration | 0.300 / 2.15 | 0.484 / 2.19 | 0.208 / 1.33 | 0.470 / 2.17 | 0.002 / 1.94 |
| Replayed on fresh layouts | -0.019 / -0.40 | 0.005 / 0.02 | -0.028 / -0.89 | 0.006 / 0.03 | 0.000 / 0.00 |
| Randomized (from privileged) | 0.007 / 0.03 | 0.004 / 0.03 | -0.002 / -0.02 | 0.003 / 0.03 | 0.000 / 0.03 |
| Randomized (from same-information) | -0.008 / -0.04 | -0.007 / -0.03 | -0.009 / -0.05 | -0.005 / -0.03 | 0.000 / -0.02 |
| Selectively randomized | 0.288 / 1.24 | 0.166 / 1.34 | 0.082 / 0.75 | 0.165 / 2.25 | 0.014 / 3.25 |
| Counterfactual copies | 0.285 / 1.27 | 0.153 / 1.34 | 0.071 / 0.65 | 0.162 / 1.90 | 0.008 / 3.25 |
| Soft interventional targets | 0.381 / 2.27 | 0.318 / 1.32 | 0.178 / 0.86 | 0.171 / 1.36 | 0.000 / 0.01 |

**How to read the tables.**

1. **Coarse learners give a task effect on determined failures whose exact logged conditional is exactly 0.** This
   holds under every goal-directed arm, including same-information. The size order (privileged largest, then
   same-information, then tester) holds for every learner. In the uninformative world the tester's effect vanishes (no legitimate information
   to leak), and the same-information effect stays: it is composition, not legitimate use and not selection.

2. **Replaying the privileged actions on fresh layouts** removes the effect in the uninformative world, and can reverse
   it (-0.40 nats for the noisy reader, -0.89 for the one-step window). These are goal-directed choices that do not
   respond to what was observed. Same-information minus replayed is large for every coarse learner. The pure selection
   account predicts it is 0, since both arms' exact logged conditionals equal the target.

3. **Task randomization** gives effects within 0.02 of zero in probability for every learner. That is the finite-sample noise
   level (Proposition 5).

4. **More exploration** lowers the effect for every learner, as the one-cell formula predicts (smaller share of informed
   goal actions). This is the opposite of A's result.

5. **Selective randomization and counterfactual copies** reduce the coarse learners' probability-scale effects by
   roughly 50 to 75% but do not remove them. For the additive reader they change nothing in nats (4.52 against 4.53). Its task coefficient is learned from
   undetermined takes, where the real task line and its selection-inflated correlation remain, and it is carried
   additively onto the determined cell.

6. **Soft interventional targets** remove selection from the outcome labels. For the additive reader this removes the
   effect in the uninformative world (0.01 nats) and leaves only the legitimate part in the informative world (1.44
   nats, close to the tester's 1.60). For the coarse learners a large effect remains (e.g. 0.381 for the noisy reader).
   The privileged policy's choices still respond to the state, so composition survives a change of labels.

7. **The additive reader shows the scale dissociation.** Log-odds effects are large (4.5 nats, privileged) while
   probability shifts stay at or below 0.013. With good reading, the log-odds contrast measures the task coefficient
   carried into the determined cell. The probability shift measures how much reading doubt is left. That is one reason
   A's scales can disagree.

**The proxy route to a randomized-arm residual** (`misspecification_demo`). Make the task weights unequal (0.7, 0.2,
0.1), so some objects are "task-typical", and fit the blind logistic **without** object identity. Then, even with the
task line randomized, the match feature becomes a proxy for a task-typical object. Those objects' takes succeed more
often in the privileged data. The result is a residual of 0.016 in probability and 0.14 nats (match coefficient 0.138;
seeds 0.131 to 0.154). With object identity among the features, it falls to -0.0015. Misspecification can produce a
consistent residual of the right sign. Whether it explains A's residual is not established.

### 6.4 Seed stability

Seeds 20261209 (default), 1 and 2 were run with the same sizes. Ranges across them:

- **Exact quantities.** On determined failures they are exactly 0 in every seed. On undetermined items the target's
  shift is 0.332 to 0.344.
- **Learner effects.** Probability shifts vary by at most 0.033, and log-odds effects by at most 0.16 nats. The
  exception is the one-step window, which varies by up to 0.06 and 0.38 nats because its table is sparse.
- **Randomized arms.** Their effects stay inside -0.015 to 0.031 in probability for every learner and seed.
- **Occlusion counterexample.** The target's shift on items determined only under the naive rule is 0.111 to 0.130.

## 7. Literature and novelty

**What is standard, with the closest sources:**

- **The selection identity (Proposition 3)** and the claim that treating actions as interventions removes it. Ortega
  et al. (2021), "Shaking the foundations: delusions in sequence models for interaction and control", arXiv:2110.10819:
  a sequence model conditioning on its own or a demonstrator's actions treats them as evidence about latent
  confounders, the "auto-suggestive delusion". The same mechanism for partial models is in Rezende et al. (2020),
  "Causally correct partial models for reinforcement learning", arXiv:2002.02836: unmodelled observations confound the
  model, fixed by backdoor adjustment. Douglas et al. (2024), "Limitations of agents simulated by predictive models",
  arXiv:2402.05829, apply it to agents simulated by predictive models that imitate demonstrators with hidden
  observations. A's design already cites the first two for exactly this argument.
- **Confounding in offline and model-based RL.** Kausik et al. (2022), "Offline policy evaluation and optimization under
  confounding", arXiv:2211.16583. Venkatesh and Malikopoulos (2025), "Model-based reinforcement learning under
  confounding", arXiv:2512.07528, state that conventional model learning is inconsistent when a hidden context
  confounds the behaviour policy.
- **Outcome or goal conditioning in stochastic environments.** Paster, McIlraith and Ba (2022), "You can't count on
  luck", NeurIPS, arXiv:2205.15967. Yang et al. (2023), "Dichotomy of control", ICLR, arXiv:2210.13435. Schramm et
  al., "USHER", CoRL 2022 (PMLR 205, 2023): hindsight relabelling biases values in stochastic environments. These are
  the closest analogues of "the conditioning variable is correlated with the environment's randomness among logged
  cases". They concern policies and values, not task-conditioned dynamics models, and do not treat determined outcomes.
- **Privileged demonstrators and causal confusion in imitation.** de Haan, Jayaraman and Levine (2019), "Causal
  confusion in imitation learning", NeurIPS. Wen et al. (2020), "Fighting copycat agents", NeurIPS. Weihs et al.
  (2021), "Bridging the imitation gap by adaptive insubordination", NeurIPS: imitating a teacher with privileged
  information averages that information away. Swamy et al. (2022), "Causal imitation learning under temporally
  correlated noise", ICML. These are the policy-side relatives of selection and of Proposition 6.
- **Invariance.** Peters, Bühlmann and Meinshausen (2016), "Causal inference using invariant prediction", JRSS-B.
  Arjovsky et al. (2019), "Invariant risk minimization", arXiv:1907.02893. Veitch et al. (2021), "Counterfactual
  invariance to spurious correlations", NeurIPS, arXiv:2106.00545. Veitch et al. show that the right invariance
  requirement and regularizer depend on the causal structure, and that marginal independence is the wrong target when
  the "spurious" variable is also legitimately informative. Proposition 6 and the cost of task randomization (loss of
  legitimate use) are instances of that point.
- **Randomizing the task line as augmentation.** Counterfactually augmented data: Kaushik, Hovy and Lipton (2020),
  ICLR.
- **The coarsened learner (Proposition 4).** This is omitted-variable bias (the law of total probability over histories
  the learner cannot separate), i.e. Simpson-type composition. In machine-learning terms it is shortcut learning:
  Geirhos et al. (2020), "Shortcut learning in deep neural networks", Nature Machine Intelligence. Hermann et al.
  (2024), "On the foundations of shortcut learning", ICLR, arXiv:2310.16228: features are used according to
  availability as well as predictivity, which is the "cannot compute the sufficient statistic, falls back on the task"
  story. Puli et al. (2023), "Don't blame dataset shift!", arXiv:2308.12553: gradient training with cross-entropy uses
  a shortcut even when a stable feature predicts the label perfectly. That is a route to task dependence in a learner
  that *can* compute the verdict, which this note does not model.

**What I did not find**, after searches on these topics and on LLM world models in text games: a treatment of
task-conditioned dynamics models (or LLM world models) that separates the following.

1. The policy-invariance of the exact logged conditional on history-determined outcomes (Proposition 2), and its
   consequence: an information-structure account of task dependence on such outcomes needs a learner-side ingredient.
2. The fact that a same-information, goal-directed logging policy, harmless for an exact learner, creates the shortcut
   correlation for a coarse learner. Its sign is set by whether goal-directed choices respond to the information the
   learner drops. This gives the discriminating prediction that same-information training produces more task
   dependence on determined items than replaying a privileged policy's actions on fresh layouts, where pure selection
   predicts zero for both.
3. That task randomization removes task dependence for every population-optimal learner while leaving selection bias,
   so a residual is learner-side.

These are **applications** of standard identities, each one or two lines long. The absence of a paper is not proof
of novelty: the searches were short, and this is the kind of point that appears in passing in causal-RL papers.

**Verdict.** No new theory. The note is useful as a precise statement of which mechanism can produce which observation,
and as a source of discriminating predictions for the project's experiments. It belongs as a section or appendix of an
empirical paper.

## 8. Predictions for workstream B, written without reading B's outputs

These follow from sections 3 and 6. They are conditional on how the trained models behave as learners, and they are
qualitative, because B's house world is not this world. B's design already states the exact identities: the tester,
same-information and replayed arms have observational = interventional; settled probes are exactly 0.

**Under LR1 (task uninformative), on settled probes:**

| How the trained models behave | Predicted ordering of task effects |
|---|---|
| Exact readers | zero in every arm |
| Coarse readers | privileged largest, then same-information; tester, replayed and randomized all near zero, so same-information minus replayed is clearly positive |
| Additive readers with good verdicts | log-odds effects track each arm's task dependence on unsettled probes (privileged large, same-information small), with near-zero probability shifts |

The comparison of same-information against replayed separates the coarse-reader account from pure selection.

**Other arms:**

- **Randomized arm.** Zero at the population level in every world; any consistent residual is learner-side.
- **More exploration (P5) against privileged.** The simple model predicts that P5's effect is smaller than P's. A found
  the opposite (P′ larger than P). If B also finds P5 larger than P, the model is missing something systematic about how exploration changes what the learner reads.
- **Selective counterfactual copies (C).** These reduce but do not remove settled-probe effects for coarse readers, and
  leave additive readers' log-odds effects unchanged. They remove the effect only to the extent the learner can
  identify settled histories. If C removes the effect fully, this argues for a learner that reads the verdict but uses
  the task through training dynamics (as in Puli et al.), rather than for coarsening. Transfer to lock-settled probes
  (held out from C's copies) depends on whether the learner confuses lock-settled with retry-settled histories. There
  is no firm prediction for it.
- **Soft interventional targets (Q).** These remove selection on unsettled probes, and remove settled-probe effects for
  additive readers. For coarse readers they leave a composition effect, because the privileged policy's choices still
  respond to the layout.

These predictions were written before any B result was read, and are committed with this note.

## 9. What would make this a paper rather than a section

1. **A quantitative test on real data.** Measure the cell-level quantities of the one-cell formula from A's actual
   training trajectories (CPU only). Test whether they predict the arm ordering and the per-cell effects A measured,
   including the unexplained exploration result. Run B's same-information-against-replayed and C/Q comparisons as
   pre-specified tests of section 8.
2. **A non-trivial learning result.** The models in A read the history almost perfectly (AUC about 0.999), yet keep the
   effect. A theorem about why gradient-trained sequence models keep a task coefficient they could do without would be
   new. Examples: Puli et al.'s margin argument extended to this setting, or availability dynamics in the sense of
   Hermann et al. A bound tying the probability-scale effect to a measurable reading error would make the
   "nats against probability" dissociation predictive.
3. **A remedy with a guarantee.** The theory says data-side remedies that act only on determined transitions (C,
   selective randomization) cannot fix a coarse reader. A remedy that acts on the reading may: auxiliary supervision of
   the verdict, or a regularizer enforcing invariance *conditional on* a supervised verdict, in Veitch et al.'s sense.
   Showing it removes the effect without removing legitimate use would be a contribution.
4. **The pretraining angle (speculative).** Narrative text is written by goal-directed authors who know how their story
   ends. That makes it a privileged logging policy at corpus scale, which could explain the untrained backbones'
   effects. This is a hypothesis only. Testing it would be its own study.

Without at least 1 and one of 2 or 3, the material is an appendix.

## 10. Limitations

- **The world is tiny.** It has three receptacles, three objects and static layouts. The learners are idealized
  (Bayes-optimal given fixed inputs, count tables, logistic regression), not language models. The simulation shows
  which mechanisms **can** produce which signs. It does not measure what an LLM does.
- **No real coarsening is modelled.** The noisy reader's error channel is symmetric and independent of the item. A real
  model's reading errors will depend on history length, wording and the object's name. A §11.3 found that the
  randomized arm's residual is smaller when the history names the object, and that the privileged arm shows a similar
  drop for reasons that cannot be separated. That pattern is not modelled.
- **The exact computations assume the policies' factors are known.** In ALFWorld they are scripted, so they could be
  computed. For LLM-generated trajectories they could not.
- **Learner-side mechanisms of source (iv) are illustrated by one example each:** additive log-odds, and an omitted
  object identity. Training dynamics and pretrained priors are not modelled.
