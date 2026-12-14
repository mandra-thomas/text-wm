# Learning world models from agent experience: a formal model, its classical parts, and its quantitative predictions

**Status (2026-12-13, 21:40 EST).** Draft, written under a hard time limit; see `theory_HANDOFF.md` for what is
incomplete. Reviewed once (`review_theory_agent_experience_2026-12-13.md`, verbatim, with responses); the findings
are fixed in place. CPU and writing only. Code: `wf/research/theory_ae/model.py`; tests:
`tests/research/test_theory_ae.py`. This note extends `theory_task_invariance.md` (same branch, from
`research/theory-invariance`, 8d2bb8e), whose propositions 1 to 3 are used and not repeated in full.

**Honesty about timing.** Before writing section 4, the author had read the committed results of DR3 (Qwen3-1.7B-Base),
DR (scratch platform) and DR3p (the value-of-information planner). The "predictions" of section 4 are therefore **not
blind**. What section 4 does instead is this: it writes down what each learner model implies **with no free parameter
chosen from data**, then compares, and labels every one-parameter fit as post hoc. A genuinely pre-registered test of
this theory needs a study whose results nobody has read; section 7 lists candidates.

## 0. Summary in plain words

A predictor ("world model") trained on transcripts of an agent learns the conditional probability of what happens next
**given that this agent chose this action**. If the agent knew things the transcript does not show (hidden state), its
choice is itself evidence about the hidden state, and the learned prediction absorbs that evidence. That is exactly
right for predicting the **logging agent's** future, and wrong for a **different agent** that takes the same action for
its own reasons, because that agent's choice carries different (or no) evidence. The first is the observational
conditional, the second the interventional one. The gap between them is the classical confounding identity: a
covariance between the outcome and the logging agent's choice probability over the hidden states that the history
leaves possible.

Goal dependence is legitimate in two situations: when the goal is itself evidence about the world (the task generator
depends on the layout), and when the deploying agent's choice policy is the logging agent's. It is inappropriate when
the deploying agent's choice is informed differently from the logging agent's, which is the normal case for planning.

Three learner-side facts change what is actually learned: (1) the learner cannot be confounded on outcomes the history
already settles (the logged and interventional conditionals coincide there); a goal effect on settled outcomes must come
from the learner (coarse reading of the history, a prior, or misspecification); (2) a learner that mixes the logged
conditional with a task-invariant prior learns a fixed fraction of the excess; (3) a learner restricted to one channel
of evidence learns a different excess from the exact one.

Against the committed metrics: every learner in the model predicts the **sign** and **reversal** of the excess, and
zero excess without coupling; all three hold in DR3 and DR. No parameter-free learner predicts the **size**: the exact
learner predicts slope 1, the goal-take-only learner 1.16; observed 0.896 (DR3) and 0.859 (DR). A post hoc one-parameter
shrinkage fit to DR3's coupling arms is consistent with DR3's held-out legitimate-use arm (0.43 predicted, 0.41
observed), a weak check that does not discriminate between uniform and side-specific shrinkage. The model **fails** on
two things: the asymmetry between the informed and anti-informed sides (in nats, the anti-informed side is learned more
fully in both platforms; the channel-only learner predicts the opposite; the order reverses on the probability scale, and
the studies' pre-specified two-reference rule read "not separated"), and the settled failed retries (a "leakage" learner
with one weight common to all arms, fitted to the settled slope, over-predicts DR3's strong reversal by a factor of about
15, under-predicts its mild-arm reversal, and under-predicts DR's strong reversal by a third). For planning, the model
predicts that an optimistic excess costs through premature commitment and that a pessimistic one causes deferral at no
cost when deferring is free; DR3p shows the first, does not determine the deferral, and finds no cost difference within
1 point. This was derived after reading DR3p.

## 1. Formal model

### 1.1 Environment, goal, logging agent

A hidden state $s \in \mathcal S$ (finite) and a goal (task line) $g$ are drawn from $p(s, g) = p(s)\,p(g \mid s)$.
Actions $a$ produce observations $o$ through a kernel $p(o \mid s, a)$ that does not depend on $g$ (assumption A1). A
history is $h_t = (o_0, a_1, o_1, \dots, a_t, o_t)$. The environment's likelihood of a history is
$\ell(h \mid s) = p(o_0 \mid s) \prod_{k} p(o_k \mid s, a_k)$. In the house world, $s$ is the location of two objects
and six lock bits (3,136 states), $g$ is "find the key", "find the coin" or "explore", and the generator LR1 makes $g$
independent of $s$ while LR9 makes a named object nine times likelier to be present.

A **logging policy** $\mu(a \mid h, g, s)$ chooses actions. It is **same-information** if it does not depend on $s$ and
**privileged** otherwise. A **replayed** action sequence is one whose actions were chosen by some policy in another
episode and are now executed on a freshly drawn state; formally, replay makes the actions independent of $s$ given what
is shown, so it is a same-information policy for the purposes below. Write
$M(h, a \mid g, s) = \prod_k \mu(a_k \mid h_{k-1}, g, s)\,\mu(a \mid h, g, s)$ for the policy factor of the history
and the queried action.

### 1.2 The two conditionals

The logged joint is $p_\mu(s, g, h, a, o) = p(s, g)\,\ell(h \mid s)\,M(h, a \mid g, s)\,p(o \mid s, a)$. The
**observational** (logged) predictive distribution, which maximum-likelihood training converges to with unlimited data
and capacity, is

$$
P_\mu(o \mid h, g, a) = \sum_s p(o \mid s, a)\, \frac{p(s \mid g)\,\ell(h \mid s)\,M(h, a \mid g, s)}{\sum_{s'} p(s' \mid g)\,\ell(h \mid s')\,M(h, a \mid g, s')}.
$$

A **deploying agent** with policy $\nu$ that sets its own actions needs the outcome of its action. If $\nu$'s choices
depend only on $(h, g)$ (and on its own randomness), the truncated factorization (Pearl 2009, ch. 3) removes the policy
factor and gives the **interventional** distribution

$$
T(o \mid h, g, a) = P(o \mid \mathrm{do}(a_{1:t}), o_{0:t}, g, \mathrm{do}(a)) = \sum_s p(o \mid s, a)\, b_g(s \mid h),
\qquad b_g(s \mid h) \propto p(s \mid g)\,\ell(h \mid s).
$$

More generally, a deploying agent whose choices depend on its own private information $s_\nu$ (some function of $s$)
needs $P_\nu(o \mid h, g, a)$, the observational conditional **under its own policy**. The interventional conditional
is the special case of an agent with no private information.

### 1.3 The selection identity and when goal dependence is legitimate

Write $\mathbb E_b$ and $\mathrm{Cov}_b$ for expectation and covariance over $S \sim b_g(\cdot \mid h)$. Proposition 3
of `theory_task_invariance.md` gives

$$
P_\mu(o \mid h, g, a) - T(o \mid h, g, a) = \frac{\mathrm{Cov}_b\big(p(o \mid S, a),\, M(h, a \mid g, S)\big)}{\mathbb E_b\big[M(h, a \mid g, S)\big]}.
$$

The **goal contrast** of any predictor $f$ is $\Delta_f = f(o \mid h, g, a) - f(o \mid h, g', a)$. For the logged
conditional it splits into a legitimate part and a selection part,

$$
\Delta_{P_\mu} = \underbrace{\big[T(o \mid h, g, a) - T(o \mid h, g', a)\big]}_{\text{evidence: } p(s \mid g) \neq p(s \mid g')}
+ \underbrace{\big[\mathrm{Sel}_\mu(g) - \mathrm{Sel}_\mu(g')\big]}_{\text{selection}},
$$

where $\mathrm{Sel}_\mu(g)$ is the right-hand side of the identity above.

**Proposition A (when goal dependence is legitimate).** For a deploying agent with policy $\nu$, the goal contrast of
$P_\mu$ is the correct one, $\Delta_{P_\mu} = \Delta_{P_\nu}$, if and only if the selection parts agree,
$\mathrm{Sel}_\mu(g) - \mathrm{Sel}_\mu(g') = \mathrm{Sel}_\nu(g) - \mathrm{Sel}_\nu(g')$. (This restates the
decomposition, so it is a remark rather than a theorem.) Two sufficient conditions are that the two policies induce the
same choice-probability factor as a function of $s$, up to a constant, on the support of $b_g(\cdot \mid h)$, for each of
the two goals separately (the deploying agent is "the same kind of agent"); or that both are same-information, in which
case only the evidence part remains. *Proof.* Both predictive distributions share the evidence part; they differ only in
the selection part. The selection part vanishes when the policy factor is constant over the support; it also vanishes
when the outcome probability is constant there, or merely uncorrelated with the factor. $\square$

So the evidence part (task generated from the layout, LR9) is legitimate Bayesian updating for **every** deploying agent.
The selection part is legitimate only for an agent whose choices carry the same evidence. Under a policy change from a
privileged logger to a same-information planner, the selection part is an error of exactly the size of the identity.

**Proposition B (tilted logging adds a constant in log-odds).** Suppose the logging policy chooses a goal take with
probability proportional to $\theta^{\,y(s)}$, where $y(s) \in \{0, 1\}$ is whether the take would succeed in state $s$,
normalised so that the action's marginal probability given $(h, g)$ is unchanged (DR's construction). Let $q_\mu$ be the
success probability of the take under the **logged** posterior over states given the history (every past action's
choice factor included, the current choice not yet), and $\beta = \ln \theta$. Then

$$
\operatorname{logit} P_\mu(\text{success} \mid h, g, a) = \operatorname{logit} q_\mu + \beta .
$$

*Proof.* The current choice reweights success states by $\theta$ and failure states by 1 relative to the logged
posterior; the odds become $\theta\,q_\mu/(1-q_\mu)$. $\square$ The interventional $q = T(\text{success} \mid h, g, a)$
equals $q_\mu$ only when the past actions' choice factors do not depend on the state over the history's support: on the
empty history, or when the past was same-information. In DR's family the non-goal actions' factor depends on the state,
so $q_\mu \neq q$ on non-empty histories, and the logged log-odds minus the interventional log-odds differs from
$\beta$; this is the second channel described next. (Corrected after review finding 1; the original statement used $q$.) (Test `test_tilted_logging_adds_beta_in_log_odds`, single step only.) In DR's family, $\beta = \rho \ln 8$.
The exact excess $x_a$ that DR reports is smaller than $\beta$ in magnitude on the informed side because the **other**
actions' choice probabilities also depend on $s$ (a second channel, `DR_design.md` section 4), which the exact learner
uses and a goal-take-only learner does not.

**Proposition C (settled outcomes; Proposition 2 of the earlier note).** If the history settles the outcome, the
observational conditional equals the interventional one under every logging policy with positive probability of the
logged case. Hence any goal effect on settled outcomes is a property of the learner, not of the data's conditional.

### 1.4 Selection effects of data generation

Two further selection effects come from which data exist at all. **Visitation**: the logging policy determines which
histories occur and how often; the learner's errors are weighted by that distribution, so a finite learner fits
frequent histories and extrapolates to rare ones. **Positivity**: if the logging policy never chooses an action in some
history, the conditional there is undefined and the learner's value comes from extrapolation (its inductive bias or
prior). Neither changes the population conditional where it is defined; both change what a finite learner outputs.

### 1.5 Finite capacity and a pretrained prior

Let the learner choose $f$ from a class $\mathcal F$ to minimise expected log loss under $p_\mu$. Its solution is the
$\mathcal F$-projection of $P_\mu$ in the KL divergence averaged over the logged distribution of $(h, g, a)$. Two
tractable cases:

*Coarsening.* If $\mathcal F$ contains exactly the functions of a coarse statistic $\phi(h, g, a)$, the optimum is
$f^*(o \mid \phi) = P_\mu(o \mid \phi)$, a logged-frequency-weighted average of $P_\mu$ over the histories that share
$\phi$. A settled history pooled with unsettled ones inherits a weighted share $\kappa$ of their goal contrast. In
log-odds, to first order,

$$
\Delta^{\text{settled}}_{f^*} \approx \kappa\, x,
$$

where $x$ is the excess of the unsettled histories it is pooled with. ("Leakage"; `theory_task_invariance.md` section
3.3 gives the exact form, which also has a composition term.)

*Pretrained prior.* Model the effect of a prior (pretraining, or regularisation toward the starting point) as a
log-linear pool of the logged conditional with a task-invariant component $r$ with weight $\lambda \in [0, 1)$:
$\operatorname{logit} f = (1 - \lambda)\operatorname{logit} P_\mu + \lambda \operatorname{logit} r$. Because $r$ does not
depend on $g$, the learned goal contrast in log-odds is $(1 - \lambda)$ times the logged one, uniformly over arms and over
the evidence and selection parts. This is a modelling choice, not a theorem about fine-tuning; a Bayesian mixture over
predictors gives a similar shrinkage only approximately.

## 2. What is classical, and where new questions begin

**Classical.** The identity of section 1.3 is the confounding of a sequence model by a policy with hidden information.
Ortega et al. (2021, "Shaking the foundations: delusions in sequence models for interaction and control", arXiv
2110.10819) call the resulting error in self-generated actions the auto-suggestive delusion and give the interventional
fix. Rezende et al. (2020, "Causally correct partial models for reinforcement learning", arXiv 2002.02836) identify the
same confounding in models conditioned on actions without the policy's inputs. The truncated factorization and the
identification of $T$ from logs when the policy's inputs are logged are textbook do-calculus (Pearl 2009, *Causality*,
2nd ed.). Imitation under unobserved confounders is studied by Zhang, Kumor and Bareinboim (2020, NeurIPS, "Causal imitation
learning with unobserved confounders"); de Haan, Jayaraman and Levine (2019, NeurIPS, causal confusion) study a related
but different failure, an imitator misled by nuisance correlates it does see. The closest work on a privileged
demonstrator or logger and a less-informed learner, not read for this note and named on the reviewer's suggestion
(not verified by the author), includes Weihs et al. (2021, NeurIPS, the imitation gap), Warrington et al. (2021, ICML,
asymmetric learning in POMDPs), Paster, McIlraith and Ba (2022, NeurIPS, return-conditioned models in stochastic
environments) and Yang et al. (2023, ICLR, dichotomy of control); they make the "not classical" list below weaker than
it would otherwise read. Evaluating
a new policy from logs of another is off-policy evaluation (Precup, Sutton and Singh 2000; Dudík, Langford and Li 2011,
doubly robust), with offline RL as its control counterpart (Levine, Kumar, Tucker and Fu 2020, tutorial, arXiv
2005.01643); its confounded, partially observed version is studied by Tennenholtz, Shalit and Mannor (2020, AAAI,
"Off-policy evaluation in partially observable environments") and Namkoong, Keramati, Yadlowsky and Brunskill (2020,
NeurIPS, sequential decisions under unobserved confounding). Covariate shift between training and deployment histories
is Shimodaira (2000). Fitting a frequent coarse statistic instead of the intended one is shortcut learning (Geirhos et
al. 2020, *Nature Machine Intelligence*) and, algebraically, omitted-variable bias. Partial observability enters only
through the belief $b_g(s \mid h)$, as in a POMDP.

**What is not classical, as far as this note can tell.** (i) The **task line as a probe of selection**: in these
transcripts the goal is the main variable through which the logging policy's privilege enters the prediction (the
policy tilts goal takes, and through normalisation every other action's probability), so "goal dependence" mixes legitimate evidence and selection, and the two are separated only by
generator manipulations such as LR1 against LR9. The identity is classical; using the goal contrast to measure it is an
application. (ii) **Learner-side transfer onto settled outcomes** (Proposition C): classical identification says nothing
about what a finite, pretrained learner does where data and target agree; the house results show such transfer exists
and is not the symmetric leakage of section 1.5 (section 4.4). (iii) **The size of the learned fraction** of an exactly
known excess, and its side asymmetry, in pretrained language models: no theory here predicts it. (iv) **Iterated
collection with a learned predictor in the loop** is performative prediction (Perdomo, Zrnic, Mendler-Dünner and Hardt
2020, ICML) with a specific mechanism (selection plus positivity); see `iterated_learning_dynamics.md`. Whether any of
(i) to (iv) is new in the literature was not checked by a systematic search in this session; treat "not classical" as
"not found in the works named here".

**Uncertain citations.** All works named above are cited from memory. Titles and venues are believed correct; the arXiv
numbers for Ortega et al., Rezende et al. and Levine et al. should be checked before any reuse.

## 3. Quantities computable in the house world

The model's predictions are written in terms of these house-world quantities, all exact (`DR_refs.json.gz` on
`origin/research/DR3`, computed by `wf/research/dr/family.py`, not recomputed here):

- the coupling of each DR arm, a log odds ratio of rho times ln 8 for rho in {−1, −0.5, 0, 0.5, 1};
- the exact excess of a perfect learner of each arm's data on DR3's probe file: −1.948, −0.962, 0, +0.887 and +1.588
  nats for rm1, rmh, r0, rph and rp1 (DR's probe file: −1.941, −0.959, 0, +0.886, +1.592);
- the exact legitimate effect on LR9 unsettled probes: +0.480 nats;
- the exact goal effect on settled probes: 0 in every arm.

## 4. Predictions, then comparisons

### 4.1 Predictions with no parameter chosen from data

Write $E_a$ for a learner's excess in arm $a$, $x_a$ for the exact excess, $\beta_a = \rho_a \ln 8$, and $b$ for the
least-squares slope of $E_a$ on $x_a$ over the five arms (DR's T1 estimand).

**P-exact (perfect learner).** $E_a = x_a$, so the slope is 1, the excess of rm1 is $x_{\text{rm1}}$, the excess of r0
is 0, the settled effect is 0 in every arm, and the LR9 legitimate effect is learned in full (0.480 nats).

**P-channel (goal-take-only learner).** $E_a = \beta_a$; the slope of $\beta_a$ on $x_a$ is

$$
b_{\text{channel}} = 1.16,
$$

computed by `model.dose_slope` (test `test_dose_slopes`); the informed side is learned **more** than the exact excess
(2.08 against 1.59 nats in rp1) and the anti-informed side about as fully (2.08 against 1.95).

**P-shrink (task-invariant prior, weight $\lambda$).** $E_a = (1 - \lambda)x_a$: slope $1 - \lambda$, equal fractions
learned on both sides, r0 at 0, settled at 0, LR9 legitimate effect $(1 - \lambda) \times 0.480$. The value of $\lambda$
is not computable from the house world.

**P-leak (coarse learner, weight $\kappa$).** Settled-retry effect $\kappa x_a$: slope $\kappa$ on the exact excess and,
for rm1 relative to r0, $\kappa x_{\text{rm1}}$. Symmetric in the sign of the coupling. **This uses one weight common
to all arms, which is an extra assumption:** under the coarsening of section 1.5 the weight is a logged-frequency share,
so it differs between arms that log the pooled histories at different rates (retry exposure is exactly such a
difference). For a named coarse statistic, arm-specific weights are computable exactly in the house world; that would
give a parameter-free version of this prediction and was not done (see the handoff).

**P-sign (every learner above with $\lambda < 1$).** The excess has the sign of $\rho$; rm1 reverses it; r0 is 0.

**P-plan (threshold planner).** A planner that takes when its predicted success exceeds the value $c$ of the
alternative, and otherwise gathers information or defers, with predicted log-odds raised by $\delta$, takes
prematurely exactly in the situations with $\operatorname{logit} c - \delta < \operatorname{logit} q \le
\operatorname{logit} c$. Its regret per decision is

$$
\mathrm{Regret}(\delta) = \mathbb E\big[(c - q)\,\mathbf 1\{\operatorname{logit} c - \delta < \operatorname{logit} q \le \operatorname{logit} c\}\big]
$$

for $\delta > 0$ (`model.threshold_regret`). For $\delta < 0$ the planner declines takes with $q$ just above $c$; the
regret is $\mathbb E[(q - c)\,\mathbf 1\{\cdot\}]$ **only if declining forfeits the take**. If declining means looking
first and the take remains available at no cost, the pessimistic planner loses nothing in expectation (it defers, then
acts on the look). So the model predicts an optimistic cost and a pessimistic cost of zero when deferral is free.

### 4.2 Comparison: dose, reversal, uncoupled arm

| Quantity | P-exact | P-channel | Observed DR3 (Qwen3-1.7B-Base, 23 seeds) | Observed DR (scratch transformer, 30 seeds) |
|---|---|---|---|---|
| Slope on exact excess | 1.000 | 1.16 | 0.896 (0.872 to 0.921) | 0.859 (0.837 to 0.882) |
| Excess of rm1, nats | −1.95 | −2.08 | −1.864 (−1.946 to −1.782) | −1.93 (−2.00 to −1.86) |
| Excess of rp1, nats | +1.59 | +2.08 | +1.31 (+1.26 to +1.36) | about +1.09 |
| Excess of r0, nats | 0 | 0 | +0.022 (−0.003 to +0.047) | +0.001 (−0.015 to +0.017) |

Sources: `DR3_results.md` sections 3 and 6 and `DR_results.md` section 2 on `origin/research/DR3x`. DR's rp1 value is
from `DR_results.md` (its dose table).

Agreement: P-sign holds in both platforms (reversal and zero without coupling). Disagreement: both parameter-free slopes
lie outside both 95% intervals; both platforms learn less than the exact excess, which P-channel cannot produce.

### 4.3 Post hoc fit: one shrinkage parameter, one held-out check

**Post hoc.** Fitting P-shrink's slope to DR3 gives $\lambda = 0.104$; to DR, $\lambda = 0.141$. Held out of the fit,
DR3's LR9 arm (legitimate use only) is predicted at $(1 - 0.104) \times 0.480 = 0.430$ nats; observed
$0.480 - 0.070 = 0.410$ (95% interval 0.370 to 0.449). The held-out arm agrees with the fit, and the exact learner
(0.480) lies outside the interval. The check is weak: any shrinkage weight between about 0.065 and 0.23 lands inside the
interval, and a side-specific account (rp1's fraction 0.83) predicts it about as well, so it does not discriminate
between uniform and side-specific shrinkage. The per-side fractions do not fit uniform shrinkage: P-shrink predicts
equal fractions (0.90), while in nats DR3 learns 0.96 of rm1's excess and 0.83 of rp1's, and DR 1.00 against 0.69. In
nats, which is P-shrink's scale, the anti-informed side is learned more fully in both platforms (DR3's offset-corrected
difference −0.157, 95% −0.207 to −0.107). On the probability scale the order reverses in DR3 (0.75 for rm1 against 0.86
for rp1), and both studies' pre-specified two-reference rule read "not separated by the two references". No learner in section 1 produces that
sign of asymmetry: P-channel produces the opposite, P-shrink none. **The theory fails on the asymmetry.** A candidate
(untested) is that the second channel, which makes the exact excess shrink with history length on the informed side,
is under-learned on longer histories (DR reports the model's informed side shrinking faster than the exact one), so the
informed-side shortfall would be a history-length effect; testing it needs the per-length metrics.

### 4.4 Comparison: settled outcomes

P-exact predicts 0 in every arm. P-leak, with $\kappa$ set **post hoc** to the observed settled-retry slope, predicts
rm1's settled-retry effect relative to r0 as $\kappa x_{\text{rm1}}$:

| Platform | Settled-retry slope (sets the leak weight) | P-leak prediction for rm1, nats | Observed rm1, nats |
|---|---|---|---|
| DR3 | 0.245 | −0.48 | −0.032 relative to r0 (90% −0.249 to +0.184) |
| DR | 0.390 | −0.76 | −1.12 (−1.26 to −0.99), absolute; r0 is +0.01 |

P-leak with a common weight fails in both platforms, in opposite directions. In DR3 the settled-retry effect is
non-monotone in the dose: rm1 −0.05, rmh −0.55 (−0.73 to −0.36), r0 −0.02, rph +0.64, rp1 +0.46 nats; P-leak predicts
−0.24 for rmh (an under-prediction) and −0.48 for rm1 (an over-prediction by about 15 times). DR3's pre-specified
reading is that the retry slope is "not separated from exposure" (informed arms log more aligned failed retries). Under
section 1.5, exposure is how a coarse learner's weight becomes arm-specific, so exposure and leakage are not rival
accounts here; the common-weight assumption is what fails. In DR the strong reversal is larger than common-weight
leakage predicts. Proposition C says these effects are learner-side; the model has no parameter-free account of their
size. On failed retries they are large in nats and at most about 0.02 in probability, with no decision changed (DR
section 2; claims register, fifth update A.1).

**Other settled or near-settled probes, not covered by the comparison above.** DR3 reports large goal effects on locked
probes (rm1 −1.70 nats) and carried-object probes (rp1 −3.32 nats), and on certain-success probes rm1's line shifts the
goal effect by −1.31 nats (−0.257 in probability) and flips 46% of decisions toward failure (`DR3_results.md` sections 6
and 7). DR3 reads the certain-success effect as the coupling acting on outcomes the models do not treat as settled
(neutral prediction 0.77 where the truth is 1): that is the coarse-learner case of section 1.5 (the learner does not
resolve that the history settles the outcome), so Proposition C does not apply to the learner's view. A quantitative
prediction for these probes needs the coarse statistic named above and was not attempted.

### 4.5 Comparison: planning (derived after reading DR3p)

DR3p's value-of-information planner, driven by DR3's adapters, takes prematurely in 0.379 more of the episodes where
looking first is optimal with rp1's line than with r0's (95% +0.344 to +0.413), costing +2.50 points of expected success
(+2.21 to +2.79). For rm1's line, the deferral contrast is −0.027 (−0.077 to +0.023), "seeds disagree in sign; not
determined", and the cost contrast −0.15 (90% −0.30 to −0.003), "no difference" within ±1.0 point (40% of the informed
cost; smaller costs are not excluded). The optimistic half agrees with P-plan. The pessimistic half does not confirm it:
P-plan predicts more deferral, which is not determined, and zero cost, which is consistent with "no difference within
1 point" but not shown. Quantitatively, P-plan's premature share needs the distribution of the planner's own success
estimates near its threshold, which DR3p reports as fragile (92% of rp1's first decisions within 0.25 nats of switching).
**Not done:** computing P-plan's premature share and regret from DR3p's archived caches; see the handoff.

## 5. What the model says about privileged and replayed data (B2 and W2s)

Replay makes the logging policy same-information (section 1.1), so Proposition A says replayed transcripts carry only
the evidence part. In LR1 the evidence part is 0, so a perfect learner of replayed data has zero excess; the privileged
minus replay contrast (B, B2) estimates the learned selection part. B2's mixture dose (share of privileged episodes)
enters the logged conditional through a trajectory-level mixture weight (`take_success_prob_mix` in the house module),
which is not linear in the share in log-odds. **Not done:** computing the exact mixture curve and comparing with B2.

## 6. Limitations

The pretrained-prior model is a log-linear pool chosen for tractability; it fits one number and predicts one held-out
number. The leak model is first order. The planning prediction is qualitative until the cached decision values are
used. No prediction here was blind (see the status block).

## 7. Candidate blind tests

Each of these is computable before any result exists and would test the model rather than describe data: (a) the
held-out-arm check of section 4.3 on a platform not yet run (a fitted $\lambda$ from coupling arms predicts the LR9
fraction); (b) the side asymmetry by history length (if the second-channel account is right, the asymmetry vanishes on
empty-history probes, where the exact excess equals $\beta$); (c) P-plan's premature share computed from cached decision
values of a planner run not yet read.

## References (from memory; see the uncertainty note in section 2)

- de Haan, P., Jayaraman, D., Levine, S. (2019). Causal confusion in imitation learning. NeurIPS.
- Dudík, M., Langford, J., Li, L. (2011). Doubly robust policy evaluation and learning. ICML.
- Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence.
- Levine, S., Kumar, A., Tucker, G., Fu, J. (2020). Offline reinforcement learning: tutorial, review, and perspectives
  on open problems. arXiv.
- Namkoong, H., Keramati, R., Yadlowsky, S., Brunskill, E. (2020). Off-policy policy evaluation for sequential
  decisions under unobserved confounding. NeurIPS.
- Ortega, P. A. et al. (2021). Shaking the foundations: delusions in sequence models for interaction and control. arXiv.
- Pearl, J. (2009). Causality, 2nd ed. Cambridge University Press.
- Perdomo, J., Zrnic, T., Mendler-Dünner, C., Hardt, M. (2020). Performative prediction. ICML.
- Precup, D., Sutton, R. S., Singh, S. (2000). Eligibility traces for off-policy policy evaluation. ICML.
- Rezende, D. J. et al. (2020). Causally correct partial models for reinforcement learning. arXiv.
- Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function.
  Journal of Statistical Planning and Inference.
- Tennenholtz, G., Shalit, U., Mannor, S. (2020). Off-policy evaluation in partially observable environments. AAAI.
- Zhang, J., Kumor, D., Bareinboim, E. (2020). Causal imitation learning with unobserved confounders. NeurIPS.
