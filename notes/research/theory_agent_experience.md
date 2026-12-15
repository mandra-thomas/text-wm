# Learning world models from agent experience: a formal model, its classical parts, and its quantitative predictions

**In short.** A model trained on an agent's transcripts learns what happens *when that agent* chooses an action. If the
agent knew hidden facts, its choices carry those facts. The model then predicts too much success (or too little) for
anyone else who takes the same action without that knowledge. This note writes that down exactly and says which parts
are textbook causal inference. It then checks what the theory predicts against experiments in a small simulated house.

It gets the direction of the error right everywhere. Driven by an exact learner it reproduces the planning consequence
of the informed side approximately, but from the trained models' own measured distortions it predicts only about half
of that consequence, and it predicts a cost on the anti-informed side that the trained models do not pay. It does not
predict how much of the error a trained model learns, nor what happens on outcomes the history has already settled. Four
predictions were fixed before their comparisons (sections 4.6 to 4.8): the length step's location held, the
second-channel account was supported by its rule on short histories (its size confounded, post hoc), and both planning
predictions failed. One test predicts data that do not
exist yet (section 7).

**Status (2026-12-14b).** Completed in a second session and extended in a third. Version history:
- **2026-12-13.** First draft (sections 1 to 4.4), reviewed once (`review_theory_agent_experience_2026-12-13.md`).
- **2026-12-14.** This version added Propositions D and E, the arm-specific leak (section 4.4), the quantitative
  planning comparison (4.5), one comparison written before reading (4.6) and the privileged-share comparison (5). It was
  reviewed once more; the review and the responses are in `review_theory_agent_experience_2026-12-14.md`.
- **2026-12-14b.** A third session added Proposition F (section 4.4), planning from the trained models' cached
  predictions (4.7), the second-channel test on probe-level scores (4.8), the exact privileged-share curve (5), verified
  citations, and section 7's executable tests with prediction records committed and pushed before each comparison.
  Reviewed once (`review_theory_agent_experience_2026-12-14b.md`).

CPU and writing only.
- **Code:** `wf/research/theory_ae/`, mainly `model.py`, `prereg.py`, `length_compare.py` and `planning_sweep.py`.
- **Tests:** `tests/research/test_theory_ae.py`.
- **Builds on:** `theory_task_invariance.md`, on the same branch (from `research/theory-invariance`, 8d2bb8e). Its
  propositions 1 to 3 are used here and not repeated in full.
- **Copied modules:** the house world, DR's family module and W9's `iterated` package. They are copied unchanged; their
  SHA-256 hashes match the source branches.

**Honesty about timing.** Before section 4 was written, the authors of both sessions had read the committed results of
DR3 (Qwen3-1.7B-Base), DR (scratch platform), DR3p (the value-of-information planner) and B. Sections 4.2 to 4.5 and 5
are therefore **not blind**. They write down what each learner model implies with no free parameter chosen from data,
then compare. Every fitted parameter is labelled post hoc.

**Section 4.6 is the partial exception.** Its predictions were committed (local commit 15a1a3d,
`theory_ae_preregistration_2026-12-14.md`) before DR3's per-length model metrics were opened. Those data already existed,
so this is a prediction written before reading, not one written before the data existed.

It is also **partly informed** (review finding 2). `DR3_results.md`, which the first session had read, contains each
arm's model "length gradient": the excess at length 0 minus its mean at lengths 3 to 5, computed from the same
per-length metrics. For rp1 it is +1.04 and for rm1 −0.39, against exact values of +0.70 and −0.19. Those two numbers
alone imply that the length-0 asymmetry exceeds the mean asymmetry at lengths 3 to 5 by about +0.65 nats. That already
disfavoured the profile of constant side fractions (H-side), which implies +0.40. This session's author had seen only the table's header, not its
values. The commits were local when made, so their order carries no external guarantee.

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

Two further identities matter for mixed data:
- **Episode-level mixtures.** A data set that mixes whole episodes from a privileged and a same-information agent
  teaches the same-information prediction, plus the privileged one weighted by the posterior probability that this
  episode came from the privileged agent (Proposition D).
- **Step-level mixtures.** When the two agents share each episode step by step, the coupling in the data is diluted by
  how often the same-information agent acts. Fewer same-information takes mean a stronger learned bias (Proposition E;
  this drives the iterated-learning results).

**Against the committed metrics.**

*What every learner gets right.* Every learner in the model predicts three things, and all three hold in DR3 and DR:
- the sign of the excess;
- its reversal under an anti-informed player;
- zero excess without coupling.

*Size of the excess.* No parameter-free learner predicts it. The exact learner predicts slope 1 and the goal-take-only
learner 1.16; the observed slopes are 0.896 (DR3) and 0.859 (DR). A post hoc one-parameter shrinkage fit is consistent
with DR3's held-out legitimate-use arm (0.43 predicted, 0.41 observed), but that check is weak.

*Side asymmetry.* In nats the anti-informed side is learned more fully. The test written before reading (section 4.6,
partly informed) located the asymmetry:
- at history length 0 both sides are learned in full. The asymmetry is −0.09 nats (95% −0.22 to +0.03), against −0.27
  under constant side fractions, so those are rejected at length 0;
- from length 1 on, the asymmetry is about what constant side fractions predict. Their prediction lies inside the
  observed interval at lengths 1, 4 and 5, and misses by 0.001 at length 2. Uniform shrinkage is far outside at every
  length from 1 to 5;
- so the data read as full learning on the empty history, then the pooled side fractions. The step comes where the
  exact excess first contains the "second channel" (the other actions' choice factors).

*Settled failed retries.* The model has no parameter-free account. A learner that ignores the history (DR's A4′) gives
arm-specific offsets: −1.74, −0.86, 0, +0.83 and +1.44 nats. Any learner that is a fixed increasing function of those
offsets orders the arms like the coupling, but DR3's end-of-training retry effects are not ordered that way.

*Planning.* The shrinkage learner at the informed side's learned fraction 0.83 drives DR3p's own planners. It gives a
premature-commitment share of 0.37 (simulation standard error about 0.03) against the observed 0.379 (0.344 to 0.413).
This reproduces DR3p's own pre-registered reference value. The cost is under-predicted: 1.93 against 2.50 points (2.21
to 2.79). No single fraction matches both the share and the cost. The predicted share is a steep step in the fraction
(0 at 0.75, 0.97 at 0.95). On the anti-informed side, the model predicts a deferral (a change of −0.85 in the take-first
share in stratum T). It fails against the observed −0.03 in stratum T\*.

*Privileged share.* In B's privileged-share arms, the ratio of observed to exact excess is 0.87 to 0.98 in the mixtures
against 0.80 in the fully privileged arm. These are point estimates from three seeds. The shortfalls of 0.07 to 0.26
nats lie well inside B's intervals of about ±0.5, and B's own slope-based fraction does not show the pattern. So
shrinkage calibrated on the privileged arm lies below all six mixture values, but this is not established.

**Added 2026-12-14b.**

*Planning from the trained models' own predictions* (section 4.7, both predictions committed before comparison). The
probe-measured excess, put as a level shift on the uncoupled models' cached predictions, predicts a premature-commitment
share of 0.03 against the observed 0.379 for rp1, and a cost of 0.5 to 0.7 points against 2.50. A short derivation
explains the failure: this planner compares taking now with looking and then taking, so a shift equal at both histories
largely cancels. With DR3p's measured shifts at the root and after a look (a profile of only 0.17 nats), the prediction
rises to 0.21 and 1.58 points: about half, and outside both intervals. On the anti-informed side both constructions
predict a cost of about 0.8 points that the trained models do not pay.

*Second channel* (section 4.8, committed before reading). On histories of length 1 and 2 the informed models learn the
goal-take tilt almost in full (0.95), and their excess falls with the non-goal actions' evidence more steeply than the
exact learner's (weight 2.08, 1.91 to 2.24, against 1). By the committed rule this supports the second-channel account
of the length step. A post hoc check found the weight's size confounded with the base success rate (1.11, 0.93 to 1.29,
once that is controlled), so only the direction is supported. On lengths 3 to 5 the models' excess is nearly flat in
that evidence (weight 0.06) at about half the tilt.

*Settled retries* (section 4.4). A parameter-free exposure-weighted leak (Proposition F) fails in DR3 and fails by an
order of magnitude on B2's two contrasts that hold logging frequencies but not information (exposure-matched replay and
the same-information player), so the settled transfer needs the privileged coupling, not just its frequencies.

*Privileged share* (section 5). The exact curve is steep near zero: 1% of privileged episodes gives a perfect learner 9%
(LR9) to 13% (LR1) of the full excess, 10% gives 35 to 48%. A GPU test of this (low doses 5% and 10%),
with its prediction committed first, has since run and supports it ([theory_lowdose_results.md](theory_lowdose_results.md)).

**Notation.** Some letters are reused in different sections:

| Letter | Meaning | Where |
|---|---|---|
| lambda | prior weight | section 1.5 |
| eta | privileged share | Propositions D and E |
| b | least-squares slope | section 4 |
| b with subscript g | belief over hidden states | section 1 |
| gamma | step-level coupling | Proposition E |
| A with subscript L | side asymmetry | section 4.6 |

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
depend only on $(h, g)$ (and on its own randomness), the truncated factorization (Pearl 2009) removes the policy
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
equals $q_\mu$ when, for example, the past actions' choice factors do not depend on the state over the history's support
(more generally, when they are uncorrelated with success under the interventional posterior): on the
empty history, or when the past was same-information. In DR's family the non-goal actions' factor depends on the state,
so $q_\mu \neq q$ on non-empty histories, and the logged log-odds minus the interventional log-odds differs from
$\beta$; this is the second channel described next. (Corrected after review finding 1; the original statement used $q$.) (Test `test_tilted_logging_adds_beta_in_log_odds`, single step only.) In DR's family, $\beta = \rho \ln 8$.
The exact excess $x_a$ that DR reports is smaller than $\beta$ in magnitude on the informed side because the **other**
actions' choice probabilities also depend on $s$ (a second channel, `DR_design.md` section 4), which the exact learner
uses and a goal-take-only learner does not.

**Proposition C (settled outcomes; Proposition 2 of the earlier note).** If the history settles the outcome, the
observational conditional equals the interventional one under every logging policy with positive probability of the
logged case. Hence any goal effect on settled outcomes is a property of the learner, not of the data's conditional.

**Proposition D (episode-level mixtures: the source posterior).** Let the data mix whole episodes. A share $\eta$
comes from a policy $\mu_P$ and the rest from $\mu_S$. The source is drawn independently of $s$ and of $g$. Write
$Z_\pi(h, a \mid g) = \sum_s p(s \mid g)\,\ell(h \mid s)\,M_\pi(h, a \mid g, s)$ for the probability, under policy $\pi$,
of the history with the queried action chosen. Then

$$
P_{\text{mix}}(o \mid h, g, a) = w\,P_{\mu_P}(o \mid h, g, a) + (1 - w)\,P_{\mu_S}(o \mid h, g, a),
\qquad w = \frac{\eta Z_{\mu_P}}{\eta Z_{\mu_P} + (1 - \eta) Z_{\mu_S}} .
$$

*Proof.* The mixture's joint is $\eta$ times $\mu_P$'s plus $1 - \eta$ times $\mu_S$'s. Divide by its marginal over
$s$ and $o$, and group the terms by source. $\square$

So a learner of mixed data implicitly infers which agent produced the transcript, and uses that agent's conditional.
The weight $w$ is concave in $\eta$ where $Z_{\mu_P} > Z_{\mu_S}$, and convex where $Z_{\mu_P} < Z_{\mu_S}$. It rises
quickly with $\eta$ wherever the history is much more typical of the privileged agent. The proposition does **not**
imply that the excess is concave in the share. The excess is a goal contrast of log-odds of mixtures, $w$ differs
between the two goal lines, and it is averaged over probes. B's exact curves happen to be concave (section 5).

Test `test_trajectory_mixture_is_source_posterior_mixture` checks the identity against the house module's own
`take_success_prob_mix`. Inferring a latent agent identity in this way is the mechanism Ortega et al. (2021) analyse.

**Proposition E (step-level mixtures: dilution).** Now let the collector mix within an episode. At each decision, with
probability $\eta$ a privileged component chooses, and otherwise a same-information component chooses. Take a binary
outcome $y(s)$ of the queried action. The privileged component chooses that action with probability $\pi_1$ where
$y = 1$ and $\pi_0$ where $y = 0$. The same-information component chooses it with probability $\alpha \in [0, 1]$, the
same in every state. The current choice then adds

$$
\gamma(\alpha) = \ln \frac{\eta \pi_1 + (1 - \eta)\alpha}{\eta \pi_0 + (1 - \eta)\alpha}
$$

to the log-odds. When $\pi_1 \neq \pi_0$, $|\gamma|$ is strictly decreasing in $\alpha$. It falls from
$|\ln(\pi_1/\pi_0)|$ at $\alpha = 0$ to $|\gamma(1)|$, which is positive, at $\alpha = 1$.

*Proof.* Write $F_y = \eta\pi_y + (1 - \eta)\alpha$, so $\gamma = \ln(F_1/F_0)$, as in Proposition B. Then
$\mathrm{d}\gamma/\mathrm{d}\alpha = (1 - \eta)(F_0 - F_1)/(F_0 F_1)$. This has the sign of $\pi_0 - \pi_1$, the opposite
sign to $\gamma$. $\square$

Propositions B and E are instances of the odds-ratio form of sensitivity analysis for unmeasured confounding. Rosenbaum's
$\Gamma$ (*Observational Studies*, 2nd ed., 2002) and Tan's marginal sensitivity model (2006, *Journal of the American
Statistical Association*, verified) bound the odds ratio of treatment across unobserved confounder values. Here the odds
ratio is not a bound but is known exactly: it is $\theta$ in Proposition B, and an effective
$\exp|\gamma(\alpha)|$ in Proposition E. Proposition E says the dilution lowers the effective odds ratio. Both works were verified
bibliographically on 2026-12-14 (Tan 2006 is credited as the origin of the marginal sensitivity model by later work).

The more often the same-information component takes, the weaker the coupling in the data. This is the engine of the
iterated-learning results (`iterated_learning_dynamics.md`, section 5; test
`test_dilution_lemma_coupling_decreases_in_same_information_takes`).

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
but different failure, an imitator misled by nuisance correlates it does see.

The closest work on a privileged demonstrator or logger and a less-informed learner is the following. These references
were verified on 2026-12-14 (title, authors, venue); their contents are known from the abstracts only.
- Weihs et al. (2021, NeurIPS, "Bridging the imitation gap by adaptive insubordination"). They name the "imitation
  gap": a teacher with privileged information that the student cannot see.
- Warrington, Lavington, Ścibior, Schmidt and Wood (2021, ICML, "Robust asymmetric learning in POMDPs"). Imitating a
  fully informed expert can be unsafe under partial observability, and they train the expert for the trainee.
- Paster, McIlraith and Ba (2022, NeurIPS, "You can't count on luck: why decision transformers and RvS fail in
  stochastic environments").
- Yang, Schuurmans, Abbeel and Nachum (2023, ICLR, "Dichotomy of control: separating what you can control from what you
  cannot").

The last two are about return-conditioned policies, whose conditioning variable (the return) is confounded by luck. That
is the same structure as an outcome prediction confounded by a privileged chooser, seen from the policy side. These
works make the "not classical" list below weaker than it would otherwise read: the asymmetry of information between
logger and learner is a known problem in imitation and offline RL. What they do not address, as far as their abstracts
show, is the **predictor** (world model) trained on such logs and then used by a different planner. Evaluating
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

**Citation status (2026-12-14b).** Every work cited in this note, and the four cited only in the iterated note (Jiang et
al. 2019, Rothschild 1974, McLennan 1984, Harrison et al. 2012), was checked by web search on 2026-12-14: title, authors,
venue and year, against the publisher's or proceedings' page, arXiv or a bibliographic index. All 23 were correct as
cited; the reference list now carries volumes and pages where they exist. Two qualifications. Ortega et al. (2021) is a
technical report on arXiv, not a peer-reviewed publication. The **location** of the truncated factorization inside Pearl
(2009) could not be checked online; the earlier "ch. 3" is replaced by a citation of the book alone (from memory it is
eq. 1.37 in section 1.3.1, restated in section 3.2; not verified). Contents are known from abstracts only, except for
textbook material.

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
difference). Section 4.4 gives the arm-specific version for one named coarse statistic, the empty one (a learner that
ignores the history).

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
DR3's LR9 arm (legitimate use only) is predicted at $(1 - 0.104) \times 0.480 = 0.430$ nats. The observed value is the
exact 0.480 minus DR3's measured shortfall of 0.070, that is 0.410 nats (95% interval 0.370 to 0.449). The held-out arm agrees with the fit, and the exact learner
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
−0.24 for rmh, an under-prediction. For rm1 it predicts −0.48, an over-prediction by about 15 times relative to r0's
value (−0.032) and about 10 times against the absolute −0.05. DR3's pre-specified reading is that the retry slope is
"not separated from exposure". Retry exposure differs by arm. The informed arms log *fewer* aligned than other failed
retries: rp1 logs about 1,156 against 1,752 per seed, a log exposure ratio of −0.45. The anti-informed arms log slightly
more. Under
section 1.5, exposure is how a coarse learner's weight becomes arm-specific, so exposure and leakage are not rival
accounts here; the common-weight assumption is what fails. In DR the strong reversal is larger than common-weight
leakage predicts. Proposition C says these effects are learner-side; the model has no parameter-free account of their
size. On failed retries they are large in nats and at most about 0.02 in probability, with no decision changed (DR
section 2; claims register, fifth update A.1).

**Arm-specific weights from a named coarse statistic (added 2026-12-14; not blind).** The coarsest statistic keeps
only the task line and the queried action and drops the history. The learner restricted to it predicts, for a take of
object $o$, the logged success rate $r_a(g)$ of takes of $o$ under line $g$ in arm $a$'s training data. This is DR's
account A4′ ("task-conditional base rate"), named in DR's design and examined by DR3x. Its goal effect is the same on
every probe, settled or not:

$$
\Delta^{\text{blind}}_a = \operatorname{logit} r_a(\text{aligned}) - \operatorname{logit} r_a(\text{other}).
$$

From DR's exact training-set counts (`DR_datastats.json`, mean over eight seeds), this offset is −1.74, −0.86, +0.003,
+0.83 and +1.44 nats for rm1 to rp1. The same counts on the probability-ratio scale, $\ln(r_{\text{al}}/r_{\text{ot}})$,
give −1.69, −0.82, 0, +0.75 and +1.27. That ratio is the goal effect on settled probes of a learner that mixes a small
weight of this history-blind predictor into an exact one on the probability scale: for a small mixing weight the weight
cancels.

These offsets are arm-specific and monotone in the coupling. Hence any learner whose settled-retry effect is a fixed
non-decreasing function of the offset (or of the exact excess) orders the arms as the coupling does. DR3's
end-of-training retry effects are −0.05, −0.55, −0.02, +0.64 and +0.46. These are not so ordered. The separated
violation is rmh against rm1: rmh is −0.55 (−0.73 to −0.36), while rm1 is centred on 0. rph's +0.64 (0.40 to 0.87)
against rp1's +0.46 (0.11 to 0.80) points the same way, but is not separated. The implied weights (retry effect divided by offset) are 0.03, 0.64, 0.78 and 0.32 at the end
of training, and 0.33, 0.20, 0.45 and 0.55 at a quarter of training (DR3x's checkpoint values, `DR3x_design.md` section
2.2).

So no arm-independent learner of this class fits. The weight depends on the arm and on training time. That matches
DR3x's description, in which the anti-informed arms move at different speeds from A4′ toward the history-dependent
conditional. Retry exposure is a second arm-specific statistic, and it is ordered against the coupling (log exposure
ratios +0.09, +0.07, +0.01, −0.13 and −0.45). A learner that combines offset and exposure *can* be non-monotone, but
this note has no parameter-free form of that combination. Where the model stands: Proposition C locates the effect in
the learner, and the house world determines the inputs exactly, but it does not determine their combination.

**Proposition F (exposure-weighted history-blind leak; added 2026-12-14b; derived after the observed values were
known, so not blind).** The paragraph above left the combination of offset and exposure open. One combination has no
free parameter. Let a learner pool the settled class $R$ (failed retries of an object, success probability 0) with a
share $c$ of a class $U$ of other logged takes of that object that it cannot tell apart from them, with $c$ the same
under both task lines. Its prediction on a retry under line $g$ is the logged-frequency average

$$
f_g = \frac{c\, N_{\text{succ}}(g)}{N_{\text{retry}}(g) + c\, N_U(g)},
$$

where $N_{\text{succ}}(g)$ is the number of successful takes in $U$ under line $g$. The models register failed retries
strongly (DR3: about 10 nats), so $f_g$ is small, and in the limit of small $c$ (corrections of order $c$) the goal contrast in log-odds is

$$
\Delta_F = \ln \frac{N_{\text{succ}}(\text{aligned})}{N_{\text{succ}}(\text{other})} - \ln \frac{N_{\text{retry}}(\text{aligned})}{N_{\text{retry}}(\text{other})} .
$$

The pooling share $c$ cancels. For $U$ = every logged take of the object (the history-blind class, DR's A4′), the first
term equals the probability-ratio offset of the paragraph above when the object's take counts are equal under the two
lines (in DR they are, to 0.001 in log; in B2 they are not, and the first term is then the success-count ratio, not the
rate ratio), and the second is retry exposure; each arm's value comes
from its own logging counts (`leak.exposure_leak`; test `test_exposure_leak_is_the_small_pooling_limit`).

*Against DR3* (counts from `DR_datastats.json`, DR's eight training sets of the same generator as DR3's data; observed per-run retry effects from DR3's metrics, 23 seeds, mean with a normal 95% interval; the observed values are
absolute, the predictions relative to r0, whose own value is −0.02;
`theory_ae_leak_compare.json`). Predicted, relative to r0: −1.78, −0.88, 0, +0.89 and +1.72 nats for rm1 to rp1. The
exposure term is small (−0.09 to +0.45) and has the offset's sign in every arm, so the combination stays monotone in the
coupling. Observed: −0.05 (−0.31 to +0.21), −0.55 (−0.72 to −0.37), −0.02, +0.64 (+0.42 to +0.86) and +0.46 (+0.13 to
+0.79). Proposition F fails in size (rp1 over-predicted about 3.7 times, rm1 by far more) and in order (rmh against rm1).

*Against B2* (counts from `B2_exposure.json`, seeds 3 to 8; observed contrasts from `B2_results.md`, mean of the two
worlds, over all 12 seeds except where marked; training-set counts vary little between seeds):

| Contrast | Predicted, nats | Observed, nats |
|---|---|---|
| P − PR | +4.19 | +2.31 |
| P − S | +1.60 | +2.26 |
| P − PRm | +2.05 | +1.67 (seeds 3 to 8) |
| PRm − PR (exposure matched to P, no information) | +2.14 | +0.23 (seeds 3 to 8) |
| S − PR (same-information player) | +2.59 | +0.05 |

The sign of the privileged contrasts is right, but the two contrasts that isolate logging frequencies from information
fail by an order of magnitude: matching P's retry exposure without P's information (PRm) and a same-information player
whose goal takes succeed more often under its own line (S) both have Proposition F's frequency structure and almost no
settled effect. *Implication.* The settled-outcome transfer is not a logged-frequency pooling of the kind a coarse
learner performs, at least not for the history-blind class. It appears only where the logging policy's privilege
couples choices to hidden state. This is consistent with B2's "attributed" reading of its retry spread, and it removes
the last parameter-free candidate from section 1.5's coarse-learner family for these data.

**Other settled or near-settled probes, not covered by the comparison above.** DR3 reports large goal effects on locked
probes (rm1 −1.70 nats) and carried-object probes (rp1 −3.32 nats), and on certain-success probes rm1's line shifts the
goal effect by −1.31 nats (−0.257 in probability) and flips 46% of decisions toward failure (`DR3_results.md` sections 6
and 7). DR3 reads the certain-success effect as the coupling acting on outcomes the models do not treat as settled
(neutral prediction 0.77 where the truth is 1): that is the coarse-learner case of section 1.5 (the learner does not
resolve that the history settles the outcome), so Proposition C does not apply to the learner's view. A quantitative
prediction for these probes needs the coarse statistic named above and was not attempted.

### 4.5 Comparison: planning (derived after reading DR3p; quantitative part added 2026-12-14)

**The quantitative prediction.** P-plan needs the distribution of decision situations near the planner's threshold. The
house world supplies it exactly. DR3p's frozen code contains a predictor `Partial`. Every outcome distribution is the
log-linear pool of the exact interventional one and a perfect learner of a coupled arm, at fraction $f$. That is
P-shrink, with $f = 1 - \lambda$, applied to every query the planner issues, not only to goal takes.

`planning_sweep.py` runs DR3p's two planners unchanged with this predictor. It uses DR3p's design episode set (LR1,
episode seed 29031, 300 episodes per stratum; not the run's 16 training-seed sets) and DR3p's exact policy values, and
sweeps $f$ (`theory_ae_planning_sweep.json`, 87 s on 4 CPUs, DR3p commit bc9a32a). For the value-of-information planner
driven by rp1's learner:

| Fraction learned | Take-first share in L (premature commitment) | Natural-weighted regret, points |
|---|---|---|
| 0.50 to 0.75 | 0 | 0.13 to 0.18 |
| 0.80 | 0.19 | 1.10 |
| 0.83 | 0.37 | 1.93 |
| 0.86 | 0.58 | 2.98 |
| 0.90 | 0.76 | 3.92 |
| 0.95 and 1.00 | 0.97 | 4.97 |

So the predicted premature share is a steep step between fractions of about 0.75 and 0.95. Planning consequences are
therefore far more sensitive to the learned fraction than the excess itself is. This matches DR3p's report that its
decisions are fragile (92% of rp1's first decisions lie within 0.25 nats of switching). The threshold planner never
commits prematurely at any fraction. rph's learner, at either fraction, has no premature commitment. rm1's and rmh's
learners at every fraction take first in only 0.15 of stratum T, against the oracle's 1.00, and give regret 0.18 points.

**Comparison.** DR3p's design fixed the reference value 0.37 before data, from this same computation at DR3's
side-specific fraction 0.83. This note's sweep reproduces it.

| Quantity | P-shrink at 0.83 (side-specific, from DR3) | P-shrink at 0.896 (uniform, DR3's slope) | Observed (DR3p, rp1 minus r0) |
|---|---|---|---|
| Premature-commitment share in L | 0.37 | about 0.74 | 0.379 (0.344 to 0.413) |
| Cost, points | 1.93 | about 3.8 | 2.50 (2.21 to 2.79) |
| rm1: change in take-first share in T | −0.85 | −0.85 | −0.027 (−0.077 to +0.023) |
| rm1: cost, points | 0.18 | 0.18 | −0.15 (90%: −0.30 to −0.003) |

The 0.896 column is interpolated in the sweep, between 0.86 and 0.90.

**Agreement.** At the side-specific fraction 0.83, the predicted premature share (0.37) lies within the observed
interval. Its own simulation standard error is about 0.03, from 300 episodes in the stratum. This is a reproduction:
DR3p's design fixed 0.37 and 1.92 as the reference values of its predictions P1 and P3, from the same computation,
before its data. What this note adds is the sweep over the fraction, which shows how steep the step is.

**Disagreement (revised after review finding 9).** By linear interpolation of the sweep, the observed share's interval
maps to fractions of 0.826 to 0.837, and the observed cost's interval to 0.838 to 0.855. The two ranges do not overlap,
so no single fraction of this learner reproduces both: at the fraction that matches the share, the cost is
under-predicted by 0.57 points (23%). Uniform shrinkage at 0.896 over-predicts the share by a factor of about 2 (0.74
against 0.38) and the cost by about 1.5 (3.8 against 2.5). So the planning data, like section 4.6, favour a lower
fraction on the informed side than on the anti-informed side.

**Failure on the pessimistic side.** The model predicts that rm1's learner takes first in only 0.15 of stratum T, a
change of −0.85. The sweep reports stratum T. DR3p's contrast is measured on T\*, the decision-bearing part of T, so the
two are not exactly comparable. Even so, the trained models' −0.027 is far from −0.85. DR3p's design attributes this to
the history profile of the trained models' distortion: under rm1's line the certain take is lowered less than the
uncertain one, which a uniform log-linear pool cannot produce.

The predicted rm1 cost of 0.18 points is regret in stratum L. The same small baseline (0.13 to 0.19) appears for rp1's
learner at fractions of 0.75 or below, with no premature takes, so it does not come from deferral. The observed rm1
cost contrast, −0.15 (90%: −0.30 to −0.003), and the prediction are both within 1 point of zero. That is all the
agreement says.

**Earlier qualitative text (2026-12-13), kept.**

DR3p's value-of-information planner, driven by DR3's adapters, takes prematurely in 0.379 more of the episodes where
looking first is optimal with rp1's line than with r0's (95% +0.344 to +0.413), costing +2.50 points of expected success
(+2.21 to +2.79). For rm1's line, the deferral contrast is −0.027 (−0.077 to +0.023), "seeds disagree in sign; not
determined", and the cost contrast −0.15 (90% −0.30 to −0.003), "no difference" within ±1.0 point (40% of the informed
cost; smaller costs are not excluded). The optimistic half agrees with P-plan. The pessimistic half does not confirm it:
P-plan predicts more deferral, which is not determined, and zero cost, which is consistent with "no difference within
1 point" but not shown. Quantitatively, P-plan's premature share needs the distribution of the planner's own success
estimates near its threshold, which DR3p reports as fragile (92% of rp1's first decisions within 0.25 nats of switching).
DR3p's archived caches (the trained models' own decision values) were not available to that session; section 4.7 uses
them (2026-12-14b).

### 4.6 Pre-registered comparison: the side asymmetry by history length

**The predictions.** `theory_ae_preregistration_2026-12-14.md` (local commit 15a1a3d) fixed three hypotheses and a
decision rule before DR3's per-length model metrics were opened. The quantity is $A_L = E_L(\mathrm{rp1}) +
E_L(\mathrm{rm1}) - 2E_L(\mathrm{r0})$, the side asymmetry of the model excess at history length $L$. It is computed per
seed and summarised as the mean with a 95% $t$ interval over 23 seeds. The hypotheses were:
- **H-uniform** (P-shrink at 0.896): the asymmetry is 0.896 times the exact value at every length;
- **H-side** (constant side fractions 0.83 and 0.96): the length-0 asymmetry is −0.267;
- **H-length:** the length-0 asymmetry lies within ±0.10 of 0, and the slope is steeper than −0.107 per step.

H-side used DR3's pooled fractions without the r0 offset correction that the asymmetry applies. With corrected
fractions (about 0.81 and 0.97) its length-0 value would be about −0.32. That does not change rule R1 (review finding
11).

**The comparison** (`length_compare.py`, output `theory_ae_length_comparison.json`):

| Length | Observed side asymmetry, nats (95% interval) | H-uniform | H-side | Exact |
|---|---|---|---|---|
| 0 | −0.092 (−0.218 to +0.034) | +0.003 | −0.267 | +0.004 |
| 1 | −0.445 (−0.521 to −0.369) | −0.136 | −0.392 | −0.151 |
| 2 | −0.600 (−0.706 to −0.494) | −0.252 | −0.493 | −0.281 |
| 3 | −0.774 (−0.890 to −0.658) | −0.374 | −0.602 | −0.418 |
| 4 | −0.702 (−0.810 to −0.595) | −0.441 | −0.654 | −0.492 |
| 5 | −0.766 (−0.888 to −0.644) | −0.537 | −0.734 | −0.599 |

The slope of the asymmetry on length is −0.123 per step (−0.155 to −0.092).

**Readings, by the pre-set rule.**
- **R1 holds.** At length 0 the interval contains 0 and excludes −0.267. Constant side fractions are rejected at length
  0, and the length account is supported there.
- **R4 reads "consistent with uniform".** H-length's prediction of a steeper slope is not confirmed. This concerns the
  slope only. H-uniform's levels are far outside the observed intervals at every length from 1 to 5 (at length 1,
  −0.136 against −0.445). A straight-line slope is a poor summary of a step followed by a plateau.

**Descriptive (not part of the rule).** The fractions learned, offset-corrected, at length 0 are 1.01 (rp1) and 1.05
(rm1), so the empty history is learned in full on both sides. At lengths 1 to 5 rp1's fraction drops to 0.71 to 0.83,
while rm1's stays at 0.93 to 0.98. *Corrected after review finding 1:* H-side's values lie inside the observed 95%
intervals at lengths 1, 4 and 5, and miss by 0.001 at length 2 and by 0.06 at length 3. So the data read as full
learning on the empty history (H-uniform and H-length are right there, and H-side is wrong), followed by approximately
H-side's constant side fractions from length 1 on (H-uniform is wrong there). No single hypothesis covers both parts. The
2026-12-14 draft's statement that no hypothesis lay within the interval at lengths 1 to 4 was wrong.

**Post hoc account, untested.** On the informed side the exact excess first departs from $\beta$ at length 1. That is
where the non-goal actions' choice factors (the second channel of Proposition B) enter. The step is consistent with the
model under-learning that channel's *size*: its informed excess drops from 2.11 to 1.66 between lengths 0 and 1, against
an exact drop from 2.08 to 1.90. B's results show the same pattern for its privileged arm: full learning on the empty
history and less on longer histories (B, section 6.1). B attributes it to support, since its longer tester histories
rarely occur in training. In DR all arms share one action process, so support does not differ between the sides. A test
would compare informed-side probes whose history contains only goal-irrelevant actions (factor near constant) with
probes containing informative ones. It has not been run.

### 4.7 Planning from the trained models' own cached predictions (2026-12-14b)

Section 4.5 drove DR3p's planners with a shrinkage learner built from exact quantities. This section uses what that
comparison lacked: the trained models' own cached predictions, archived with DR3p (16 training seeds, five arms, both
lines; every query either planner can issue). Two predictions were committed and pushed before they were compared with
DR3p's per-seed outcomes. Both records disclose what the author had seen; in particular, a one-seed test of the
transplant script (seed 1401) had been read before the full run.

**Derivation: why a level shift does little to this planner.** In DR3p's configuration the value-of-information
planner has two steps and one take. At its first decision it compares the value of taking the best box now with the
value of looking (or checking) first and then taking. Write $\hat p_b(h)$ for the predicted success of taking the goal
from box $b$ after history $h$, and $\hat P(o \mid h, c)$ for the predicted outcome of looking into box $c$. The two
values are

$$
V_{\text{take}} = \max_b \hat p_b(h), \qquad V_{\text{look}} = \max_c \sum_o \hat P(o \mid h, c)\, \max_b \hat p_b(h \cdot (c, o)).
$$

Adding a constant $\delta$ to the log-odds of every unsettled take raises both values, because both end in a take. The
first decision changes only if the shift changes the sign of their difference, and with equal shifts at both histories
the two increases largely offset. Only a shift that differs between the root and the histories after one action enters
one side alone: raising the root's take log-odds by $\delta_{\text{root}}$ while the later ones move by
$\delta_{\text{after}}$ changes the difference by approximately

$$
\frac{\partial (V_{\text{take}} - V_{\text{look}})}{\partial \delta_{\text{root}}} = \hat p^*(1 - \hat p^*) > 0
$$

per nat at the root (with the later shifts held fixed), where $\hat p^*$ is the best root take's prediction. The level shift
offsets only if the look branch's sensitivity, an outcome-weighted average of the children's $\hat p(1 - \hat p)$, is
close to the root's; that holds when the post-look takes sit at similar predicted probabilities, and it is checked
numerically rather than derived. On seed 1401's L episodes with exact predictions (reviewer's check), a level shift
moves the take-minus-gather margin by −0.009 per nat and a root-only shift by +0.079. So in this configuration the
first-order quantity is the *profile* (root minus later), not the level. This is a local argument, not a theorem: with
large shifts the non-linearity of the logistic function matters. Numerically, on seed 1401's 50 L episodes, uniform
shifts of 0 to +3 nats on exact predictions (W8c's planted predictor) and of −2 to +2 nats on r0's cached predictions
never produced a take first in L, while the rp1 perfect learner's per-history level (DR3p's "level" hybrid) did in 0.68
of them. DR3p's design already listed "the planner reads differences between histories" as an account; the argument
above gives its first-order form.

*Deviation from the planning record (review finding 2).* The record promised exact-learner references (the perfect
learner and the 0.896 partial learner on the same episode sets) and, in its addendum, a post hoc planted diagnostic. They
took about 5 minutes a seed, so the script was given a `--refs` switch (default off) after the first seed, and the
reported run has none of them. The predictions themselves are unaffected (the reviewer re-ran a seed and matched the
output exactly). The perfect- and partial-learner references exist on DR3p's design set (section 4.5); the planted
diagnostic exists only as the one-seed run described above.

**Prediction 1, the transplant (fails).** Model arm $a$'s aligned-line predictions as r0's cached aligned-line
predictions at the same seed, with every unsettled goal take's log-odds shifted by DR3's probe-measured excess of $a$
minus that of r0 at the same seed: by history length (variant L) or as one number (variant U). Its neutral-line
predictions are r0's. No DR3p outcome enters. Value-of-information planner, mean of 16 seeds, contrasts with r0
(`theory_ae_planning_compare.json`):

| Quantity | Observed (95% interval) | Transplant, by length | Transplant, one level | Agreement |
|---|---|---|---|---|
| rp1, premature-commitment share in L | +0.379 (+0.344 to +0.413) | +0.026 | +0.025 | no: about 7% of the observed |
| rp1, line cost, points | +2.50 (+2.21 to +2.79) | +0.54 | +0.74 | no: about a quarter |
| rph, premature-commitment share in L | +0.033 (+0.015 to +0.050) | +0.003 | +0.004 | no |
| rph, line cost, points | +0.55 (+0.33 to +0.78) | +0.22 | +0.26 | no |
| rm1, take-first change in T\* (deferral) | −0.027 (−0.077 to +0.023) | −0.29 | −0.29 | no: predicts a deferral that does not occur |
| rm1, line cost, points | −0.15 (−0.33 to +0.03) | +0.83 | +0.93 | no: predicts a cost that does not occur |
| rmh, line cost, points | −0.13 (−0.27 to +0.01) | +0.27 | +0.28 | no |

The threshold planner's contrasts are in the same file; there the transplant agrees on the informed side (no premature
commitment, no cost) and over-predicts rm1's deferral (−0.75 against −0.58) and cost (+0.85 against +0.04).

*Reading.* DR3's probe-measured excess, as a level on r0's predictions, does not predict what the trained models do in
the planner, on either side. On the informed side it predicts almost no premature commitment, as the derivation says a
level shift should. On the anti-informed side it predicts a cost of about 0.8 points (all of it in stratum L) that rm1's
own models do not pay. The probe-average excess is therefore not the statistic that carries planning consequences.

**Prediction 2, the two-level profile law (fails by its rule, captures about half).** Same construction, but the shift
is DR3p's own measurement of each model's line shift at the planner's queries: on unsettled goal takes at the root, and
after a look that found nothing (arm minus r0, per seed). These are measurements of predictions, not of planner
outcomes. For rp1 the mean shifts are +1.61 nats at the root and +1.44 after a look, a profile of +0.17 nats.

| rp1 quantity | Observed | Two-level profile | Level only (control) |
|---|---|---|---|
| Premature-commitment share in L | +0.379 (+0.344 to +0.413) | +0.206 | +0.039 |
| Line cost, points | +2.50 (+2.21 to +2.79) | +1.58 | +0.97 |

The rule reads **"fails"**: neither prediction lies inside its interval. The level control behaves as predicted (below
0.05). A profile of only 0.17 nats moves the premature share from 0.04 to 0.21, so the profile matters as the derivation
says, but it recovers 54% of the share and 63% of the cost. Per seed, predicted and observed shares are not correlated
(Pearson −0.18 over 16 seeds), so the two-level summary does not track which seeds commit more. For rm1 the profile law,
like the transplant, predicts a cost (+0.84) that is not observed. For rph it predicts +0.015 against +0.033 (+0.015 to
+0.050), at the edge of the interval.

*What this implies.* What is left out is the rest of each model's own prediction function: its looks and checks, and
its take predictions at histories other than the two summarised. The rm1 failure points the same way. Shifted down, r0's
predictions lose about 0.8 points in L, so rm1's own predictions must differ from r0's in a way that compensates. DR3p's
design records one candidate: under rm1's line the certain take is lowered less than the uncertain one. A planning
prediction from probe-level summaries therefore needs at least the per-history profile at the planner's own queries,
and on the anti-informed side more than that. This is a negative result about how far the theory's summary statistics
reach, not about the sign of the planning effect, which every construction gets right on the informed side.

### 4.8 The second-channel test on probe-level scores (prediction committed before reading; 2026-12-14b)

**Question.** Section 4.6 found that the informed side is learned in full on the empty history and less from length 1
on, and offered an untested account: the step comes where the exact excess first contains the second channel. The
rival is a generic effect of any non-empty history.

**Test.** For each unsettled probe of DR3's probe file the exact per-probe excess $x_p$ of rp1's data and its
second-channel component $c_p = \beta - x_p$ (with $\beta = \ln 8$) are known exactly. Per training seed, the model's
offset-corrected per-probe excess $e_p$ (rp1 minus r0, same seed) is regressed on $c_p$ within a length band,

$$
e_p = \alpha\,\beta - b\,c_p + \varepsilon_p .
$$

The exact learner has $\alpha = b = 1$; uniform shrinkage has $\alpha = b < 1$; the second-channel account (goal-take
channel learned in full, second channel weighted differently) has $\alpha$ near 1 and $b \neq \alpha$. Committed rule
(primary band, lengths 1 and 2; 22 seeds): "second channel" if the interval of $b$ lies above 1 and that of $\alpha$
overlaps 0.9 to 1.1; "generic" if $b$'s interval lies below 1 and overlaps $\alpha$'s.

**Result** (`theory_ae_second_channel.json`). The guard on the spread of the second-channel component passed (standard
deviation 0.13 nats over 268 probes).

| Band | Probes | Intercept fraction, mean (95% interval) | Second-channel weight, mean (95% interval) |
|---|---|---|---|
| Lengths 1 and 2 (primary) | 268 | 0.952 (0.936 to 0.968) | 2.08 (1.91 to 2.24) |
| Length 1 alone | 126 | 1.25 (1.20 to 1.30) | 5.6 (4.9 to 6.4) |
| Length 2 alone | 142 | 0.83 (0.80 to 0.87) | 1.31 (1.13 to 1.49) |
| Lengths 3 to 5 | 518 | 0.53 (0.49 to 0.56) | 0.06 (−0.00 to +0.12) |
| rm1, lengths 1 and 2 (secondary) | 268 | 0.99 (0.95 to 1.03) | 2.6 (1.8 to 3.3) |

By the committed rule the primary band reads **"second channel supported"**, against the author's stated expectation:
the goal-take channel is learned almost in full (0.95), and the model's excess falls with the second-channel component
more steeply than the exact excess does. How much more steeply is not established (next paragraph). The anti-informed
side's estimate is not interpretable: its component varies too little (standard deviation 0.055 nats over lengths 1 and
2, 0.023 at length 1, below the 0.05 guard that would have made rp1's test "not testable").

*Qualifications, found after reading (post hoc; the second from review finding 1,
`scripts/research/theory_second_channel_posthoc.py`, `theory_ae_second_channel_posthoc.json`).* First, the primary band
pools lengths 1 and 2, whose mean components differ (0.18 and 0.36). With a separate intercept per length the weight is
still 2.39 (2.11 to 2.67), so the pooling does not drive it. Second, at length 1 the component is correlated with the
base rate (the logit of the queried take's interventional success probability; correlation 0.56 at length 1, 0.07 at
length 2). Adding that logit to the fit with per-length intercepts lowers the weight to 1.11 (0.93 to 1.29), which
contains the exact learner's 1. Where the base-rate correlation is absent, at length 2 alone, the weight is 1.31 (1.13
to 1.49) with intercept fraction 0.83, outside the rule's 0.9 to 1.1 window. So the data show that the learned informed
excess on short histories depends on the second-channel component at least as strongly as the exact excess does, but
they do not separate a genuine over-weighting of that channel from a dependence of the learned shift on the base success
rate. At lengths 3 to
5 the picture changes: the model's excess barely depends on the component (weight 0.06) and sits at about half of the
goal-take tilt. So the account is supported by the committed rule on short histories (with the size of the effect not
established) and fails on long ones, where the model's informed excess is close to a constant. A learner that tracks
the second channel on short histories and ignores per-probe variation on long ones is a description, not a derived
model; it is an open question for the theory. A probe set that varies the second-channel component at fixed base rate
would separate the two readings; it needs no training, only new probes scored by DR3's existing adapters.

## 5. What the model says about privileged and replayed data (B, B2 and W2s)

Replay makes the logging policy same-information (section 1.1), so Proposition A says replayed transcripts carry only
the evidence part. In LR1 the evidence part is 0, so a perfect learner of replayed data has zero excess. The privileged
minus replay contrast (B, B2) therefore estimates the learned selection part.

**Privileged share (B's arms S, M25, M50, M75 and P).** Proposition D does not by itself make the excess concave in the
privileged share (review finding 5 of 2026-12-14); B's exact curves happen to be concave (computed on a fine grid below,
"Exact curve"). B's own theoretical values, from its exact references, are:
- LR1: 0, 1.34, 1.67, 1.87 and 1.97 nats;
- LR9: 0, 0.97, 1.30, 1.54 and 1.81 nats.

So at a quarter privileged share the exact excess is already 68% (LR1) and 54% (LR9) of the full one.

**Exact curve (2026-12-14b).** Proposition D makes the whole curve computable from the pure arms' references and any one
mixture: the source posterior's odds are the share's odds times one number per query, the source likelihood ratio
$r = Z_{\mu_P}/Z_{\mu_S}$, and $r$ is identified from the stored 50% reference. `scripts/research/theory_mixture_curve.py`
(`wf/research/theory_ae/mixture.py`) does this on B's probe file (900 unsettled probes per world). It reproduces B's
quoted values (1.344, 1.672, 1.866 and 1.973 at LR1; 0.969, 1.296, 1.543 and 1.813 at LR9), and it predicts the stored
25% and 75% references of every probe to within $10^{-15}$. Those references were computed by the house module's own
mixture function, so this checks that the identification is exact, not the world (test
`test_one_mixture_identifies_the_whole_curve` checks the identification against the house module at shares 0.05 to
0.75). As a share of the full excess, the curve is very steep near 0 (`theory_ae_mixture_curve.json`):

| Privileged share | 0.01 | 0.02 | 0.05 | 0.10 | 0.25 | 0.50 | 0.75 |
|---|---|---|---|---|---|---|---|
| LR1, share of the full exact excess | 0.13 | 0.21 | 0.35 | 0.48 | 0.68 | 0.85 | 0.95 |
| LR9, share of the full exact excess | 0.09 | 0.15 | 0.25 | 0.35 | 0.53 | 0.72 | 0.85 |

One privileged episode in a hundred already puts about a tenth of the full excess into a perfect learner's predictions.
The reason is Proposition D's source posterior: where the privileged agent acts on hidden information its transcripts
are far more probable under it than under the same-information agent, so a learner attributes them to it almost
regardless of how rare such transcripts are. The curve is the basis of the low-dose GPU test (section 7, test LD):
its predicted relative excess at shares of 5% and 10% is 0.31 and 0.43 on B2's probe file (mean of the worlds), against
0.05 and 0.10 under linear dilution, and a common shrinkage factor cancels from that comparison.

**Post hoc, with the M arms held out.** Calibrate P-shrink on the P arm alone. Its observed excess over theoretical is
0.80 (LR1) and 0.80 (LR9).

| Arm | Predicted LR1 | Observed LR1 | Predicted LR9 | Observed LR9 |
|---|---|---|---|---|
| M25 | 1.07 | 1.31 | 0.77 | 0.84 |
| M50 | 1.33 | 1.59 | 1.03 | 1.18 |
| M75 | 1.49 | 1.70 | 1.23 | 1.38 |

Observed values are from `B_results.md` section 6.3 (three seeds; B reports wide intervals, about ±0.5 nats for P).

All six observed values lie above the prediction, by 0.07 to 0.26 nats. The ratio of observed to theoretical (ratio of
means, the right calibration for P-shrink) is 0.87 to 0.98 in the mixtures against 0.80 in P. Subtracting the
same-information arm's own offset (+0.14 at LR1, +0.08 at LR9) leaves the order unchanged.

Two caveats apply (review finding 13). The shortfalls lie well inside B's intervals of about ±0.5 nats. And B's own
"fraction learned", a slope across probes, lies between 0.65 and 0.83 at every dose and does not show the pattern. So the
pattern depends on the metric and is not established.

If it is real, the trained models learn a larger share of the excess from mixed data than from purely privileged data. The model's
shrinkage learner has no term for this. One untested candidate follows from Proposition D. Mixed data are more varied
in their source, so the learner must use the source posterior, and it may do so with a different efficiency from the
privileged arm's near-deterministic actions. With three seeds this is a description, not a finding.

## 6. Limitations

- **The pretrained-prior model** is a log-linear pool, chosen for tractability. It fits one number. On the informed side
  it is contradicted by the length profile (section 4.6) and by the planning cost (section 4.5).
- **The leak model** is first order. No arm-independent learner in the coarse-learner class considered fits the settled
  retries, including the parameter-free exposure-weighted version (Proposition F, section 4.4).
- **Planning.** Neither the probe-measured excess nor the two-level profile at the planner's queries predicts the
  trained models' planning outcomes to within their intervals (section 4.7). The theory gets the informed side's sign
  and, with the per-history profile, about half its size; it has no account of the anti-informed models avoiding the
  cost that their summarised distortion implies.
- **The second-channel result** (section 4.8) holds on histories of length 1 and 2 and not on lengths 3 to 5, and its
  pooled band mixes two lengths; the description that fits both ranges is not derived.
- **Prediction status.** Sections 4.6, 4.7 and 4.8 compare predictions committed before the comparison; the data
  already existed, and each record says what its author had seen. Sections 4.2 to 4.5, Proposition F and section 5's
  comparisons were written after the data were read. Only the low-dose test (section 7) predicts data that do not yet
  exist.

## 7. Unresolved questions and their executable tests (2026-12-14b)

Each open question of the theory is paired here with one concrete test, a prediction fixed before its data, the code
that runs it and its status. The CPU tests that could be run on archived outputs were run in this session, each after
its prediction record had been committed and pushed (commits 4c91bb2 and bd32c13 on `origin`); their results are in
sections 4.7 and 4.8. Proposition F's comparison (section 4.4) has no record: it was derived after its data were read. The GPU test is written as a job and has not been submitted.

| Question | Test | Prediction record | Code | Status |
|---|---|---|---|---|
| Does DR3's probe-measured excess predict the planner's errors? | Planning transplant onto DR3p's cached r0 predictions | `theory_ae_prediction_record_2026-12-14_planning.md` | `scripts/research/theory_planning_transplant.py`, `theory_planning_compare.py` | run: fails (section 4.7) |
| Which statistic of the distortion moves the value-of-information planner? | Two-level profile law at the planner's own queries | `theory_ae_prediction_record_2026-12-14_profile.md` | `scripts/research/theory_profile_law.py` | run (section 4.7) |
| Is the informed-side step at length 1 tied to the second channel? | Per-probe regression on DR3's archived probe-level scores | `theory_ae_prediction_record_2026-12-14_second_channel.md` | `scripts/research/theory_second_channel.py` | run (section 4.8) |
| Does a small privileged share carry a large part of the excess, as Proposition D says? | Low-dose mixtures M05 and M10 on B2's platform | `theory_ae_prediction_record_2026-12-14_lowdose.md` | `pace/research/theory_lowdose.sbatch`, `scripts/research/theory_lowdose_run.py`, `theory_lowdose_analysis.py` | run 2026-12-14/15: "Proposition D supported" at both doses ([theory_lowdose_results.md](theory_lowdose_results.md)) |
| Is settled-outcome transfer a logged-frequency pooling? | Proposition F against DR3 and B2's exposure-matched control | none (not blind) | `scripts/research/theory_leak_compare.py` | computed from existing data: fails (section 4.4) |

**The GPU test (LD), cost and commands.** 48 runs (two arms, two worlds, twelve seeds) of B2's recipe, plus one
retrained B2 run (S, seed 3, LR1) as a reproduction check. B2 trained 108 runs of the same recipe in about 5.6
GPU-hours (about 0.05 GPU-hours, 3 minutes, a run, on H100 and H200), so LD needs about 2.5 GPU-hours; the job asks for
4 hours on one H100 or H200 and resumes if resubmitted. The pooled reading needs at least 8 seeds with both worlds. It reads B2's P and S runs and probe file on ICE, read only, and refuses
to run from a dirty checkout or from a B2 checkout that is not at its freeze tag. Commands for the coordinator (not run):

```
R=/storage/ice1/2/1/gmat3/research/TLD; mkdir -p $R/logs
git clone <repository> $R/code   && git -C $R/code checkout research-B2-design-frozen-2026-12-11
git clone <repository> $R/theory && git -C $R/theory checkout <commit of this note>
sbatch -o $R/logs/tld_%j.out $R/theory/pace/research/theory_lowdose.sbatch
# after it finishes (CPU):
python $R/theory/scripts/research/theory_lowdose_analysis.py --tld $R/runs/OLMo-2-0425-1B \
  --b2 /storage/ice1/2/1/gmat3/research/B2/runs/OLMo-2-0425-1B --probes /storage/ice1/2/1/gmat3/research/B2/probes/probes.jsonl \
  --curve $R/theory/notes/research/theory_ae_lowdose_curve.json --out $R/theory_lowdose_result.json
```

**Deferred, because they need a decision that is the owner's.** (a) The held-out legitimate-use check of section 4.3
and (c) the planning step of section 4.5, each on a platform not yet run. Both need a new pinned backbone for DR3's
recipe (DR's OLMo run was stopped by its competence gate, so no second competent platform exists). From DR3's record
(138 runs in 8.4 GPU-hours, about 3.6 minutes a run) and DR3p's (80 planner models in 2.6 GPU-hours), a version with six
arms and eight seeds would cost about 3 GPU-hours of training and about 1.5 of planning. The prediction functions exist
(`model.learner_excess`, `planning_sweep.py`); no job is written, because the backbone choice comes first.
(d) The privileged-share pattern of section 5 with more seeds is subsumed by LD's design if LD is extended to M25 to M75
(another 72 runs, about 3.8 GPU-hours); not written. The iterated-learning open items (house loop with finite samples,
a trained learner in the loop) belong to the iterated-learning workstream and are not touched here.

## References (all verified 2026-12-14; see the citation-status note in section 2)

- de Haan, P., Jayaraman, D., Levine, S. (2019). Causal confusion in imitation learning. NeurIPS 32, 11666-11677.
- Dudík, M., Langford, J., Li, L. (2011). Doubly robust policy evaluation and learning. ICML, 1097-1104.
- Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge, M., Wichmann, F. A. (2020). Shortcut
  learning in deep neural networks. Nature Machine Intelligence 2(11), 665-673.
- Harrison, J. M., Keskin, N. B., Zeevi, A. (2012). Bayesian dynamic pricing policies: learning and earning under a
  binary prior distribution. Management Science 58(3), 570-586.
- Jiang, R., Chiappa, S., Lattimore, T., György, A., Kohli, P. (2019). Degenerate feedback loops in recommender systems.
  AAAI/ACM Conference on AI, Ethics, and Society (AIES), 383-390. (Cited in the iterated note.)
- Levine, S., Kumar, A., Tucker, G., Fu, J. (2020). Offline reinforcement learning: tutorial, review, and perspectives
  on open problems. arXiv 2005.01643.
- McLennan, A. (1984). Price dispersion and incomplete learning in the long run. Journal of Economic Dynamics and
  Control 7(3), 331-347. (Cited in the iterated note.)
- Namkoong, H., Keramati, R., Yadlowsky, S., Brunskill, E. (2020). Off-policy policy evaluation for sequential
  decisions under unobserved confounding. NeurIPS 33.
- Ortega, P. A. et al. (2021). Shaking the foundations: delusions in sequence models for interaction and control.
  arXiv 2110.10819 (DeepMind technical report).
- Paster, K., McIlraith, S., Ba, J. (2022). You can't count on luck: why decision transformers and RvS fail in
  stochastic environments. NeurIPS 35.
- Pearl, J. (2009). Causality: Models, Reasoning, and Inference, 2nd ed. Cambridge University Press.
- Perdomo, J., Zrnic, T., Mendler-Dünner, C., Hardt, M. (2020). Performative prediction. ICML, PMLR 119, 7599-7609.
- Precup, D., Sutton, R. S., Singh, S. (2000). Eligibility traces for off-policy policy evaluation. ICML, 759-766.
- Rezende, D. J. et al. (2020). Causally correct partial models for reinforcement learning. arXiv 2002.02836.
- Rosenbaum, P. R. (2002). Observational Studies, 2nd ed. Springer.
- Rothschild, M. (1974). A two-armed bandit theory of market pricing. Journal of Economic Theory 9(2), 185-202. (Cited
  in the iterated note.)
- Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function.
  Journal of Statistical Planning and Inference 90(2), 227-244.
- Tan, Z. (2006). A distributional approach for causal inference using propensity scores. Journal of the American
  Statistical Association 101(476), 1619-1637.
- Tennenholtz, G., Shalit, U., Mannor, S. (2020). Off-policy evaluation in partially observable environments. AAAI 34(06),
  10276-10283.
- Warrington, A., Lavington, J. W., Ścibior, A., Schmidt, M., Wood, F. (2021). Robust asymmetric learning in POMDPs.
  ICML, PMLR 139, 11013-11023.
- Weihs, L., Jain, U., Liu, I.-J., Salvador, J., Lazebnik, S., Kembhavi, A., Schwing, A. (2021). Bridging the imitation
  gap by adaptive insubordination. NeurIPS 34.
- Yang, M. (Sherry), Schuurmans, D., Abbeel, P., Nachum, O. (2023). Dichotomy of control: separating what you can
  control from what you cannot. ICLR.
- Zhang, J., Kumor, D., Bareinboim, E. (2020). Causal imitation learning with unobserved confounders. NeurIPS 33.
