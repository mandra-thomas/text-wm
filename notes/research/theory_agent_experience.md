# Learning world models from agent experience: a formal model, its classical parts, and its quantitative predictions

**In short.** A model trained on an agent's transcripts learns what happens *when that agent* chooses an action. If the
agent knew hidden facts, its choices carry those facts. The model then predicts too much success (or too little) for
anyone else who takes the same action without that knowledge. This note writes that down exactly and says which parts
are textbook causal inference. It then checks what the theory predicts against experiments in a small simulated house.

It gets the direction of the error right everywhere, and the planning consequence of the informed side approximately.
It does not predict how much of the error a trained model learns, nor what happens on outcomes the history has already
settled. One prediction was fixed before its data were read. It was partly informed by numbers already known, and its
main rule held.

**Status (2026-12-14).** Completed in a second session. Version history:
- **2026-12-13.** First draft (sections 1 to 4.4), reviewed once (`review_theory_agent_experience_2026-12-13.md`).
- **2026-12-14.** This version added Propositions D and E, the arm-specific leak (section 4.4), the quantitative
  planning comparison (4.5), one comparison written before reading (4.6) and the privileged-share comparison (5). It was
  reviewed once more; the review and the responses are in `review_theory_agent_experience_2026-12-14.md`.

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
$\exp|\gamma(\alpha)|$ in Proposition E. Proposition E says the dilution lowers the effective odds ratio. Rosenbaum
(2002) is cited from memory.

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

**Citation status.** The following were checked by web search on 2026-12-14 (title, authors, venue or arXiv number):
- Ortega et al. (arXiv 2110.10819);
- Rezende et al. (arXiv 2002.02836);
- the four privileged-expert works above;
- Harrison, Keskin and Zeevi (2012);
- Rothschild (1974) and McLennan (1984), cited in the iterated note.

Every other work named here is cited from memory. Its title and venue are believed correct but were not re-checked in
this session: Levine et al. 2020, Pearl 2009, Zhang et al. 2020, de Haan et al. 2019, Precup et al. 2000, Dudík et al.
2011, Tennenholtz et al. 2020, Namkoong et al. 2020, Shimodaira 2000, Geirhos et al. 2020 and Perdomo et al. 2020.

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
DR3p's archived caches (the trained models' own decision values) are not on any branch. The comparison above therefore
uses the shrinkage learner, not the trained models' predictions.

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

## 5. What the model says about privileged and replayed data (B, B2 and W2s)

Replay makes the logging policy same-information (section 1.1), so Proposition A says replayed transcripts carry only
the evidence part. In LR1 the evidence part is 0, so a perfect learner of replayed data has zero excess. The privileged
minus replay contrast (B, B2) therefore estimates the learned selection part.

**Privileged share (B's arms S, M25, M50, M75 and P).** By Proposition D the exact excess is concave in the privileged
share. B's own theoretical values, from its exact references, are:
- LR1: 0, 1.34, 1.67, 1.87 and 1.97 nats;
- LR9: 0, 0.97, 1.30, 1.54 and 1.81 nats.

So at a quarter privileged share the exact excess is already 68% (LR1) and 54% (LR9) of the full one.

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
- **The leak model** is first order. Its arm-specific weights are not determined by the data statistics of any
  arm-independent learner in the class considered (section 4.4).
- **The planning comparison** uses the shrinkage learner on DR3p's design set, not the trained models' cached decision
  values.
- **Only section 4.6 was written before reading** the data it is compared with. Those data already existed, and the
  prediction was partly informed by a known per-arm summary of them (see the status block).

## 7. Candidate blind tests

Each of these can be computed before any result exists, and would test the model rather than describe data.

- **(a)** The held-out-arm check of section 4.3, on a platform not yet run. A shrinkage weight fitted on the
  coupling arms predicts the LR9 fraction.
- **(b)** The second-channel account of the step in section 4.6. For informed-side probes of length 1 to 2, the
  shortfall should be larger where the history's non-goal actions carry more information about the goal take, that is,
  where the exact excess departs further from the goal-take tilt beta. This is computable from the probe file and existing metrics, but
  only if a probe-level model output is available. The committed metrics are per arm and per length.
- **(c)** The planning step of section 4.5 on a new platform. If its informed-side fraction (measured on probes) lies
  below about 0.75, the value-of-information planner should show no premature commitment. Above about 0.9 the share
  should exceed 0.7.
- **(d)** The privileged-share pattern of section 5 with more seeds. Mixtures should learn a larger fraction of their
  exact excess than the fully privileged arm.

## References (see the citation-status note in section 2)

- de Haan, P., Jayaraman, D., Levine, S. (2019). Causal confusion in imitation learning. NeurIPS.
- Dudík, M., Langford, J., Li, L. (2011). Doubly robust policy evaluation and learning. ICML.
- Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence.
- Harrison, J. M., Keskin, N. B., Zeevi, A. (2012). Bayesian dynamic pricing policies: learning and earning under a
  binary prior distribution. Management Science 58(3), 570-586. (verified)
- Levine, S., Kumar, A., Tucker, G., Fu, J. (2020). Offline reinforcement learning: tutorial, review, and perspectives
  on open problems. arXiv.
- Namkoong, H., Keramati, R., Yadlowsky, S., Brunskill, E. (2020). Off-policy policy evaluation for sequential
  decisions under unobserved confounding. NeurIPS.
- Ortega, P. A. et al. (2021). Shaking the foundations: delusions in sequence models for interaction and control.
  arXiv 2110.10819. (verified)
- Paster, K., McIlraith, S., Ba, J. (2022). You can't count on luck: why decision transformers and RvS fail in
  stochastic environments. NeurIPS. (verified)
- Pearl, J. (2009). Causality, 2nd ed. Cambridge University Press.
- Perdomo, J., Zrnic, T., Mendler-Dünner, C., Hardt, M. (2020). Performative prediction. ICML.
- Precup, D., Sutton, R. S., Singh, S. (2000). Eligibility traces for off-policy policy evaluation. ICML.
- Rezende, D. J. et al. (2020). Causally correct partial models for reinforcement learning. arXiv 2002.02836.
  (verified)
- Shimodaira, H. (2000). Improving predictive inference under covariate shift by weighting the log-likelihood function.
  Journal of Statistical Planning and Inference.
- Tennenholtz, G., Shalit, U., Mannor, S. (2020). Off-policy evaluation in partially observable environments. AAAI.
- Warrington, A., Lavington, J. W., Ścibior, A., Schmidt, M., Wood, F. (2021). Robust asymmetric learning in POMDPs.
  ICML (PMLR 139). (verified)
- Weihs, L. et al. (2021). Bridging the imitation gap by adaptive insubordination. NeurIPS. (verified)
- Yang, M. (Sherry), Schuurmans, D., Abbeel, P., Nachum, O. (2023). Dichotomy of control: separating what you can
  control from what you cannot. ICLR. (verified)
- Zhang, J., Kumor, D., Bareinboim, E. (2020). Causal imitation learning with unobserved confounders. NeurIPS.
