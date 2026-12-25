# Why a log can teach the wrong prediction for an action

A predictive model trained on a log answers a conditional question about the people or agents who generated that log. A planner needs an answer about what happens if it chooses the action itself. The two questions agree when the choice tells the learner nothing more about the state that governs the reply and when the deployment history carries the same state information as the logging history. A task line can legitimately change the starting distribution. It can also change which hidden facts a privileged logger acts on. The following account separates those channels.

## 1. Define the targets on the same query

Let $G$ denote the task, $H_t$ the visible transcript before a choice, $Z_t$ a latent state sufficient for the reply and state transition, and $Y_t$ the queried reply. Use $B$ for the logging law and $T$ for the law that generated the planner's earlier transcript. Fix $h,a,g$ on the support of both targets. The intervention fixes the queried action while leaving the earlier deployment history in place.

$$
m(z;h,a,g)=P(Y_t=1mid z,h,operatorname{do}(A_t=a),g).
$$

Assume that the action has no hidden versions that change the outcome kernel, and that the conditional reply and transition kernels are shared between the logging and deployment laws after conditioning on the relevant state. A source with different dynamics must be included in that state or modeled separately. Then

$$
p_I=sum_z m(z;h,a,g)P_T(zmid h,g),qquad
p_O=sum_z m(z;h,a,g)P_B(zmid h,a,g).
$$

Let $ar b(z)=P_B(A_t=amid Z_t=z,H_t=h,G=g)$, after averaging over unobserved source information conditional on the state and history. Bayes' rule makes the observational state weights proportional to $ar b(z)P_B(zmid h,g)$. In particular, the difference has two additive terms in probability space.

$$
p_O-p_I=
rac{operatorname{Cov}_{B(Z_tmid h,g)}(m,ar b)}
{E_{B(Z_tmid h,g)}[ar b]}
+
sum_z m(z;h,a,g){P_B(zmid h,g)-P_T(zmid h,g)}.
$$

The first term measures what the queried choice reveals. The second measures what earlier choices and replies reveal under one history-generating policy versus the other. Either term may vanish accidentally by cancellation. A logger with the same information as the model makes the first term zero. If both policies use only the visible history, their action probabilities factor out of the latent-state posterior at a fixed history. In that case their different frequencies of visiting histories still matter for population-average evaluation and coverage.

For interior probabilities, define $Delta_j$ as the difference of log odds between tasks $g$ and $g'$ for target $j$. Define the statistical and learned excesses as follows.

$$
D^*=Delta_O-Delta_I,qquad D_	heta=Delta_	heta-Delta_I.
$$

The same definition permits informative, uninformative and misleading tasks, as well as actions insensitive to a legitimately informative task. For example, a task may change the prior probability that an object is present. If the same history has already shown the object carried and the action is a repeated take, the event remains impossible. A task comparison that uses a different logical history or denotes a different action is a different estimand. A goal swap must retain support under both prompts. Report the two goal lines relative to neutral for interpretation, as their direct contrast can mask opposing effects.

If every deployment-compatible latent state gives the same deterministic outcome, observational agreement additionally requires every logger-compatible state to give that outcome. This is automatic when the transcript logically settles the event under shared dynamics and a shared set of compatible initial states. It can fail if settlement came from restricted deployment support. Where the transcript settles the event and the logger supports the query, its statistical distortion in probability units is zero. Where the logger lacks support, its observational target is undefined. In neither case is a finite logit contrast from the ideal distribution an appropriate target.

$$
p_	heta-p_I=(p_O-p_I)+(p_	heta-p_O).
$$

On a settled failure, absolute probability error is $p_	heta$. The difference in two finite model log scores can be large while the difference in probability is small. A model trained to rank reply strings may also put probability on alternatives outside the two candidate replies. Treat normalized binary scores as event probabilities only under an appropriate measurement model and calibration check. Binary log loss and Brier score then provide interpretable comparisons. Avoid clipping the theoretical target to force finite log odds. If numerical clipping is essential for model scores, fix the scale, bound its effect, and distinguish the clipped diagnostic from the probability target.

## 2. Episode source and current action

Let $S$ be selected once per episode with $ho_s(g)=P_B(S=smid G=g)$. Selection independent of the task reduces this to a single source share. For a complete latent prefix $zeta$, the source-conditional history law contains its initial-state distribution, each logged action propensity and the reply-transition kernel. Integrate over $zeta$ to obtain $P_s(hmid g)$.

$$
P_B(S=smid h,g)=rac{ho_s(g)P_s(hmid g)}
{sum_u ho_u(g)P_u(hmid g)}.
$$

In the binary case, let $L_t=log[P_1(hmid g)/P_0(hmid g)]$. The pre-query source posterior is $sigma(operatorname{logit}ho_1(g)+L_t)$. Zero source likelihood gives the corresponding boundary value, provided total history mass is positive. For each source define the expected query propensity $ell_s$ and the propensity-weighted success $v_s$.

$$
ell_s=E_s[pi_s(amid Z_t,h,g)mid h,g],qquad
v_s=E_s[m(Z_t;h,a,g)pi_s(amid Z_t,h,g)mid h,g].
$$

The action updates the source weights in proportion to their products with $ell_s$. The observational success is

$$
p_O=rac{sum_s P_B(smid h,g)v_s}
{sum_s P_B(smid h,g)ell_s}.
$$

Thus a changed pre-action source posterior is one possible reason for a changed distortion. Another is a different source-specific latent posterior after the same amount of source evidence. The current action can change both the odds on source and the state distribution within a source. Even constant weights before or after the action do not make mixture probabilities linear in log-odds excess. The episode-mixture law averages products of policy factors, whereas a source selected afresh at each step generally gives a product of averaged factors. For the six-box policies, the fresh initial source is independent of layout so the two agree at empty history.

In the six-box simulator the initial layouts have finite support, the visible transcript determines which objects have been collected, the reply law is fixed conditional on state and action, the two players have a known exploration floor, and the privacy of the logger's information is specified. Enumeration recovers the training-distribution conditional under these conditions. A consistent learner with adequate capacity and coverage trained under a strictly proper loss can approach it. Agreement of a neural model with a contrast of two exact means does not establish consistency, latent source representation, or calibration by history. The matched-panel test targets that gap.

## 3. What weighting identifies

For a full path through the queried reply, suppose the target and logging laws share the transition and reply kernels and have a common latent-state representation. Positivity requires the full logging path to have positive mass whenever the target has positive mass. In particular an action never taken for a relevant source and state cannot be restored by reweighting that source. If the target is defined with a source label but does not use it for decisions, choose a target distribution over that label as part of the joint law.

$$
W_t =
rac{P_T(G,S,Z_0)}{P_B(G,S,Z_0)}
prod_{k=0}^t
rac{pi_T(A_kmid H_k,G)}
{pi_B(A_kmid Z_k,H_k,G,S)}.
$$

If the logger has additional private observations with independent noise, include them and their kernel in the full path or condition directly on a state sufficient for the actual action propensity. Unchanged transition and reply factors cancel. Initial and source factors cancel only when the joint initial law is shared. A conditional comparison at fixed task can use the conditional version of that ratio. If there is an action-dependent truncation, sampling or retention step, it also enters the path law. Under these conditions, weighting the population risk by $W_t$ recovers the risk under the target policy. A deterministic query intervention can be represented by a target action distribution concentrated on that query, if positivity holds there.

Current-action-only weights cancel the queried choice but preserve the logger's history and its latent state posterior. They suffice when the history posterior already agrees with deployment for the outcome of interest. Marginal visible-history weights are constant within a fixed transcript and choice. They can change the weighting of training examples, but cannot change their conditional label law for an unrestricted population predictor. Source labels alone do not repair within-source hidden confounding. A genuinely same-information source with support on the target can identify its own conditional if it has compatible dynamics, initial law and history posterior. A randomized query reveals the outcome under intervention on histories as collected. Earlier policy selection can still matter when transporting that result to deployment histories.

For realized weights, the usual importance-sampling diagnostic is

$$
N_{mathrm{eff}}=rac{(sum_i W_i)^2}{sum_i W_i^2}.
$$

This summarizes weight concentration. It is not an effective number of independent training seeds or a complete measure of gradient noise. Measure it by history length and outcome type alongside clipped mass, tails and raw coverage. Clipping changes the induced law. Dividing by a fixed normalizer rescales population risk without changing the minimizer. Dividing each realized minibatch by its random weight sum makes a ratio estimator whose expected objective can differ from normalized population risk, particularly with small or heterogeneous batches. A useful finite-model experiment holds source examples, updates and optimizer schedule fixed while changing normalization, then compares clean subsamples with comparable stepwise coverage and effective sample size. This distinguishes consequences of the target law from optimization and information loss.

## 4. An observational nonidentification result

Fix the history and task. In a causal-action world, the action is a fair coin and the event probabilities are 0.26 and 0.74 for the two actions. In a confounded world, a fair hidden coin controls both choice and outcome. Conditional on the hidden coin, the probability of choosing action one is 0.1 or 0.9, the outcome probabilities are 0.2 or 0.8, and choice and outcome are otherwise independent. Both worlds assign the same four strictly positive probabilities to the observable action-outcome pairs. Their interventional probabilities differ. In the confounded world an intervention leaves the hidden coin fair and success is 0.5 under either action. Therefore the observable joint law alone cannot identify even the sign of the causal action contrast in general. The result can be placed at any compatible history. It remains true if a source tag that conveys no information about the hidden coin is supplied in both worlds.

Known relevant hidden propensities can identify the full weighted law when they are available per realized path. Visible propensities or a marginal summary are insufficient in this example. Randomized actions under a same-information target can identify the desired conditional within their coverage. Targeting the collection of such data trades coverage for information: the benefit depends on where the logger differs from the target, where the current model is uncertain and where evaluation puts weight. These quantities need not align.

## 5. Selectivity and decisions are separate tests

On a calibrated, interior probability panel, regress model task response on the exact interventional task contrast and the exact extra observational contrast. The coefficients describe retention of warranted and unwarranted response, conditional on the chosen evaluation distribution.

$$
Delta_{	heta,i}=alphaDelta_{I,i}+eta D_i^*+r_i.
$$

Keep exact task effects varying in sign and size within each action type. Include a balanced subset where either component is zero, and examples where both are present. Report singular values of the scaled design, its condition number, and paired uncertainty over training seeds. A useful within-category comparison residualizes both predictors against action-type indicators, and evaluates model correction against global and within-action shrinkage trained on a separate development panel. Adequate design variation is required for a meaningful coefficient; no regression can identify two separate effects when the two columns are proportional. Settled outcomes use absolute probability errors and their neutral movements separately. Evaluate generalization on unseen histories and action categories, and require retention within a prospectively justified equivalence margin, improved proper score, preserved neutral competence, and reduced excess together. The existing categorical test cannot substitute for this joint claim.

For a fixed evaluation distribution over queries, expected excess log loss under an exact event law is expected Bernoulli Kullback–Leibler divergence to the model. Use the same evaluation distribution to compare logged and interventional targets. In the population, an ideal predictor for either conditional has zero excess risk under that conditional. If the conditionals differ on positive mass, its excess risk under the other conditional is strictly positive. This predicts a crossover in prediction risk when training shifts toward the interventional law, subject to finite-model approximation. TG already supplies a descriptive crossover. A planner needs correct action values at the histories it visits. For a fixed menu with exact values, a changed forecast affects regret only when it changes choice, and regret is determined by the true margin. Multistep assessment also needs the policy-induced distribution of menus and exposure to informative actions. Use exact and learned planners, frozen thresholds, controlled prediction replacement at matched menus, and absolute regret under both task and neutral. A smaller task-minus-neutral penalty can occur when the neutral planner worsens.
