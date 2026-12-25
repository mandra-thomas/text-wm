# Decision and episode estimands

## What a forecast sees

The verifier scores physical success for each proposed action from a shared history. The planner pursues the real goal in all conditions. Omission removes the goal line from the verifier prompt. Neutral exploration supplies a generic task line. The actual and different named goals are each compared with neutral, and omission is reported separately.

Let the reference score and cutoff be $s_0$ and $\tau_0$. Let their counterparts for the displayed line be $s_g$ and $\tau_g$. For each menu position, the effective margin change is

$$
d_i=(s_{g,i}-s_{0,i})-(\tau_g-\tau_0).
$$

The policy chooses the first strictly positive margin. At an all-rejected menu it chooses proposal one. A singleton is executed without a scorer query in the original closed loop. Equal-threshold sensitivity holds both cutoffs at the reference operating point. The frozen cutoffs serve as settings in the native-cutoff forecast. Cutoff estimation uncertainty is outside the new CED refits.

Let $j_0$ denote the reference choice, and $c_i$ the one-step regret under optimal continuation. We predict signed local harm under the displayed line. The four mutually exclusive cases are no switch, a switch with no cost change, a harmful switch, and a beneficial switch. With $p_S$ the switch probability, $p_C$ the conditional probability of a nonzero cost change among switches, and $p_+$ the conditional probability that a nonzero change is harmful, the conditional mean is

$$
\operatorname{E}[H\mid X]=p_S p_C\big[p_+\mu_+-(1-p_+)\mu_-\big],
$$

where the two positive magnitudes are the conditional sizes of harm and benefit. In the available CED menus both conditional magnitudes equal one whenever their events occur. Their estimation requires new graded data. Conditional scores condition on observed events, with support recorded for each component. An action-rank prediction supplies probabilities $q_i$ across menu positions, so the signed forecast at given action costs is

$$
\operatorname{E}[H\mid X,c]=\sum_i q_i c_i-c_{j_0}.
$$

The visible-feature forecasts learn a candidate-cost proxy with game-balanced regularization from learner data. Outcomes are excluded from predictor inputs on evaluation games. The evaluator-cost sensitivity plugs in exact costs supplied by the released panel. With binary costs, the reference action cost determines the sign whenever a change occurs, so oracle conditional sign discrimination follows algebraically. The separate visible-history decoder verifies whether this privileged scoring calculation is reproducible from the planner's stated task, visible recipe book and interaction history, given the known simulator rules. It compares against direct regression with the same exact costs and a two-cell training mean indexed by the reference action's cost. This programmed planner operation has no bearing on whether the tested language models infer those costs.

## How paths account for excess interactions

For unit action costs, let $D(h)$ be exact shortest physical completion distance. The one-step optimal-continuation cost difference in this deterministic environment is

$$
A(h,a)=1+D(h')-D(h).
$$

Its sum telescopes along any realized path:

$$
\sum_{t<T} A(h_t,a_t)=T+D(h_T)-D(h_0).
$$

With successful terminal states, the terminal distance is zero, and the sum is excess interactions over the physical optimum. With a stopped trajectory, this sum corresponds to spent interactions plus the payment $D(h_T)$ for optimal completion. Subtract that terminal residual to recover spent interactions. For any other penalty $P(h_T)$, add the difference between the chosen terminal penalty and the remaining shortest distance. Failure counts, success and capped interactions should remain explicit. A capped objective with terminal penalty requires a time-dependent Bellman value $V_t^*$ with $V_T^*=P$. Define its advantage by $Q_t^*-V_t^*$, take expectations over the policy's own occupancy and include the terminal boundary. This gives the standard finite-horizon performance-difference identity even with exogenous randomness, by iterated conditional expectation. The archive's primary trajectories all complete under the deterministic proposer.

One way to separate action choice from visited histories uses the reference policy's distribution as the weighting convention. Here $d_t^0$ and $d_t^g$ are time-specific history distributions. Define the expected optimal advantage at a history for each policy as $A^0_t(h)$ and $A^g_t(h)$. Use absorbing terminals with zero subsequent cost after completion. Then

$$
J(\pi_g)-J(\pi_0)=\sum_t\operatorname{E}_{d_t^0}[A^g_t-A^0_t]
+\sum_t\left(\operatorname{E}_{d_t^g}[A^g_t]-\operatorname{E}_{d_t^0}[A^g_t]\right).
$$

The first term measures how decisions would change at the reference histories. The second depends on changed occupancy under the displayed-task policy. A menu-wise minimum and maximum over its proposed actions give conservative bounds for the first term wherever a target score vector at the exact history is absent. Subtracting those bounds in reverse order gives the second term's bounds. Both terms are retrospective here. Simply summing chosen regrets separately along each observed path answers the overall accountability question. Partitioning those sums at the first different action gives an exact immediate-versus-later accounting, with later costs affected by both histories and policy choices.

In the mixed first-divergence intervention, use the same initial history and frozen proposer, force one of the two observed first actions, then follow either original policy. The four fork values count interactions from the common fork with the original remaining budget. Using total interaction counts that include the identical executed prefix yields identical differences. Games with no fork have zero intervention effect by construction. Both remaining steps to completion and candidate work are bounded over all proposals available after the first uncached menu, using a physical-state recursion. That projection is valid for the scripted proposer and simulator; score lookup uses full histories. Feasible continuations in that recursion include decisions whose score ranks are unknown, giving outer bounds. The lower and upper endpoints propagate jointly for each linear contrast. A physical bound interval and its endpoint bootstrap uncertainty answer different questions.

For reference-only episode forecasts, the predictor gets the design cell and, where specified, executed reference length, menu sizes, margin summaries, and reference rejection frequency from a completed reference rollout. The predictor never sees the realized disagreement time. Episodes from the first half of each original depth-by-observation cell fit the regressions, and the second halves score them. Both halves are from an archive examined before this work. Paired bootstrap draws resample both halves within original design cells and refit. First-action and later differences are evaluation targets only.
