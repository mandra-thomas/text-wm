# Predicting and attributing the cost of objective-conditioned action choices

We tested whether a planner's decision rule and environmental costs can explain which objective-conditioned score changes matter. The analysis combined a released-data audit, exact fixed-menu counterfactuals, prediction using development scores and reference inputs, and pathwise replay of archived episodes. The new calculations are retrospective. They reuse 81 opened crafting games for fixed-menu analyses and archived DS-CL games for the interactive analyses. No reserved outcomes entered the analyses.

The strongest retrospective forecasts combined development score shifts with action costs reconstructed from visible recipes and action histories. The Qwen3.5-9B forecast with independent residuals reduced squared error against a zero-change forecast, while overestimating the mean penalty. Both models have binary local costs in this panel. This constrains how much the forecasts can establish about severity.

## Framework

Let $L_i^r(s)$ be a reference verifier score, and let $\tau_r$ be its cutoff. A candidate's decision margin is $m_i^r(s)=L_i^r(s)-\tau_r$. The objective perturbation is $\delta_i(s)=L_i^g(s)-L_i^r(s)$, and the cutoff perturbation is $\Delta\tau=\tau_g-\tau_r$. The objective margin is

$$
m_i^g(s)=m_i^r(s)+\delta_i(s)-\Delta\tau.
$$

The rule $a_c(s)=\pi(m^c(s),o(s))$ chooses an action under the ordered menu and fallback policy $o(s)$. The strict first-pass rule can change its choice even when every pair of scores keeps its rank. A threshold crossing can be irrelevant if some earlier candidate still passes, or it can change the chosen action without changing cost. With $Q^*(s,a)$ denoting the action's immediate cost plus optimal remaining cost, the signed local effect is $D(s)=Q^*(s,a_g(s))-Q^*(s,a_r(s))$. Positive values mean extra interactions.

If exact costs are supplied, or are computable from publicly visible game information, and $p_i(s)$ forecasts objective selection before its scores are known, then the forecast of signed cost is

$$
\widehat D(s)=\sum_i p_i(s)\big[Q^*(s,a_i)-Q^*(s,a_r(s))\big].
$$

With uncertain costs, the corresponding expectation uses the conditional expected cost difference given the predicted action. A product of choice probabilities and marginal cost estimates is an approximation whose validity depends on that conditional expectation.

## What the released fixed menus establish

The factorial replay independently swapped the scores and cutoff, holding actions, order and fallback fixed. It reproduced all ten published signed costs. It used 552 menus across 81 games, with equal game weights and original calibration cutoffs. Positive numbers below mean more interactions per 100 menus. Intervals are pointwise paired whole-game bootstrap intervals with the cutoffs held fixed.

| Model | Reference | Score only | Cutoff only | Interaction | Combined |
|---|---|---:|---:|---:|---:|
| Qwen3.5-9B | Neutral exploration | 3.92 | 7.80 | −6.60 | 5.12 [1.17, 9.07] |
| Qwen3.5-9B | Task omitted | 0.91 | 9.94 | −8.64 | 2.20 [−1.96, 6.12] |
| Gemma-4-31B-it | Neutral exploration | −0.46 | 0.00 | 0.00 | −0.46 [−1.72, 0.79] |
| Gemma-4-31B-it | Task omitted | −0.50 | 1.56 | −0.68 | 0.39 [−0.98, 1.79] |

For Qwen against neutral, infeasible inflation accounted for 26 harms and newly induced fallback for 19 harms. Moves from earlier feasible candidates to later accepted ones yielded 37 harms and 15 rescues. Other accepted-action switches yielded 36 rescues and one harm. This matters because a feasibility gain and a cost gain answer different questions. The analysis records signed contributions, equal-cost switches and same-action changes in whether rank one was accepted or reached by fallback. In Qwen's 525 crossings against neutral, 225 were individually pivotal for action at the reference endpoint and 158 changed cost under that single-bit intervention. Among 141 consequential endpoint switches, 15 required changing at least two crossed bits to reproduce the objective's cost. A separately calibrated cutoff can therefore amplify or offset score shifts in ways that cannot be inferred from crossing counts alone. The four-cell contrast identifies what changing specified policy inputs does on the same menu.

![Score, cutoff and interaction effects for each reference and model](factorial_figure.png)

The panels use separate horizontal scales. Each diamond marks the combined effect. See the [complete decomposition](factorial_metrics.json) and [independent checks](factorial_review.md).

## Predicting direction and aggregate cost

The [CED-Craft protocol](../ced_craft_2026-12-24/protocol.md) had 18 calibration games and 42 separate learner games. On its 81 previously examined evaluation games the learned multiclass action forecast was worse on action Brier loss than a replay of intact development score shifts. For Qwen3.5-9B it scored 0.627 versus 0.450 against neutral and 0.630 versus 0.457 against omission. For Gemma it scored 0.376 versus 0.091 against neutral and 0.374 versus 0.090 against omission. All scores are mean sums of squared errors across action probabilities.

An intact donor adds the five score changes from one development menu to the five reference scores, then reruns the selection rule. Averaging across donors gives a distribution over actions. The independent Gaussian forecast instead fits the expected score shift from development data and simulates residual shifts separately for each candidate. Both combine their action probabilities with costs reconstructed from the visible recipe and history. The learned rank model in the final column uses costs estimated from development menus. Direct ridge is a regularized linear prediction of signed cost change.

The table reports the mean squared error (MSE) of the predicted cost difference per menu, averaging first within each game. The zero baseline predicts that the selected action will have the same cost as the reference choice.

| Model | Reference | Zero | Development mean | Direct ridge | Intact shifts and public cost | Independent shifts and public cost | Learned rank and estimated cost |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | Neutral exploration | .25477 | .25215 | .24672 | .15004 | .13105 | .24945 |
| Qwen3.5-9B | Task omitted | .24277 | .24340 | .23383 | .15400 | .12846 | .23907 |
| Gemma-4-31B-it | Neutral exploration | .02501 | .02500 | .02305 | .02048 | .01748 | .02583 |
| Gemma-4-31B-it | Task omitted | .02165 | .02201 | .02240 | .01752 | .01412 | .02219 |

![Paired menu loss differences against a zero-change forecast](prediction_figure.png)

Negative values favor the model over predicting zero change. The two model panels use different scales. Intervals resample games in pairs with fits held fixed.

For the sum of signed menu effects per game, Qwen's independent public-cost forecast reduced MSE against zero by 0.93 [0.38, 1.56] against neutral and 0.66 [0.13, 1.24] against omission. Its gains against the intact public-cost donor at this game level were 0.23 [−0.04, 0.52] and 0.15 [−0.13, 0.47]. Gemma's corresponding gains against zero were 0.037 [−0.008, 0.088] and 0.040 [−0.008, 0.094]. All matched covariance-versus-independence intervals span zero across menu loss, game mean loss and game sum loss in both models and references. The older CED donor-geometry regression estimated signed cost directly from predictors that included donor features. Here the replay assigns an explicit cost to every candidate before averaging over predicted choices.

The four-fold, game-disjoint development screen found small Qwen improvements with learned estimated-cost methods over the best simple estimated-cost comparator. The learned rank forecast improved MSE by .00286 against neutral and .00472 against omission. In the opened evaluation population this method was worse in point estimate than direct ridge for both references. Its action distribution paired with exact cost also strongly lost to the replay baselines. Gemma supplied harms on only two learner games against each reference and rescues on only five or seven. The new learned predictors do not justify a fresh confirmatory superiority claim.

The releases contain 711 zero and 2,049 unit candidate regrets. Once exact reference cost is supplied here, the sign of any consequential change follows deterministically from that reference cost. Good oracle conditional sign classification supplies no evidence of learning graded severity. Qwen's independent public-cost model forecasts a positive average effect for both references, but overestimates magnitude. Gemma's small beneficial estimate against neutral is reproduced in direction by that model and the true mean interval spans zero. The learned direction, calibration, common cutoff and paired uncertainty diagnostics in the predictor metrics are exploratory. The fixed-menu game sum is the aggregate of logged opportunity costs and carries no interpretation as a native episode policy effect.

Resampling learner and evaluation games together, with calibration held fixed, did not establish a gain over direct ridge for the learned rank and estimated-cost forecast. All four model–reference sensitivity intervals crossed zero. For Qwen the approximate intervals for MSE relative to direct ridge were −0.0186 to 0.0113 against neutral and −0.0124 to 0.0092 against omission. The 200 resamples support a coarse fitting-uncertainty check.

See the [paired loss audit](aggregate_review.md) for the four model and reference comparisons, including how often the game sum was zero.

## Ordering and path costs

The fixed-menu prerequisite-first interaction for Qwen is 0.0447 interactions per menu against omission and 0.0744 against neutral. The omission interval includes zero when cutoff-fitting uncertainty is included. The separately executed order-only development control solves all 60 games optimally under prerequisite-first ordering, saving 11.22 interactions per game over goal-first. That control shows a large proposer effect even without a verifier. The archived scores leave the scored closed-loop ordering interaction compatible with either sign for each model and reference.

For each executed transition the local regret is $r_t=1+V^*(s_{t+1})-V^*(s_t)$. Summation yields $T+V^*(s_T)-V^*(s_0)$, and the charged budget in an early-stopped run additionally includes the unspent part of the cap. All selected 180-game structured-proposer panels completed. In Qwen3.5-9B versus omission, 372 extra failed goal fallback attempts and 246 extra failed intermediate fallback attempts were partially offset by 141 fewer accepted failed goal attempts, with five additional accepted failed intermediate attempts. This accounts for 482 excess interactions. Of these, 165 accrue at the first divergent action and 317 accrue on subsequent paths. The latter combines later verifier choices and changed visitation. The separate learned-proposer result failed its competence gate and remains not assessable.

The independent exact-history replay verified 9,360 trajectories. Where a mixed first-divergence continuation requires unavailable scores, it constrains possible outcomes by enumerating simulator-reachable actions. In Qwen3-8B versus omission, forcing the objective policy's first different action and then continuing under omission reduces mean capped cost by between 0.93 and 4.31 interactions on these 180 games. Against neutral the analogous range includes both signs. This is a conditional missing-outcome range on the sample, distinct from a confidence interval or an executed new intervention.

See the [episode and ordering analysis](order_trajectory.md) for the full breakdown of both references for Qwen3.5-9B, Qwen3-8B, Gemma-4-31B-it and Mistral-7B-v0.3. The [reproduction guide](README.md) lists the code, checksums and data requirements.
