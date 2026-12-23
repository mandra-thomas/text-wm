# Which training effects does the episode theory predict?

A training history can give clues about who produced it. In the six-box house, a player who knows the hidden layout may try to take a named object precisely when taking it will work. A player who sees only what the tester sees has less information. If training mixes their episodes, the model may learn to treat the player's choice as evidence. A tester who deliberately chooses the action cannot count on that same evidence.

The **episode forecast** assumes that one player generates the entire episode. As actions accumulate, their pattern can change how likely each player is to be the source. A **step forecast** instead mixes the players afresh at every action. Both were computed before this audit. The new question is how much the episode forecast gains by distinguishing individual histories of the same length.

**On these fixed probes, the episode forecast beats both the step forecast and a forecast of no change. Its advantage over a forecast using only history length remains unresolved in both worlds.** That last comparison matters because a model can get the decline with history length roughly right and still miss which histories change most. The unrestricted claim about predicting individual histories needs stronger evidence.

## What changed in training

All runs used OLMo-2-0425-1B. In the mixture, a player with privileged information generated 10% of episodes. The comparison training set used only the player with the tester's information. Both players chose randomly on 20% of steps in the earlier study and 50% in the later one. The **exploration rate** changed for both players. The privileged share stayed fixed. At each rate the analysis subtracts the same-information training result from the mixture result. It then subtracts the increment at 50% exploration from the increment at 20%. A positive interaction means the training increment was larger under less exploration.

Each probe asks what would happen if the tester tried to take an object. The task names that object, names the other object, or names neither. The outcome score is the log likelihood of the success reply minus that of the failure reply, in nats. For each task contrast we subtract the difference in exact environmental log odds under the tester's intervention. This leaves **excess task response**. For example, in the informative world under the 20% mixture the named-minus-other score difference averaged 1.1141 nats. The excess was 0.6383. Calling the whole movement inappropriate would count 0.4758 nats of warranted response as distortion.

Write $X$ for the named-minus-other excess, $M$ for mixture training and $S$ for same-information training. The quantity forecast on each probe and seed is

$$
Y=(X_{M,20}-X_{S,20})-(X_{M,50}-X_{S,50}).
$$

The exact environmental contrast is the same in all four arms of a matched probe, so it cancels in this interaction. It remains essential for interpreting individual arms and for taking absolute values before subtraction. The episode and step forecasts concern the direct named-minus-other contrast. Neither simulator supplies a separate neutral forecast.

The two worlds differ in what the task tells the tester about the layout. In the first, called LR1, it carries no information. In the second, LR9, it is informative. Each contributes 900 previously analyzed uncertain probes, equally weighted by ID, with 300 in each of three bands of exact success probability under the named task. Repeated history and query pairs retain their original weights. There are 748 distinct pairs in the first world and 738 in the second. These quotas describe a fixed test panel. They do not estimate how often a deployed player encounters each history.

## Three competing explanations of the forecast gain

The step forecast tests whether the episode model beats a particular rival account of how players mix. Zero predicts no additive interaction. It does not test equality of ratios. The length control takes the mean **episode forecast** at each history length within each world and assigns it to every probe of that length. It retains the theory's predictions about length while discarding finer differences. None of these forecasts was fitted or rescaled using the model responses.

For a control forecast $C$ and the episode forecast $F$, the gain is

$$
G_C=E\left[(Y-C)^2-(Y-F)^2\right].
$$

Positive values favor the episode forecast. The table gives gains in squared nats with simultaneous 95% Bonferroni intervals. Decisions use two-sided paired Student tests with Holm adjustment over all nine comparisons. Each of the twelve training seeds supplies one gain per comparison. The equal-world analysis averages the two worlds **within** seed.

| Task information | Against step | Against zero | Against length |
|---|---:|---:|---:|
| Uninformative | 0.4233 [0.3313, 0.5152] | 0.2042 [0.0449, 0.3636] | −0.0232 [−0.1000, 0.0537] |
| Informative | 0.5859 [0.4819, 0.6899] | 0.1882 [0.1283, 0.2481] | −0.0029 [−0.0509, 0.0450] |
| Equal weight per world | 0.5046 [0.4518, 0.5574] | 0.1962 [0.1014, 0.2911] | −0.0130 [−0.0614, 0.0353] |

All six advantages over step or zero survive adjustment. All twelve seeds favor the episode forecast over step in each world. The three comparisons with length have adjusted $p=0.9682$. Their negative point estimates establish neither a loss nor equivalence. Neither the pooled requirement to beat all three controls nor the stronger requirement across worlds is met.

The [forecast figure](PB_analysis/forecast.png) shows the per-probe seed means, intervals for the comparisons and component errors. Points can coincide and the two worlds use different axis ranges. The [complete report](PB_analysis/report.md) gives counts, individual seed gains, omissions and both losses.

## Where the apparent success comes from

**Empty histories explain most of the advantage over zero.** They make up 115 of 900 probes in the uninformative world and 104 of 900 in the informative world. At this point the two simulators agree and the length control matches them to rounding. There is no earlier behavior from which to infer the player. Yet the mean observed interaction is already 1.2014 and 1.2676 nats, respectively. On just the nonempty histories the gains over zero fall to 0.0233 and 0.0051 squared nats. The gains over step remain 0.4853 and 0.6624. Thus the two favorable comparisons answer different questions.

At length one, the episode forecast improves on the length control by 0.2193 and 0.1616 squared nats. At lengths three through five, it loses in point estimates to both length and zero in each world. These are descriptive slices of the original panel with no additional tests. Removing one seed or one length never reverses the sign of a full-panel win. Several omissions do reverse the comparison with length.

**Within a length, positive covariance can coexist with worse squared error.** Let $H$ be the length forecast and $D=F-H$ the extra variation the episode forecast predicts. Expanding the two squared losses gives

$$
G_H=2E[(Y-H)D]-E[D^2].
$$

The first term rewards covariance with the observed pattern. The second charges for the size of the predicted departures. In the uninformative world the reward is 0.1660 and the cost 0.1892 squared nats. In the informative world they are 0.1220 and 0.1250. A positive association therefore coexists with no established improvement in squared loss. An intermediate forecast averages the episode predictions within each combination of length and evidence band. This retains more detail than length alone and improves slightly on it in point estimates in both worlds. The episode forecast trails this intermediate control by 0.0346 and 0.0141 squared nats. Changing to absolute error instead favors the episode forecast over length by 0.0371 and 0.0145 nats, but omitting length one reverses both signs. These checks do not support a stable advantage across losses.

## Attenuation, redistribution and cancellation

Most of the mean interaction comes from the line naming the queried object. In the uninformative world, the named-versus-neutral interaction is 0.3029 nats and the other-versus-neutral interaction is −0.0145. Their difference is 0.3174, compared with episode and step forecasts of 0.4080 and 0.6731. In the informative world the neutral contrasts are 0.2403 and 0.0045. Their difference is 0.2358, compared with forecasts of 0.2630 and 0.6933. The close informative-world average partly reflects subtraction of two errors. The episode forecast overpredicts the training increment at 20% by 0.1077 nats and at 50% by 0.0805, leaving an interaction error of only 0.0272.

Two different absolute quantities distinguish attenuation from cancellation. First, for each exploration rate, compute the change in **how far each arm departs from justified task use**, averaging the mixture's absolute excess minus that of same-information training. The table gives the direct named-minus-other result in nats. Intervals are descriptive paired 95% seed intervals for the difference between rates.

| Task information | Increase at 20% | Increase at 50% | First increase less second |
|---|---:|---:|---:|
| Uninformative | 0.7096 | 0.3869 | 0.3227 [0.2569, 0.3884] |
| Informative | 0.4717 | 0.2336 | 0.2381 [0.1967, 0.2795] |

The magnitude increase is smaller with more exploration and remains positive on average. The difference between rates is 0.2972 and 0.2492 nats for named versus neutral, and 0.0010 and −0.0217 for other versus neutral. Absolute values prevent reconstructing the direct result by subtracting these summaries. Even a near-zero net change can hide redistribution. In the informative world at 20% exploration the other-versus-neutral absolute excess increases by 0.0675 nats and decreases by 0.0675 in gross contributions averaged over all probes and seeds. The net is about −0.00002.

Second, the mean **absolute interaction** averages $|Y|$ directly. It is 0.4541 and 0.4681 nats, respectively. Compared with the signed means, opposing movements cancel 30.1% and 49.6% of this magnitude. On informative-world nonempty histories the signed mean is 0.1010 against 0.3637 absolute movement, or 72.2% cancellation. Averaging over seeds per probe first reduces full-panel cancellation to 8.0% and 21.4%. Run-level cancellation includes training variability, and twelve seeds still leave uncertainty in the mean pattern. A stable latent split into opposite types of history has yet to be demonstrated.

## Scope of the revision

The evidence favors the episode forecast over the particular step forecast on this logged training contrast. A claim that the model infers the player from specific observed actions requires a comparison that isolates that prediction. A useful independent test would hold history length and warranted evidence fixed while varying source-diagnostic actions, with forecasts frozen before observing responses. These results cannot identify an internal source representation, establish event calibration or explain a planner's actions on unrelated episodes.

This is a retrospective CPU analysis of two completed studies. The [protocol](plans/PB_PLAN.md) fixes the inputs, forecasts, losses and tests. The analysis admitted all 96 selected score files and 259,200 scores, reproducing 56 historical observed levels and 12 simulator means. The previously published competence gate passed. The intervals condition on the fixed probes and assume approximately normal independent seed gains. Numerical agreement cannot bound shared low-precision error. The simulator stored predictions to ten decimal places, and whether its original probability clipping bound any prediction remains unknown. The [metrics](PB_analysis/metrics.json) and [independent review](reviews/PB_RESULTS_REVIEW.md) document reconstruction and its limits.
