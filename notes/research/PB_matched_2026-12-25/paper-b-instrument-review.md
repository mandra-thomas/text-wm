# Independent review of the Paper B computation

I reviewed the model-free development version of `panel.py`, `DESIGN.md` and `programmed.py` against the six-box environment. The panel checked here has SHA-256 `bf2b3b2e4c57ee8e11c56a6044ba590b9adca35ff9b1fec7988dc9195e34282f`. The arithmetic supports a matched prediction instrument. A claim about which computation a trained model uses requires a stronger comparison. No checkpoint replies were opened.

## Identification and the main design issue

There are 240 six-permutation groups and 1,440 records including both exploration rates and worlds. Within each group, the interventional target and terminal knowledge are held fixed. I separately centered the named-minus-neutral forecast and each rival within each group. Fixed pre-action share, fixed post-action share, pure-source scaling and the box-blind comparator all reduce to zero to within 4 trillionths of a nat. They make the same prediction as a group mean or any fixed length-and-evidence forecast. Stepwise mixing and using the source posterior from history in place of the post-query posterior give distinct predictions. A win against the collapsed set contributes one contrast. In particular, the panel cannot distinguish the collapsed rivals from each other. Comparing uncentered levels is a separate estimand.

The episode forecast for the other line relative to neutral has zero within-group range to numerical precision across every family, even when source likelihood varies. The design's requirement of an advantage on each line would therefore be unattainable with these rows. Treat that line as a negative control, or add a discriminating family. Both worlds give the same centered named forecast to within 3 quadrillionths of a nat. The family with both objects seen accounts for 99.57% and 99.84% of total squared centered named forecasts at 20% and 50% exploration, respectively. The twelve box/object renderings largely repeat the same numerical opportunity.

A rival needs only two visibly available features in each exploration condition. Count the distinct boxes looked into by the end of the history. Count them again at the first sighting of the queried object, assigning a separate value if never sighted. There are just six resulting cells. The greatest within-cell range in centered exact predictions is below 7 quadrillionths of a nat. Thus a six-cell fitted lookup has the capacity to mimic the entire theoretical pattern without modeling a source. This does not imply that a trained model has learned such a lookup. Freeze a genuinely independent test of transfer to a family where this rule and the source forecast disagree before drawing mechanistic conclusions. Group any calibration/test split by structural type, and keep seed cohorts disjoint.

## A tested repair

Use the third box as an auxiliary search location. Ask whether taking object zero from box one will work. The history first reports that boxes one and two look empty. It then reports seeing only object one in a repeated look into one of those boxes and seeing no objects in a look into box three, in either order. Finally a repeated look into box one reports only object zero. The repeated look for object one either uses box one, giving a shared lock, or box two, giving independent locks. The queried object is always seen last. Even for the other object, the timing pattern is identical between the shared and separate versions within each order. The simulator allows missed detections. All three task lines give interventional success probability 0.8 for all four transcripts.

I independently evaluated these histories in the released environment using the direct state enumeration in `mixture_arms.success_prob`, at a 10% episode share. With an uninformative task and 20% exploration, the other-minus-neutral excess moves from −1.328812 to −0.105348 nats as the fresh look moves from after to before the sighting of object one. At 50% the same shift is from −0.571540 to −0.104813. Both shifts vanish when the locks differ. The named-minus-neutral excess is invariant to this order and location manipulation, at −0.001132 and −0.003887 nats respectively. A difference of order differences therefore tests a new prediction that common sighting order alone misses. The decisive physical feature is that evidence about the hidden lock of one object changes the take probability for a different object only if they share a box. The expected interaction in the two settings is about 1.2235 and 0.4667 nats. This test would still leave open a learned heuristic sensitive to co-location. Verify rendering, support, precision and competence before model scoring. The five events are at the upper history length used in the original study.

## Independent analytic validation

For the both-objects-seen family, the two locations are pinned by the observations. The queried box remains unlocked with probability 0.8 under intervention. Write $e$ for the exploration rate divided by 24, $q$ for the probability of taking the known goal from a suitable box, and $b_j$ for the probability of making an exploratory or search look at the designated fresh box on look number $j$. Let $k$ denote the position of the first sighting of the queried object.

$$
q=1-\epsilon+e,\quad b_j=e+\frac{1-\epsilon}{7-j},\quad
s=e^{3-k}\prod_{j=1}^k b_j,\quad B=\prod_{j=1}^3 b_j .
$$

On the named line, the ordinary logger has history factor $s$ and history-plus-query factor $sq$. The privileged logger's corresponding factors are

$$
u=0.8e^3+0.2B,\qquad v=0.8e^3q+0.2Be.
$$

On a takeable layout the privileged policy would have attempted the goal immediately, explaining the three exploration factors. On a locked layout it searches throughout. With a one-to-nine prior, the source posteriors and mixture outcome are

$$
P(S=1\mid h,g)=\frac{u}{u+9s},\qquad
P(S=1\mid h,a,g)=\frac{v}{v+9sq},\qquad
P_O(Y=1\mid h,a,g)=\frac{0.8e^3q+9(0.8)sq}{v+9sq}.
$$

All three expressions and the history log likelihood ratio agree within 9 ten-quadrillionths across every row in this family. At 20% exploration the named-line source posterior is 0.918217 before the query and 0.107877 after it if the object appears first. The mixture predicts 0.718363. If it appears last, the corresponding values are 0.021749, 0.000239 and 0.799819. The complementary two-check test also agrees with direct calculation. With the box known unlocked, both objects have interventional probability one twelfth. The queried goal object has logged success probability 0.490741 or 0.236111 according to exploration, and the other object stays at one twelfth.

The simulation is a valid multinomial layout sample with action and observation likelihood weighting, a self-normalized ratio and its first-order standard error. It shares the simulator's prior and policy code. It checks one named history in each configuration, with a maximum discrepancy of 0.672 estimated standard errors across the 16 dependent checks. No conclusion about sampling precision on rare, untested histories follows. The analytic check above does not share the vectorized implementation.

## Reproducibility and baseline details

At `panel.py` lines 150–155, choosing raw floating-point extrema violates the intended first-order tie break when mathematical ties differ by rounding. At a tolerance of one trillionth, 47 minimum and 53 maximum selections depart from the first tied order among 240 families. Ties can change actual prompt selection. A deterministic tolerance and a no-contrast marker for constant families should precede checkpoint scoring. At lines 135–140, the box-blind comparator is a coarse mixture probability. For uncentered comparisons of mixture minus same-information models, subtract the corresponding coarse same-information prediction or document a different target. Both components are constant within the present groups. The code omits non-interior coarse values and lacks an explicit support marker, although all checked rows had the field. The exact intervention and episode predictions are interior here. Pre-action and post-action masses have the correct likelihood normalization.

## Programmed cases

The two-step weighting arithmetic and the positive-overlap nonidentification example pass. For two actions equal to one, the logged state masses are 0.005 and 0.405. Current-action adjustment leaves an event mean of 0.74. Cumulative weighting balances both at 0.125 for a mean of 0.5. Clipping at two gives masses 0.010 and 0.125 for a mean of 0.755556. The reported effective-sample fraction is conditional on that particular observed pair. The one-step observable joint has diagonal values 0.37 and off-diagonals 0.13 in both structural models.

I summed the binomial outcome distribution directly to check the intervention-budget risks of the posterior-mean estimator. At 16 labels, the aligned case gives excess Brier losses 0.0150125 under uniform acquisition and 0.0066722 under targeting. The original `misleading_alert` setting at `programmed.py` line 80 has correct prior means in both strata. Targeting still achieves lower risk, 0.0026722 versus 0.0069125, because it avoids adding sampling variance in one already correct stratum. A genuine reversal would use targets 0.74 and 0.26, so the missed stratum is biased. Uniform then gives 0.0132125 and targeting 0.0314722. This comparison isolates the toy allocation rule's dependence on whether it finds the biased stratum. It supplies no evidence of language-model correction. The reviewed script computes predictive losses and allocation. An actual decision or sign-varying legitimate-evidence experiment would require separate implementation.

## Independent analytic check of the five-event interaction

Using the same search factors as above, write $s_E$ for the ordinary logger's history factor when the other object is seen **before** the fresh look and $s_L$ for when it is seen **after**. Write $U$ for the privileged factor after integrating out that object's lock. Condition on the locations pinned by sightings. Missed detections in the transcript contribute multiplicative factors common to sources and lock states within that history, so they cancel.

$$
s_E=b_1 b_2 e^3,\qquad s_L=B e^2,\qquad U=0.8e^5+0.2Be^2.
$$

On the line naming the other object, every policy can attempt to take object zero only by exploration. The query therefore cannot change the source posterior. A privileged logger faced with an available goal has to explore on all five looks. One faced with a locked goal searches on the three fresh looks and explores on both repeats. The ordinary logger searches on fresh looks until the goal is sighted. For either ordering $s$, the privileged-source posterior and the logged success probability when both objects use the same lock are

$$
P(S=1\mid h,a,g)=P(S=1\mid h,g)=\frac{U}{U+9s},\qquad
P_O(Y=1\mid h,a,g)=\frac{0.8(e^5+9s)}{U+9s}.
$$

With different locks, the queried lock is independent of this selection after locations are known, so the second expression becomes 0.8. The source posterior stays the same. At 20% exploration the two shared-lock success probabilities are 0.51436653 and 0.78261090. The source posterior is 0.35724981 and 0.02174904 respectively. At 50% the two probabilities are 0.69312169 and 0.78270178 and the corresponding source posteriors are 0.13690476 and 0.02215800. These scalar calculations reproduce the direct-enumeration log-odds shifts above, without relying on the six-box module. For the named task, the goal appears last in both orders, so the ordinary history factor is always $s_L$. Here the take is favored when the privileged player's goal is available, and the named-minus-neutral excess for either order is

$$
\log\frac{e^5q+9s_Lq}{Be^3+9s_Lq}.
$$

The physical conditional event and sighting-order features are matched across co-location, while the frequency of the visible transcript in the training distribution can differ. The shared-lock and separate-lock regimes are distinguishable from their box labels. A model that learned an object co-location rule without explicitly tracking a posterior could reproduce their interaction. Precision and ability to integrate the missed detections still need checking in trained models.
