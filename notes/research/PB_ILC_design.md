# PB-ILC: what makes the count learner's error grow, and where the house should cycle or have two basins

**This study was designed after the follow-up F1 and the frozen W9v2 grid had been read** (`PB_ILC_results.md`,
section 1, commit 95dfc71). It does not change any reading of either. It has its own name, its own code and fresh seeds
(1000 and up; F1 and the grid used 0 to 7), and F1's seeds are never pooled with the new ones. CPU only, one job.

**What was seen before this note was written.** F1's means and spreads, including its frozen-policy controls, which
grew as much as or more than its loops; and, after the F1 write-up was committed, a post hoc look at F1b's recorded
regret and support, which differ by start (regret 0.30 from the pessimistic starts and 0.06 to 0.22 from the others).
That look suggested that two behavioural basins already existed there and that the 40-cell panel did not show them. The
closed form of section 2 was compared with F1's means (one-round values 0.51 and 0.40 predicted; 0.51 and 0.40 observed
in the loops). The tests below are therefore tests on fresh data of explanations formed on old data.

Code: `wf/research/ilc/`, `scripts/research/PB_ILC/`, `tests/research/test_PB_ILC.py`. Every number called
"predicted" is in `PB_ILC_analysis/predictions.json`, written by `predict.py` before any run.

## 1. Setup in plain words

A predictor says how likely a take is to succeed. An agent without hidden information plans with it in the six-box
house and collects episodes; the predictor is refitted by counting successes; the agent plans with the new predictor,
and so on. Histories with the same summary are counted together (the pooling key). The recorded error is the mean, over 40
fixed situations in which the goal object was seen in a box and not yet tried there, of the estimate's log-odds minus
the true log-odds. The true success probability is 0.8 in all 40. A situation that has never received data keeps the
exact start value, so its error is 0. Estimates are clipped to 0.0001 and 0.9999 before taking log-odds.

## 2. Growth: four candidate causes and the control that removes each

**Exact statement 1 (population learner).** With expected instead of sampled counts, each estimate is the average of
the true probabilities of the pooled histories, weighted by how often each is visited. Where all pooled histories share
one true probability the estimate equals it for every policy, so a loop started exact stays exact. `popkey.py` computes
these counts exactly (the policy factor of a same-information collector does not depend on the hidden state, so the
sum over orders is a recursion on the last step). For all 40 panel situations the pooled value equals the true one to
rounding, and the population loop's error is below 1e-15 in every round of every family.
So pooling, with or without changing visitation, cannot create growth on this panel in expectation.

**Exact statement 2 (sampling noise alone, frozen policy).** If a situation receives a Poisson number of takes with mean
$\lambda$ per round, the expected recorded error after $k+1$ rounds with all data kept is

$$
E_k = \sum_{n \ge 1} \operatorname{Pois}\big(n; (k+1)\lambda\big)\, e(n), \qquad
e(n) = \sum_{j=0}^{n} \operatorname{Bin}(j; n, p)\,\Big[\operatorname{logit}\big(\operatorname{clip}(j/n)\big) - \operatorname{logit}(p)\Big],
$$

and with each round trained on its own data, an unvisited situation keeping its last estimate,

$$
E_k = \big(1 - e^{-(k+1)\lambda}\big)\; \frac{\sum_{n \ge 1} \operatorname{Pois}(n;\lambda)\, e(n)}{1 - e^{-\lambda}}.
$$

On the probability scale the expected error is 0 for every $n$. On the log-odds scale it is not: at $p = 0.8$,
$e(1) = e(2) = +4.14$, $e(5) = +2.25$, $e(10) = +0.81$ and $e(20) = +0.18$ nats, because a situation with one or two successful
takes is recorded as near certainty. Growth then needs no feedback at all: each round a few more of the 40 situations
get their first data. Most expect fewer than 0.2 takes per 1,000 episodes. With all data kept the growth must reverse
once the counts are large. (The Poisson form is an approximation to multinomial sampling; everything else is exact.)

**Controls.** All use 1,000 episodes per round and the soft planner, from the exact start, in the four families of F1a
(exploration 0 or 0.2; latest round or all rounds).

| Candidate cause | Control that removes only it | Contrast |
|---|---|---|
| Pooling histories that differ | each pooled outcome is recoded to the queried history's own probability; counts and noise stay, nothing changes where pooled histories agree | loop minus recoded loop |
| Planner acting on its own noisy estimate (selective data, winner's curse) | an independent shadow learner gets 1,000 other episodes of the same policies in every round; the planner never sees its noise | loop minus shadow |
| Changed visitation | the policy stays the start policy in every round | shadow minus frozen |
| Sampling noise | the population learner with the same key | loop minus population |

The first three remove one cause each. The last removes noise and therefore also everything that acts through noise; a
non-zero contrast says that growth needs sampling noise, not that noise alone suffices. The frozen arm against the
closed form says whether noise alone suffices.

**Planted validation** (`validate_controls.py`, output `planted_validation.json`, 1,000 seeds per case, same reading
function as the house). Four toy loops with a known cause: noise only; a sharp planner on its own estimate; situations
behind a gate with a pessimistic start; pairs of situations with probabilities 0.9 and 0.3 under one key. Every
constrained reading came out as planted. A first version with 300 seeds left two true zeros "not determined", because
the shadow's noise is independent of the loop's; the seed count was raised, the readings were not changed. In the
selection case the noise contrast is non-zero too, as it must be: selection acts on noise.

**Seeds.** F1's largest between-seed standard deviation of the size change was 0.60 nats (eight seeds; one-sided 95% upper
bound about 1.1). The smallest growth of interest is 0.25 nats, the equivalence margin of the frozen house loop. At a
standard deviation of 1.1, about 270 seeds give 90% power for 0.25 at the level used here; the planted cases need about
1,000 for the contrasts. So: **1,000 fresh seeds (1000 to 1999)**, fixed, with no interim reading.

**Readings (frozen).** All intervals are two-sided t intervals over seeds at level 98.75% (95% for four families
together). "Change" is the mean of rounds 7 to 10 minus round 1.

1. *Does it grow?* F1's quantity, the size of the late mean minus the size after one round: **growth** if the interval
   is above 0, **shrinkage** if below, otherwise **not determined**; and separately whether the interval is above 0.25,
   below 0.25, or straddles it.
2. *Contrasts* (signed change): **negligible** if the interval is inside ±0.15, else **positive** or **negative** if it
   excludes 0, else **not determined**.
3. *Noise alone:* frozen arm minus closed form (round 1, late mean, change), same reading.
4. *Probability scale:* late mean error and its interval in each arm, on the panel and on two other fixed sets of
   situations the exact planner visits often (12 with the goal seen, 12 with it not seen).

**Predictions.** (a) The frozen arm agrees with the closed form (changes +1.05 and +0.70 without exploration, latest and
all data; +0.86 and +0.57 with exploration 0.2): negligible difference. (b) Pooling is negligible. (c) The noise
contrast is positive. (d) Selection is **negative**: a situation whose first outcomes failed is taken less and keeps its
low estimate, one whose first outcomes succeeded is tried again and corrected, so feedback reduces the growth. This
sign is an argument, not a proof. (e) On the probability scale the frozen and shadow arms are unbiased and the loop is
biased downward. (f) Growth is read in all four families. For visitation no sign is predicted.

**Two further blocks.** 200 seeds (2000 to 2199) run for 40 rounds, loop and frozen: the closed form says the frozen
kept-data curve without exploration peaks near round 21 and the other three still rise at round 40. 100 seeds (3000 to
3099) at 5,000 episodes: the closed form says the kept-data curves peak near rounds 4 and 8. Reading: frozen minus
closed form (mean over rounds), and rounds 37 to 40 minus rounds 7 to 10. No prediction is made for the loop.

## 3. Oscillation: the local slope of the round-to-round map

**Setting.** The collector that mixes a component with hidden information (share 0.5) with the planner; exploration 0.2;
each round trained on its own data.

**Exact statement 3 (the map splits by decision point).** For the exact learner that conditions on the full history, the
new value at history $h$ depends on the old predictor only through the policy at $h$ and at the prefixes of $h$.
Ordered by length, the Jacobian of the round map is block triangular, so its eigenvalues are those of the 6 by 6 blocks at
single histories. With $w(s)$ the state weights at $h$, $u$ the planner's share of choices, $b(s)$ the rest of the
take's probability, $\pi$ the planner's take probabilities and $\tau$ its temperature,

$$
F_i = \frac{\sum_s w\, y_i\,(b_i + u\,\pi_i)}{\sum_s w\,(b_i + u\,\pi_i)}, \qquad
J = \operatorname{diag}\!\Big(\frac{\partial F}{\partial \pi}\Big)\,\frac{\operatorname{diag}(\pi) - \pi\pi^{\top}}{\tau},
$$

where $y_i(s)$ says whether a take from box $i$ succeeds. An informed component makes every $\partial F_i / \partial
\pi_i \le 0$ (checked at all 178 decision points). The second factor is positive semidefinite, so all eigenvalues of $J$ are real
and at most 0, and the fixed point at a decision point, given its prefixes, is unique: for two fixed points the
softmax gives $\sum_i (\pi_i - \pi_i')(q_i - q_i') \ge 0$, while the decreasing $F_i$ make every term at most 0.

**Numerical fact.** At the empty history the fixed point is 0.314 for each box and the eigenvalues are −0.054 for the
direction common to all boxes and **−3.23** for the five contrasts between boxes. Numerical differentiation of the repository's own
map agrees to 4e-9. So the slope is below −1 in the very setting of the frozen grid, and a cycle should exist. A scan
over exploration (0 to 0.2), hidden-information share (0.1 to 0.9) and temperature (0.01 to 0.2) at the empty history
gives contrast slopes from −0.2 to −23; they are below −1 at temperatures up to 0.1 for shares of 0.3 and more.

**Why the frozen grid did not see it (explanation to be tested).** The exact learner starts with all boxes equal, and
the contrast direction is then never excited (the map treats boxes alike). The error is recorded at situations where the object
was seen, and averaged over 40 of them. The unstable direction at the empty history is neither started nor measured.
In addition 38 of the 178 decision points have a slope below −1 even among directions that treat interchangeable boxes alike, so some
single decision points should cycle in the exact learner too.

**Retention.** With all data kept and about the same number of takes each round, round $k+1$ moves the estimate by a
share $1/(k+1)$ of the new data, so the local slope is $(k + F')/(k+1)$, which exceeds −1 once $k > (-F'-1)/2$: no
sustained cycle is possible with kept data.

**Tests and predictions.**

1. *Exact learner, 60 rounds, exact start.* Swing of a decision point: largest change of its six values between two
   rounds. Damped: swing in round 24 below half of that in round 8, or below 0.001. Sustained: at least half, and above 0.01.
   Predicted: at least 90% of the 128 points whose own and prefix slopes are all above −1 are damped, and at least 90%
   of the points that are the first unstable one on their history are sustained. (Rounds after about 30 are not used:
   rounding errors of 1e-16 grow by 3.23 per round and break the box symmetry.)
2. *Exact learner with 0.001 added to box 1 at the empty history.* Predicted: the contrast is multiplied by −3.23 (±5%) per
   round while small, then a lasting two-round cycle.
3. *Count learner, 30 rounds, seeds 4000 and up (50 at 1,000 episodes, 10 at 20,000), loop and frozen.* Autocorrelation
   of the between-box contrasts at the empty history. Predicted by simulating only the empty history's map, without
   free parameters: soft planner lag one −0.76 and −0.97, lag two +0.57 and +0.97; frozen about 0. Threshold planner: a
   box just taken falls to 0.124 and an untaken one returns to 0.778, so the best-rated box never repeats (lag one −0.38
   and −0.25); frozen, it repeats in about one sixth of rounds. Holds if the lag-one mean is within 0.1 of the
   prediction in each loop arm and the frozen arms' intervals are inside ±0.1.

## 4. Two basins: the condition in expected counts

**Exact statement 4.** Threshold $\tau$, true probability $p > \tau$, prior value $p_0 < \tau$ with $A$ pseudo-counts,
each round trained on its own data. After a round with $n$ expected takes the estimate is $(np + A p_0)/(n + A)$, which
is at least $\tau$ exactly when

$$
n \ge A\,\frac{\tau - p_0}{p - \tau}.
$$

A situation therefore has both a low and a high self-consistent state exactly when

$$
n_{\text{low}} < A\,\frac{\tau - p_0}{p - \tau} \le n_{\text{high}},
$$

with $n_{\text{low}}$ and $n_{\text{high}}$ its expected takes per round when the planner holds the low and the high
predictor. Both are proportional to the episodes per round $N$, so in expectation only $N/A$ matters. Here the factor is 1.113.
This is the reduced theory's condition with the share of rounds that reach the situation made explicit.

**Why the frozen block and F1b saw no basins.** The threshold planner opens boxes in order and takes when it sees the
object. Only 12 summaries are reached at least once per 1,000 episodes. Of the 40 panel situations, one lies inside the
two-basin window at 1,000 episodes per pseudo-count. The other 39 are reached only through random actions and stay at
the prior whatever the planner does.

**Predicted window** for the 12 situations on the planner's path (exploration 0.05, prior 3 nats pessimistic): no high state at
$N/A \le 50$; both states in 8 of 12 at 100, 10 of 12 at 1,000 and all 12 from 2,000 to 30,000; only the high state in 10 of 12 from 50,000 and in all 12
at 1,000,000. The old panel's mean separates the starts by less than 0.5 nats up to 100,000.

**Runs.** 50,000 episodes per round, 12 rounds, starts −3, −1.5, 0 and +1.5, ten fresh seeds each (5000 to 5009), four
frozen controls, and three prior strengths:

| Setting | Prior pseudo-counts | Episodes per pseudo-count | Predicted late error on the path from the pessimistic / other starts |
|---|---|---|---|
| only the low basin | 2,000 | 25 | −3.00 / −3.00 |
| both basins | 25 | 2,000 | −2.80 / −0.28 |
| only the high basin | 0.05 | 1,000,000 | 0.00 / 0.00 |

**Readings (frozen).** The frozen classifier, unchanged, on the mean error over the 12 path situations.
- *Both basins* holds if the label is bistability, every run from −3 and −1.5 ends below −2 and every run from 0 and
  +1.5 ends above −1 (mean of the last four rounds).
- *Only low* holds if the label is not bistability and every run ends below −2.5.
- *Only high* holds if the label is not bistability and the mean over seeds is above −0.75 from every start. (Two of the
  12 situations are so rarely tried from the low state that some seeds will not have left it within 12 rounds.)

The bistability prediction holds only if all three do. The old panel is recorded and is predicted not to read bistable in the first two
settings; no prediction is made for it in the third.

## 5. Running and limits

One CPU job (`pace/research/PB_ILC.sbatch`), 24 workers, resumable, smoke first on separate seeds. Expected 30 core-hours from
F1's record (about 3 s per 1,000 episodes and ten rounds). Output is estimated below 20 MB; the job stops starting runs at 150 MB or 210 minutes. No
episodes are stored: they are regenerated from seed and round, and growth files hold a hash of the counts.

What this cannot show: anything about neural learners (no counts, no empty cells, other smoothing), other houses, or
whether an average over another set of situations would move the same way. The panel's composition decides how much
growth noise produces.
