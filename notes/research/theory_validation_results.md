# Theory validation results: the coarse-reader account against workstreams A and B

**Status.** 2026-12-11. CPU only. Part A is a pre-specified analysis of largely public data (pre-registration
`theory_validation_prereg.md` version 2, frozen at tag `research-W7-design-frozen-2026-12-11`, reviewed twice before anything was
computed). Section 3 (part B) is post hoc, as the pre-registration says. Section 4 was chosen after part A's results
were read. Revised the same day after an independent review (`review_theory_validation_results_2026-12-11.md`); section 7 lists what changed. Outputs: `text-wm-runs-archive/research_2026-12/W7/` (`theory_validation_A.json`, `theory_validation_B.json`,
`theory_validation_posthoc.json`).

## 1. Summary

- **The theory's quantitative prediction fails in A's main backbone.** Taken literally, the coarse-reader account predicts the
  size of the effect from training counts. In the same-information arm it predicts 9.8 nats and the models show 1.9 (T1,
  contradicted). The other four pre-specified tests are not determined, and none is met.
- **It fails less clearly in the second backbone.** In OLMo 2 7B (descriptive, three seeds) the observed effects are 45% and 68%
  of the prediction, and neither arm would be contradicted.
- **It does not predict the order of arms.** Its predictions fall from same-information to privileged to more exploration; the
  observed point estimates rise. Privileged against same-information is clearly reversed. The exploration step is not
  determined in nats, so the exploration result remains unexplained.
- **No simple learner account fits B.** Each misses something, most clearly the size of the shift on reported locks. The
  mixtures come closest: in the privileged arm that is their only scored failure.
- **What settles the size of the effect is still open.** It differs sharply between kinds of settled failure in both
  studies. We looked for a cause in how often each kind appears in training, and the evidence does not hold up (section 4.1).

## 2. Part A: does the training data predict the size of the effect?

### 2.1 What was tested

A world model is asked whether an action will succeed when the history already settles that it fails. The *task effect* is
how much its log-odds of success rise when the task line names the action's object (aligned) rather than another
object (swapped). The theory note's explanation is a *coarse reader*: a model that now and then misreads the history and
falls back on what it learned about the kind of action and whether the task names its object (*match*).

Written out as the note's own simulated learner, this account has no free parameter on the log-odds scale. Whatever the
error rate, the task effect must equal the log odds ratio between success and match in the training data,

$$
\Lambda = \log\frac{n^+_1}{n^-_1} - \log\frac{n^+_0}{n^-_0},
$$

where $n^+_m$ and $n^-_m$ are the (loss-weighted) training counts of successes and failures for actions that match the
task ($m=1$) or do not ($m=0$), within each verb. The identity assumes misreading does not depend on match. We
rebuilt every run's training sample from A's archived trajectories (all sample hashes match) and counted.

### 2.2 The five pre-specified tests

| Test | Claim | Observed | Predicted | Verdict |
|---|---|---|---|---|
| T1 | same-information arm: effect within a factor of 2 of the prediction | 1.94 nats | 9.78 nats | **contradicted** (Holm p = 0.001) |
| T2 | privileged arm: the same | 3.26 nats | 8.90 nats | not determined (Holm p = 0.08, below) |
| T3 | randomized-goal arm: the same | 1.13 nats | 0.22 nats | not determined (Holm p = 0.10, above) |
| T4 | direction of more exploration against privileged | higher | no prediction (difference 0.03) | not determined |
| T5 | effect on determined successes within a factor of 2 of that on determined failures | 3.34 against 2.04 nats | equal | not determined (Holm p for met = 0.19) |

No test is met. T1 was expected to be contradicted: the seed-1 rates were public, and the pre-registration said so.

**Reading.** The coarse reader with uniform reading errors is rejected as a description of the size of the effect in the
same-information arm. The models pass on only part of the association in their data. Descriptively, the effect is 20% of the
prediction in the same-information arm (95% interval 15 to 25%), 36% in the privileged arm (26 to 49%) and 50% in the
more-exploration arm (41 to 61%).

### 2.3 The arm order is not predicted

This is descriptive. The theory note's simulation said the privileged arm should show the
largest effect because its data associate match with success most strongly. In the real data the opposite holds.

| Arm | Predicted from training data (nats) | Observed (nats) | Observed probability shift |
|---|---|---|---|
| Same-information | 9.78 | 1.94 | 0.055 |
| Privileged | 8.90 | 3.26 | 0.109 |
| Privileged, more exploration | 8.08 | 4.07 | 0.230 |
| Randomized goal | 0.22 | 1.13 | 0.012 |

The predictions fall by about 0.8 nats at each step while the observed values rise. The first step is clear: privileged minus
same-information is +1.3 nats (95% interval 0.2 to 2.5) where the prediction is −0.9. The second is not: more exploration minus
privileged is +0.8 nats (−0.3 to 1.9), and T4, the pre-specified test of it, had no prediction to test. So the exploration result is not
explained, and it is not shown to contradict the account.

The predictions order the arms as they do because matched actions succeed more often in the same-information data (97 to 99%,
against 86 to 96% in the privileged data), and because unmatched actions succeed more often with more exploration. Unweighted
counts and a wide range of smoothing constants give the same order. So the note's qualitative agreement ("privileged
largest, then same-information", its section 4.2) does not follow from the account when the real counts are used with the verb
cell.

### 2.4 Rivals and other cells

- **No effect at all** fails in the three arms tested (same-information, privileged, randomized).
- **The prediction-level mixture** (the review's alternative: the model's probability mixes the exact answer with the
  cell's success rate) also overpredicts: 5.4 against 1.8 nats on its own scale in the same-information arm, and 5.8 against 2.8
  in the privileged arm, where it is not determined (p = 0.32).
- **Finer cells** (object named in the history, object type, missed fact) were unusable in the goal-informative arms:
  most evaluation items sit in cells with fewer than five training successes or failures in some class. The missed-fact
  cell was usable for the randomized arm only, and gave the same prediction (0.22).

**How much the prediction depends on a convention.** For clean, cool and heat there is not one successful unmatched action in
any seed of the goal-informative arms, and for take and move only 2 to 14 per seed. Without the half count added to every cell,
three of the five verbs would predict an infinite effect. So "no free parameter" is true of the formula but not of
its use. The reviewer found the arm order survives constants from 0.05 to 5, and T1's gap (a factor of five) is far larger than
any of these choices; the 0.8-nat differences between arms are not.

### 2.5 The effect is not uniform across items

The account says every item of the same verb shows the same effect. It does not. In every arm, failures decided by the
agent being in the wrong place usually show smaller effects, and failures decided by what is in the receptacle, or what the agent is
holding, show large ones. For the take verb:

| Reason the take fails | Items | Same-information | Privileged | More exploration | Randomized |
|---|---|---|---|---|---|
| Agent is elsewhere | 414 | 1.00 | 1.75 | 1.70 | 0.63 |
| Object not there, or receptacle closed | 332 | 2.81 | 5.68 | 6.82 | 1.80 |
| Hands full | 49 | 2.23 | 5.02 | 5.65 | 1.11 |

(Nats; the prediction is the same in each column.) A had already reported this for one arm; here it holds in all. The exception is move actions in the more-exploration arm, where
being elsewhere still gives 3.8 nats. The pre-specified missed-fact prediction has no relation to the observed pattern (rank
correlations −0.25 to 0.02).

### 2.6 Failures and successes

The additivity prediction, that the task line moves settled successes as much as settled failures, is within about a factor of two in the
goal-informative arms (ratio 1.3 in the same-information arm, 2.0 in the privileged arm, not determined overall). It is not specific to this account: any model that adds a task term to its
log-odds predicts it.

### 2.7 A2 (OLMo 2 7B, the same training samples; descriptive)

The effects are larger and closer to the predictions: same-information 4.42 against 9.87 nats (not contradicted, p = 0.24),
privileged 6.05 against 8.94 (inside the factor of two, p for met = 0.04), randomized 0.94 against 0.21. These p-values are
unadjusted, with three seeds. The order is again privileged above same-information, against the prediction.

## 3. Part B: which learner account fits the house world? (post hoc)

B trains a 1B model in a small house world where every correct probability is known. The comparison uses its 66
base-model runs (11 arms, two generators, three seeds). The recomputed observations equal B's published ones exactly, and
the regenerated training data match every run's hash. Accounts were fitted to the uncertain ("unsettled") probes only; the
settled probes are the check. With three seeds most comparisons are not determined.

The accounts: an **exact reader** (learns its training data perfectly); a **coarse mixture** (with some probability ignores
the history and uses either the empty-history answer or the average take); **log-odds shrinkage** (the same in log-odds);
and an **additive goal bias** (a constant added when the task names the object).

### 3.1 The four quantities, privileged arm

Numbers are for the two generators, uninformative and informative task line.

| Quantity | Observed | Exact reader | Coarse mixture | Shrinkage | Additive bias |
|---|---|---|---|---|---|
| Fraction of the excess learned, all histories | 0.68, 0.65 | 1, 1 | 0.75, 0.81 | 0.88, 0.89 | 0, −0.06 |
| the same, histories of 3 or more steps | 0.46, 0.42 | 1, 1 | 0.71, 0.77 | 0.88, 0.88 | 0, −0.05 |
| Settled probability shift | 0.18, 0.22 | 0, 0 | 0.08, 0.06 | 0, 0 | 0.04, 0.05 |
| of which reported locks | 0.42, 0.50 | 0, 0 | 0.08, 0.06 | 0, 0 | 0.08, 0.10 |
| Settled effect, reported locks (nats) | 2.35, 3.19 | none | 2.67, 2.70 | 0.54, 0.52 | 1.57, 1.92 |
| Settled effect, retried takes (nats) | 1.36, 2.22 | none | 2.67, 2.70 | 0.54, 0.52 | 1.57, 1.92 |
| Settled effect, carried objects (nats; not scored) | −4.43, −4.95 | none | 2.67, 2.70 | 0.54, 0.52 | 1.57, 1.92 |

(The coarse mixture column uses the empty-history fallback; the average-take fallback is close. The additive column
starts from the model's own neutral answers; starting from exact answers gives probability shifts of 0.)

- **Fraction learned.** This is a regression slope: how much the model's excess rises when the theoretical excess does. The
  exact reader is outside tolerance on it overall and on long histories, and inside on histories of one or two steps at one
  generator. Measured as a ratio of means instead, the privileged models learn all of the excess on the empty history, about 80%
  after one or two steps and about 60% after three or more. The additive bias is outside everywhere, because a constant cannot
  track a quantity that varies with the history. The mixtures are not determined.
- **Settled signs.** Of the scored types (retries and locks), 22 of the 23 determined signs across all arms are positive, as
  every fitted account predicts in the arms with an excess. The pre-registered support-asymmetry account, which predicts signs from training counts, gets 20 of 23, so it
  does worse than "always positive". The negative carried sign, which no fitted account gives, is reported but was never to be
  scored, and is not used as evidence here.
- **Probability shifts.** Every account underpredicts the reported-lock shift and is outside tolerance on it. There are only 28
  and 15 lock probes per run. In nats the mixtures are close on locks, so they get the *ratio* between task lines right and the
  *level* wrong.
- **Q's legitimate use.** The arm trained on exact probabilities keeps 0.34 nats (0.23 to 0.44) of a legitimate 0.48, a
  shortfall of 0.14 (0.04 to 0.25). Every account with a non-circular prediction gives 0.48 or more, so none explains the
  shortfall. Our tolerance here (0.5 nats) was larger than the quantity itself, a mistake in the rule, so the "within
  tolerance" labels in the output mean nothing for this row.

### 3.2 Fit quality and identifiability

- **Mixtures:** for the privileged arm the misreading rate ranges from 0.01 to 0.24 (0.02 to 0.36 with the average-take
  fallback) across seeds, and explains 52 to 89% of variance. Probe bootstrap intervals are narrow (about ±0.02 to ±0.04), and
  most do not overlap across seeds. So the parameter is well measured in a run but is not one number for the arm.
- **The two fallbacks** give nearly the same predictions and cannot be told apart here.
- **The additive bias** explains 45 to 60% of variance from the model's own answers, and 6 to 53% from exact ones.
- **The neutral-task fit** disagrees with the main fit in all six privileged runs: for at least one of the two
  fallbacks, the neutral estimate lies outside the main fit's bootstrap interval (for example 0.39 against 0.20 to 0.26), and
  some neutral estimates are negative, which a misreading rate cannot be. So the mixture's parameter is not the same under every task line, as the account assumes.
- **Overall tally**, checks not touched by the fit, all arms: the empty-history mixture has 41 cells within tolerance, 42 not determined and
  11 outside; the average-take mixture 47, 38 and 13; shrinkage 45, 37 and 28; the additive variants 49 to 53, 41 to 45 and 16. Most
  of the "within" cells are arms where every account predicts zero, so this does not rank the accounts.
- **Q** is the most informative failure to fit. Two of its three seeds ignore most of the history at the uninformative generator
  (misreading rate about 0.9), yet Q shows no settled task effect. Misreading alone is not enough; there must also be a
  task dependence to fall back on.

## 4. Post hoc findings

None of these was pre-specified. Each needs a fresh test.

### 4.1 Kinds of settled failure differ, and training counts are not shown to be why

In B's arms with an excess, the settled probability shift is large for reported locks (0.24 to 0.50), smaller for retried takes (0
to 0.24) and near zero for carried objects. Locks are also the rarest kind in training and carried objects the commonest, so shift and
count are strongly correlated (rank correlation −0.89 over 36 cells). An earlier draft read this as "the effect fades as the model
sees more examples". The review showed it does not support that, and we agree:

- **It is a contrast between three kinds.** The kinds barely overlap in count, and the kind alone explains more of the
  variance than the count does (88% against 81%). Within kinds the correlations are −0.80, −0.70 and +0.60. Leaving out the more-exploration arm, the retry one drops
  to −0.49, and outside that arm lock counts span only 23 to 32.
- **It holds only in probability.** In nats the most common kind, carried objects, has the largest effects of all (negative), and
  locks change little with five times the examples.
- **The excess is not clearly required.** At the informative generator, four of the five arms without an excess show a lock effect in
  nats whose interval excludes zero (0.3 to 0.7). B's own clean test, privileged against replayed on settled outcomes, is
  not determined at either generator.
- **A says the opposite across arms.** Within each arm of A, effects are smaller for commoner kinds of failure (−0.64 to −0.75), but
  this is one contrast, between being in the wrong place (common, small effects) and everything else (rare, large effects). Inside each group there is no such
  pattern. And for a fixed kind, arms with *more* examples of it show *larger* effects in four of the five kinds.

What remains is a description: the effect depends strongly on the kind of settled failure, in both studies, and we do
not know why.

### 4.2 A's randomized-goal arm acquires a bias early and does not lose it

The untrained backbone's effect on these failures is 0.115 nats. At the first checkpoint (a seventh of the steps) the randomized arm is
already at 1.17 nats, though its task lines carry almost no information. From there to the end the effect changes by −0.05 nats (95%
interval −0.50 to 0.40, so a loss of up to 43% is possible), while its probability shift falls about ninefold (0.098 to 0.011). On
settled failures the second fact need not mean the bias faded: the model also became much surer of failure.

We have no explanation for the rise. It is not a pretrained bias simply persisting, since it was about ten times smaller before
training. It may be a latent one that grows as the model learns the format, or the lexical match A suggested (its section 11.3). W2 is
designed to tell these apart.

The pre-registered "shortcut first" pattern (the probability shift peaks early) appears in 4 of 5 privileged, 5 of 5 same-information, 5 of 5
randomized and 1 of 3 more-exploration runs. For the reason just given, that does not show a shortcut being unlearned.

### 4.3 A count rule that does not survive

A learning-dynamics argument (`theory_hypotheses_program.md`, section 3.2) predicted the negative carried sign and its size in B's
privileged arm (−3.8 and −4.3 predicted, −4.4 and −5.0 observed) from training counts alone. We do not claim it. The same rule
predicts about the same for Q, whose counts are identical, and Q shows −0.4 and −0.3; it also fails in the same-information and
replayed arms. The match in one arm was a coincidence, or depends on something the rule leaves out.

## 5. What this does and does not show

**Shows.** The coarse reader with uniform misreading does not give the size of the effect in Llama's same-information arm
(pre-specified). Descriptively, it does not give the order of arms or the differences between kinds of failure, in either backbone.
In B, no account with one parameter fits everything.

**Does not show.** That coarsening is wrong in general: a version that misreads some kinds of failure more than others is not excluded,
and nothing here tests it. That training counts matter. Anything about why more exploration has a larger effect. The T1 result is not
a surprise: the pre-registration said it was nearly certain.

**Numbers examined.** Part A: five tests plus about 60 exploratory cells. Part B: 1,458 comparison rows, of which about 50 are
quoted here, chosen after reading.

## 6. Disclosures

- Part B's script was first written to clip log-odds at about ±14 nats, which would have distorted settled effects. It was fixed
  before any output was read (commit c2f17ea).
- While writing part A's code we saw one run's learning-curve values in a log line; they belong to the exploratory
  analysis in 4.3.
- Part B's data regeneration took about 25 minutes on a laptop.
- The cells used for the correlations in 4.1 were limited to those with at least 15 items.

## 7. Changes after the review

The review verified the pre-specified results and found that three post hoc readings did not stand. Changed: the support finding
withdrawn as a mechanism (4.1); the randomized arm's bias no longer called pretrained, and the backbone's 0.115 nats stated (4.2);
exploration no longer called a contradiction (2.3); A2's better fit reported in the summary; the zero counts and
smoothing stated (2.4); the support-asymmetry account, neutral-fit disagreement, lock nats and tally reported (3); "all" and "under
half" of the excess corrected to a slope, with ratios of means (3.1). Checks: `scripts/research/theory_validation_review_checks.py`.
