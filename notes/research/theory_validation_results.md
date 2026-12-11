# Theory validation results: the coarse-reader account against workstreams A and B

**Status.** 2026-12-11. CPU only. Part A is a pre-specified analysis of largely public data (pre-registration
`theory_validation_prereg.md` version 2, frozen at tag `research-W7-design-frozen-2026-12-11`, reviewed twice before anything was
computed). Section 3 (part B) is post hoc, as the pre-registration says. Section 4 was chosen after part A's results
were read. Outputs: `text-wm-runs-archive/research_2026-12/W7/` (`theory_validation_A.json`, `theory_validation_B.json`,
`theory_validation_posthoc.json`).

## 1. Summary

- **The theory's quantitative prediction fails on A.** Taken literally, the coarse-reader account predicts the size of the
  effect from training counts with nothing to fit. In the same-information arm it predicts 9.8 nats and the models show
  1.9 (T1, contradicted). The other four pre-specified tests are not determined, and none is met.
- **It also predicts the wrong order of arms.** From A's real counts, more exploration should show the smallest effect and
  same-information the largest. The reverse is observed. The exploration result is now a contradiction, not a puzzle.
- **B rejects every one-parameter learner we tried.** Each misses at least one basic fact: how much of the excess is
  learned, the sign of one settled type, the probability shifts, or how much they differ between settled types.
- **What both studies point to (post hoc).** Misreading is not uniform. In B the settled effect appears only where the
  training data carry an excess, and there it is large for kinds of settled failure the model saw a few dozen times and
  absent for kinds it saw more than five hundred times. A shows the same pattern within each arm, but not between arms.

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

### 2.3 The arm order is reversed

This is descriptive, but it is the clearest failure. The theory note's simulation said the privileged arm should show the
largest effect because its data associate match with success most strongly. In the real data the opposite holds.

| Arm | Predicted from training data (nats) | Observed (nats) | Observed probability shift |
|---|---|---|---|
| Same-information | 9.78 | 1.94 | 0.055 |
| Privileged | 8.90 | 3.26 | 0.109 |
| Privileged, more exploration | 8.08 | 4.07 | 0.230 |
| Randomized goal | 0.22 | 1.13 | 0.012 |

Among the three arms with real task lines the order is exactly reversed. The predictions differ by about 0.8 nats per step,
in the opposite direction to the observations. The reason is visible in the counts: matched actions succeed 97 to 99% of
the time in the same-information data against 86 to 96% in the privileged data, because the privileged sample contains
more exploratory goal-object failures.

Unweighted counts give the same order. So two statements in the theory note do not survive contact with A's real data
(under the verb cell; finer cells could not be used, section 2.4). The note's qualitative agreement
("privileged largest, then same-information", its section 4.2) does not follow from the account, and the exploration
result is not merely unexplained: the real counts predict the opposite of what was seen. The privileged-against-same-information
difference in A (1.3 nats, 95% interval 0.2 to 2.5) needs another explanation.

### 2.4 Rivals and other cells

- **No effect at all** fails in every arm.
- **The prediction-level mixture** (the review's alternative: the model's probability mixes the exact answer with the
  cell's success rate) also overpredicts: 5.4 against 1.8 nats on its own scale in the same-information arm, and 5.8 against 2.8
  in the privileged arm.
- **Finer cells** (object named in the history, object type, missed fact) were unusable in the goal-informative arms:
  most evaluation items sit in cells with fewer than five training successes or failures in some class. The missed-fact
  cell was usable for the randomized arm only, and gave the same prediction (0.22).

A limit on precision: matchless actions almost never succeed in training (often fewer than ten cases a verb), so the
predictions lean on the half-count smoothing. A factor-of-two error in those rare counts moves a prediction by about 0.7
nats, far less than the gap.

### 2.5 The effect is not uniform across items

The account says every item of the same verb shows the same effect. It does not. In every arm, failures decided by the
agent being in the wrong place show small effects and failures decided by what is in the receptacle, or what the agent is
holding, show large ones. For the take verb:

| Reason the take fails | Items | Same-information | Privileged | More exploration | Randomized |
|---|---|---|---|---|---|
| Agent is elsewhere | 414 | 1.00 | 1.75 | 1.70 | 0.63 |
| Object not there, or receptacle closed | 332 | 2.81 | 5.68 | 6.82 | 1.80 |
| Hands full | 49 | 2.23 | 5.02 | 5.65 | 1.11 |

(Nats; the prediction is the same in each column.) A had already reported this for one arm; here it holds in all.

### 2.6 Failures and successes

The additivity prediction, that the task line moves settled successes as much as settled failures, is roughly right for the
goal-informative arms (ratio 1.3 in the same-information arm, 2.0 in the privileged arm, not determined overall). It is
the only prediction of the account that comes close. It is not specific to it: any model that adds a task term to its
log-odds predicts it.

### 2.7 A2 (OLMo 2 7B, the same training samples; descriptive)

The effects are larger and closer to the predictions: same-information 4.42 against 9.87 nats, privileged 6.05 against
8.94, randomized 0.94 against 0.21. The order is again privileged above same-information, against the prediction.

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
| Settled effect, retried takes (nats) | 1.36, 2.22 | none | 2.67, 2.70 | 0.54, 0.52 | 1.57, 1.92 |
| Settled effect, carried objects (nats) | −4.43, −4.95 | none | 2.67, 2.70 | 0.54, 0.52 | 1.57, 1.92 |

(The coarse mixture column uses the empty-history fallback; the average-take fallback is close. The additive column
starts from the model's own neutral answers; starting from exact answers gives probability shifts of 0.)

- **Fraction learned.** The exact reader is outside tolerance overall and on long histories, and inside on histories of one
  or two steps (0.97 at the informative generator). So the models learn the training conditional in full where
  histories are common in training and less than half of it on longer ones. The additive bias is outside everywhere,
  because a constant cannot track a quantity that varies with the history. The mixtures are not determined.
- **Settled signs.** No fitted account predicts the negative sign for carried objects. All give every type the same sign.
- **Probability shifts.** Every account underpredicts the reported-lock shift and is outside tolerance on it.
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
- **The neutral-task fit** roughly agrees with the main fit, so the mixture's parameter does not obviously depend on the
  task line.
- **Q** is the most informative failure to fit. Two of its three seeds ignore most of the history at the uninformative generator
  (misreading rate about 0.9), yet Q shows no settled task effect. Misreading alone is not enough; there must also be a
  task dependence to fall back on.

## 4. Post hoc findings

None of these was pre-specified. Each needs a fresh test.

### 4.1 Training examples of the settled kind (B)

In the six arms whose data carry an excess, the settled probability shift falls as the number of training examples of that kind
rises (rank correlation −0.89 over 36 arm, generator and type cells). Reported locks had 23 to 32 examples and shifts
of 0.24 to 0.50 (about 0.28 with 150 to 170 examples). Retried takes had 109 to 275 examples and shifts of 0.05 to 0.24, and 0.00
with more than 670. Carried objects had more than 530 and shifts of about 0. Within types the correlation is −0.80 for locks and −0.70 for
retries. In the five arms without an excess, no shift exceeds 0.04, whatever the count.

So two things seem to be needed: an excess to borrow, and a kind of settled failure the model has not learned. This
is coarsening whose misreading rate depends on training support, close to the theory note's source (a), a positivity failure.
The cells are not independent (arms share data), and kinds differ in more than their counts. The effect of count is
best seen in one comparison: more exploration has about six times as many retry examples as the privileged arm, a similar
excess, and a retry shift of 0.00 against 0.18 and 0.24.

### 4.2 The same pattern within A's arms, but not between them

Across ten verb-and-reason cells of A's failures, the effect falls with the number of training failures of that kind in every
arm (rank correlations −0.64 to −0.75). The untrained backbone's effect on the same cells does not predict it (−0.16 to 0.03). But the
more-exploration arm has more failures of every kind than the other arms and larger effects, so count cannot explain the
difference between arms.

### 4.3 A's randomized-goal arm stops learning its bias away (A)

A scored six checkpoints. From the first to the end of training, the randomized arm's effect changes by −0.05 nats
(95% interval −0.50 to 0.40), while its probability shift falls about twelvefold (from 0.098 to 0.011). The bias is there from the first seventh of
training and training does not remove it; it only becomes invisible on the probability scale, because the model becomes surer of
failure. Our pre-registered "shortcut first" pattern (an early peak in probability shift) is present in 4 of 5 privileged, 5 of 5
same-information, 5 of 5 randomized and 1 of 3 more-exploration runs, but this makes it look like growing certainty
rather than a shortcut being unlearned.

### 4.4 A count rule that does not survive

A learning-dynamics argument (`theory_hypotheses_program.md`, section 3.2) predicted the negative carried sign and its size in B's
privileged arm (−3.8 and −4.3 predicted, −4.4 and −5.0 observed) from training counts alone. We do not claim it. The same rule
predicts about the same for Q, whose counts are identical, and Q shows −0.4 and −0.3; it also fails in the same-information and
replayed arms. The match in one arm was a coincidence, or depends on something the rule leaves out.

## 5. What this does and does not show

**Shows.** The coarse-reader account with uniform misreading does not give the size of A's effect (pre-specified), nor, descriptively,
its order across arms or its pattern across reasons. In B no one-parameter account fits all four quantities.

**Does not show.** That coarsening is wrong in general: a version whose misreading depends on the kind of settled failure fits B's
pattern, but it was built from that pattern. That training counts cause anything. Anything about models larger than 8B or other
environments. Nor is the failure of T1 a surprise: the pre-registration said it was nearly certain.

**Numbers examined.** Part A: five tests plus about 60 exploratory cells. Part B: 1,458 comparison rows, of which about 50 are
quoted here, chosen after reading.

## 6. Disclosures

- Part B's script was first written to clip log-odds at about ±14 nats, which would have distorted settled effects. It was fixed
  before any output was read (commit c2f17ea).
- While writing part A's code we saw one run's learning-curve values in a log line; they belong to the exploratory
  analysis in 4.3.
- Part B's data regeneration took about 25 minutes on a laptop.
