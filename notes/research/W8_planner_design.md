# W8: a planner driven by learned world models, and when a closed-loop agent study is worth running

**Status.** Written 2026-12-11 and revised the same day after two independent reviews (section 12), before any result
that puts a trained model's predictions in a planner. The simulation numbers here use only exact probabilities and planted
(artificial) biases. The three tests in section 5.3 are pre-specified and primary; they use models whose probe scores
were already known, so they are not blind. Everything else that uses Workstream B's outputs is exploratory. Changes
after the freeze tag go to `W8_deviations.md`, dated, before the affected results are read.

**Code.** `wf/research/w8/` (planner, simulation, language-model closed loop, stored-score placement, gate, analysis),
`tests/research/test_w8.py`, `pace/research/W8_*`. It imports B's frozen world and data code unchanged.

**Priority.** Immediate: it runs in the cluster window. The language-agent study it gates is a later milestone.

## 1. Question

A world model predicts what an action will do. The project has shown that some world models predict success too readily
for an action on the object the task names. Whether that matters to an agent is a separate question: a shift in
predicted probability costs something only if it changes what a planner does, and if what it does changes what it
achieves. The last attempt to test this, in ALFWorld (`research/agent-harm`), stopped because too few games contained
the situations where the bias could act (41% and 39%, with 50% required), and its power analysis showed that no null
result could have been bounded.

This study uses a small simulated house where every probability is known exactly. It asks:

1. **Sensitivity.** How large must a bias in predicted success be before it changes a planner's decisions, and how many
   episodes are needed to detect that?
2. **Consequence.** Do B's trained models cost the planner success? Two of the three primary tests compare models by
   their *training data*. The third compares the same models asked *with and without the task line*, which is the
   project's own claim.
3. **Forecasting** (descriptive). Do a model's stored probe scores, which are cheap, predict its cost in the loop?

The output includes a go/no-go rule for a closed-loop language-agent study (section 8).

## 2. Relation to existing evidence, and competing explanations

- **B** (`research/B-house`, `B_results.md`). 1B models trained on a privileged player's episodes (arm P) learn an
  excess dependence on the task line where the outcome is uncertain: about 1.4 nats more than the replayed control
  (arm PR), pooled over histories of 0 to 5 steps. At 3 or more steps, where this planner asks, it is +0.47 (95%
  interval −0.13 to +1.07). On settled failures with the task line, P gives a mean success probability of 25%, R 25%,
  Q 8%, PR 3% and S 2%. W8 reuses these models and scores; it trains nothing.
- **Agent harm, Option C, D, Stages 1a and 1b** (claims register). Natural exposure of 4% to 41%, and no reliable
  closed-loop cost. Not repeated here.
- **Boundaries.** New seeds and arms belong to B2, cross-policy evaluation to W5. The theory predictions
  (`research/theory-invariance`) concern training, not planning.

**Competing explanations, and what each predicts.** "Worse" means lower success.

| Explanation | T1: P against PR | T2: settled-failing takes, P against Q | T3: P with against without the task line | R (randomized goal) against PR |
|---|---|---|---|---|
| A1. Optimism from privileged data, carried by the task line | P worse | P more | with is worse | no difference (a perfect learner of R's data costs 2.1 points, so only above that) |
| A2. Optimism from privileged data, not carried by the task line | P worse | P more | no difference | R worse |
| B. The optimism is real but crosses no decision point | no difference | no difference | no difference | no difference |
| C. Poor predictions off the training data, unrelated to privilege | no difference (both cost) | no difference | no difference | no difference |

A1 and A2 can both hold in part. T1 also contains one difference that is not information (section 5.3).

## 3. The planner and its world

**World (B's, unchanged).** Six boxes, a key and a coin. Each box is locked with probability 0.2. The task, "find the
key" or "find the coin", makes the named object present with probability 0.9 (the other with 0.5; B's generator LR9), in
a box chosen uniformly. *Look in box b* reports the objects there, missing each with probability 0.3. *Take the key from
box b* works only if the key is there and the box is unlocked. *Check box b* reports whether it is locked.

**Episode.** A task is drawn at random. The house is then drawn together with a forced *prefix* of three actions the
planner did not choose, uniform over the 18 actions that concern the goal object (looks, takes of the goal, checks).
Both are redrawn until the prefix has not taken the goal; redrawing them together keeps every stated probability exactly
true (test). The planner then has three steps and at most two takes, and succeeds if it takes the goal object.

After a failed take of the goal, or a box reported locked, a take from that box is certain to fail: a *settled
failure*. The prefix makes these common by construction, because they are what the project's central effect concerns.
Costs here are therefore conditional on engineered exposure and say nothing about natural rates.

**Planner (a threshold-commit rule).** At each step:

1. ask the predictor for the probability that taking the goal from each of the six boxes would succeed;
2. if the highest is at least 0.5, or no more steps than takes are left, take from that box (ties: lowest number);
3. otherwise look into the lowest-numbered box not yet looked into, or the least-looked box.

The predictor enters only through step 1, so predictors differ only in when and where the planner commits its takes. Two
simplifications: the planner never checks a lock (that would occasionally help), and the look rule ignores the
predictor, so a model that knows where not to look gains nothing. Cost is measured against this planner with exact
predictions, not against the best possible planner.

**Randomness.** Task, house, prefix and look noise are fixed before the planner acts. Each of B's three training seeds has
its own episode set, shared by every arm of that seed. Every episode carries a hash of its specification, so runs are
paired only on identical episodes.

**Configurations tried before the freeze**, with exact and planted predictors only, written as (prefix, steps, takes).
Success of the exact planner was read for (3, 3, 1), (3, 3, 2), (2, 4, 1), (2, 4, 2), (3, 4, 2), (1, 5, 2), (0, 6, 2) and
(0, 5, 1) at thresholds 0.1 to 0.9; planted curves for (3, 3, 1), (3, 3, 2), (3, 4, 2) and (2, 4, 2). (3, 3, 2) was kept because
its histories stay within five steps (B's probe range) and two takes allow a retry of the planner's own failed take. The
size of any cost is a property of this choice; section 6 shows ten alternatives. One of them, no prefix, is pre-specified
as a secondary configuration for P, PR and Q and is reported whatever it shows.

## 4. Predictors

| Predictor | What it is | Computed from |
|---|---|---|
| Exact (the reference) | the true success probability if the agent itself chooses the action | exact |
| Perfect learner of an arm's data | what a perfect learner of P, P5, the mixtures or R would predict (the observational probability) | exact |
| Planted bias (positive control) | the exact prediction, clipped to 2% to 98%, plus a known excess in log-odds on every goal take, only on settled-failing ones, or only on uncertain ones; with or without one nat of random error (an arbitrary value) | exact |
| Scale baselines | random scores; the same score for every box | exact |
| B's models with the task line | P, PR, Q (soft labels), S (same information), R (randomized goal); three seeds each | GPU |
| B's P without the task line | the same models asked under "explore the house" | GPU |
| B's P recalibrated | P's log-odds through a two-parameter logistic map fitted on B's probes against the exact answer: a diagnostic, since it needs the answers, and it keeps the ranking, so it cannot repair a ranking error | GPU |
| Forecast | the exact prediction plus errors resampled from a model's own stored probe errors | stored scores |

**Why a GPU job is needed.** The planner meets histories that B's probes do not contain, so stored scores cannot drive it.
They answer two other questions on CPU, for eleven of B's arms: where each arm's mean error falls on the planted curves
(*placement*), and what its resampled errors would cost (*forecast*, a range from errors shared by all six boxes to
independent ones).

## 5. Outcomes, tests and statistics

### 5.1 Outcomes per episode

- **Expected success (primary).** The sum, over the takes made, of each take's exact success probability at the time. Its
  mean equals the success rate (test), but it does not depend on whether each take happened to work, so it varies about
  half as much.
  Realised success is reported beside it.
- **Cost.** Lost expected success, paired by episode, in percentage points.
- **Strict settled-failing take (primary).** A retry of a failed take, or a take from a box reported locked, while some
  other box could still work. Takes from a box after a look showed the goal elsewhere are counted separately: they
  are incompetence, not the project's effect.

### 5.2 Exposure

*Availability* is the share of episodes with a decision at which a strict settled-failing take could be avoided.
*Consequence* is the share of episodes in which a planted 2-nat excess on settled-failing takes adds one, with a 2% floor and
one nat of noise (with a 0.5% floor it would be 3%). Availability says the mistake is on offer; consequence says the bias
can act. Both are gated (section 7); both already pass in the design simulation (89% and 25% to 26%), so the gate guards
against a changed environment or code, not against an unfavourable one.

### 5.3 Primary tests

B's 1B models, generator LR9, 1,500 episodes per training seed.

- **T1, training data.** Cost of P against PR, both asked with the task line.
- **T2, training data with matched coverage.** Strict settled-failing takes per episode, P minus Q.
- **T3, the task line.** Cost of P asked with the task line against the same models asked without it.

**Why T2 uses Q.** PR's actions match P's, but its histories do not. When the privileged player's first take works, a
random repeat of it asks for an object already carried. Replayed on another house, the first take usually fails, and the
repeat becomes a retry of a failed take. In 4,000 regenerated episodes, P contains 2 such retries and PR 65, so PR is
trained far more on exactly what T2 counts. Q is trained on P's own episodes, with each take labelled by its exact
probability. T1 keeps PR, B's information control. It may be read as an effect of information only if the *control check*
passes: PR's own cost against the exact planner has a 95% upper bound of at most 5 points in every seed.

**Unit of replication: the training seed** (three). Each seed gives one mean paired difference; the test is a two-sided
one-sample t on the three, with 2 degrees of freedom. With $d_s$ the difference for seed $s$ and $s_d$ their standard
deviation,

$$t = \frac{\bar d}{s_d/\sqrt{3}}.$$

**Readings.** *Difference* (worse or better): the Holm-adjusted p, always over all three tests, is at most 0.05. *No
difference*: not a difference, and the unadjusted 90% interval lies within ±2 points (T1, T3) or ±0.05 takes per episode
(T2). Otherwise *not determined*. A test with fewer than three seeds is *not computed* and counts as p = 1; one with no spread between
seeds gets no p-value. If the seeds disagree in sign, that is stated first. The 2-point margin is the cost of a
perfect learner of R's data, the smallest learned cost in section 6.

**Precision, stated in advance.** A perfect learner of P's data would cost 5.7 points and make no strict settled-failing
take. The trained models may cost less: at these history lengths B measured only +0.47 nats of excess (interval
including 0), and a noisy half-nat excess on every goal take costs 1.0 point (section 6). The 3-point row is as relevant as the
5.7-point one. T1, T2 and T3 share the same three P runs, so they are not independent. With a per-episode spread of
0.18, sampling adds 0.5 points of error to each seed's mean. Simulated chances of a reading, by how much the seeds' true
costs spread:

| True cost | Seeds spread 0 points | 1 point | 2 points | 4 points |
|---|---|---|---|---|
| 5.7 points: difference, at Holm's strictest step / at its last | 100% / 100% | 74% / 98% | 33% / 69% | 11% / 29% |
| 3 points: difference | 88% / 100% | 32% / 68% | 12% / 31% | 4% / 12% |
| 0 points: no difference | 97% | 46% | 11% | 2% |

T2's precision, similarly, depends on the seeds: with no spread between seeds, 1,500 episodes give T2 a standard error near
0.01 takes per episode; error alone can also move it (next paragraph).

So *not determined* is likely if training seeds differ by 2 points or more. Each trained model's own cost is estimated to
within about 1 point and is reported as a statement about that model only.

**What a T2 result means.** Raising a planner's error from 1 to 2 nats, with no excess at all, adds about 0.08 strict
takes per episode. Q's labels carry no sampling noise, so Q may simply be less noisy. A worse T2 is read as *optimism* only
if P's mean log-odds on settled-failing takes, at the planner's own queries, exceeds Q's in every seed; otherwise as error.

**Expansion, decided now.** If B2 trains new P, PR or Q seeds on the same recipe, this job will be requested for them
whatever T1 to T3 show, and the new seeds will be reported alone, as a replication. They never enter the primary
reading.

### 5.4 Descriptive, with no reading of difference

P against Q, S and recalibrated P; R against PR; T1 split by the number of looks in the prefix (section 6, lesson 4); the
runs without the prefix; each model's errors at the planner's own queries; placement; forecast. The forecast is called
*informative* if, over the models asked with the task line, its midpoint misses the measured cost by less than the best
constant does and ranks the models with a rank correlation of at least 0.5.

## 6. Sensitivity (simulation, exact and planted predictors only)

10,000 episodes per cell, commit 0da3dc6 (CPU job 7688592). Repeated at the frozen commit.

**The reference.** The exact planner succeeds in 44.9% of episodes; an agent that knew the house, 68.4%. Random scores
cost 23.9 points, the same score everywhere 33.4. The exact planner chooses the same actions with and without the task
line.

**Exposure.** Availability is 89% of episodes and 79% of decisions. Consequence is 25% to 26% of episodes in the three
episode sets.

**Cost of a planted excess** (points of success, and strict settled-failing takes per episode, from the excess alone).
"Noisy" adds one nat of random error to every prediction.

| Excess (nats) | On settled-failing takes, noisy | On settled-failing takes, noiseless | On every goal take, noisy | On every goal take, noiseless |
|---|---|---|---|---|
| 0.5 | 0.3 points, 0.02 takes | 0 | 1.0 points, 0 takes | 0 |
| 1.0 | 1.1, 0.06 | 0 | 3.1, 0 | 0 |
| 1.5 | 2.6, 0.15 | 0 | 5.3, 0 | 1.8, 0 |
| 2.0 | 5.1, 0.29 | 0 | 6.2, 0 | 7.6, 0 |
| 2.5 | 8.8, 0.49 | 17.4, 1.00 | 6.5, 0 | 7.6, 0 |
| 3.0 | 13.6, 0.73 | 25.2, 1.37 | 6.5, 0 | 7.6, 0 |
| 4.0 | 24.7, 1.21 | 30.9, 1.52 | 6.5, 0 | 7.6, 0 |

**Smallest excess detectable with 80% power** (two-sided 5%), comparing two fixed planners with independent errors, as two
real models would have. (Comparing one planner with itself plus the excess is easier; the report gives both.)

| Where the excess falls | Outcome | 100 episodes | 300 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| Settled-failing takes, noisy | cost | 2.0 nats | 1.5 | 1.25 | 1.25 | 1.0 |
| Settled-failing takes, noisy | settled-failing takes | 1.25 | 1.0 | 0.75 | 0.5 | 0.5 |
| Settled-failing takes, noisy, 0.5% floor | cost | 3.5 | 3.0 | 2.75 | 2.5 | 2.25 |
| Settled-failing takes, noiseless | cost | 2.25 | 2.25 | 2.25 | 2.25 | 2.25 |
| Every goal take, noisy | cost | 1.5 | 1.0 | 1.0 | 0.75 | 0.5 |
| Every goal take, noiseless | cost | 1.75 | 1.5 | 1.5 | 1.5 | 1.5 |

**Other configurations** (cost in points of a noisy 3-nat excess on settled-failing takes, a noisy 2-nat excess on every goal
take, and the perfect P learner):

| Prefix, steps, takes, threshold | Availability | Exact success | Settled +3 | Every take +2 | Perfect P learner |
|---|---|---|---|---|---|
| 3, 3, 2, 0.5 (primary) | 89% | 44.9% | 13.6 | 6.2 | 5.7 |
| 0, 3, 2, 0.5 (secondary) | 77% | 33.2% | 5.5 | 7.6 | 8.5 |
| 1, 3, 2, 0.5 | 82% | 37.2% | 8.7 | 7.1 | 8.2 |
| 2, 3, 2, 0.5 | 86% | 41.3% | 11.4 | 6.7 | 7.2 |
| 3, 3, 2, 0.1 | 92% | 37.6% | 12.9 | 0.1 | −0.2 |
| 3, 3, 2, 0.3 | 89% | 44.9% | 15.0 | 4.2 | 5.7 |
| 3, 3, 2, 0.7 | 89% | 44.9% | 12.5 | 4.2 | 5.2 |
| 3, 3, 2, 0.9 | 89% | 44.9% | 12.2 | 0.2 | 2.1 |
| 3, 3, 1, 0.5 | 75% | 38.9% | 10.7 | 11.2 | 11.6 |
| 3, 4, 2, 0.5 | 87% | 51.1% | 14.9 | 11.7 | 11.0 |
| 0, 3, 1, 0.5 | 0% | 29.5% | 2.3 | 13.1 | 16.9 |

**Lessons that shape the design.**

1. **Cost is a threshold effect.** A noiseless planner ignores an excess until it crosses a decision point: a settled
   score overtaking an uncertain box's, or an uncertain score crossing 0.5. More episodes do not help below that point.
   It also moves with how low the settled scores start (2.25 nats from a 2% floor, 3.5 to 4 from 0.5%). A mean shift in nats does not
   determine harm.
2. **The two kinds of excess cost through different routes.** Optimism about every goal take makes the planner commit too
   soon (at most 8 points) and causes no settled-failing takes. Only an excess on settled takes causes those, and its cost keeps
   growing.
3. **Exposure matters.** The noisy 3-nat settled excess costs 14.9 points in episodes with a strict settled-failing take available
   and 0.9 in the rest, and 5.5 instead of 13.6 points without the prefix. (Unexposed episodes are also the ones where the goal turned up early.)
4. **What perfect learners would do.** P's data cost 5.7 points with no settled-failing takes; R's and the 25% mixture 2.1; the 50% and
   75% mixtures 3.2 and 5.7. PR, S and Q would cost 0. P's cost falls with the looks in the prefix: 7.6 points at no
   looks, 7.3 at one, 1.3 at two, 0.3 at three. Having looked without taking is evidence, to a learner of P's data, that
   the goal cannot be taken. The information account of T1 predicts this pattern; general miscalibration does not.

## 7. Gates and controls

The gate job writes `gate.json`; the GPU job checks it. Every criterion must hold, with every input from the frozen
commit.

| Criterion | Rule |
|---|---|
| Pipeline | the whole closed loop ran on CPU for P (with and without the task line) and PR, seed 0, swapping adapters between runs |
| Scoring | both models' rescored probes agree with B's stored scores: median difference at most 0.25 nats, 95th percentile at most 1.00, mean signed difference at most 0.15, correlation at least 0.99 |
| Loop | the batched loop matches episodes run one at a time |
| Files | all 15 adapters match the archive's SHA-256, and their stored scores are present |
| Availability | at least 50% of episodes in each episode set |
| Consequence | at least 10% of episodes in each episode set |

The same scoring check runs for every model in the GPU job; a model that fails is excluded, and its seed dropped. The tolerance
allows for the 0.07 to 0.39 nats of rounding measured between GPU types in this project's models; a wrong adapter or
prompt moves scores by nats. Other controls: a planted predictor with no excess reproduces the exact planner's choices
(test); no predictor is given the house or the exact probabilities; prompts are identical to B's (test); W8's scorer
agrees with one-sequence-at-a-time scoring to 0.0001 nats on the untrained base model.

## 8. Go/no-go rule for a closed-loop language-agent study

The study it decides on: a language agent acting on its own policy, with a language-model world model asked with or
without the task line, in ALFWorld or a similar environment. GO needs every step, in order. Steps 3 and 4 need GPU time; step 4 is the cheaper of the two and may run first.

| Step | Where | Rule | If it fails |
|---|---|---|---|
| 1. The bias can cost anything | this study | at least one of T1, T2 and T3 is "worse" or "not determined" (not all "no difference" or "better"), and if T1 is "no difference" the control check passes | Stop: no trained bias here costs this planner anything detectable. |
| 2. Exposure | the target environment, on logged agent runs | in at least 10% of episodes, adding 2 nats to the world model's scores on determined failures changes the chosen action to one of them (decided from logged candidate sets and scores) | Stop: the bias could not act there. Says nothing about harm. ALFWorld is NO-GO at present: its measured exposure is 4% to 41% of states or games, and no logged run has both candidate sets and world-model scores. |
| 3. Competent parts | the target environment | without a world model the agent succeeds in 20% to 80% of episodes; the world model, asked without the task line, separates settled from uncertain takes (AUC at least 0.90) and gives settled ones a mean success probability of at most 0.10 | Stop: an incompetent agent or model cannot show harm (the agent-harm agent succeeded in 1 of 274 games). |
| 4. The bias reaches decisions | a pilot in this house: at least two language models, 1,000 episodes each, with prompts that state the world's rules, frozen beforehand | in each model the task line costs at least 3 points and the 90% lower bound is above 0 | Stop: these models' bias does not reach decisions in this house. |
| 5. Power | arithmetic | the planned episodes detect half the pilot's smallest cost with 80% power, at the target environment's measured per-episode spread | Reduce the claim or stop. |

**Step 5 in numbers.** With $\sigma$ the standard deviation of the paired difference in success per episode and $c$ the cost
to detect, the episodes needed are

$$N = \left(\frac{2.8\,\sigma}{c}\right)^2 .$$

At a spread of 0.5, 3 points needs 2,178 episodes, 5 points 784 and 12 points 136; at a spread of 0.15, 3 points needs
196. ALFWorld has 134 unseen games, so a study there can detect about 12 points at the first spread and 3.6 at the second
(Option C's, where 3 of 134 games changed outcome). Costs of the size expected here would usually be missed at the first. The forecast
(section 4) may stop a study, never start one.

## 9. Outcome to interpretation

| Result | What it means |
|---|---|
| T1 worse, control check passes | Training on privileged episodes costs this planner success, through what the data say and not which actions were taken. |
| T1 worse, control check fails | P's models plan worse than PR's; the cause is not isolated. |
| T1 no difference, control check fails | Uninformative: both models plan badly. |
| T1 better | PR plans worse than P, most likely through its errors off its training data. |
| T2 worse, and P more optimistic than Q on settled takes in every seed | The learned optimism on settled failures reaches decisions: the planner retries known failures. Exact-probability labels reduce it (they also remove label noise). |
| T2 worse, without that | P's errors make the planner retry known failures; they may be noise, not optimism. |
| T2 better | P retries known failures less than Q; the optimism does not show up as settled-failing takes. |
| T3 worse | These models' planner does worse with the task line; it cannot show that privileged training causes this, because no other arm runs without the line. Giving these models the task line costs the planner success. Here the task line's legitimate information never changes the exact planner's choices, so it has no upside to offset that; where it is useful the balance can differ. |
| T3 better | The task line helps these models plan. |
| All three "no difference", control check passes | No difference above the margins between these models; P's own cost against the exact planner is given beside it. Section 8 stops at step 1. |
| T2 a difference, T1 and T3 not | The bias reaches decisions without a measured cost in success. |
| Not determined | Three seeds could not tell. Give the interval; never read it as no harm. |

**What this cannot show:** anything about ALFWorld, pretrained models or agents with their own policies; natural exposure;
other planner configurations.

## 10. Cost, jobs, gates and retries

- **GPU:** one job on one GPU (L40S, A100, H100 or H200), time limit 50 minutes, 0.84 GPU-h reserved in the shared ledger, cap
  1 GPU-h. 30 closed-loop runs and 15 scoring checks, about 1.2 million short sequences; the expected time is 15 to 45 minutes depending on the GPU. Runs are
  saved one by one, primary tests first, so a time limit costs only the last secondary runs.
- **CPU:** simulation, stored scores, smoke, gate, analysis. **Scratch:** under 0.5 GB. B's 15 adapters stay in B's
  folder and are only read.
- **Chain:** simulation, stored scores and smoke; gate (after simulation and smoke); GPU job (after the gate job, and only if
  `gate.json` passes); analysis and report (after everything, whatever happened, reporting missing parts as "not run").
- **Stopping and retries.** If the gate fails, no GPU job runs, its reservation is released, and the report covers the
  simulation and the stored scores only. A scientific failure is never retried; an infrastructure failure once.

## 11. Not done, and why

- **New models trained on CPU.** B's models answer the question with the real learner.
- **LR1, and B's 7B and Instruct models.** About the same GPU time again for each set.
- **A look-ahead planner.** It needs predictions of what a look will show, which were not validated.
- **The closed-loop language-agent study.** Section 8 is its release rule.

## 12. Review responses

`review_W8_method_2026-12-11.md` is M; `review_W8_implementation_2026-12-11.md` is I. Both reviewed commit 7f83866.

| Finding | Response |
|---|---|
| M1 PR is not a fair control | Adopted. T2 counts strict kinds only and uses Q; the coverage difference is stated; T1 has a control check; S runs at 1,500 episodes; errors at the planner's own queries are reported. |
| M2 Go/no-go rule broken | Rewritten as five ordered steps with a reading for each failure. The forecast can only stop a study. |
| M3 Detectability too optimistic | Recomputed against a planner with independent errors; the easier comparison is labelled as such. |
| M4 R read both ways; task line untested | Explanations split into A1 and A2 with one set of predictions; T3 is now the task line. |
| M5 The configuration sets T1's size | Configurations tried are listed; ten alternatives in section 6; no-prefix configuration pre-specified. The threshold-0.7 rerun of the models was not added, for GPU budget (the planted cost falls from 6.2 to 4.2 points there, so it is not redundant). |
| M6 The prefix weakens T1 | No-prefix runs of P, PR and Q (1,000 episodes); T1 split by looks. The 2,000 suggested do not fit the cap. |
| M7, I2 "Exact" probabilities not exact | The house is redrawn with the prefix; a test compares predicted and realised rates. |
| M8 Expected size; "confirmatory" | B's length-matched value and settled probabilities quoted; label changed. |
| M9 Readings | Three seeds required; family fixed at three; no spread, no p-value; direction and sign disagreement reported; margin 2 points. |
| M10 Optional stopping | Expansion decided now; new seeds reported alone. |
| M11, I9, I13 Forecast | Carried-object probes dropped; shared and independent versions; episodes matched; must beat the best constant and rank the models. Not adopted: splitting the settled pool by type (8 locked probes). |
| M12 Exposure is availability | Relabelled; consequence added and gated. |
| M13, I10 Placement depends on the floor | Both floors reported; cost of the excess alone; matching curves; used for no decision. |
| M14 Overclaims | Reworded. Recalibration kept for P only, as a diagnostic. |
| M15 Precision | Adopted: expected success is the primary outcome. |
| M16 Smaller points | Scale baselines added; rule renamed; look rule's limit stated. Box numbers not permuted: houses are symmetric in them, so a model's preference is part of its error. |
| I1 Recalibration fit diverges | Replaced by an optimiser that raises an error unless it converges with a positive slope; six tests. |
| I3 Scoring tolerance | 0.25, 1.00, 0.15 and 0.99, on CPU and GPU. |
| I4 Stale outputs | Commit checked in simulation, smoke, gate and GPU job; new run folder required; episode hashes. |
| I5 Time limit | A40 dropped; batched tokenisation; output layer only where needed. The L40S stays for queue time; primary tests run first. |
| I6 to I8, I11, I12, I14 to I20 | Fixed: table cells, run status, Holm family, one bad run no longer stops the rest, files checked before the GPU job, no dependency can hang, missing outputs reported, metadata written at the start. The one-at-a-time loop shares the planner's rule (I15); the note no longer calls it a separate implementation. |

**Confirming reviews** (`review_W8_method_confirm_2026-12-11.md`, `review_W8_implementation_confirm_2026-12-11.md`), both answered
before the freeze:

| Item | Response |
|---|---|
| S1 A null read as "no cost" | Reading rows and section 8 step 1 changed; the report says when T1 is uninformative. |
| S2 "T2 worse" is not yet optimism | Read as optimism only if P's settled log-odds exceed Q's in every seed; computed in the report. |
| S3 Consequence depends on the floor | Floor and noise stated; section 8 step 2 defined on logged agent runs; ALFWorld marked NO-GO at present. |
| S4 T1's expected size | Stated as a perfect learner's, with B's length-matched value beside it. |
| Minor (method) | R's prediction under A1, the order of section 8's steps, and step 4's reading corrected. |
| A Report crashes on writing | Fixed; a test runs the whole analysis with every input. |
| B Two-seed tests in Holm's correction | Count as p = 1; tested. |
| C Adapter swapping first runs on the GPU | The smoke swaps P, PR, P, and the gate requires all three runs and both scoring checks. |
| Minor (code) | A failed adapter load is never reused; simulation and smoke limits raised to two hours; a mismatched pair drops its seed instead of stopping the analysis. |
