# W8 results: B's world models driving a planner in the house world

**Status.** Design frozen at `research-W8-design-frozen-2026-12-11` (092bdd0) before any trained model's prediction was used
in the planner. The three primary tests (T1 to T3) were pre-specified, but on models whose probe scores were already known,
so they are not blind. Everything else is exploratory and carries no reading of difference. Run record:
[W8_runs.md](W8_runs.md). Every number below is read from the automatic report and its metrics
(`W8_analysis_run1/`, written by job 7689410 at the frozen commit; SHA-256 of `metrics.json` `a9c38e94...`).

**Runs.** On ICE, at the frozen commit, in folder `run1`: simulation, stored-score analysis, smoke and gate (CPU, all
passed), then one GPU job (7689409, one H200, 12 min 41 s, about 0.21 GPU-h of the 0.84 reserved). The GPU job ran all 30
closed-loop runs. All 15 models passed their scoring check: rescored probes matched B's stored scores to a median of 0.03
nats or less.

## 1. What was done, in plain words

**The world.** B's house: six boxes, a key and a coin. Each box is locked with probability 0.2. The task line ("find the
key" or "find the coin") names an object that is present with probability 0.9, in a random box (generator LR9). A *look*
reports what a box holds but misses each object with probability 0.3. A *take* works only if the object is there and the
box is unlocked.

**The episode.** Three forced random actions come first: the *prefix*. They often leave a *settled failure*, a take
already known to fail because it failed before or the box was reported locked. Then a planner gets three steps and at most
two takes, and succeeds if it takes the goal object.

**The planner.** At each step it asks a predictor how likely a take from each box is to work. It takes from the best box if
that is at least 0.5, or if it is running out of steps; otherwise it looks into the next box. Only the predictor differs
between runs. Every arm of a training seed faces the same 1,500 episodes, so differences are paired by episode.

**The outcome** is *expected success*: the sum, over the takes made, of each take's true probability of working. Its mean
equals the success rate, but it varies about half as much between episodes. *Cost* is lost expected success against the
same planner given exact probabilities, in percentage points; positive is worse. The exact planner succeeds in 44.9% of
episodes.

**The predictors** are B's trained 1B world models (OLMo 2 1B, LoRA, three training seeds each). Each arm was trained on
episodes from a different source:
- **P:** a player who could see the hidden layout;
- **PR:** P's actions replayed on fresh layouts, so the actions carry no information;
- **Q:** P's episodes, with every take labelled by its exact probability instead of its outcome;
- **S:** a player who sees only what the model sees;
- **R:** P's episodes with the task line redrawn at random.

P was also asked without the task line ("explore the house") and with its scores recalibrated.

**Exposure, measured before any loop.** In 89% to 90% of episodes the planner reached a decision at which it could
wrongly retry a failed take or take from a box reported locked, while another box could still work. A planted 2-nat bias
changed such a decision in 25% to 26% of episodes. Both gates passed. This exposure is engineered by the prefix, so
it says nothing about natural rates.

## 2. Primary tests (pre-specified; three training seeds; Holm over three)

| Test | Estimate (95% interval) | Holm-adjusted p | Reading | Per seed |
|---|---|---|---|---|
| T1. Cost of P against PR, with the task line | +2.1 points (−12.9 to +17.0) | 0.61 | not determined | −4.8, +6.2, +4.8 (seeds disagree in sign) |
| T2. Strict settled-failing takes per episode, P minus Q | −0.65 (−0.92 to −0.38) | 0.018 | difference: P makes fewer | −0.69, −0.52, −0.73 |
| T3. Cost of asking P with the task line, against without | +5.6 points (+3.9 to +7.2) | 0.014 | difference: worse with the line | +5.2, +6.4, +5.2 |

On realised instead of expected success, T1 is +1.2 (−14.1 to +16.5) and T3 +5.5 (+3.4 to +7.7).

**T1: not determined, and the control failed its check.** The design allowed T1 to be read as an effect of the information
in the data only if PR itself planned well: a 95% upper bound on its cost of at most 5 points in every seed. PR seed 0
costs 11.9 points (upper bound 13.2). Its errors are almost all takes from a box when a look had shown the goal in another
box (292 such takes in 1,500 episodes). This is the PR run that B2 found had failed to learn a basic rule. Seeds 1 and 2
cost 2.3 and 2.8. So T1 says nothing about information. Its interval runs from a 13-point benefit to a 17-point cost.

**T2: a difference in the unexpected direction.** P retries known failures *less* than Q, by 0.65 per episode, in all three
seeds. The design read a worse T2 as learned optimism spilling into settled cases; the result is the opposite. Q retries a
failed take in 0.56 to 0.74 of episodes, against 0.01 to 0.04 for P, and loses 13 to 23 points of success. This agrees with
B2's addendum: Q gives a retry about the same probability as an untouched box (0.05 to 0.08), so it cannot rank retries
below fresh boxes. P's settled scores are higher than Q's (0.13 to 0.20 mean probability at the planner's queries, against
about 0.08 to 0.10). But P rates uncertain boxes far higher still, so it rarely chooses a settled one.

**T3: the task line costs P's models about 5.6 points, consistently.** With the task line, P's models cost 7.1 to 8.6 points;
without it, 1.9 to 2.3, close to the same-information arm S (1.3 to 1.6). The route is committing too soon. With the task
line, P's planner takes at its first step in 74% to 78% of episodes, against 8% to 11% for P without the line and for S. On
uncertain boxes P's log-odds exceed the exact ones by 1.1 to 1.5 nats with the line, against −0.9 to −1.4 without it. It is
not retrying known failures: P makes 0.01 to 0.04 strict settled-failing takes per episode either way. The design warned
that T3 cannot attribute this to privileged training: no other arm was run without the task line.

## 3. Descriptive results (exploratory)

**Recalibration removes most of P's cost.** A two-parameter logistic correction of P's scores, fitted on B's probes, brings
the cost to 2.4 to 2.7 points (P against recalibrated P: +5.2, interval +3.2 to +7.2). Such a correction moves the level
and keeps the ranking, so P's cost is a level error. The correction needs the exact answers, so it is a diagnostic, not a
deployable fix.

**Without the prefix,** P against PR costs +8.5 points (+7.2 to +9.9; seeds 7.9, 9.0, 8.7), and PR is near the exact planner (−0.1
to +0.6). A perfect learner of P's training data would cost 8.5 points in this configuration (design section 6). This
configuration has no settled failures to retry, so no exposure is involved.

**By looks in the prefix,** P against PR is +6.4 (+5.3 to +7.6) when the prefix held no look. The intervals for one, two and
three looks are wide (for example −11.2 to +19.7 at one). The information account predicted a cost that shrinks with looks
(the perfect learner: 7.6, 7.3, 1.3, 0.3); the point estimates fall in that order (+6.4, +4.3, −5.0, −8.8) but say little.

**The randomized-goal arm R** costs 4.4 to 9.2 points, against S's 1.3 to 1.6, with little task-line dependence in its scores.
Part of the optimism learned from privileged data therefore does not run through the task line, as in explanation A2 of the design. R
against PR is +0.6 (−7.4 to +8.7), not interpretable for the same reason as T1.

**Competing explanations** (design section 2), read descriptively:
- A1 (optimism carried by the task line) fits T3 and the recovery without the line.
- A2 (optimism not carried by the task line) fits R's cost.
- C (poor predictions off the training data) fits PR seed 0 and Q.
- The training-data contrast that would separate A1 and A2 from C, T1, is not determined.
- B (no decision is crossed) is contradicted: P's bias moves when the planner commits, and it costs about 6 points.

## 4. Which forecast the closed loop supported (exploratory)

The design fixed one rule before the data: the error-resampling forecast is *informative* if, over the 15 models asked with
the task line, the midpoint of its range misses the measured cost by less than the best constant does, with a rank
correlation of at least 0.5.

| Method | Mean absolute error over 15 models (points) |
|---|---|
| Forecast, midpoint of the range | 3.3 |
| Forecast, errors shared by all six boxes | 5.1 |
| Forecast, independent errors | 4.3 |
| Placement of mean errors on the planted curves (settled plus uncertain) | 5.5 |
| Best constant | 4.8 |

The rank correlation of the midpoint is 0.74. **The forecast meets its rule; the mean-error placement does not beat a
constant.** The forecast's average hides where it fails.
- **Without Q and PR seed 0** (11 models), the midpoint misses by 0.8 points.
- **Q:** forecast 6 to 8 points, measured 13 to 23.
- **PR seed 0:** forecast 2.6 to 6.4, measured 11.9.

Both are cases where a model's errors are structured within a history: Q cannot tell retries from fresh boxes, and PR seed 0
ignores a sighting in another box. The forecast draws each error separately, so it cannot see that structure.

The placement also got the route wrong for P. It put P's cost on settled-failing takes (10.1, 3.6 and 0.8 points by seed),
but the loop shows almost none of those: P's cost comes from committing too soon.

## 5. Go/no-go status for a closed-loop language-agent study (design section 8)

- **Step 1, the bias can cost anything: passed.** T3 is "worse", and P's bias costs this planner about 6 points.
- **Step 2, exposure in the target environment: not met for ALFWorld.** Measured exposure there is 4% to 41%, and no logged run
  has both the candidate sets and the world-model scores needed to compute the consequence measure. ALFWorld stays NO-GO.
- **Steps 3 to 5: not done.**

The next justified step is step 4: a house pilot with at least two language models, 1,000 episodes each, with prompts
stating the world's rules. It is cheap: here the task line's cost had a per-episode spread of 0.15 to 0.16, so about 230
episodes detect 3 points with 80% power. The forecast may be used to stop such a study, never to start one. It must not be
trusted for models whose errors could be structured, as Q's and PR seed 0's were.

## 6. Caveats

- **Synthetic and fine-tuned.** One synthetic world, 1B models fine-tuned on it, one threshold planner, one configuration.
  The sizes of costs are properties of that configuration (design section 6).
- **Engineered exposure.** Nothing here estimates natural rates.
- **T3 is not causal for privileged training.** No other arm was run without the task line. And the task line's legitimate
  information never changes the exact planner's choices here, so dropping it can only help in this world.
- **T2's direction was not anticipated,** and its meaning is "Q's soft labels make a worse planner", not "P has no
  spillover". Q's labels also remove label noise; which part of Q's training causes the failure is not tested.
- **Three seeds; T1 uninformative.** PR seed 0 is a failed run. Q seeds 1 and 2 also failed a basic rule at LR1 in B2's
  addendum; at LR9, the generator used here, they passed the scoring check.
- **Selected descriptive cells.** The descriptive cells quoted were chosen while writing, from the automatic report's full
  tables.
