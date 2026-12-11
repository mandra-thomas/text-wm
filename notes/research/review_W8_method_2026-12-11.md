# W8 planner study: independent methodological review before the freeze

**Date.** 2026-12-11. **Reviewed at** commit 7f83866 (`notes/research/W8_planner_design.md` and
`wf/research/w8/{planner,sim,lm_loop,offline,analysis,gate}.py`), against B's design, B's results note,
`wf/research/house/{world,data}.py` and the agent-harm design's readout.

**What was not touched.** No stored per-probe model score was opened, and nothing was read from the run archive. The
simulations below use only exact predictors, planted predictors, and training episodes and probe histories regenerated
from B's world code. Statements about B's trained models come from the published results note.

**Verdict.** Do not freeze yet. Four findings are blocking: the replayed control is not a fair control for T2 (and is
not shown to be one for T1); the headline power table assumes a pairing that no real contrast has; the go/no-go rule
does not do what it says; and two sections read the same result in opposite ways. All can be fixed without new
training and with little compute.

| Number | Finding | Severity |
|---|---|---|
| 1 | P and PR differ about 30-fold in how often they were trained on the settled failures T2 counts; error spread alone can also produce T1 and T2 | BLOCKING |
| 2 | The go/no-go rule is partly vacuous, partly impossible to compute, and too imprecise for its own threshold | BLOCKING |
| 3 | The "smallest detectable excess" table assumes identical noise in both planners | BLOCKING |
| 4 | Sections 2, 6 and 9 contradict each other about the R arm; none of T1 to T3 tests the goal line | BLOCKING |
| 5 | T1 is one yes/no decision per episode, and its size is set by the planner configuration | SHOULD-FIX |
| 6 | The forced prefix weakens the bias it is meant to expose, and flips its sign in some episodes | SHOULD-FIX |
| 7 | "Exact" probabilities are not exact: the prefix redraw selects on the layout | SHOULD-FIX |
| 8 | The expected T1 size and the "confirmatory" label ignore what B already published | SHOULD-FIX |
| 9 | Readings: two-seed tests, shrinking Holm family, no direction, no rule for disagreeing seeds, unjustified margin | SHOULD-FIX |
| 10 | The expansion is optional stopping unless its trigger and role are fixed | SHOULD-FIX |
| 11 | The forecast's construction and its adequacy rule | SHOULD-FIX |
| 12 | Exposure measures availability, not exposure to the bias, and the gate cannot fail | SHOULD-FIX |
| 13 | Positive controls and stored-score placement depend on an arbitrary floor and noise level | SHOULD-FIX |
| 14 | Overclaims in the interpretation table and elsewhere | SHOULD-FIX |
| 15 | A free precision gain is being left out | MINOR |
| 16 | Smaller points | MINOR |

## BLOCKING

### 1. PR is not a fair control for this planner

**What is wrong.** The design says PR's "actions are the same but carry no information about the state", so P minus PR
isolates information. The actions are the same, but the histories are not, and T2 counts takes in exactly the histories
where they differ most. When the privileged player's first take works, a later random repeat of it is a take of a
*carried* object. Replayed on a fresh layout the first take usually fails, so the same repeat becomes a *retry of a
failed take*, with the failure shown. I regenerated 4,000 seed-0 LR9 training episodes per arm and counted takes of the
named goal object (one draw of the replay, not B's own replay stream):

| Situation at a take of the goal object | P | PR | S |
|---|---|---|---|
| Retry of a take that already failed | 2 | 65 | 14 |
| Box reported locked | 3 | 8 | 3 |
| Goal seen by a look in another box | 22 | 92 | 87 |
| Object already carried | 467 | 89 | 110 |
| Goal seen by a look in this box | 18 | 18 | 1,154 |

PR is directly trained, about 30 times more often than P, that a retried take fails. P almost never sees one. A
positive T2 is therefore predicted by plain coverage of settled failures, with no privileged-information mechanism and
no goal bias. The statement in section 5.3 that "any positive T2 would be learned spillover" is wrong.

There are three further problems.

- **PR may simply be a bad model off its support.** B's results note flags two of three PR runs at LR9, with PR seed 0
  the worst in the grid (0.34 nats from its own reference, which is the interventional one), and attributes this to
  extrapolation to random-tester histories. The planner's prefixes are random-tester-like. The last row of the table
  shows that PR, P and Q have about 64 times fewer examples than S of "seen here, so take it", which is the planner's
  main route to success after a look. A bad PR biases T1 toward zero or negative.
- **Error spread alone moves both outcomes.** With planted predictors that have *no* excess, over 1,000 paired episodes,
  raising per-query noise from 1 to 2 nats costs 5.2 points and adds 0.08 settled takes per episode. Going from 1 to 1.5
  nats costs 2.6 points and adds 0.02. These are the size of the expected T1 and above the T2 margin. If P's scores are
  merely noisier than PR's on these histories, T1 and T2 read "difference".
- **T2 counts a third kind of error.** Section 5.2 ties the strict kinds (retry, locked) to the project's effect, but T2
  also counts "seen elsewhere", which is failure to use a look, that is, incompetence.

**Why it matters.** T1's and T2's stated reading, "through the information in the data rather than the actions", would
not follow from a positive result.

**Fix.**

- Publish the coverage table above, from B's actual training streams, in section 5.
- Restrict T2 to the strict kinds and report "seen elsewhere" beside it.
- Change T2's comparison to Q minus P, or require it. Q is trained on P's own trajectories, so its settled-failure
  coverage is identical and only the labels differ. If P minus PR stays, read it as "information plus the settled-failure
  coverage that goes with it".
- Add a control-adequacy rule: T1 and T2 carry the information reading only if PR's own regret against the exact planner
  has a 95% upper bound below a stated value in each seed. Otherwise the reading is "control not adequate".
- Run S, the only arm shown to be competent, at 2,000 episodes rather than 600, and report P minus S beside T1.
- For every model, report the spread of its log-odds error at the planner's own queries, by stratum, beside T1 and T2.

### 2. The go/no-go rule in section 8 does not work

The rule is the study's stated output, so each defect matters.

- **Condition 1 cannot fail in this world.** I measured strict exposure of 78% with *no* prefix. Any planner with two
  forced takes that fails the first has an "avoidable" retry on offer. Section 8 also uses the looser "avoidable"
  measure, while section 7 gates on "strict".
- **Condition 2 is undefined for the models it targets.** B's probe prompts state no rules, because B's models learned
  them. A pretrained model cannot know that locked boxes refuse takes or that looks miss. No prompt is specified, and AUC
  says nothing about level, while the planner uses a fixed probability threshold.
- **Condition 3's power clause adds nothing.** At a per-episode standard deviation of 0.45, 3 points needs about 1,770
  episodes, so a planned 2,000 always passes once the 3-point clause does. Nor is this power for a replication: it treats
  episodes, not models, as the unit, against section 5.3.
- **The fallback pilot cannot decide.** With 100 episodes the standard error is 4.5 points, against a 3-point threshold.
  A model with zero true cost passes "at least 3 points" 25% of the time, and one with a true 6-point cost fails 25% of
  the time. The study's own table says 100 episodes detects nothing below 2.5 nats.
- **The adequacy rule is looser than the decision it serves.** It allows an error of 6 points in one run and 3 on average,
  to support a 3-point decision. It validates *regret*, while the condition needs the *aware-minus-blind difference*. It
  validates on B's fine-tuned models and is then applied to pretrained ones.
- **Condition 4 contradicts its own preamble.** All four are to be "computed by machine before the closed-loop job", but
  this one runs "in the same job". It also does not say which noise or floor the planted predictor has, and that choice
  decides the result: by section 6's table a 2-nat settled excess costs 0 without noise and 5.5 points with it. This is
  the easiest place to game the rule.
- **The aware-minus-blind contrast is tilted by construction**, as section 9 admits, so a GO would be a decision to run a
  test whose favourable direction is known.
- **The NO-GO reading is wrong for conditions 2 and 4.** An incompetent model does not show that "this planner would not
  show a cost of the bias".

**Fix.** Rewrite section 8 as follows.

- Replace condition 1 with a decision-relevant measure computed from a planted predictor at fixed settings: for example,
  at least 10% of episodes change a *consequential* action under a 2-nat settled excess.
- Give the prompt and a level criterion in condition 2.
- For condition 3, require the *lower* 90% bound of the estimated cost to exceed 0 and its point estimate to exceed 3
  points, from at least 1,000 pilot episodes (the GPU cost is small), and require at least two models.
- Drop the forecast as a route to GO. Allow it only as a NO-GO screen.
- Fix floor and noise for condition 4, and run it on CPU beforehand.
- Give a separate reading for each failed condition.

### 3. The detectable-excess table answers a question nobody will face

**What is wrong.** In section 6 the planted predictor and its no-excess baseline receive *the same* noise draws. Two real
predictors (P and PR, or aware and blind prompts) do not share their errors. I repeated the 1-nat settled, noisy case
with the baseline's noise and with independent noise. The per-episode standard deviation of the success difference is
0.06 with shared noise and 0.52 with independent noise.

**Why it matters.** Section 1's first question ("how many episodes are needed to detect that?") is answered by this table.
With a standard deviation of 0.5 and the costs the design itself reports, the smallest detectable settled, noisy excess
on success is roughly as below. This is a hand calculation from the 80%-power multiplier of 2.8 standard errors; real
contrasts of one model under two prompts will lie between the two rows.

| Episodes | 100 | 300 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|
| Design's table (shared noise), nats | 2.5 | 1.5 | 1.25 | 1.0 | 0.75 |
| Independent noise, nats | about 3.0 | about 2.5 | about 2.5 | about 2.0 | about 2.0 |

**Fix.** Recompute with independent noise streams as the main table, keep the shared version as a labelled best case, and
say that both concern one fixed predictor pair and not replication over models. "Closer to a real model" for 1 nat of
noise is unsupported and should read "an arbitrary value".

### 4. The design contradicts itself about R, and its primary tests do not test the goal line

**What is wrong.** Section 2 says that if the learned *goal* excess does the harm (explanation A), R's regret should be
"about as large as P". Section 9 says that "P and R both worse than PR" means the harm is *not* specifically the goal
line. The same result is thus evidence for A and against A. Section 6 adds a third position: a perfect learner of R's
data costs 2.2 points and of P's 5.7, so R should be well below P. Explanation C predicts regret for R as well, so the R
column separates nothing.

Explanation A is also not what T1 to T3 test. All three hold the task line fixed and vary the training data. The only
comparison that varies the task line (P blind) is exploratory, at 600 episodes. T1 cannot separate "goal excess" from
"a privileged player's takes succeed 70% of the time, so every take looks good".

**Why it matters.** The project's claim is about the task line. A positive T1 will be read that way, and the design
invites it.

**Fix.**

- Rename A as "level optimism from privileged data" and split it into A1 (through the task line) and A2 (not through it).
  Under A1, P is worse than PR, R is near PR, and P blind is near PR. Under A2, P and R are both worse than PR and blind
  does not help. Make section 9 agree.
- State in section 1 that the primary family tests the *training data*, not the task line.
- If the task line is wanted in the family, run P blind at 2,000 episodes and replace T3 with it. T3 is largely redundant:
  it and T1 share the same three P runs, so if PR and Q are both near exact the two estimates are nearly the same number.

## SHOULD-FIX

### 5. T1 is one threshold crossing per episode, and the configuration sets its size

With three steps and two takes, rule 2 forces a take whenever steps left are no more than takes left. So the threshold is
consulted only at the first step (and at the second if the first was a take). The whole planner is "look once, or not,
then take twice". Over 1,500 episodes, *all* of the exact P learner's regret (5.2 points) comes from episodes where it
takes at step 1 and the exact planner looks. Regret elsewhere is exactly zero. This is why the level cost saturates at 8
points: it is the value of one look. It also explains why thresholds of 0.3 to 0.9 give the exact planner the same
success, which is not evidence of robustness.

The regret of a perfect P learner over 1,000 episodes, changing only steps and takes (prefix still three), is:

| Steps, takes | 2, 2 | 3, 2 (chosen) | 3, 1 | 4, 2 | 6, 2 |
|---|---|---|---|---|---|
| Regret, points | 0.0 | 5.2 | 12.7 | 10.7 | 17.2 |

With the chosen steps and takes, regret is 5.2 points at threshold 0.3, 4.9 at 0.7, 1.7 at 0.9 and 0.0 at 0.99. So
"harm" ranges from none to large on choices the design describes in one sentence. The code's default is one take and the
primary configuration is two, which suggests alternatives were tried.

**Fix.** List every configuration simulated before the freeze and why this one was kept. State that T1's size is a
property of this configuration. Pre-specify one secondary configuration for P, PR and Q (for example no prefix, three
steps, one take) and one threshold (0.7), and report all of them whatever they show.

### 6. The prefix works against T1

A perfect P learner's excess at the planner's first decision depends on how many looks the random prefix contained. A
player that knows the layout would have taken the goal, so each look is evidence that it cannot be taken. Over 1,000
episodes the mean excess on uncertain boxes is as follows.

| Looks in the prefix | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Share of episodes | 27% | 43% | 26% | 4% |
| Excess, nats | +4.6 | +2.6 | +0.2 | −2.4 |

So "predicts success too readily" is false in about 30% of the engineered episodes. The perfect P learner's regret
falls from 9.5 points with no prefix to 8.3, 7.0 and 5.2 with one, two and three steps. B's trained models also follow
their theory almost exactly at length 0 and least well at length 3 or more, the only lengths the planner queries. The
prefix buys a few points of exposure (78% to 89% of episodes) and spends about half of the effect T1 tests, at the
worst-supported histories.

**Fix.** Add a no-prefix run of P, PR and Q at 2,000 episodes as a pre-specified secondary. Pre-specify T1 split by looks
in the prefix: the information account predicts the cost at 0 and 1 looks, and general miscalibration does not. This is a
far better discriminator than section 2's table.

### 7. The reference probabilities are not exact

`make_spec` redraws the prefix, keeping the layout, until the goal has not been taken. That conditions on an event whose
probability depends on the layout: about 0.84 when the goal can be taken and 1 when it cannot. The redraw hides this, so
the posterior given the history is not the one `exact_take_probs` computes. Over 1,500 episodes the exact probabilities of
the six boxes sum to 0.688 on average at the first decision, but the goal can actually be taken in 0.729 (a difference of
3.7 standard errors). Zero probabilities and the ranking of boxes are unaffected, so the damage is small, but "every
probability is known exactly" is false and every probability error is measured against a biased reference.

**Fix.** Redraw the layout and the prefix together, with the task held fixed, and add a test that the sum matches the
realised rate. This must precede the freeze because it changes every episode set.

### 8. The expected size and the confirmatory label ignore B's published numbers

Section 2 quotes an excess of 1.4 to 1.6 nats, pooled over lengths 0 to 5. The planner only queries lengths 3 to 5. B's note
gives P minus PR there as +0.47 (interval −0.13 to +1.07). Section 6's own table says a half-nat excess on every goal take
costs 1.1 points, far below the 3-point margin and the 5.6 points used for power. (That B number is a goal-line difference
rather than a level, so it bounds nothing, but the design should not cite the pooled value.)

In the other direction, B's note already reports that P gives settled probes a 25% mean success probability under the
aligned task, against 3% for PR, and the planner's queries are near-copies of those probes. So T2's sign is close to known.
The tests are pre-specified, but they use already-scored models and are not blind.

**Fix.** Quote the length-3-plus band, give power for 1, 3 and 5.6 points, and write "pre-specified, on models whose probe
scores were already known" in place of "confirmatory". List in section 5 what was known.

### 9. The readings have holes

- **Two seeds.** If a scoring check drops a seed, the test runs with 1 degree of freedom and can still read "no difference"
  when two values happen to be close. With no extra seed variation and a true cost of 3 points, two seeds read "no difference" 5% of the time.
  Require three seeds for any reading.
- **Holm shrinks.** `analysis.py` corrects over the tests that were computed. A missing run makes the rest easier to pass.
  Fix the family size at three.
- **Zero variance gives p equal to 0**, hence "difference". Make this "not determined".
- **Direction.** The tests are two-sided but section 9 has no row for P *better* than PR, which finding 1 makes plausible,
  nor for T1 and T2 disagreeing, nor for only one being "no difference".
- **Seeds that disagree in sign** are averaged silently. State that they are reported first whenever this happens.
- **The 3-point margin is unjustified.** It is over half the expected effect, and larger than the exact cost of R's data and
  M25's data (2.2 points), real costs that would be called "no difference". Nor is its power stated: with true zero cost,
  "no difference" is reached 88%, 61% or 26% of the time at seed standard deviations of 0, 1 and 2 points (200,000 draws).
  Justify it or use 2 points.

I reproduced the design's difference power (79%, 55%, 28%, 10% and 99%, 90%, 62%, 27%). Separate episode sets per seed are
the right choice: a shared set would give all three differences a common sampling error the t-test cannot see. Because the
sampling error (about 1 point) sits inside the seed spread, the word "seeds' true costs" in section 5.3 is correct and
should stay.

### 10. The expansion is optional stopping

New seeds are added if another workstream trains them, requested after T1 to T3 are seen. Testing at three seeds and again
at six, reporting whichever passes, has a false-positive rate of about 9% (400,000 draws). "Beside, not instead of" does
not say which governs when they differ.

**Fix.** The three-seed family is the only confirmatory result. Decide now, unconditionally, whether the expansion is
requested and how many seeds. Report the *new seeds alone* as a replication, with the pooled estimate descriptive.

### 11. The forecast is built to be biased and judged by a test that is hard to fail

- **Independent draws inflate regret.** The planner takes the largest of six scores, so six independent errors produce
  selection toward positive errors. With 1.5 nats of noise and no excess, regret is 7.3 points when errors are independent
  across boxes, 4.1 when half the variance is shared, and 2.9 when 90% is. Draw one probe history's errors jointly, or
  present the forecast as an upper bound.
- **The settled error pool is the wrong mix.** Of the 207 zero-probability probes of length 3 or more, 161 are retries, 28
  are takes of a *carried* object (which the planner never asks about, and where B reports an effect of opposite sign), 10 are
  "other" and only 8 are locked. Drop the carried ones and sample by type.
- **The comparison is not on the same episodes.** The forecast uses 2,000; the twelve secondary runs use 600. The docstring
  says they match. Their 1.8-point standard error is also charged to the forecast.
- **The rule has no baseline.** If measured regrets lie between 0 and 6 points, the constant forecast "3 points" passes. Require
  the forecast to beat the best constant, and to rank P above PR and Q. Treat the 21 runs as 15 models, since P's three
  deployments share adapters.

### 12. Exposure is measured as availability

"Strict exposure" means that at least one of six queried boxes is a retry or is locked. It says nothing about whether the
biased score is near the top, so the bias may have no chance to act (the noiseless row costs nothing up to 2 nats). The
89% is also not comparable with agent-harm's 41% and 39%. That gate counted games whose own policy visited a state offering
a failing take, and *also* required at least two visits per episode, which section 1 omits. Having found that the prefix
mostly manufactures exposure, the design must say its harm numbers are conditional on it. Section 6's "exposure controls the
cost" is a correlation: unexposed episodes are the ones where the goal turned up early.

**Fix.** Keep the number, relabel it "availability", gate on the planted decision-change share, and add to section 9's list
that engineered exposure says nothing about natural rates.

### 13. Positive controls and placement rest on free parameters

Moving the floor from 2% to 0.5% moves the crossing from 2.25 to about 4 nats. A model's "measured settled excess" inherits
that choice, because the exact value is minus infinity. Placement also reads the *mean* error off a curve, although lesson 1
says the mean does not determine harm. And `interp` reads the cost against the *exact* planner on the noisy curve, so a
model with zero mean error is assigned the noise's own cost (about 3 points).

**Fix.** Use the cost against the noise-only baseline, state settled scores as probabilities, and report both floors. Drop
placement from any decision.

### 14. Statements that go beyond the evidence

- "Blind can only help here, by construction" holds for the exact planner. I confirmed identical choices over 1,000
  episodes. It is not true of a trained model, whose blind predictions may be worse.
- "The excess B measured does not reach this planner's decisions" does not follow from a 3-point margin.
- "A closed-loop study is justified" does not follow from T1 on fine-tuned models with engineered exposure. Generality and
  mechanism must stay apart.
- "The replayed-action model is an excess-free learned control": its *theory* is excess-free; the model is flagged.
- "Exact soft targets recover planning performance": Q also removes label noise (its labels are exact probabilities), so it does
  not isolate removal of the selection effect. Say "soft exact labels".
- The "cal" correction is called deployable but is fitted on exact probabilities. It exists only for P, so it cannot say
  whether PR would change too. Fit it for PR and Q as well.
- "Decision change" counts swaps between boxes of equal exact probability. Noise of 0.5 nats changes 64% of episodes at a
  cost of 1.5 points. Report instead the share of decisions whose chosen action has lower exact probability.
- The section 1 question "worse than the exact predictions" has no test. Label it descriptive.

## MINOR

### 15. Precision is available for free

Each take's exact probability of success is logged. Summing it over an episode's takes estimates the same expected success
without the coin flips, once finding 7 is fixed. For the exact P learner it cuts the per-episode standard deviation from
0.30 to 0.16, with the estimate unchanged (5.2 and 5.1 points). Pre-specify it as the estimator for T1 and T3, with realised
success beside it. Alternatively, move the seed-level test off the 1-point sampling floor with more episodes.

### 16. Smaller points

- The design calls the planner "SayCan's product rule with a constant usefulness" and "the published form". SayCan has no
  commit threshold, forced take or scripted look. Call it a threshold-commit rule.
- The lowest-box tie rule and the lowest-unlooked look rule share an ordering. Costless for the exact planner, but a learned
  model's box-number preference will interact with it. Permute box labels per episode.
- Add a random-box and a constant predictor as a scale (I measured 25 and 37 points of regret), so that "3 points" has
  meaning.
- The look rule ignores the predictor, so a model that knows where *not* to look gains nothing. Say so as a limit.

## What was verified, and how

All simulations ran on one laptop with one process per script and at most two at once, from the worktree, without writing
to it.

- Regret location, first-decision calibration and the sum-of-probabilities estimator: 1,500 episodes.
- Noise-only, shared against independent noise, correlated errors, thresholds, steps and takes, prefix length, and excess
  by prefix looks: 1,000 episodes each, episode seed 991, so each success estimate carries a standard error of about 1 to
  1.6 points.
- Training-support counts: 4,000 regenerated episodes per arm. P's rare cells are single digits and are approximate.
- Probe composition: B's `int` probe histories rebuilt from its generator; no score read.
- Test power, two-seed readings, pilot error rates and expansion inflation: Monte Carlo or closed form.

Checked and found sound: the exact planner never makes an avoidable settled-failing take; the neutral and aligned exact
planners agree; the per-seed episode sets; the paired reference loading; query prompts never exceed five steps.

Not checked: any trained model's score, any GPU-side code path, and the adapter hashes.
