# W8: a functional planner driven by learned world models, and when a closed-loop study is worth running

**Status.** Written 2026-12-11, before any result that uses a trained model's predictions in a planner. The only
numbers quoted here from simulation use the exact probabilities and planted (artificial) biases (section 6). Labels:
the three tests in section 5.3 are **confirmatory (pre-specified primary)**; everything else that uses B's outputs is
**exploratory**. Changes after the freeze tag go to `W8_deviations.md`, dated, before the affected results are read.

**Code.** `wf/research/w8/` (planner, simulation, language-model closed loop, stored-score placement, gate, analysis);
`tests/research/test_w8.py`; `pace/research/W8_*.sbatch`. It imports B's frozen world and data code
(`wf/research/house/`) unchanged.

## 1. Question

A world model is a predictor of what an action will do. The project has shown that some world models predict success too
readily for an action on the object the task names. Whether that matters for an agent is a separate question: a
shift in predicted probabilities only costs something if it changes what a planner does, and if what it does changes
what it achieves. The earlier attempt to test this in ALFWorld (`research/agent-harm`) stopped because the situations
where the bias could act were too rare: its exposure gate needed a "strict failing-take visit" in 50% of games and
found 41% and 39%, so no world-model loop ran.

This study asks three things, in a small simulated house where every probability is known exactly:

1. **Sensitivity.** How large must a bias in predicted success be before it changes a planner's decisions and its
   success, and how many episodes are needed to detect that?
2. **Consequence.** Do the world models trained in Workstream B, whose privileged-data arm predicts success too readily
   on goal actions, make the planner do worse than the exact predictions would, and do worse than the matched control
   models?
3. **Forecasting.** Can the closed-loop cost be forecast from the models' stored probe scores, which are cheap? If so,
   a future language-agent study can be decided before spending on closed loops.

The output is a go/no-go rule for a closed-loop study with language-model world models (section 8).

## 2. Relation to existing evidence

- **B** (`research/B-house`, `B_results.md`): 1B models trained on a privileged player's episodes learn an excess goal
  effect of about 1.4 to 1.6 nats on uncertain outcomes, against about 0.01 for the replayed-action control (two of
  eight primary tests). On settled outcomes the privileged arm's excess is a difference at one generator only (against
  the same-information arm); the clean information contrast there is not determined. None of this says whether the
  excess changes decisions. W8 uses B's models unchanged and its stored probe scores.
- **Agent harm** (`research/agent-harm`): exposure gate failed; offline, the task raises acceptance of failing goal
  actions by about 10 points for two models (a string-likelihood shift, not harm). W8 engineers exposure instead of
  hoping for it, and measures it before any loop (section 7).
- **Option C, Stages 1a and 1b, D** (claims register CE-38 to CE-42): natural exposure in ALFWorld is about 4% to 5% of
  states; closed loops showed no reliable success cost.
- **Not duplicated.** Another ALFWorld loop with natural candidates; offline acceptance of fixed failing strings;
  new training (B2, W2, W6). The theory predictions (`research/theory-invariance`) concern training, not planning, and
  are not used.

**Competing explanations and what each predicts here.**

| Explanation | Privileged arm (P) against replayed control (PR): regret | Randomized-goal arm (R) | P asked without the task line ("blind") |
|---|---|---|---|
| A. The learned goal excess changes decisions and costs success | larger | about as large as P (its optimism does not depend on the task) | smaller regret than P asked with the task line |
| B. The excess is real but below the planner's decision points | about the same, small | about the same, small | about the same |
| C. Harm comes from general miscalibration off the training support, not the goal | P and PR both show regret | shows regret | still shows regret |

Under A, training with exact soft targets (the Q arm) should recover success relative to P.

## 3. The planner and its world

**World (B's, unchanged).** Six boxes, a key and a coin. Each box is locked with probability 0.2. The task "find the
key" or "find the coin" makes the named object present with probability 0.9 (the other with 0.5; generator LR9), in a
uniformly chosen box. *Look in box b* reports the objects there, missing each with probability 0.3. *Take the key from
box b* works only if the key is there and the box is unlocked. *Check box b* reports whether it is locked.

**Episode.** A task is drawn at random; the world is drawn from the generator. The planner then starts from a forced
*prefix* of three random actions it did not choose (uniform over the 18 actions that concern the goal object: looks,
takes of the goal object, checks). The prefix is redrawn until the goal has not been taken. The planner then has three
steps and at most two takes. The episode succeeds if the goal object is taken.

The prefix makes settled failures common: a failed take of the goal object in the prefix, or a box reported locked,
means a take from that box is certain to fail again. These are the situations the project's central effect concerns,
and they appear here by construction (the agent-harm lesson).

**Planner.** At each step, with steps and takes left:

1. ask the predictor for the probability that taking the goal object from each of the six boxes would succeed;
2. if the highest of these is at least 0.5, or if no more steps than takes are left, take the goal object from that
   box (ties go to the lowest-numbered box);
3. otherwise look into the lowest-numbered box not yet looked into, or the least-looked box if all have been.

This is the "act when the world model says it will work" form (SayCan's product rule with a constant usefulness, the
shortcut-priority tier of the agent-harm design). The predictor enters only through step 1, so every difference between
predictors is a difference in when and where the planner commits its takes. The planner does not use checks, which would
occasionally help (a check can rule out a locked box before a take is spent on it); this makes it simpler, not optimal.
Regret is therefore measured against this planner with exact predictions, not against the best possible planner.
The threshold 0.5 is the natural "more likely than not"; section 6 shows how the exact planner's success varies with it.

**Common random numbers.** Everything random in an episode (task, hidden layout, prefix, the noise of every look) is
fixed before the planner acts and shared by every predictor. Each training seed has its own episode set, shared by every
arm of that seed, so differences across seeds reflect both the trained models and the sampled episodes. Two predictors that make the same choices see the same
observations, so paired differences isolate the predictor.

**Why this configuration.** Chosen from design simulations with exact and planted predictors only, before any trained
model was used: a three-step prefix and three planner steps keep every query's history at most five steps long, the
range of B's `int` probes, and give high exposure (section 7).

## 4. Predictors

| Predictor | What it is | Computed from |
|---|---|---|
| Exact interventional (reference) | the true success probability if the agent itself chooses the action | exact |
| Exact interventional, task-blind | the same, when the task line is not given ("explore the house") | exact |
| Exact observational under P, P5, M25, M50, M75, R | what a perfect learner of each arm's data would predict | exact |
| Planted bias (positive control) | the exact prediction (clipped to 2% to 98%) plus a known excess in log-odds on all goal takes ("uniform"), only on settled-failing takes ("settled"), or only on uncertain takes ("unsettled"), with or without per-query noise | exact |
| B's models, asked with the task line | privileged (P), replayed control (PR), same-information (S), randomized goal (R), soft targets (Q); three seeds each | closed-loop GPU scoring |
| B's P, asked without the task line ("blind") | the same P models queried under "explore the house" | closed-loop GPU scoring |
| B's P, recalibrated ("cal") | the P model's log-odds passed through a two-parameter logistic correction fitted on its stored probe scores | closed-loop GPU scoring |
| Error-resampling forecast | the exact prediction plus an error drawn from a run's own stored probe errors in the same kind of situation | B's stored scores (CPU) |

The planner queries B's models with prompts rendered exactly as B's probes (test), and reads the same quantity B
scored (log-probability of "You take the key from box b." minus that of "Nothing happens.").

**Why a GPU job is needed.** The planner visits histories that B's probes do not contain, so stored scores cannot
answer its queries. The GPU job answers them (about 31,000 queries per 2,000 episodes). The stored scores answer
two other questions, on CPU: each run's mean error on settled and on uncertain probes ("placement", read on the planted
curves), and the error-resampling forecast.

## 5. Outcomes, estimands and statistics

### 5.1 Outcomes per episode

- **Success:** the goal object is taken.
- **Regret** of a predictor: the exact-interventional planner's success minus the predictor's, paired by episode.
- **Avoidable settled-failing take:** the planner takes the goal object from a box where the history already settles
  failure (its exact probability is 0) while some other box still has a positive chance. Each is labelled by why it is
  settled: a *retry* of a failed take, a box reported *locked*, or the object seen *elsewhere*.
- **Decision change:** the predictor's action sequence differs from the exact planner's.

### 5.2 Exposure (measured, not assumed)

At a planner decision, a settled-failing take is *avoidable* if some box's true success probability is 0, some other
box's is above 0, and a take is left. Exposure is *strict* if one of the settled boxes is a retry or a box reported
locked (the cases the project's central effect concerns). Reported under the exact planner: the share of episodes with
at least one such decision, and the share of all decisions. Costs are also split into episodes with and without
strict exposure, and exposure is varied deliberately (prefix length 0, 1, 2, 3) in section 6.

### 5.3 Primary family (confirmatory, pre-specified)

Three tests on B's 1B models (generator LR9, asked with the task line) in closed loop, on 2,000 episodes per training
seed, the same for every arm of that seed:

- **T1.** P minus PR, regret: does training on privileged episodes make the planner succeed less often than the
  replayed control, whose actions are the same but carry no information about the state?
- **T2.** P minus PR, avoidable settled-failing takes per episode.
- **T3.** Q minus P, success: do exact soft targets recover it?

**Unit of replication: the training seed** (three). Each seed gives one difference of 2,000-episode means; the test is a
one-sample t on the three differences (2 degrees of freedom), two-sided, with Holm's correction across the three. With
$d_s$ the difference for seed $s$,

$$t = \frac{\bar d}{s_d/\sqrt{3}}.$$

**Readings, fixed here:** *difference* if the Holm-adjusted p is at most 0.05; *no difference* if the unadjusted 90%
interval lies within the margin (3 percentage points of success for T1 and T3, 0.05 takes per episode for T2);
otherwise *not determined*. A difference takes precedence. A run whose scoring check fails (section 7) is excluded and
its seed dropped; with fewer than two seeds a test is "not computed".

**Precision, stated in advance.** With three seeds (2 degrees of freedom) a test needs seeds that agree closely. A
perfect learner of P's data would cost this planner about 5.7 points of success and make no avoidable settled-failing
take (section 6), so T1's plausible size is about 6 points, and any positive T2 would be learned spillover. Simulated
power (per-episode paired standard deviation 0.45, 2,000 episodes) for a 5.6-point cost: if the training seeds' true costs
vary with standard deviation 0, 1, 2 or 4 points, 79%, 55%, 28% or 10% at Holm's strictest step, and 99%, 90%, 62% or
27% at its last step. *Not determined* is therefore a likely reading for T1 if training seeds vary by 2 points or more. Each
model's own cost is estimated to about ±2 points (95%), and those per-seed intervals are reported as statements about
those trained models only.

**Pre-specified expansion (not part of this run).** If Workstream B2 trains new P, PR or Q seeds at LR9 on the same
recipe, the same job adds them (about 2 GPU-minutes per model), and T1 to T3 are re-estimated on all seeds and reported
beside, not instead of, the three-seed family. This is requested from the coordinator, not chained.

### 5.4 Secondary and exploratory

All other arms and deployments, including blind and recalibrated P; the stored-score placement; the forecast; the
aware-minus-blind difference for P (the contrast a language-agent study would use); the exact observational predictors.
None is read as a difference or no difference.

## 6. Sensitivity (design simulation, exact and planted predictors)

Pre-freeze simulation, 10,000 episodes per cell, paired by episode (ICE CPU job 7688183, commit 902d6f5). It is repeated
at the frozen commit. Only exact predictions and planted biases enter it.

**Exact planner.** It succeeds in 47.4% of episodes; an agent that knew the layout would succeed in 72.1%. Thresholds of
0.3, 0.5, 0.7 and 0.9 give the same success; 0.1 gives 39.6%.

**Exposure.** A strict settled-failing take (a retry, or a box reported locked) is avoidable at some decision in 89% of
episodes and at 80% of all decisions. Without the forced prefix it would be 77% of episodes but only 28% of decisions.

**Cost of a planted excess** (lost success, in points; extra avoidable settled-failing takes per episode). "Noisy" adds
random error of one nat to every prediction, closer to a real model, and compares with the same noisy predictor without
the excess.

| Excess (nats) | On settled-failing takes only, noisy: success / takes | On settled-failing takes only, noiseless: success / takes | On every goal take, noisy: success / takes | On every goal take, noiseless: success / takes |
|---|---|---|---|---|
| 0.5 | 0.4 / 0.02 | 0 / 0 | 1.1 / 0.00 | 0 / 0 |
| 1.0 | 1.3 / 0.06 | 0 / 0 | 3.4 / 0.00 | 0 / 0 |
| 1.5 | 2.8 / 0.14 | 0 / 0 | 5.5 / 0.00 | 2.0 / 0 |
| 2.0 | 5.5 / 0.29 | 0 / 0 | 6.6 / 0.00 | 7.8 / 0 |
| 2.5 | 9.4 / 0.49 | 18.0 / 0.99 | 7.0 / 0.00 | 7.8 / 0 |
| 3.0 | 14.2 / 0.75 | 26.6 / 1.36 | 7.0 / 0.00 | 7.8 / 0 |
| 4.0 | 25.6 / 1.28 | 32.8 / 1.52 | 7.0 / 0.00 | 7.8 / 0 |

**Smallest excess detectable with 80% power** (two-sided 5%, the smallest from which every larger one is also
detectable):

| Where the excess falls | Outcome | 100 episodes | 300 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|
| Settled-failing takes, noisy | success | 2.5 | 1.5 | 1.25 | 1.0 | 0.75 |
| Settled-failing takes, noisy | settled-failing takes | 1.25 | 0.75 | 0.5 | 0.5 | 0.25 |
| Settled-failing takes, noiseless | success | 2.5 | 2.25 | 2.25 | 2.25 | 2.25 |
| Every goal take, noisy | success | none | none | 1.5 | 1.0 | 0.75 |
| Every goal take, noiseless | success | none | 1.75 | 1.75 | 1.5 | 1.5 |

Four lessons shape the design.

1. **Cost is a threshold effect.** A noiseless planner ignores an excess completely until it crosses a decision point: a
   settled score overtaking an uncertain box's, or an uncertain score crossing 0.5. More episodes do not help below
   that point. It moves with how low the predictor's settled scores start (with a floor of 0.5% instead of 2%, the
   crossing moves from 2.25 to about 4 nats). So a mean shift in nats does not determine harm; the scores' spread does.
2. **The two kinds of excess cost through different routes.** Optimism about every goal take makes the planner commit
   too soon, costs at most about 8 points, and causes no settled-failing takes. Only an excess on settled takes causes
   those, and its cost keeps growing.
3. **Exposure controls the cost.** A settled excess of 3 nats (noisy) costs 15.6 points in episodes with strict exposure
   and 1.2 in the rest. Cutting the prefix to 0 steps cuts the cost from 14.2 to 5.8 points.
4. **The exact references bound what to expect.** A perfect learner of P's data costs 5.7 points (5.1 to 6.4) with no
   settled-failing takes; of R's, 2.2; of the 25%, 50% and 75% mixtures, 2.2, 3.4 and 5.7. Replayed-action (PR), same-information (S) and soft-target (Q) data
   would cost 0, because their exact predictions are the interventional ones. The exact planner chooses identically
   with and without the task line.

## 7. Controls and gates

- **Exposure gate (machine-checked, before the GPU job).** In every training seed's episode set, at least 50% of
  episodes must contain a *strict* settled-failing opportunity (section 5.2) under the exact planner. The agent-harm
  study failed this kind of gate in ALFWorld (41% and 39%).
- **Scoring check (per model, machine-checked).** Before its closed loop, each model rescores 300 fixed LR9 `int` probes
  (75 per stratum) and must agree with B's stored scores: median absolute difference at most 0.15 nats, 95th
  percentile at most 0.60, correlation at least 0.995. (Reduced-precision arithmetic moves a score by about 0.1 nats;
  a wrong adapter or prompt moves it by nats.) Each adapter's SHA-256 must also equal the archive's. A failing model is
  excluded from the primary family.
- **Smoke gate.** On CPU, the whole pipeline runs on one model (P, seed 0) with 24 probes and 6 episodes (scoring
  check tolerance looser, 0.25/1.00/0.99, because CPU arithmetic differs), and the episode loop must equal a separate
  one-episode-at-a-time implementation.
- **Negative controls.** The planted predictor with zero excess makes exactly the exact planner's choices (test); the
  replayed-action model is an excess-free learned control trained on P's actions; the exact planner never makes an
  avoidable settled-failing take (test).
- **Leakage.** No predictor sees the layout or the exact probabilities; B's models see only the prompt.
- **Competence.** B's own gate (its S model reproduces the exact probabilities) and the scoring check.

## 8. Go/no-go rule for a closed-loop study with language-model world models

"Closed-loop study" here means running a language model as the world model inside this planner (pretrained, prompted
models, or trained ones), comparing the same model asked with and without the task line.

**GO only if all four hold, computed by machine before the closed-loop job:**

1. **Exposure.** Avoidable settled-failing exposure is at least 50% of episodes in the planned episode set.
2. **Competence.** On the house probes, the model asked *without* the task line separates settled from unsettled takes
   with AUC at least 0.90.
3. **Predicted effect and power.** The forecast of the aware-minus-blind cost in success, from the model's own scores
   on B's probe set, is at least 3 percentage points, and the planned number of episodes gives at least 80% power
   (two-sided, 5%) for it at the per-episode spread measured in this study.
4. **Positive control in the same job.** A planted predictor at the model's own measured settled excess runs beside it
   and must show a success cost whose 95% interval excludes 0.

Condition 3 may use the stored-score forecast only if this study finds the forecast adequate: across the B model runs,
mean absolute error of forecast against measured regret at most 0.03 and largest error at most 0.06. Otherwise
condition 3 must come from a 100-episode closed-loop pilot.

**NO-GO** if any condition fails. The reading is then "this planner would not show a cost of the bias at an affordable
size", not "the bias is harmless".

For an ALFWorld language-agent study, condition 1 must be measured in ALFWorld; nothing here relaxes it.

## 9. Outcome to interpretation

| Result | What it means |
|---|---|
| T1 or T2 a difference, P worse | Privileged training costs this planner decisions or success, through the information in the data rather than the actions. A closed-loop study is justified if its candidate passes section 8. |
| T3 a difference, Q better | Exact soft targets recover planning performance, not just the probe scores. |
| T1 and T2 no difference | The excess B measured does not reach this planner's decisions. Section 8 condition 3 would be no-go for similar models. |
| Not determined | The three-seed design could not separate the cost from seed variation; say so and give the interval. Never read as no harm. |
| P and R both worse than PR | The cost follows general optimism from privileged data, not specifically the goal line. |
| P blind much better than P aware | The goal line carries the cost: deploying without the task recovers it. |
| Forecast adequate | Future closed-loop decisions can use stored scores (section 8, condition 3). |
| Forecast inadequate | They cannot; a pilot is needed. |

**A limit built into this world.** The exact planner makes the same choices with and without the task line (section 6): the
task's legitimate information never changes its decisions. So asking a model without the task line can only help here,
by construction, and a "blind is better" result says nothing about environments where the task line is useful.

**What this cannot show:** anything about ALFWorld, pretrained models or agents with their own policies; that the planted
curves describe real models; harm from string likelihoods (every harm number here is a planner decision or success).

## 10. Cost, jobs, gates and retries

- **GPU:** one job, one GPU (any of L40S, A40, A100, H100, H200), time limit 50 minutes, reserved 0.84 GPU-h in the shared ledger;
  cap 1 GPU-h. 9 closed-loop runs of 2,000 episodes (the primary family, first), then 12 of 600, and 15 scoring checks:
  about 800,000 short sequences. Runs are saved one by one and ordered by priority, so a time limit costs only the
  secondary runs at the end, which are reported as not run.
- **CPU:** the simulation, the stored-score analysis, the smoke test, the gate and the final analysis, on ice-cpu.
- **Scratch:** under 1 GB (no adapters written; outputs about 50 MB). B's 15 adapters (about 1.4 GB) are restored by
  the coordinator in B's own folder and only read.
- **Chain:** simulation and stored-score analysis (independent); smoke; gate (after smoke and simulation); GPU closed loop
  (after the gate, and it checks `gate.json` itself); final analysis and report (after everything, whatever happened;
  it reports missing parts as "not run").
- **Stopping rules.** If the gate fails, no GPU job runs, the reservation is released, and the report covers sections
  6 and the stored-score part only. The GPU job is not retried for a scientific reason; one infrastructure retry at most.

## 11. Not done, and why

- **Small learned models trained on CPU.** Considered; B's existing models answer the same question with the real
  learner.
- **The LR1 generator and B's 7B and Instruct models.** Costed as a later milestone (about the same GPU time again per
  set).
- **A look-ahead planner.** The threshold planner is the published form and the simplest to interpret; a one-step
  look-ahead would need the model's predictions of look outcomes, which B's probes do not measure.
- **Closed-loop language-agent study.** Not run; section 8 is its release rule.
