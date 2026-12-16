# PB_SC: which resources reduce the distortion a finite learner takes from a privileged logger?

2026-12-15. **Designed after W6, W6b, W6c and W6e (and B, DR3 and DR3p) were read.** It is a new study with new training
seeds, new probes, new planner episodes and new training conditions. It does not re-read or amend any of them. Theory:
[PB_SC_theory.md](PB_SC_theory.md). Frozen predictions: `PB_SC_predictions/`. CPU only.

## 1. Question

A world model trained on the episodes of a player that sees the hidden house expects too much success when the task
names an object, for anyone who does not see the house. That the *limit* of learning is biased is known (Gasse et al.
2021; Ortega et al. 2021; Douglas et al. 2024). This study asks how much of the known gap a small neural learner takes
on, and whether it persists, shrinks or grows with more episodes, more steps, a larger network, or other data mixed in.
It asks separately about *open* cases (the history leaves the outcome uncertain) and *settled* ones (the history shows
the take must fail, so the exact gap is 0). Three learner models with numbers fixed on old data give predictions first.

## 2. World, learner and arms

W6's platform, unchanged: the house world in generator LR1 (the task says nothing about the house, so any dependence of
the right answer on the task is zero), symbolic rendering, a Transformer trained from random weights in two stages.
Stage 1: 80,000 goal-free episodes, 4,000 steps, learning rate 0.0003. Stage 2: the condition's episodes, learning
rate 0.001. A test shows the runner reproduces W6's training loop.

Every condition has three arms, trained from the same stage-1 model, with the same seeds and the same places in the
data:

- **Privileged:** some or all episodes come from the player that sees the house (20% random actions).
- **Replayed control:** those episodes are replaced by the same actions replayed in a freshly drawn house. Same
  behaviour, no information.
- **Same-information control:** those episodes are replaced by those of a player that sees only what the model sees.

The **privileged effect** is privileged minus replayed. Nothing else is called a privileged effect. The comparison with
the same-information arm is reported beside it.

## 3. Quantities

For a probe (a history and a take), the *contrast* is the model's success probability under the line naming the object
minus that under the line naming the other object. Six groups of probes: open with 0, 1 to 2, and 3 to 5 steps of
history; and settled because the take was already tried (*retry*), the box was reported locked, or the object is already
carried. The scored quantity is the privileged effect on the contrast, in probability, in each group. Log-odds are
reported for open groups only (a settled outcome has no meaningful log-odds size).

Probes: 1,200 new ones from B's generator at a new seed (a quarter settled). Planner episodes: section 6.

## 4. Predictions

The three models of the theory note: **A** (finite data), **B** (box-blind state, with a large network resolving boxes)
and **C** (optimisation time). Their numbers were fitted once, on 17 existing W6 conditions at LR1, and are in
`PB_SC_predictions/params.json`. Predictions for every condition, arm and group, and for the planner, are in
`PB_SC_predictions/predictions.json`. Both are committed and pushed, with this note's tag, before any run of the study
other than the calibration of section 8.

Baselines: the **exact** learner; one **common shrinkage** fraction (fitted the same way: 0.99); **zero**; and
**carry-forward**, W6's observed reference values assumed unchanged everywhere. Carry-forward is the strongest one where
a resource does nothing, and was added so that a theory cannot win by predicting "no change".

## 5. Conditions

44 conditions, 8 new seeds (700 to 707), 121 distinct runs a seed, 968 runs. Unless stated: 20,000 episodes, all
privileged, 2,000 steps, the reference network (2 layers, width 128).

| Factor | Levels |
|---|---|
| Episodes, steps fixed at 2,000 | 2,500, 5,000, 10,000, (20,000), 40,000, 80,000, 160,000, 320,000 |
| Episodes, passes fixed (a step per 10 episodes) | the same, with 250 to 32,000 steps |
| Steps at 20,000 episodes | 500, (2,000), 8,000, 32,000 |
| Steps at 320,000 episodes | 500, 2,000, 8,000, 32,000 |
| Privileged share, the rest same-information | (0), 1, 2, 5, 10, 25, 50, (100)% |
| The same at 80,000 episodes and 8,000 steps | (0), 1, 5, 10, 25, (100)% |
| Goal-free episodes of the stage-1 kind retained (many retries and follow-ups) | (0), 5, 10, 25, 50% |
| Random-tester episodes added (broad, few retries) | (0), 25, 50% |
| Diversity at fixed total: half privileged, half split over three other players | one condition |
| The privileged player's own random actions | (20%), 50% |
| Network | 1 layer of width 32; 1 of 128; 2 of 64; (2 of 128); 4 of 256 |
| Network at 80,000 episodes and 8,000 steps | 2 of 64, (2 of 128), 4 of 256 |

Levels in brackets are shared with another row. The retained goal-free episodes are freshly seeded per training seed
and drawn independently of the privileged ones. Not a full factorial; in particular no factor is crossed with LR9.

Five conditions repeat ones W6 ran (the reference, 5,000 and 80,000 episodes at 2,000 steps, 50% random actions, the
small network). They are **not** in the prospective score.

Each run also scores the probes after 1/16, 1/8, 1/4 and 1/2 of its steps (reported, not scored).

## 6. Planner

W8c's value-of-information planner in DR3p's configuration: three forced random steps, then two planner steps with one
take, exact policy values. 300 new episodes, 150 where the exact planner takes first and 150 where it looks or checks
first, weighted to their natural shares. The planner reads all its predictions (takes, looks, checks) from the model
under the line naming its goal. *Regret* is the exact planner's expected success minus the model-driven planner's, in
points. W8's threshold planner is reported beside it. An array version of both planners is tested for identical decisions
and values against the frozen code.

A learner model predicts regret by supplying its take predictions at every history the planner can reach, with exact
looks and checks (the models are derived for takes only: a stated limit).

## 7. Analysis and what counts as failure

**Competence.** A run is competent if, on 400 held-out takes per player weighted to its own data mix, the average
divergence from the exact logged conditional *of its own data* is at most half that of the best constant, and its mean
prediction is within 0.05 of the exact mean. A condition is interpreted if at least three quarters of the privileged
arm's seeds are competent. One that is not is reported as not competent and left out of the primary score. The replayed
and same-information arms' shares are printed beside it, and the score is repeated on conditions where the replayed arm
is competent too.

**Primary score.** Mean absolute error of the predicted privileged effect over the prospective, interpreted conditions
and the six groups, equal weights. Intervals: 10,000 bootstraps over the 8 seeds (a narrow base: they are approximate).
- *Supported:* the error is at most 0.05, and lower than that of **all four** baselines with the 95% interval of each
  difference below 0.
- *Better than every baseline, not adequate:* the second holds without the first.
- *Fails:* otherwise.

The same table is given for each factor, for open and settled groups, and for W6's five conditions.

**Four directional tests** (Holm over four; seed-paired t; retry group; margin 0.05).

| Test | A predicts | B predicts | C predicts |
|---|---|---|---|
| D1: 320,000 against 10,000 episodes, 2,000 steps | falls | no change | no change |
| D2: 32,000 against 2,000 steps, 320,000 episodes | no change | no change | falls |
| D3: 4 layers of 256 against the reference | no change | falls | no change |
| D4: a quarter of goal-free episodes retained against none | falls | falls | falls |

Readings: *falls* or *rises* (adjusted p at most 0.05 and a size of at least 0.05); *no change* (90% interval inside
the margin); otherwise *not determined*, which confirms no model. D4 does not separate the models. A model's account of
a resource fails if its reading is wrong, whatever the primary score says.

**Persist, shrink or grow** (exploratory). For each resource, the change between the smallest and the largest
interpreted level, per group, with the same readings unadjusted.

**Towards which limit** (exploratory). On open probes, the *position* of the privileged arm: the coefficient of the
line from the interventional values (0) to the logged ones (1) that fits the model's predictions best, with its root
mean squared distance to each end.

**Planner** (secondary). Outcome: the privileged effect on regret, per interpreted condition. Two predictors: the regret
that the learner model with the lowest primary error predicts from its profile over the planner's own histories; and the
model's measured average log-odds distortion on open probes. Each is mapped to regret by a straight line fitted on the
other conditions (leave-one-condition-out), which favours the second, as the first needs no fit. The profile "predicts
better" if its error is lower with a 95% seed-bootstrap interval below 0. Also reported: every learner model, errors
without any fit, the average distortion put through the planner as a level shift, and the models' own measured takes
at the planner's histories.

**Failed predictions are reported with the same weight.** No number is refitted and no term is added.

## 8. Checks before the run

**Planted learners.** Each learner model, and the exact and zero learners, was made the truth in all conditions (with
seed noise of 0.03) and the analysis run: see `PB_SC_predictions/planted.json` and the table below.

Not assessable: `planted.json` was missing at freeze. The planted-learner check was not run before the main job was
submitted (outage triage; see `PB_SC_runs.md`). No gate number is stated here.

**Calibration** (seed 690, outside the study; privileged arm only, competence and timing only; no control was trained and
no contrast was read): 6 runs, 42 minutes, about 9 GB (job 7760049 on ICE). Competence and timing only, as above.

## 9. Execution

One CPU job (24 cores), resumable: one file per run, written whole; a finished run is skipped. Training episodes are
regenerated from (player, seed, number) and only their hash is stored. Weights are kept for stage 1 only. The job starts
no new run in its last 45 minutes or when its folder passes 0.9 GB. Runs go seed by seed (one seed after another, longest
first within a seed), so a time limit costs whole late seeds and no condition falls behind another. Expected size: 0.3 GB.

If fewer than 6 seeds of a condition finish, that condition is not read.

## 10. Limits known in advance

- One small world, one family of small networks trained from random weights, LR1 only. Nothing here concerns pretrained
  language models.
- The models were chosen after seeing W6, whose data pointed to the box-blind state. The test is whether they predict
  *new* conditions.
- Privileged and replayed arms differ in everything the information changes, including how often takes succeed.
- The learning rate is the same for every network and number of steps, as in W6. It may suit some networks badly; the
  competence rule is the guard.
- Steps at fixed episodes also means passes over the data. The two step rows (at 20,000 and 320,000 episodes) separate
  the two only partly.
- Eight seeds.

## 11. Review

Independent design review was skipped for the cluster outage (process deviation, `PB_SC_runs.md`). This design was
frozen without it.
