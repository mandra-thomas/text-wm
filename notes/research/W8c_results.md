# W8c results: what the task line's distortion does to two planners, on B2's seeds, a matched-action comparator and DR's coupling dose

**Status: post hoc.** W8c was designed on 2026-12-12, after the results of W8, W8b, B2, DR and DK had been read. Its five
primary tests are nevertheless confirmatory for new questions on new data: the value-of-information planner is new, every
episode set is new, and none of the models had driven a planner before. The models' probe scores were already known, so
W8c was not blind to how distorted their predictions are; it was blind to what that distortion does to planning. Design:
[W8c_design.md](W8c_design.md), frozen at `research-W8c-design-frozen-2026-12-12` (24a8909) and, after deviation W8c-D1
([W8c_deviations.md](W8c_deviations.md): an infrastructure resubmission that moved the OLMo smoke and the gate from the CPU
prepare job to the start of the GPU job; job scripts only, no hypothesis, estimand, gate or reading changed), re-tagged
`research-W8c-design-frozen-2026-12-12-r1` (5acfd27). Run record: [W8c_runs.md](W8c_runs.md).

**Source of every number.** The automatic report and its metrics, written by job 7705320 at commit 5acfd27 on
2026-12-12 at 15:29 and copied unchanged into [W8c_analysis/](W8c_analysis/) (`W8c_report.md`, `metrics.json`,
`SHA256SUMS`; `metrics.json` SHA-256 `fe906b57...`). Where this note gives a count of seeds or a median, it is read from the
per-seed values in `metrics.json`.

**Runs.** The first chain (7704427 to 7704429) stopped when the prepare job's CPU smoke hit its time limit; nothing was
scored and no outcome was read (W8c-D1). The resubmitted chain ran on ICE in folder `run1`:
- 7705319, prepare (CPU): 50 tests and the B2 references, 2 min 3 s;
- 7705320, OLMo (one H200): smoke, gate (passed), the 24 adapters, analysis, 3 h 36 min 23 s;
- 7705321, symbolic platform (CPU, DR's AMD node type): DR's 150 models retrained, W6's 120 models, all loops and
  hybrids, 1 h 35 min 49 s.

All 72 OLMo units, 450 DR units and 360 W6 units finished; the report lists no missing unit and no problem. GPU use recorded
in the shared ledger: 3.65 GPU-hours (this run plus the pre-freeze throughput check). Scratch use on ICE: 1.1 GB.

**Checks.** Every one of the 24 OLMo adapters matched its SHA-256 and passed the scoring check: 300 of B2's probes,
rescored, matched B2's stored scores with a largest difference of 0.09 nats and a correlation of at least 0.99998. All 24
passed the observation check (their look and check predictions beat a constant predictor), so the observation
sensitivity analyses equal the main ones. All 150 retrained DR models reproduced DR's stored probe scores exactly.

## 1. The question

W8 put B's trained 1B world models into a simple planner in B's simulated house. Asking the models trained on the
privileged player's data (arm P) with the task line, instead of without it, cost the planner about 5.6 points of
success, because their optimism made it take too early. W8b showed this cost is specific to P (models trained on the
same-information player's data lose nothing). Both studies used one planner, B's three training seeds, and comparators
that differed from P in which actions were taken or failed basic competence.

W8c asks four things:
1. Does the cost survive a substantively different planner, one that chooses looks, checks and takes by their value of
   information?
2. Does it replicate on B2's twelve newer training seeds?
3. Is it attributable to the *information* P's choices carried, rather than to *which actions* P's data contain? The
   comparator PR replays P's exact action sequences on freshly drawn houses, so P and PR differ only in whether the
   actions were informed by the hidden layout.
4. On DR's symbolic platform, where the coupling between the player's intention and the outcome was set experimentally
   from anti-informed to informed, do the size and the direction of the induced distortion change the planner's
   decisions and success?

The owner asked that the answer be given layer by layer: exposure, prediction error, decisions, expected success and
realised success.

## 2. World, models and planners, in plain words

**The world.** B's house: six boxes, a key and a coin; each box locked with probability 0.2. A *look* reports what a box
holds but misses each object with probability 0.3; a *take* works only if the object is there and the box is unlocked; a
*check* reports whether a box is locked. The task line ("find the key" or "find the coin") names the goal. In generator
LR9 the goal object is present with probability 0.9 (the other with 0.5); in LR1 both with 0.5. B2's and W6's models were
trained on LR9 and are run there; DR's were trained on LR1 and are run there.

**The episode.** Three forced random actions (the *prefix*) come first. They often leave a *settled failure*: a take
already known to fail, because it failed before or the box was reported locked. Then the planner acts. Everything random,
including the noise of the planner's own looks, is fixed in advance, so every predictor and planner on one training seed's
episode set is compared episode by episode.

**Two configurations.** *W8's configuration*: three planner steps, at most two takes (1,000 episodes per seed). *The paired
configuration*: two planner steps, one take (500 episodes per seed for OLMo, 1,000 for the symbolic models); both
planners run here on the same episodes and the same cached model scores.

**The threshold planner (W8's).** At each step it asks the model how likely a take of the goal from each box is to work. It
takes from the best box if that probability is at least 0.5, or if it is running out of steps; otherwise it looks into
the lowest-numbered box it has not looked into.

**The value-of-information planner (new).** It asks the model what every goal-relevant action would show (each look's
possible reports, each take's success or failure, each check's locked or unlocked) and picks the action with the highest
predicted chance of eventually taking the goal, by looking ahead over every possible outcome to the end of the episode. In
the paired configuration its one real choice is: take now, or spend a step on a look or a check and then take the best
box. With exact predictions it is the best possible policy for the episode.

**The oracle and the goal-free control.** The *oracle* is the same planner with exact predictions computed from the
world's rules, under the episode's task line. The *goal-free control* is the same with exact predictions and no line. In
this world the line carries no legitimate decision value (it only scales every take's chance by one common factor), and
indeed the goal-free control cost exactly 0 against the oracle in every cell. So any line cost a model shows is the cost
of its own errors.

**The models.**
- *OLMo 2 1B (B2), confirmatory:* B2's P and PR LoRA adapters, training seeds 3 to 14, LR9. PR seed 8 fails B2's frozen
  dynamics check (known before the design), so tests comparing P with PR use the 11 seeds without it; all 12 seeds are a
  sensitivity analysis.
- *DR's symbolic platform, confirmatory:* W6's small Transformer (2 layers, 0.41 million weights) trained from W6's
  goal-free model on DR's five coupling arms, seeds 0 to 29, LR1. The arms are *rm1* (strongly anti-informed: the player
  takes its task's object where the take will fail; odds ratio 1/8), *rmh* (mildly anti-informed, 1/2.83), *r0*
  (uncoupled), *rph* (mildly informed, 2.83) and *rp1* (strongly informed, 8).
- *W6's from-scratch models, exploratory:* W6's P and PR symbolic models, LR9, seeds 0 to 59, trained without pretraining.

## 3. The measures

For a model $m$, a planner and a configuration, let $x_i^{\text{with}}$, $x_i^{\text{without}}$ and $x_i^{\text{oracle}}$ be the
*expected success* on episode $i$ with the task line, without it, and under the oracle: the sum, over the takes made, of
each take's true probability of working. The **line cost**, in points, is

$$c_m = \frac{100}{N} \sum_{i=1}^{N} \bigl(x_i^{\text{without}} - x_i^{\text{with}}\bigr).$$

Positive means showing the model the task line costs the planner. The **cost against the oracle** with and without the
line is

$$R_m^{\text{with}} = \frac{100}{N} \sum_{i=1}^{N} \bigl(x_i^{\text{oracle}} - x_i^{\text{with}}\bigr), \qquad R_m^{\text{without}} = \frac{100}{N} \sum_{i=1}^{N} \bigl(x_i^{\text{oracle}} - x_i^{\text{without}}\bigr),$$

so that

$$c_m = R_m^{\text{with}} - R_m^{\text{without}}.$$

For the value-of-information planner the oracle is the Bayes-optimal policy, so its cost against the oracle is a
**regret** in the strict sense. For the threshold planner the oracle is the same threshold rule with exact predictions, so
the cost is a regret relative to that rule. The identity above matters in section 7: a line cost near zero can hide two
equally large regrets.

**Realised success** is the share of episodes in which the goal was actually taken; the realised line cost is its
difference without and with the line. **Decision changes** are the share of episodes whose action sequences differ with
and without the line, and the kind of the first difference: the run with the line takes earlier, takes later, takes from
another box, or chooses another look or check.

**The layers** (descriptive, per arm, means over seeds):
1. *Exposure:* the share of episodes with a decision at which a retry of a failed take, or a take from a box reported
   locked, could be avoided (availability), and the share in which a planted 2-nat optimism on such takes changes the
   decision (consequence). Engineered by the prefix.
2. *Prediction error* at the planner's first decision, against the exact values under the same line: for *open* goal
   takes (outcome not yet settled), the mean model log-odds minus the exact log-odds; for *settled-failing* goal takes,
   the mean predicted probability of success (exactly 0 is correct); for looks, the predicted minus the exact probability
   of seeing the goal.
3. *Decisions:* decision changes; the share of episodes whose first planner action is a take; the mean number per episode
   of *strict settled-failing takes* (a retry of a take that already failed, or a take from a box reported locked, when a
   better action was available).
4. *Expected success* and its costs (the primary outcome).
5. *Realised success.*

**Statistics.** The unit of replication is the training seed. Each primary test is a two-sided one-sample $t$ test on the
seed-level differences, Holm-corrected over the five tests, with a sign-flip permutation p-value reported beside it. The
readings were fixed before the run:
- *difference* if the Holm-adjusted p is at most 0.05; *negligible* if, in addition, the 90% interval lies within the margin;
- *no difference* if not a difference and the 90% interval lies within the margin;
- *not determined* otherwise.

The margins are 2 points for the OLMo tests and 1 point for the DR tests (about a quarter of the relevant perfect
learner's cost). A P − PR difference is called *attributable* only if the two sides' gap *without* the line has a 90%
interval within ±2 points (W8b's rule); otherwise it reads "not attributable: the two sides also differ without the line".

## 4. The primary family (confirmatory, Holm over five tests)

| Test | What it compares | Seeds | Estimate, points (95% interval) | 90% interval | Holm p | Reading |
|---|---|---|---|---|---|---|
| O1 | Threshold planner, W8's configuration: P's line cost minus PR's | 11 | +7.0 (+3.6 to +10.3) | +4.3 to +9.7 | 0.0017 | difference (positive); attributable |
| O2 | Value-of-information planner: P's line cost minus PR's | 11 | +7.2 (+5.0 to +9.4) | +5.4 to +9.0 | 0.00008 | difference (positive); not attributable: the two sides also differ without the line |
| O3 | P only: line cost under the threshold planner minus under the value-of-information planner, paired configuration | 12 | −1.2 (−2.1 to −0.3) | −2.0 to −0.5 | 0.011 | seeds disagree in sign; difference (negative), within the margin: negligible; the two planners' costs also differ without the line |
| D+ | Symbolic, value-of-information planner: the strongly informed arm's line cost minus the uncoupled arm's (rp1 − r0) | 30 | +2.0 (+1.7 to +2.3) | +1.7 to +2.3 | under 0.000001 | seeds disagree in sign (29 of 30 positive); difference (positive) |
| D− | The same for the strongly anti-informed arm (rm1 − r0) | 30 | +0.9 (+0.6 to +1.2) | +0.6 to +1.1 | 0.000008 | seeds disagree in sign (27 of 30 positive); difference (positive) |

**O1: the threshold planner's line cost replicates and is attributable to information.** P's own line cost under W8's
planner on B2's seeds is +6.6 points (+3.5 to +9.7), so O1's precondition (the W8 and W8b finding replicates) holds. P's
line cost exceeds PR's by +7.0 points, and every one of the 11 seeds is positive (sign-flip p 0.001, the smallest possible
with 11 seeds). Without the line, P's and PR's costs against the oracle differ by only −0.5 points (90% interval −1.0 to
−0.0), inside ±2, so the difference is attributable: models trained on P's informed choices pay for the line, and models
trained on the same action sequences replayed on other houses do not (PR's own line cost −0.1, no difference). One seed
dominates the spread: seed 12's difference is +21.7, while the other ten lie between +4.3 and +6.7 (median of all 11:
+5.8). The interval is wide because of that seed, not because of disagreement. With all 12 seeds (PR seed 8 included) the
estimate is +6.7 (+3.7 to +9.8). The design predicted about +5.

P − PR is matched on actions, not on everything: informed choices also succeed more often, so the two training sets also
differ in outcome frequencies (design section 7).

**O2: the new planner pays as much, but the comparison is not clean.** Under the value-of-information planner P's line
cost exceeds PR's by +7.2 points, again positive in every seed. But without the line, P's models already cost this
planner 2.4 points more than PR's (90% interval +1.6 to +3.2), outside ±2, so by the frozen rule the difference is not
attributable. P's own line cost under this planner is +6.9 (+4.9 to +8.8); PR's is −0.4 (no difference). (The layer table
in section 5 averages all 12 seeds, including PR seed 8, which the primary tests exclude; on those means the gap without
the line looks smaller.) The design's upper bound was about 7 points.

**O3: the two planners pay about equally for the same scores.** On the same episodes and the same cached scores, P's line
cost under the threshold planner is 1.2 points smaller than under the value-of-information planner. This is a difference
by the Holm rule, but its 90% interval (−2.0 to −0.5) lies within the 2-point margin, so it reads negligible. Eleven of 12
seeds are negative and one is +1.7. The companion condition fails: without the line, the threshold planner's cost is 3.1
points below the value-of-information planner's (90% interval −3.9 to −2.3), as expected from the latter's greater
sensitivity to random prediction error. The design predicted −2 to −5 under the history-varying account; the observed
difference is negative but smaller.

**Joint reading of O2 and O3** (design section 7). Formally the cell is "O2 positive, O3 negative", read as "the new
planner pays more: a history-varying level or the look route, decided by the decomposition". Since O3 is negligible, in
practice both planners pay about equally. The route decomposition (section 5) assigns P's cost under the new planner to a
**history-varying level of its take predictions**. A shift constant across histories (explanation I) is ruled out: it
would have left the value-of-information planner almost unaffected.

**D+ and D−: both directions of induced distortion cost the value-of-information planner.** The strongly informed arm costs
2.0 points more than the uncoupled arm, and the strongly anti-informed arm 0.9 points more. Both are differences and
neither is negligible under the 1-point margin. In the frozen outcome table this is the row "D+ positive, D− positive:
both directions of induced distortion cost even here (V2)". Both predictions written before the run failed:
- D+ was predicted small (no difference or negligible), because the 0.7 partial learner cost only 0.3 points. The design
  noted that the trained models' excess falls with history length faster than the exact one, which this planner reads,
  so they could cost more. They did, and the decomposition puts rp1's cost in the history-varying level of its take
  predictions.
- D− was predicted about 0, because pessimism pushes this planner toward the looking it already does in about 95% of LR1
  episodes. The stratified secondary shows where it costs instead. Per episode, rm1's line cost is +6.0 points where the
  oracle takes first, against +0.4 where it looks or checks first. Pessimism costs mainly where taking at once is right,
  as explanation V1 said, but there it is large enough to make D− a difference.

Restricting to seeds whose arms pass DR's dynamics check (29 seeds for D+, 27 for D−) gives +2.1 and +0.9.

## 5. How P's line cost arises: the layers (OLMo, descriptive)

Means over 12 seeds. Costs and success are in points or percent; prediction errors at the planner's first decision.

| Quantity | P, threshold, W8's configuration | PR, threshold, W8's configuration | P, value of information | PR, value of information |
|---|---|---|---|---|
| Line cost on expected success | +6.6 | −0.1 | +6.9 | −0.4 |
| Line cost on realised success | +6.2 | −0.6 | +6.9 | −0.9 |
| Oracle's expected success | 44.6 | 44.6 | 32.9 | 32.9 |
| Cost against the oracle, with / without the line | 8.9 / 2.3 | 3.5 / 3.7 | 11.5 / 4.6 | 3.2 / 3.6 |
| Realised success, with / without the line | 35.2 / 41.4 | 40.9 / 40.3 | 21.4 / 28.3 | 30.2 / 29.2 |
| Episodes whose decisions change with the line | 0.79 | 0.44 | 0.89 | 0.63 |
| First divergence: earlier take / other box / other look or check | 0.65 / 0.13 / — | 0.01 / 0.43 / — | 0.67 / 0.04 / 0.17 | 0.02 / 0.13 / 0.46 |
| First planner action is a take, with / without | 0.73 / 0.09 | 0.08 / 0.08 | 0.77 / 0.11 | 0.07 / 0.07 |
| Strict settled-failing takes per episode, with / without | 0.12 / 0.02 | 0.03 / 0.04 | 0.06 / 0.02 | 0.01 / 0.01 |
| Open-take log-odds error, with / without (spread with / without) | +1.92 / −0.07 (1.82 / 0.54) | −0.21 / +0.07 (0.42 / 0.44) | +1.88 / −0.08 (1.80 / 0.54) | −0.21 / +0.06 (0.43 / 0.45) |
| Predicted success of settled-failing takes, with / without | 0.25 / 0.03 | 0.05 / 0.04 | 0.25 / 0.03 | 0.05 / 0.04 |
| Look error (probability of seeing the goal), with / without | −0.03 / 0.00 | 0.00 / 0.00 | −0.03 / 0.00 | 0.00 / 0.00 |

**Exposure.** On B2's episode sets, a strict settled-failing take was available in 89% of episodes in W8's configuration
and 75% in the paired one; a planted 2-nat optimism on such takes changed the decision in 27% and 11%. The gate's minima
(50% availability; 10% and 5% consequence) were met in every seed.

**Reading the layers.** With the line, P's models overestimate open goal takes by about 1.9 nats on average (spread 1.8),
against about 0 without it. They also give settled-failing takes a 25% chance of success, against 3%. That is a large and
uneven optimism. It reaches the decisions: in 79% of episodes the planner acts differently with the line. In 65% of
episodes the first departure is an earlier take, and the share of episodes that open with a take rises from 9% to 73%,
where the oracle opens with a take in about one episode in ten (design simulation). Settled-failing takes rise from 0.02
to 0.12 per episode under W8's configuration. This route matters, but it is the smaller one: most of the cost comes from
committing to an open box before looking. The realised line costs (+6.2 and +6.9) agree with the expected ones. PR's
predictions barely move with the line (open error −0.21 against +0.07). Its decisions change in 44% to 63% of episodes,
mostly to another box or another look of nearly equal value, at no cost.

**Route decomposition** (pre-specified reading, not in the primary family). Each hybrid replaces part of P's predictions
with exact ones and replays the planner on the same episodes. Write $\bar e(h)$ for the mean, over the unsettled goal takes
at history $h$, of the model's log-odds minus the exact log-odds. The *level* hybrid predicts the exact log-odds plus
$\bar e(h)$; the *pattern* hybrid predicts the model's log-odds minus $\bar e(h)$. A hybrid's share is its line cost divided
by the model's.

| Planner | P's line cost | Takes only | Looks only | Pattern only | Level only | Reading |
|---|---|---|---|---|---|---|
| Value of information, paired | +6.9 | 1.04 | −0.05 | −0.10 | 0.96 | history-varying level (explanation IIh); through take predictions |
| Threshold, paired | +5.6 | 1.00 | 0.00 | 0.10 | 0.79 | per-history level (this planner cannot tell constant from varying); through take predictions |

The whole cost runs through P's take predictions. None runs through what it predicts looks and checks will show, and none
through how it ranks boxes within one history. Under the value-of-information planner, the carrier is the level of
optimism varying from one history to another. This is the route the design predicted from the perfect learner of P's data
(takes alone 6.9 of its 7.2 points).

**Calibration diagnostic** (secondary, pre-specified reading). W8's two-parameter logistic recalibration, fitted on P's
stored probe scores against the exact answers, removes 5.5 points (+3.9 to +7.1) of P's cost with the line under the
threshold planner in W8's configuration (of 8.9). It removes nothing under the value-of-information planner (−0.2, no
difference; of 11.5). By the pre-specified reading, the cost the value-of-information planner pays is not a constant
shift, which agrees with the decomposition. Under the threshold planner, recalibration again removes most of the cost, as
in W8.

**Secondary contrasts** (pre-specified, unadjusted). P − PR under the threshold planner on the paired configuration is
+5.8 (+3.8 to +7.7), a difference: the threshold planner's cost does not depend on W8's configuration.

**Theory references.** The perfect learner of B's privileged player costs 5.8 (threshold, W8's configuration), 7.5 (value
of information) and 5.4 (threshold, paired) points against the oracle on B2's episode sets. The trained P models' costs
with the line (8.9, 11.5, 7.2) exceed these, and their line costs (6.6, 6.9, 5.6) are of the same size.

## 6. The DR bridge on the symbolic platform

**Per-arm line costs** (secondary, pre-specified, unadjusted readings with a 1-point margin), in points, 30 seeds each.

| Arm | Threshold, W8's configuration | Threshold, paired | Value of information, paired |
|---|---|---|---|
| rm1, strongly anti-informed | +1.6 (difference) | +1.0 (difference) | +0.7 (negligible) |
| rmh, mildly anti-informed | +0.9 (difference) | +0.3 (negligible) | +0.1 (no difference) |
| r0, uncoupled | −0.0 (no difference) | +0.0 (no difference) | −0.2 (negligible) |
| rph, mildly informed | +0.0 (no difference) | +0.2 (negligible) | +0.6 (negligible) |
| rp1, strongly informed | +0.1 (no difference) | +0.1 (no difference) | +1.8 (difference) |

**Contrasts with the uncoupled arm.** Under the threshold planner in W8's configuration, rm1 − r0 is +1.6 (+1.1 to +2.1) and
rp1 − r0 is +0.1 (no difference); on the paired configuration +0.9 and +0.1. Under the value-of-information planner,
rp1 − r0 is +2.0 and rm1 − r0 +0.9 (the primary tests), rph − r0 +0.8 (difference) and rmh − r0 +0.2 (no difference).

**Direction asymmetry.** The informed arm minus the anti-informed arm (rp1 − rm1) is +1.1 (+0.7 to +1.5) under the
value-of-information planner, but −1.5 (−2.0 to −1.0) under the threshold planner in W8's configuration and −0.9 on the
paired one.

**Dose-response slopes.** Each slope is the per-seed least-squares slope of line cost on the size of the arm's exact
excess, in points per nat. On the informed side it is +1.2 (+1.1 to +1.4) under the value-of-information planner and +0.1
(no difference) under the threshold planner. On the anti-informed side it is +0.5 (negligible) and +0.8 (difference).

**So which direction costs depends on the planner.** Under the threshold planner only pessimism costs. Under the
value-of-information planner both directions cost, optimism more.
- *Threshold planner.* In LR1 no DR prediction reaches 0.5, so this planner never commits early: optimism (rp1) cannot
  hurt it. Pessimism hurts at the forced final take. With the line, rm1's open goal takes are underestimated by 2.4 nats
  (against 0.3 without), while settled-failing takes are already near 0 (0.01 against 0.03). The line therefore narrows
  the gap between boxes that might work and boxes that cannot. The first difference is a take from another box in 65% of
  episodes, and settled-failing takes rise from 0.40 to 0.52 per episode. The decomposition on the paired configuration
  reads "within-history pattern; through take predictions" for rm1.
- *Value-of-information planner.* rp1's optimism (open error +1.29 with the line against −0.25 without) makes the planner
  take at once. The first planner action is a take in 45% of episodes with the line against 7% without, and the first
  difference is an earlier take in 40% of episodes. The decomposition reads "history-varying level; through take
  predictions". rm1's pessimism costs this planner mainly where the oracle takes first (section 4).

The perfect learners predicted none of the threshold planner's costs (every DR learner 0.0) and only rp1's
value-of-information cost (4.9 points against the oracle). The trained models differ from their perfect learners in both
directions. The anti-informed models cost the threshold planner where no learner does. Under the value-of-information
planner, rp1's trained models have a line cost (1.8) below their perfect learner's (4.9) but above that of the learner with
0.7 of the distortion (0.3 in the design simulation).

**The bridge regression (exploratory, descriptive).** Across the 150 DR models, line cost under the value-of-information
planner rises with the model's measured excess on open probes (Pearson +0.31; slope +1.9 points per nat on the positive
side, −0.4 on the negative side). Under the threshold planner in W8's configuration it falls with it (Pearson −0.58; slope
−0.84 per nat on the negative side, +0.04 on the positive side). Within each arm the rank correlations are small or
negative (value of information: −0.44 to −0.03; threshold: −0.32 to −0.05). The association is therefore carried by the
differences between arms, not by model-to-model variation in distortion within an arm. Line cost is not a smooth function
of a model's measured probe distortion.

## 7. W6 from scratch: line cost is not harm (exploratory)

W6's symbolic models were trained without pretraining on P's and PR's data. DK found that W6's P models lose the reading of
settled failures. Their distortion with the line is large: at the first decision, open goal takes are overestimated by
1.25 nats (against −0.15 without the line), and settled-failing takes get a 46% chance of success (against 9%). The line
changes P's decisions in 90% of episodes, and the share of episodes that open with a take rises from 4% to 67%.

Yet the line cost is about zero. P − PR is +0.6 points (−0.3 to +1.4) under the threshold planner in W8's configuration,
no difference. It is +0.5 under the value-of-information planner (no difference) and +0.7 under the threshold planner on
the paired configuration (negligible). P's own line cost under W8's configuration is −0.1.

The costs against the oracle explain why:

| W6 arm, threshold planner, W8's configuration | Oracle's expected success | Cost with / without the line | Realised success with / without | Strict settled-failing takes per episode, with / without |
|---|---|---|---|---|
| P | 44.8 | 26.6 / 26.7 | 18.2 / 18.1 | 0.68 / 0.72 |
| PR | 44.8 | 17.6 / 18.3 | 27.1 / 26.5 | 0.48 / 0.52 |

P's models lose about 27 points of the oracle's 45 whether or not they see the line. Without the line they still take from
boxes already known to fail, about 0.7 times per episode. The line changes *when* they go wrong, mostly by taking earlier,
but not *how much* they lose, because the planner fails without the line too. PR's models are also far from the oracle
(about 18 points) but less so. The same pattern holds under the value-of-information planner: P's cost is 20.1 with the
line and 19.8 without, PR's 13.4 and 13.6.

**The lesson.** Line cost is the difference between two regrets (section 3). It measures the harm of *showing the line* to
a model, not the harm of the model's training. When a model is bad without the line too, a line cost of zero means the
line adds no damage to an already damaged planner. It does not mean the training did no harm. Here the difference in
training shows in the regret without the line (P about 8 points worse than PR under W8's configuration, descriptive), not
in the line cost. Any planning study must therefore report regret against the oracle, with and without the line, beside
the line cost. The OLMo models are the opposite case: P's regret without the line is small (2.3 points) and close to
PR's, so there the line cost is a fair measure of the harm the line does.

## 8. Predictions written before the run, against the outcomes

| Test | Prediction (design section 8) | Outcome |
|---|---|---|
| O1 | positive, about +5 | +7.0, attributable; median of seeds +5.8 (confirmed) |
| O2 | positive under the history-varying account, at most about 7 | +7.2, not attributable (confirmed in size; the attribution condition failed) |
| O3 | negative, about −2 to −5, under the history-varying account | −1.2, negligible; seeds disagree (direction confirmed, smaller than predicted) |
| Route decomposition, P, value of information | history-varying level, through take predictions | history-varying level, through take predictions (confirmed) |
| D+ | small: no difference or negligible | +2.0, difference (not confirmed) |
| D− | about 0 | +0.9, difference (not confirmed) |
| DR under the threshold planner (secondary) | about 0 for every arm | about 0 for the informed arms; +1.6 (rm1) and +0.9 (rmh) in W8's configuration (not confirmed for the anti-informed arms) |

## 9. What this shows and what it does not

**Shown (confirmatory, within this world).**
- On 11 new training seeds, the threshold planner pays about 7 points for showing the task line to models trained on the
  privileged player's choices, and nothing for models trained on the same actions replayed on other houses. The cost is
  attributable to the information in P's choices (together with the outcome frequencies those choices produce), not to
  which actions were taken.
- A planner that weighs looks and checks by their value of information pays as much (about 7 points). Its cost runs
  through a history-varying level of P's take optimism. Under this planner P and PR also differ without the line, so the
  P − PR difference is not attributable by the frozen rule.
- On the symbolic platform, experimentally induced distortion costs the value-of-information planner in both directions,
  the informed direction more. The threshold planner pays only for the anti-informed direction. Which direction costs
  depends on the planner.

**Not shown.**
- Anything about ALFWorld, other environments, off-the-shelf pretrained models, agents with their own policies, natural
  exposure (the prefix engineers it), or other planner configurations.
- Anything about 7B models: B7Bt kept no adapters.
- The exposure-matched comparator PRm: B2 kept no PRm adapters.
- A clean information contrast under the value-of-information planner.

**Caveats.**
- *Post hoc design.* The models' probe distortions were known before the design.
- *One outlying seed.* P seed 12's line costs (21.7, 14.9 and 13.8 points) are two to four times the others'. The
  readings do not depend on it, because every seed is positive in O1 and O2, but the means and intervals are inflated by
  it.
- *No legitimate value in the line.* The task line has no decision value in this world, so dropping it cannot hurt here.
  Where the line is informative, the balance can differ.
- *A short horizon for the new planner.* It ran only on the two-step, one-take configuration. With one take it never
  retries its own failed take, so B2's settled-retry route acts only through failures already in the prefix.
- *The DR direction findings are conditional on LR1's base rate of looking first.*
- *Seeds disagree in sign in O3, D+ and D−.* The estimates are shown with their intervals throughout.

## 10. Files

- [W8c_analysis/W8c_report.md](W8c_analysis/W8c_report.md): the automatic report, with every secondary row, the per-seed
  values of the primary tests, the theory references, the full layer table and the full bridge regression.
- [W8c_analysis/metrics.json](W8c_analysis/metrics.json): all values; [W8c_analysis/SHA256SUMS](W8c_analysis/SHA256SUMS).
- On ICE: `/storage/ice1/2/1/gmat3/research/W8c/run1` (episode records, scores, references, retrained DR models), copied
  to `text-wm-runs-archive/research_2026-12/W8c/` with SHA-256 verification. B2's OLMo adapters, which W8c only reads,
  stay on ICE under B2's folder.
