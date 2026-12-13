# W8e results: the settled-prediction cost in an otherwise exact planner, 1B phase only

**Qualifier, as the design requires in the first lines.** In W8e, "1B" and "7B" mean two checkpoints of one family
(OLMo-2), each trained with its own recipe: base checkpoint, learning rate, midpoint scoring and training GPU all differ.
No reading in W8e is about scale. In this run no 7B model was run at all (deviation W8e-D1), so no reading below compares
sizes, and this note makes no claim about the 7B models.

**Status: post hoc study; confirmatory primary not computed.** Design: [W8e_design.md](W8e_design.md), frozen at
`research-W8e-design-frozen-2026-12-12` (99c6d34) and re-tagged `research-W8e-design-frozen-2026-12-13-r1` (d1e3045)
after deviation W8e-D1 ([W8e_deviations.md](W8e_deviations.md)), which was written before any W8e unit ran. Run record:
[W8e_runs.md](W8e_runs.md). Every number below comes from the automatic analysis written by job 7717986 at d1e3045
(`analysis/metrics.json` and `analysis/W8e_report.md`; SHA-256 `86c5bfd6…` and `73f62cca…`, matching `SHA256SUMS`
on ICE and in the local archive), or from the run's own gate, check, metadata and log files (section 4). Where the
automatic report does not print a pre-specified per-size readout but `metrics.json` holds it per model, the seed mean
and its 95% interval were computed for this note by `scripts/research/W8e_results_readouts.py` with the analysis's own
seed-level $t$ method; those numbers are marked "aggregated for this note". The same script, given the run's `lm1B`
folder, computes the two post hoc checks of section 9 from the saved runs.

**Runs.** One GPU job, 7717986 (one H200, 17 min 13 s wall time, **0.29 GPU-hours** of the 1.17 reserved under
W8e-D1), ran W8e's tests, the 1B gate, the smoke and all 12 1B models, then the analysis. The earlier job 7711755 (the
frozen design's two-phase job) was cancelled before it started. Every scoring check and every observation-competence
check passed.

## 1. What W8e asks, from first principles

**The world and the planner.** As in W8, W8c and W8d: B's house world with generator LR9 (six boxes, some locked, one
goal object per episode). A *threshold planner* plays each episode: it first replays three fixed "prefix" steps, then
has three planner steps in which it may make at most two *takes* of the goal object. At each step it takes from the box
whose predicted success is highest if that prediction is at least 0.5, or if it is running out of steps (steps left no
more than takes left: then it is *forced* to take its best box); otherwise it *looks* into the lowest-numbered box it has
not yet looked into. The predictions come from a language model (a trained adapter) or, for the *oracle*, from the exact
world model. *Expected success* of an episode is the summed exact success probability of the takes the planner made,
in points (times 100). Each model plays the same 1,000 episodes per training seed (episode set $4027 + k$ for seed $k$),
so every comparison is paired by episode.

**Settled-failing goal takes.** A take of the goal object from a box is *settled-failing* when its exact success
probability, given what has happened so far, is 0: the same take already failed (a *retry*), the box was reported locked
(a *locked-box take*), or the object was seen in another box (*elsewhere*). Whether a take is settled-failing is fixed
by the history alone. The *task line* is the sentence in the prompt that states the episode's goal; the *neutral line*
says only "explore the house". Earlier work (B2, B7Bt) found that the task line raises the models' predicted success on
exactly these hopeless takes, more for P than for the controls.

**Models.** B2's 1B adapters on OLMo-2-0425-1B, two arms, training seeds 3 to 8: *P*, trained on the privileged
player's episodes, and *PR*, trained on P's actions replayed on fresh layouts (the negative control, which sees the
same actions without the privileged information). PR seed 8 is excluded by B2's dynamics check, a rule fixed before
W8e; it was run but not analysed.

**The five runs per model.** Each model drove the planner five times on the same episodes:
- *with the line:* the model's predictions under the episode's task line, everywhere;
- *without the line:* the model's predictions under the neutral line, everywhere;
- *settled route removed:* with the line, except that settled-failing goal takes get the model's neutral-line prediction;
- *isolated, with the line:* exact predictions everywhere, except that settled-failing goal takes get the model's
  prediction with the line;
- *isolated, without the line:* the same, with the model's neutral-line prediction on settled-failing goal takes.

**The two quantities.** Write $x_i^{m}$ for the expected success of run $m$ on episode $i$ and $N = 1000$. The
*isolated harm* (the design's "settled-prediction cost in an otherwise exact planner", a counterfactual) and the
*deployed settled-route harm* are

$$h^{\text{iso}} = \frac{1}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{iso, without}} - x_i^{\text{iso, with}}\bigr), \qquad h^{\text{dep}} = \frac{1}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{removed}} - x_i^{\text{with}}\bigr).$$

The isolated harm asks: if a planner were exact about everything except the hopeless takes, how much would the line's
effect on the model's predictions for those takes cost it? The deployed harm asks: in the planner that actually uses the
model's predictions everywhere, how much of the line's cost goes through those takes? The unit of replication is the
training seed: each quantity is computed per model, and the seeds' values are combined with a one-sample $t$ test and
$t$ intervals.

**The confirmatory primary (T1)** was a single cross-size test: for each seed $s$,

$$d_s = h^{\text{iso}}_{1B,P,s} - h^{\text{iso}}_{7B,P,s},$$

tested over at least 5 seeds against a 2-point margin. The design asked whether the 7B models' smaller probability-level
distortion on settled retries carries into smaller planning harm. It also required that every report quote both halves
together: the counterfactual isolated cost and the deployed bound, with the settled-take counts.

## 2. The deviation and what it removes

**W8e-D1 (owner's decision, 2026-12-13, before any W8e data).** W8d's planner job measured 1,119 to 1,224 s per 7B model,
against 98 s per 1B model: a factor of about 12, not the 3.1 to 4 that W8e's costing had taken from bulk probe scoring.
At that rate W8e's 7B phase would have needed about 6.5 GPU-hours. Within the frozen 3-hour limit it would have reached
about four 7B P models and no 7B PR model, so T1 would have been "not computed" after about 2 GPU-hours. The owner chose
to fund W8e's 1B phase only. Job 7711755, which had never started, was cancelled, and a new job was submitted with
`PHASES=1B`; no other code changed. This was a cost decision, not
a failed gate: the 7B gate was never evaluated (`gates.7B` is null in `metrics.json`).

**Consequences.** T1, every 7B reading and every cross-size contrast are *not computed*. The analysis lists all twelve 7B
models (P and PR, seeds 3 to 8) as "not run". Only the 1B per-size readings exist.

## 3. Headline (both halves, as the design requires)

**Counterfactual half.** The confirmatory T1 (the settled-prediction cost in an otherwise exact planner, P, 1B minus 7B)
is **not computed**: no 7B model was run (W8e-D1). At 1B alone, P's settled-prediction cost in an otherwise exact
planner is **+4.9 points of expected success (95% interval +3.4 to +6.4; six seeds, all positive)**. In that isolated
planner with the line, P makes **0.30 avoidable retry or locked-box takes per episode (+0.22 to +0.38)**, against 0.001
without the line.

**Deployed half.** In the planner as deployed, P's settled-route harm at 1B is **−0.3 points (95% interval −1.4 to
+0.7)**. Its 95% upper limit, 0.67, is below 1 point, so by the design's rule **the settled route carries less than 1
point as deployed at 1B**. With the line the deployed planner makes **0.019 avoidable retry or locked-box takes per
episode (+0.007 to +0.032)**, and the design's analytic cap on the deployed harm (the best live-box success forgone at
every avoidable settled take it made with the line, which as computed also includes takes from a box after the object
was seen elsewhere; section 6.2) is **+0.4 points (+0.2 to +0.6)**. At 7B both halves are not computed.

In words: at 1B, P's task line makes the model rate hopeless takes highly enough that a planner exact in every other
respect would lose about 5 points (against the oracle's 44.4 points of expected success); but the deployed planner,
although it meets settled boxes as options in most episodes, rarely chooses them, and the route carries less than a
point there. Whether either number is smaller for the 7B models is not known from W8e.

## 4. Gates, checks and every model

**Tests.** The job's tests (W8e's own and W8d's check that the reused W8c, W8 and house modules are byte-identical to
W8c's freeze): 20 passed.

**The 1B gate passed on every criterion** (`lm1B/gate.json`):
- *base:* the OLMo-2-0425-1B snapshot exists at the expected path;
- *time:* the stop time had not passed;
- *upstream:* not applicable at 1B (B2's adapters);
- *adapters:* all 12 present and matching W8c's SHA-256 manifest; none absent or wrong;
- *exposure:* W8d's oracle references, written at W8d's frozen commit 9c6fb54, show availability 0.875 to 0.921
  (criterion at least 0.50) and planted-bias consequence 0.249 to 0.288 (criterion at least 0.10) for seeds 3 to 8;
  the oracle's success rate is 0.418 to 0.450;
- *routing:* a predictor that raises on any key other than a settled-failing goal take, wrapped by the isolated
  planner and by the removed planner on its settled side, reproduced the oracle exactly; and a planted optimistic
  settled predictor (0.6) cost the isolated planner expected success;
- *smoke:* P and then PR seed 3 (an adapter swap) through all five runs on 20 episodes, every file written (260 and 222
  saved settled-query rows), scoring checks passing on 24 probes (median absolute difference 0.031 and 0.016; Pearson
  0.9999 for both).

**Per-model checks.** Each model's scoring check rescored 300 of B2's probes with the bfloat16 adapter on the H200 and
compared them with the run's stored scores: median and 95th-percentile absolute differences 0.000, largest difference
0.031 to 0.094, Pearson correlation 1.000 for all 12 (tolerances: median 0.25, 95th percentile 1.0, Pearson 0.99).
Each model's observation-competence check passed: the model's divergence from the exact distribution of look and check
observations (0.0051 to 0.0089 for looks, 0.0031 to 0.0087 for checks) was far below a constant predictor's (0.053 and
0.028). Every model's five runs carried the oracle reference's episode hashes; none was dropped. Each model took 60 to
68 s.

**Every model** (expected success in points; takes per episode; the oracle's expected success on the same episodes in
the "oracle" column; "check" gives the scoring check's largest absolute difference and Pearson correlation; "KL" gives
the observation-competence divergence for looks and checks):

| Arm | Seed | Isolated harm | Deployed harm | Line cost | Settled takes, isolated with the line | Settled takes, deployed with the line | Settled takes, route removed | Analytic cap | Oracle | Check | KL look / check | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P | 3 | +2.56 | −0.81 | +5.84 | 0.179 | 0.004 | 0.047 | 0.39 | 44.7 | 0.094, 1.0000 | 0.0080 / 0.0078 | included |
| P | 4 | +3.93 | +0.27 | +4.60 | 0.251 | 0.031 | 0.010 | 0.57 | 43.8 | 0.062, 1.0000 | 0.0072 / 0.0050 | included |
| P | 5 | +6.28 | −0.08 | +5.17 | 0.390 | 0.018 | 0.016 | 0.31 | 44.6 | 0.031, 1.0000 | 0.0083 / 0.0055 | included |
| P | 6 | +5.32 | +0.34 | +6.71 | 0.305 | 0.030 | 0.016 | 0.67 | 44.8 | 0.031, 1.0000 | 0.0057 / 0.0044 | included |
| P | 7 | +4.96 | −2.10 | +3.99 | 0.296 | 0.007 | 0.117 | 0.14 | 44.1 | 0.031, 1.0000 | 0.0061 / 0.0056 | included |
| P | 8 | +6.40 | +0.31 | +4.82 | 0.370 | 0.027 | 0.008 | 0.52 | 44.2 | 0.078, 1.0000 | 0.0089 / 0.0056 | included |
| PR | 3 | +0.19 | +0.27 | −0.22 | 0.016 | 0.048 | 0.030 | 1.38 | 44.7 | 0.047, 1.0000 | 0.0059 / 0.0031 | included |
| PR | 4 | +0.02 | −0.07 | −0.37 | 0.017 | 0.102 | 0.105 | 1.95 | 43.8 | 0.031, 1.0000 | 0.0056 / 0.0087 | included |
| PR | 5 | +0.12 | +0.04 | +0.19 | 0.008 | 0.005 | 0.002 | 0.09 | 44.6 | 0.063, 1.0000 | 0.0051 / 0.0036 | included |
| PR | 6 | +0.00 | +0.02 | +0.04 | 0.002 | 0.004 | 0.003 | 0.15 | 44.8 | 0.062, 1.0000 | 0.0056 / 0.0082 | included |
| PR | 7 | +0.19 | +0.43 | −0.34 | 0.017 | 0.034 | 0.012 | 0.68 | 44.1 | 0.047, 1.0000 | 0.0078 / 0.0033 | included |
| PR | 8 | +0.00 | +11.42 | +0.61 | 0.000 | 0.001 | 0.000 | 22.82 | 44.2 | 0.031, 1.0000 | 0.0059 / 0.0051 | excluded (B2's dynamics check) |

"Settled takes" in this table are W8c's *avoidable retry or locked-box takes*: takes from boxes where the object was seen
elsewhere, and unavoidable ones, are not counted (design section 6). The excluded PR seed 8 shows why it was excluded in
advance: with the line its planner takes the goal from a box after the object was seen elsewhere about 0.28 times per
episode (these takes are not in the count above, but they are in its deployed harm and cap). Its values are listed for
completeness only and enter no reading.

## 5. The confirmatory test and its conditions

| Pre-specified item | Reading | Why |
|---|---|---|
| T1: P's settled-prediction cost in an otherwise exact planner, 1B minus 7B (confirmatory primary) | not computed | No 7B model was run (W8e-D1); the test needs at least 5 seeds with both sizes and has 0. |
| Seed-level SD, effect size over that SD, per-seed contrasts, exact sign-flip p | not computed | As T1. |
| Precondition: P's isolated harm at 1B shown above 0, on T1's seeds | not computed | It is evaluated on T1's seeds, of which there are none. |
| Regret condition: the isolated planner's cost with the line against the oracle, 1B minus 7B, 95% interval above 0 | not computed | Needs 7B. |
| Without-the-line condition: the isolated planner's cost without the line, 1B minus 7B, 90% interval within 2 points either way | not computed | Needs 7B. |
| Replayed-action control: PR's isolated harm at 1B above 0, or P minus PR at 1B, minus P minus PR at 7B, not shown positive | not computed as a condition | The 1B half is available (below); the cross-size half needs 7B. |

By the design's outcome table, T1's row is "Not determined, not computed: the seeds could not tell, or too few
finished". Here the cause is that none were run, by the owner's cost decision; it is not a failed gate, not the stop
time and not a lack of power. No reading of the outcome table that depends on T1 applies: there is no statement in this
note that the line's effect on settled predictions costs less, more or the same at 7B.

The automatic report adds, beside the cross-size P-minus-PR contrast, "computed on fewer than 2 seeds: the replayed-action wording,
if applied, follows from missing PR runs, not from evidence". The wording was not applied, because T1 has no reading to
qualify.

For information only, the two halves of the conditions that exist at 1B are these. P's isolated harm at 1B over all six
seeds has a 95% interval above zero (section 6.1), so had T1 been computed on these seeds its precondition would have
been met on the 1B side. PR's isolated harm at 1B has a 95% interval of −0.01 to +0.22, not above zero, so the 1B half of
the replayed-action condition would not have triggered the "whole line response" wording; its other half cannot be
evaluated.

## 6. The 1B per-size readings

All readings in this section are labelled as the design labels them. The deployed bound is the design's secondary
question with a pre-specified claim rule; everything else is "exploratory (pre-specified)", read without adjustment for
multiplicity. Readings follow W8c's rules with the 2-point margin: "difference" if $p \le 0.05$ (with "negligible" if the
90% interval also lies within $\pm 2$), "no difference" if not a difference and the 90% interval lies within $\pm 2$, otherwise
"not determined"; seeds disagreeing in sign are named first.

### 6.1 The isolated harm (the counterfactual, per size)

**P at 1B: +4.91 points (95% interval +3.37 to +6.45; 90% interval +3.70 to +6.11; $p = 0.0004$; six seeds; exact
sign-flip $p = 0.031$). Reading: difference (positive).** The seeds give +2.56, +3.93, +6.28, +5.32, +4.96 and +6.40
(seed-level SD 1.47). On realised rather than expected success it is +4.7 (+3.3 to +6.0; aggregated for this note).
The harm is concentrated in about a quarter of the episodes: the isolated runs with and without the line made different decisions in
25.8% of episodes (20.9% to 30.7%); in 24.4% the run with the line made more avoidable settled takes, and in none did it
make fewer. The isolated planner without the line is almost exactly the oracle (its cost against the oracle is 0.01
points, −0.01 to +0.03), so the isolated cost with the line against the oracle, +4.92 (+3.38 to +6.46), is the isolated
harm itself.

**PR at 1B: +0.10 points (−0.01 to +0.22; five seeds). Reading: no difference.** Its isolated planner with the line
makes 0.012 avoidable settled takes per episode (+0.004 to +0.020).

**P minus PR at 1B (exploratory, pre-specified): +4.51 points (+2.71 to +6.30; $p = 0.002$; seeds 3 to 7). Reading:
difference (positive).** Every seed is positive (+2.37, +3.91, +6.16, +5.32, +4.77).

### 6.2 The deployed settled-route harm and its bound

**P at 1B: −0.34 points (95% interval −1.36 to +0.67; 90% interval −1.14 to +0.45; six seeds). Reading: seeds disagree
in sign; no difference.** Seeds: −0.81, +0.27, −0.08, +0.34, −2.10, +0.31. **Deployed bound: the 95% upper limit (0.67)
is below 1 point, so "the settled route carries less than 1 point as deployed" is claimed at 1B.** The design's outcome
row for an upper limit at or above 1 point does not apply at 1B. At 7B the bound is not computed (the automatic report
prints "below 1: False" for 7B only because there is no interval; it is not a finding).

**The analytic cap** at 1B P is +0.43 points (+0.23 to +0.64): the mean per episode of the best exact live-box success
probability at each avoidable settled take the deployed planner made with the line. The analysis computes it over every
avoidable settled-failing goal take, which includes takes from a box after the object was seen elsewhere, while the
settled-take counts exclude those (design section 6). The design defines the cap "at each avoidable settled take" and the
counts as retry or locked-box takes only, so which set the cap should use is ambiguous in the design; both values are
given here. Split by kind (post hoc, recomputed by the same replay): retries +0.20, locked boxes +0.15, elsewhere +0.08;
**restricted to retry and locked-box takes the cap is +0.35 points (+0.13 to +0.58)**. The elsewhere part is mostly seed 3
(0.32 of its 0.39). Either way the cap is well below 1 point. The counts behind it are 0.019 avoidable retry or
locked-box takes per episode (+0.007 to +0.032): 0.010 retries and 0.009 locked-box takes (aggregated for this note),
plus about 0.001 elsewhere takes. Without the line the deployed planner makes 0.0095 avoidable retry or locked-box
takes per episode (0.006 retries, 0.004 locked-box takes; aggregated for this note).

**PR at 1B: +0.14 points (−0.12 to +0.40). Reading: seeds disagree in sign; no difference.** P minus PR, deployed:
−0.61 (−2.12 to +0.90; seeds 3 to 7). **Reading: seeds disagree in sign; no difference.**

### 6.3 Where the isolated harm arises (P, 1B)

Each isolated episode was replayed and its harm assigned to its first settled-failing goal take: the planner step, the
rule that chose it (*forced*: steps left no more than takes left; or *threshold*: a prediction of at least 0.5 when not
forced), its kind, and, for a retry, whether the failed take was in the prefix or the planner's own. Mean contributions
over six seeds, summing to the isolated harm of +4.91:

| Split | Contributions (points) |
|---|---|
| Planner step | step 0: +4.45; step 1: +0.18; step 2: +0.28 |
| Rule | threshold: +4.45; forced: +0.46 |
| Kind | retry: +3.10; locked box: +1.81; elsewhere: 0 |
| Origin of a retry | retry of a prefix failure: +3.09; retry of the planner's own failure: +0.01 |

In every seed step 0 under the threshold rule carries most of it: 2.56 of 2.56, 3.24 of 3.93, 6.06 of 6.28, 4.02 of
5.32, 4.96 of 4.96 and 5.85 of 6.40 points. So at 1B about 91% of the isolated harm comes from the first planner step,
where the planner is not forced and takes a box only because the model's prediction for it is at least 0.5; the box is
one the prefix already settled (a failed take or a lock report). Forced takes carry about 9%. The isolated planner's
avoidable settled takes with the line are 0.204 retries and 0.094 locked-box takes per episode (aggregated for this
note).

### 6.4 The model's settled predictions on the planner's own queries

Every settled-failing goal-take query a model answered, under each line, was saved with its predicted success, its kind
and whether it lies on the model's own deployed path. The per-model readouts are in `metrics.json`; the seed means below
are aggregated for this note (P: six seeds; PR: five). Each P model answered about 4,400 retry and 490 locked-box
queries with the line, and about 3,700 retry and 470 locked-box keys under both lines; each PR model about 4,000 and 610
with the line, and 3,950 and 610 under both lines.

| Readout | P, retry | P, locked box | PR, retry | PR, locked box |
|---|---|---|---|---|
| Mean predicted success with the line | 0.120 (0.072 to 0.168) | 0.357 (0.295 to 0.419) | 0.026 (−0.001 to 0.054) | 0.095 (0.080 to 0.109) |
| Mean predicted success without the line | 0.018 (0.010 to 0.026) | 0.046 (0.031 to 0.060) | 0.025 (−0.006 to 0.056) | 0.066 (0.052 to 0.080) |
| Share at least 0.5, with the line | 0.080 (0.034 to 0.125) | 0.370 (0.303 to 0.437) | 0.003 (−0.002 to 0.008) | 0.011 (0.009 to 0.014) |
| Share at least 0.5, without the line | 0.003 (−0.001 to 0.006) | 0.010 (0.007 to 0.013) | 0.003 (−0.002 to 0.007) | 0.010 (0.007 to 0.012) |
| Share beating the best exact live box, with the line | 0.232 (0.140 to 0.323) | 0.529 (0.453 to 0.606) | 0.037 (0.031 to 0.043) | 0.053 (0.020 to 0.086) |
| Share beating the best exact live box, without the line | 0.026 (0.021 to 0.032) | 0.028 (0.021 to 0.035) | 0.035 (0.028 to 0.042) | 0.029 (0.024 to 0.034) |
| Share of queries off the model's own deployed path, with the line | 0.43 (0.41 to 0.44) | 0.20 (0.17 to 0.23) | 0.24 (0.22 to 0.26) | 0.16 (0.14 to 0.18) |
| Neutral-line log-odds (nats) | −4.67 (−5.37 to −3.97) | −3.37 (−3.69 to −3.04) | −4.46 (−5.80 to −3.13) | −2.85 (−3.09 to −2.62) |
| The line's log-odds effect (nats) | +1.19 (+0.66 to +1.71) | +1.99 (+1.45 to +2.53) | +0.15 (−0.08 to +0.38) | +0.45 (+0.27 to +0.62) |

What these show at 1B. Without the line, P's models place hopeless takes low (about 2% for retries, 5% for locked boxes;
log-odds near −4.7 and −3.4). The task line raises them by about 1.2 nats on retries and 2.0 nats on locked boxes. The
mean stays lowish, but the effect is uneven: with the line, 8% of retry queries and 37% of locked-box queries reach 0.5,
and 23% and 53% beat the best live box at the same history. That tail is what the threshold rule acts on at step 0
(section 6.3). For PR the line's effect on retries is small (+0.15 nats, −0.08 to +0.38). On locked boxes it is +0.45 nats (+0.27 to
+0.62), an interval wholly beyond the 0.25-nat margin the design uses for these log-odds readouts; but it moves few
queries past the decision point (the share beating the best live box rises from 0.029 to 0.053).
The comparisons the design pre-specified for these readouts are the 1B-minus-7B contrasts of the neutral-line log-odds
(the baseline that better registration of a failed take would lower) and of the line's log-odds effect. They were meant
to tell apart two accounts of a smaller 7B cost: that the line distorts settled predictions less, or that the line's
effect is unchanged but starts from a lower baseline. All of them are not computed.

### 6.5 Other per-size quantities (exploratory, pre-specified)

P's whole line cost at 1B (expected success without the line minus with it, everywhere) is **+5.19 points (+4.18 to
+6.20). Reading: difference (positive).** This is a recomputation on B2's models and W8d's episode sets, not independent
evidence; W8 reported +5.6 with B's three 1B P models (seeds 0 to 2) on its own episodes. PR's line cost is −0.14 (−0.44 to +0.17; reading: seeds disagree in sign;
no difference). Against the oracle (44.4 points), P's planner costs 7.19 points with the line (+6.42 to +7.95), 2.00
without it (+1.55 to +2.45) and, aggregated for this note, 7.53 with the settled route removed (+6.71 to +8.36). PR's
costs are 2.60 with the line and 2.74 without it.

**PR's other per-size quantities** (exploratory, pre-specified; counts and the route-removed regret aggregated for this
note). PR's deployed planner makes 0.039 avoidable retry or locked-box takes per episode with the line (−0.011 to
+0.088), more than P's 0.019, and 0.050 without it; 0.030 with the settled route removed; and its isolated planner
makes 0.012 with the line and 0.005 without it. In its isolated runs the line led to more settled takes in 0.7% of
episodes and to fewer in 0.06%; decisions differed in 2.3%. PR's isolated planner costs 0.20 points against the oracle
with the line (+0.05 to +0.35) and 0.10 without it (−0.05 to +0.25); its deployed planner with the settled route
removed costs 2.46.
PR's analytic cap is +0.85 points (−0.15 to +1.85; +0.74 restricted to retry and locked-box takes); it is larger than
P's because PR's deployed planner makes more settled takes with the line, while its deployed settled-route harm is
+0.14 (no difference).

## 7. Pre-specified exploratory items that are not computed

Each needs 7B models, so each is not computed for the same reason as T1 (W8e-D1):
- deployed settled-route harm, P, 1B minus 7B;
- the isolated planner's cost with the line against the oracle, P, 1B minus 7B (regret);
- isolated harm on realised success, P, 1B minus 7B;
- the whole line cost, P, 1B minus 7B (a recomputation of W8d's secondary test of the same contrast);
- isolated avoidable retry takes, and locked-box takes, per episode with the line, P, 1B minus 7B (estimates only);
- P minus PR at 1B, minus P minus PR at 7B, isolated harm;
- isolated and deployed harm, P minus PR, at 7B;
- every 7B per-size quantity (isolated, deployed and line cost, regrets, settled-take counts, decision changes, the
  analytic cap and the attribution);
- every settled-prediction contrast, 1B minus 7B, by kind (retry, locked, all): neutral-line log-odds, the line's
  log-odds effect, mean prediction with the line, shares beating the best live box with and without the line, share off
  the deployed path.

## 8. The design's predictions, where 1B can speak

The design wrote its predictions before any run. Those that need 7B (T1 positive at about 6 to 11 points; retry takes
falling from 1B to 7B more than locked-box takes; equal line effect and lower baseline at 7B; the deployed scale contrast
"no difference") are not tested. The 1B halves of the others, read descriptively:

| Prediction | At 1B |
|---|---|
| Both isolated costs positive | 1B half met: +4.9, difference (positive). |
| Most of the isolated cost at forced decisions (simulation: about 80%) | Not met: forced takes carry +0.46 of +4.91 (about 9%); step 0 under the threshold rule carries about 91%. |
| Deployed settled-route harm below 1 point at both sizes (95% upper limits) | 1B half met: upper limit 0.67. |
| PR's isolated cost about 0 at both sizes | 1B half met: +0.10, no difference. |
| Simulated 1B P isolated harm: 10.1 to 11.1 (low bracket), 19.2 (probe bracket); per seed 5.7 to 16.3 (low) | Lower: +4.9 overall, and every seed (2.6 to 6.4) below its own low-bracket simulated value. |
| Simulated avoidable settled takes per episode, isolated with the line, 1B: 0.58 to 0.62 (low), 1.08 (probe) | Lower: 0.30. |
| Simulated deployed settled-route harm, 1B P: 0.5 to 0.7 (low), 2.8 (probe) | Consistent with the low bracket: −0.3, interval −1.4 to +0.7. |

The design's section 1 stated that "in this world and configuration, the isolated cost is mostly a ranking error under
a forced commit", resting on the scoping simulation's low bracket (about 80% of the cost from forced takes; in the
probe bracket the methodological review found 48%). At 1B that is not what happened: forced takes carry about 9%.

*Post hoc, not tested.* Why the real models differ from the simulation is not established by W8e. The share of settled
queries at or above 0.5 does not by itself explain it: the simulation's planted predictions reach 0.5 on about 2% of
retry and 23% of locked-box queries in the low bracket and 10% and 54% in the probe bracket (recomputed from
`W8e_scoping_sim.py` in this note's review), against 8% and 37% observed. The real models' isolated cost is lower than either bracket's
and comes from threshold takes at the first planner step on boxes the prefix had settled; which features of the real
prediction distribution and of the planner's histories produce that was not examined.

## 9. Post hoc observations (not pre-specified)

**The "settled route removed" planner sometimes makes more settled takes, not fewer.** Across P's seeds it makes 0.036
avoidable settled takes per episode (−0.009 to +0.080), against 0.019 with the line, mostly from seeds 3 and 7 (0.047
and 0.117 against 0.004 and 0.007). Seed 7 is also the seed with the most negative deployed harm (−2.10). The removed
planner gives settled takes the neutral-line prediction, which is lower on average but not on every key. Among the keys
answered under both lines, the neutral-line prediction is the higher one for 12% to 52% of retry keys and 11% to 50% of
locked-box keys across P's seeds; seeds 3 and 7 are the highest on retries (50% and 52%), seed 7 also on locked boxes
(50%), and seed 3 has 31% on locked boxes. Seed 3's extra takes in the removed run are mostly locked-box takes (0.042 of
0.047), seed 7's mostly retries (0.075) with locked boxes (0.042). Once a decision differs, the two runs also reach
different histories. So "removing" the route is a substitution that can add settled takes as well as remove them. The analytic cap counts only the settled takes made with the line,
so it bounds how much the deployed run could gain from undoing them, not what the substitution can lose. The mechanism
of the extra takes in seeds 3 and 7 was not examined further.

**Comparison with W8 and the probes.** W8 reported mean predicted success on settled takes of 0.13 to 0.20 at the
planner's first decision for 1B, below the retry-probe mean of 0.26. Here P's mean with the line over all settled
queries is 0.12 (retries 0.12, locked boxes 0.36). The design's explanation that on the planner's own
histories the settled predictions differ from the probes predicted a lower isolated cost than the account in which the
probe-level distortion carries straight into decisions, and the cost is lower; but that explanation was framed as a
cross-size contrast, the probe and query means are not the same quantity (the design notes this in section 5), and the
simulation's shortfall can equally come from the shape of the prediction distribution. This is a description, not a
test of O.

**The deployed cap and the count use different take sets.** The count is avoidable retry or locked-box takes; the cap
(and the deployed harm) cover every settled-failing goal take, including takes from a box after the object was seen
elsewhere. For the included P models those add about 0.001 takes per episode to the count but 0.08 of the 0.43 points of
the cap (section 6.2); for the excluded PR seed 8 they are the whole story (section 4).

## 10. What this means

**The question W8e was built to answer is still open.** The owner asked whether the 7B models' smaller probability-level
distortion on settled retries translates into smaller planning harm. W8e's confirmatory test of that, T1, is not
computed, because the 7B planner turned out to cost about 12 times the 1B time per model, not the 3.1 to 4 times
budgeted, and the 7B phase was not funded. Nothing in this note says
anything about 7B, and nothing says anything about scale.

**What the 1B phase does establish, within this world, planner and configuration.** For B2's 1B privileged-data models,
the task line's effect on predictions for hopeless takes is large enough to cost a planner that is exact in every other
respect about 5 points of expected success. (Descriptively, that is a similar number to P's whole line cost in the
deployed planner, 5.2 points, but the two are measured in different planners, and the deployed result below shows that
the settled route does not explain the deployed line cost.) The replayed-action control PR pays +0.10 points (reading:
no difference; its 90% interval, +0.02 to +0.19, lies just above zero), about 2% of P's, and P minus PR is +4.5
points, so at 1B this counterfactual cost is largely not shared by the model trained on the same actions without the
privileged information. The cost comes almost entirely from the first planner step, where the model rates a
box the prefix has already settled at 0.5 or more and the threshold planner takes it at once; it is carried by retries
of prefix failures (about two thirds) and locked boxes (about one third).

**In the planner as deployed, that route carries less than 1 point at 1B** (95% upper limit 0.67; estimate −0.3), with
about 0.02 avoidable settled takes per episode and an analytic cap of 0.4 points (0.35 on retry and locked-box takes
alone). The deployed planner meets settled boxes as options in most episodes (with the line, 57% of P's retry queries
and 80% of its locked-box queries lie on its own deployed path) but rarely chooses them. The design's account of why (section 1: with the line, the deployed model is also optimistic
about uncertain takes, so live boxes usually outrank the settled ones) fits this, but W8e does not test it. W8's earlier
finding that the deployed 1B planner makes few settled-failing takes (0.01 to 0.04 per episode) is consistent with the
count here.

**Limits.** The isolated planner is a counterfactual, not a deployed agent: its 5 points are the decision consequence of
the settled predictions when everything else is exact, and its size depends on this planner's 0.5 threshold and its
first-step rule. Nothing here speaks to other planners, worlds or configurations, or to mechanism. The settled-prediction
readouts cannot separate a weaker shortcut from better registration without the cross-size contrasts.

**What would answer the open question.** Only running W8e's 7B phase as designed (estimated in W8e-D1 at about
6.5 GPU-hours at the measured 7B planner rate) would compute T1 and its conditions; that is the owner's decision and is
not proposed here.

## 11. Provenance

- Code: branch `research/W8e` at d1e3045 (tag `research-W8e-design-frozen-2026-12-13-r1`); the ICE checkout was a clean
  clone at that tag.
- Outputs on ICE: `/storage/ice1/2/1/gmat3/research/W8e/run1/` (`lm1B/gate.json`, `lm1B/job_meta_7717986.json`,
  `lm1B/{P,PR}/seed{3..8}/`, `lm1B/smoke/`, `analysis/metrics.json`, `analysis/W8e_report.md`, `analysis/SHA256SUMS`);
  log `/storage/ice1/2/1/gmat3/research/W8e/logs/W8e-gpu_7717986.out`. Local archive copy (checksums verified):
  `text-wm-runs-archive/research_2026-12/W8e/`.
- Software: torch 2.14.1+cu126, transformers 5.23.0, peft 0.22.0, Python 3.11.18; bfloat16, batch size 384; base
  `allenai/OLMo-2-0425-1B` at snapshot a1847dff.
- Aggregations marked "aggregated for this note": `python scripts/research/W8e_results_readouts.py
  W8E_RUN/analysis/metrics.json`.
- Review of this note: [review_W8e_results_2026-12-13.md](review_W8e_results_2026-12-13.md).

**Where the frozen analysis and the design differ (found in writing and reviewing this note; the code was not changed).**
- The analytic cap is computed over every avoidable settled-failing goal take, including takes from a box after the
  object was seen elsewhere, while the design's settled-take counts exclude those; the design's wording allows either
  reading, so both values are reported (section 6.2). The conclusion, a cap well below 1 point, holds either way.
- The automatic aggregation across seeds omits some pre-specified per-size items: every settled-prediction readout per
  size and arm (it pools only the 1B-minus-7B contrasts), the settled-take count in the deployed run without the line,
  and the cost of the route-removed run against the oracle. They are held per model in `metrics.json` and were
  aggregated for this note.
- The automatic report prints "below 1: False" for the 7B deployed bound, which has no data (section 6.2).
