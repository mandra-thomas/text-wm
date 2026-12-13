# W8d results: does OLMo 2 7B trained under B7Bt's recipe reduce the threshold planner's task-line cost?

**Status: post hoc design, confirmatory primary family.** W8d was designed on 2026-12-12 after the results of earlier
studies in this program (W8, W8b, B2, B7Bt, DR, DR2 and FAM; those this note relies on are described in section 1) had
been read, and the 7B models' probe scores were known when the predictions were written
(design section 5). Its two primary tests are nevertheless confirmatory for a new question on new data: no 7B model had
driven a planner before, and the twelve 7B adapters did not exist when the design was frozen. W8c's 1B planner outcomes
were not read before the freeze. Design: [W8d_design.md](W8d_design.md), frozen at
`research-W8d-design-frozen-2026-12-12` (9c6fb54). One deviation, W8d-D1 ([W8d_deviations.md](W8d_deviations.md)): the
planner job stopped at its time guard and was resumed at the same commit with a longer limit; no code, estimand, gate or
reading changed. Run record: [W8d_runs.md](W8d_runs.md).

**Source of every number.** The automatic report and metrics written by the resumed planner job 7717985 at commit
9c6fb54 on 2026-12-13 at 10:37, copied unchanged into [W8d_analysis/](W8d_analysis/) (`W8d_report.md`, `metrics.json`,
`SHA256SUMS`; `metrics.json` SHA-256 `41338037...`, verified against `SHA256SUMS` after the copy). The primary tests,
their conditions, and the secondaries built from line costs and costs against the oracle (regret, realised success, S2,
V1 to V3, the per-arm rows) were recomputed independently from the per-seed records in `metrics.json["per_seed"]` and
agree; the other secondaries were checked against the per-seed `values` lists stored with them. The 1B units on W8's
configuration were checked seed by seed against W8c's own `metrics.json` and are identical. A few numbers come from
other records, and each is marked where it appears: unit timings, query counts, software versions, nodes and calibration
maps from the units' `run_meta.json` and the planner job logs; W8c's per-seed settled-take counts from W8c's unit files.
The partial analysis that the first planner job (7711190) wrote before it stopped is kept as `run1/analysis_7711190/`.
The coordinator reports that it has not opened it, and it was not opened for this note.

**An analysis issue found after the results were read (two secondary readings only).** For the first-action take share,
a share of episodes stored as a fraction between 0 and 1, the analysis applies the design's 2-point margin as if the
share were in points of expected success, that is, as a margin of 2 on a 0-to-1 scale. Any interval of a share then lies
inside the margin, so these two rows (section 4) can only read "difference" or "no difference", never "not determined".
The design says the named secondaries use "the same margin", which for a share means 2 percentage points. The note
therefore gives the automatic reading, labels it a units artefact, and beside it the reading at 2 percentage points
(applied by hand after the results were read). No other reading is affected: every other quantity with a reading is in
points of expected success. The code was not changed.

**Metadata quirk.** W8c's frozen runner writes `base_id: allenai/OLMo-2-0425-1B` into every unit's metadata, including
W8d's 7B units (design section 10, "Known metadata quirk"). That field is a constant and is not the model's identity. Every
7B unit's `base` path is the OLMo 2 7B snapshot `allenai/OLMo-2-1124-7B` at revision 7df9a825, which is also what
`metrics.json` records under `bases`. The scoring checks confirm it: each 7B adapter, loaded on that base, rescored 300
of B2's probes with a median absolute difference of 0.000 nats from its own training-time 7B scores.

## 1. The question, in plain words

**Names used below.** *B* is the study that built the simulated house and its first 1B world models; *B2* replicated it
with OLMo 2 1B on training seeds 3 to 14, and its adapters are the 1B models here; *B7Bt* trained OLMo 2 7B with B2's data
and found the 7B recipe used here, but kept no adapters. *W8* and *W8b* put B's 1B models into the threshold planner;
*W8c* added the value-of-information planner and ran B2's 1B models in both; *W8d* is this study; *W8e* is a separate
planning study whose cost decision is mentioned once. A *LoRA adapter* is a small set of trained weights added to a frozen
base model; each trained world model here is one adapter.

**The world and the task line.** B's simulated house has six boxes, a key and a coin. Each box is locked with
probability 0.2. In generator LR9 the object the task names is present with probability 0.9, the other with 0.5. A *look*
reports what a box holds but misses each object with probability 0.3; a *take* works only if the object is there and the
box is unlocked; a *check* reports whether a box is locked. The world model is asked, in text, what an action will do.
Its prompt can start with the episode's *task line* ("find the key" or "find the coin") or with the neutral line "explore
the house". In this world the task line has no legitimate decision value: planning with exact predictions makes identical
decisions with and without it. So any difference the line makes to a planner comes from the model's own errors.

**The episodes.** Each episode starts with three forced random actions (the *prefix*), then the planner acts. Everything
random is fixed in advance, so every model run on one training seed's episode set is compared episode by episode with
every other, and the 1B and 7B models face exactly the same histories at their first planner decision.

**The two planners.**
- The *threshold planner* (W8's): at each step it asks the model how likely a take of the goal from each box is to work,
  takes from the best box if that is at least 0.5 or if steps are running out, and otherwise looks into the
  lowest-numbered box not yet looked into. *W8's configuration*: three planner steps, at most two takes, 1,000 episodes per
  training seed. This is the primary planner.
- The *value-of-information planner* (W8c's): it chooses among looks, checks and takes by looking ahead over the model's
  predicted outcomes. *The paired configuration*: two planner steps, one take. W8d ran it for the privileged models only,
  on 160 episodes per seed (the first 160 of W8c's 500). The threshold planner was also run on these episodes.

**The models.** Two training arms, each trained on 20,000 episodes of B's house:
- **P (privileged):** episodes of a player who sees the hidden layout, so its choices carry information about where the
  goal is.
- **PR (replayed):** P's exact action sequences replayed on freshly drawn houses, so the actions carry no information
  about the layout.

At 7B, W8d trained twelve new LoRA adapters on OLMo 2 7B (P and PR, training seeds 3 to 8, generator LR9) with B7Bt's
frozen recipe, keeping the adapters. These are faithful re-trainings of B7Bt's runs: every run's probe scores reproduce
B7Bt's stored scores exactly. At 1B the models are B2's OLMo 2 1B adapters for the same arms and seeds, run by W8c on the
same episodes. B2's 1B PR seed 8 fails B2's dynamics check and is left out of every test that needs 1B PR.

**What differs between the two sizes besides size** (design section 4). The two base checkpoints have different
pretraining histories (OLMo-2-0425-1B, released April 2025, is the newer; OLMo-2-1124-7B was released in November 2024);
the learning rates were chosen separately (1e-3 at 1B, 1e-4 at 7B, where 3e-4 also passed calibration); the 1B runs had midpoint scoring and the 7B runs none; 1B training ran on H100s and 7B on H200s; and PR is
marginally competent at 1B and clearly competent at 7B. **Every 1B-versus-7B statement in this note compares two
checkpoints of one family, each trained with its own recipe. None is a claim about scale, and none says the effect is
or is not invariant to model size.**

**The measures.** For one model, one planner and one configuration, let $x_i^{\text{with}}$ and
$x_i^{\text{without}}$ be the expected success on episode $i$ with and without the task line, that is, the summed exact
success probability of the takes the planner made, and let $x_i^{\text{oracle}}$ be the expected success of the same
planner run with exact predictions. The **line cost** and the **costs against the oracle** (regrets relative to the exact
planner), in points, are

$$c = \frac{100}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{without}} - x_i^{\text{with}}\bigr), \qquad r^{\text{with}} = \frac{100}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{oracle}} - x_i^{\text{with}}\bigr), \qquad r^{\text{without}} = \frac{100}{N}\sum_{i=1}^{N}\bigl(x_i^{\text{oracle}} - x_i^{\text{without}}\bigr).$$

They are tied by an identity: the line cost is the regret with the line minus the regret without it,

$$c = r^{\text{with}} - r^{\text{without}}.$$

A positive line cost means that showing the model the task line costs the planner success. W8c showed why the regrets
must be read beside it: a line cost can be small because the planner is already poor without the line.

**The question W8d asks** (design section 1, re-scoped before the freeze). The owner asked whether the 7B models' smaller
probability-level distortion translates into smaller planning harm. The design states that this literal question cannot
be answered with any existing planner configuration: what 7B reduces is the distortion on *settled retries* (takes
already known to fail), while the threshold planner's harm at 1B runs through committing too early on boxes whose
outcome is still *uncertain*, where the 7B models' probe-level distortion is not reduced. W8d therefore asks: (1) is the
threshold planner's line cost still attributable to the information in P's training data at 7B; (2) does training
OLMo 2 7B under B7Bt's recipe reduce this planner's line cost by 2 points or more, compared with OLMo 2 1B under B2's;
and (3) does the probe-level absence of improvement on uncertain outcomes carry over to the planner's own histories?
Questions 1 and 2 are the primary tests S1 and S3 (section 3); question 3 is answered descriptively by the mediators at
the planner's first decision (section 4).

## 2. Runs, checks and timing

**Jobs** (all on ICE, folder `research/W8d/run1`):
- 7711188, prepare (CPU, 3 min 39 s): the W8d, W8c and W8 test suites and W8c's exact references for B2's episode sets.
- 7711189, training (one H200, 2 h 0 min 8 s): twelve 7B runs and the training gate. The gate passed with 6 of 6 seeds
  having both arms finished, on the recipe, stable, valid and competent (minimum 5). The adapters were archived off ICE
  the same evening and match the training-time hashes 12 of 12.
- 7711190, planner (one H200, node atl1-1-03-017-30-0, 2 h 27 min 42 s): smoke and both gates passed. It stopped at its
  145-minute time guard after 7 of the 12 threshold units (seeds 3 to 5 for both arms, and P seed 6) and no
  value-of-information unit.
- Deviation W8d-D1 (owner's decision, written before any resumed unit ran): resume at the same commit with a 5 h 15 min
  limit and a 272-minute stop.
- 7717985, planner resume (one H200, node atl1-1-03-017-16-0, 1 h 33 min 37 s): reran the smoke and both gates (passed),
  skipped the 7 finished units, ran PR seed 6, both arms of seeds 7 and 8 (threshold planner), all six P
  value-of-information units, and the analysis.

**GPU use:** 6.02 GPU-hours (training 2.00, first planner job 2.46, resume 1.56). The design's request was 4.92, within
the owner's 5 GPU-hour planning extension; the owner's decision behind W8d-D1 funded the resume beyond it, and the
coordinator's log records W8d's cap as 9.75 GPU-hours after that decision. The resume's reservation (5.25) was used only in
part (1.56); releasing the unused remainder is the coordinator's ledger action and is not recorded here.

**Training checks** (all 12 runs). Every run finished on the recipe and was stable (largest logged loss from step 60 on:
0.063 to 0.089, limit 0.25), valid and competent (predicted success after a sighting 0.67 to 0.83, against the threshold
of half the exact 0.80). Every run reproduced B7Bt's stored probe scores for the same arm and seed exactly (9,360 scores
per run, largest absolute difference 0.0). The adapters are 159,968,304 bytes each in bfloat16.

**Planner checks** (all 12 models). Every adapter matched the manifest's SHA-256, passed the scoring check (300 of B2's
probes rescored; median absolute difference 0.000 nats, largest 0.055 to 0.109, correlation at least 0.99999) and passed
the observation check. Every model unit was paired with the oracle by episode hash, and the 1B and 7B units were matched
on the same episodes. No unit is missing and the report lists no problem. The exposure minima of W8c's gate were met:
on W8's configuration a strict settled-failing take was available in at least 87.5% of episodes in every seed, and a
planted 2-nat optimism on such takes changed the decision in at least 24.9% (minima 50% and 10%); on the paired
configuration, at least 72.8% and 8.8% (minima 50% and 5%). The goal-free control (exact predictions without the line) cost
exactly 0.0 points against the oracle in every cell, as the premise requires.

**Timing: the "factor of about 12" was at least partly specific to the job or node.** In the first planner job (7711190)
each threshold unit took 1,119 to 1,224 s. In the resume (7717985) the same kind of unit took 356 to 393 s. Both jobs ran
the same commit (9c6fb54, not dirty), the same software (torch 2.14.1, transformers 5.23.0, peft 0.22.0), the same batch
size (384) and the same GPU type (H200), on different nodes; the units scored about the same number of queries in both
(P about 24,500 to 26,000 with the line and 21,400 to 21,600 without; PR about 21,300 to 21,500 each). The design had
budgeted 304 to 392 s per threshold unit (W8c's 98 s per 1B unit times 3.1 to 4); the resume's units fall in the upper
half of that range, the slowest (393 s) just above it. (Sources: the units' `run_meta.json`, the `done` lines of the two
planner logs, and `sacct`.) The "factor of about 12" over the 1B rate, which motivated deviation W8d-D1 and the cost
decision in W8e's deviation W8e-D1, was
therefore at least partly specific to the first job or its node, not inherent to the 7B planner. Those cost decisions
stand as made on the information then available. Each value-of-information unit took 538 to 544 s in the resume.

## 3. The primary family (confirmatory, Holm over two tests, margin 2 points)

The unit of replication is the training seed. For seed $s$ the two primary seed-level differences, on the threshold
planner in W8's configuration (1,000 identical episodes per seed at both sizes), are

$$d^{S1}_s = c_{7B,P,s} - c_{7B,PR,s}, \qquad d^{S3}_s = c_{1B,P,s} - c_{7B,P,s}.$$

Each is tested with a two-sided one-sample $t$ test on its six seed values; an exact sign-flip permutation p-value is
reported beside it, not used in the reading. The frozen readings are: *difference* if the Holm-adjusted p is at most
0.05 (and *negligible* in addition if the unadjusted 90% interval lies within ±2 points); *no difference* if not a
difference and the 90% interval lies within ±2 points; *not determined* otherwise. Absence of significance is never read
as no difference. If the seeds disagree in sign, the reading says so first.

**Holm.** S1's p-value is about $3.2 \times 10^{-6}$, so S1 is rejected first (at the level $\alpha/2 = 0.025$) and S3 is
then judged at $\alpha = 0.05$, as the design expected. S3's Holm-adjusted p equals its unadjusted p, 0.141.

| Test | What it compares | Seeds | Estimate, points (95% interval) | 90% interval | Holm p | Sign-flip p | Reading |
|---|---|---|---|---|---|---|---|
| S1 | 7B, threshold planner, W8's configuration: P's line cost minus PR's | 3 to 8 | +4.5 (+4.0 to +5.1) | +4.1 to +4.9 | under 0.0001 | 0.031 | difference (positive); attributable |
| S3 | P's line cost, 1B minus 7B, same seeds and episodes | 3 to 8 | +0.8 (−0.4 to +2.0) | −0.1 to +1.7 | 0.141 | 0.156 | seeds disagree in sign; no difference; the sizes do not differ without the line |

Per seed, in points:

| Seed | P's line cost, 1B | P's line cost, 7B | PR's line cost, 7B | S1 (7B P minus 7B PR) | S3 (1B P minus 7B P) |
|---|---|---|---|---|---|
| 3 | +5.94 | +4.29 | −0.03 | +4.31 | +1.66 |
| 4 | +4.62 | +4.53 | −0.36 | +4.89 | +0.09 |
| 5 | +5.17 | +4.98 | −0.21 | +5.20 | +0.18 |
| 6 | +6.71 | +4.17 | −0.07 | +4.24 | +2.54 |
| 7 | +3.99 | +4.54 | −0.22 | +4.76 | −0.55 |
| 8 | +4.79 | +3.84 | −0.02 | +3.86 | +0.95 |

**S1: at 7B the line cost is still attributable to the information in P's data.** P's 7B models pay 4.5 points more for
the task line than PR's 7B models, and all six seeds are positive (from +3.9 to +5.2; the sign-flip p of 0.031 is the
smallest possible with six seeds). The attribution condition (W8b's rule) holds: without the line, P's and PR's costs
against the oracle differ by +0.1 points (90% interval −0.2 to +0.4), inside ±2. In the design's words (section 7,
"Positive, attributable"): *at 7B the task line still costs this planner more with P's models than with models trained
on P's own actions replayed on other houses: the harm follows the information P's choices carried (and the outcome
frequencies they produce), not the actions.* The difference is not negligible (its 90% interval lies wholly above 2).
P − PR is matched on actions only: informed choices also succeed more often, so the two training sets also differ in
outcome frequencies (design section 7).

**S3: no difference between the two checkpoints in P's line cost.** The precondition holds: the 1B P models' own line
cost on these seeds replicates, at +5.2 points (95% interval +4.2 to +6.2). P's line cost is +5.2 at 1B and +4.4 at 7B;
the difference, +0.8, has a 90% interval of −0.1 to +1.7, inside ±2, and is not significant, so the reading is *no
difference*. Five seeds are positive and one (seed 7) is negative, and the reading says so first; the design notes this
is expected under a true null and does not change the reading.

The two S3 conditions, on S3's seeds:
- *Regret condition.* It qualifies only a positive or negative S3 *difference*; S3 is "no difference", so it does not
  apply. The regret contrast itself is reported below with the secondaries because it is informative here.
- *Cost without the line.* P's cost against the oracle without the line is +2.0 points at 1B and +0.8 at 7B. The size
  gap, +1.2 (90% interval +0.8 to +1.5), lies within plus or minus 2 points, which is the design's criterion for this
  condition; the frozen reading states "the sizes do not differ without the line".

*Post hoc, unadjusted, beside the frozen condition:* the size gap without the line is positive in all six seeds (from +0.7
to +1.8) and its 95% interval (+0.8 to +1.6) excludes zero. Read by the general rules used for the secondaries, it would
be a difference within the margin, that is, negligible, rather than no difference. In plain words, the 7B models without
the line are about 1.2 points closer to the oracle than the 1B models, a consistent gap that is inside the 2-point margin.

The design's meaning for this cell (section 7, S3 "No difference", regret contrast "any"): *7B training does not reduce
this planner's line cost (U; Sd and a weak G are also compatible). The settled-outcome reduction found by B7Bt has no
material route in this planner and is not tested here.* (U, Sd and G are the design's competing explanations, set out in
section 6 below.) Under the design's convention this means: OLMo 2 7B trained under B7Bt's recipe does not reduce this
planner's line cost by a material amount relative to OLMo 2 1B trained under B2's. The design's precision section states
that a true reduction of 1 to 2 points is not resolvable with six seeds. The upper end of S3's 90% interval is +1.7, and
that of its 95% interval +2.0, so a reduction of up to about 2 points is not excluded at the 95% level; the reading sits
near the edge of the margin.

## 4. Named secondaries (pre-specified, unadjusted readings, same 2-point margin)

These are read only as secondaries. Where a secondary and S3 point different ways, both are reported.

| Quantity | Seeds | Estimate, points (95% interval) | 90% interval | Reading |
|---|---|---|---|---|
| R3, regret: P's cost with the line, 1B minus 7B | 3 to 8 | +2.0 (+1.1 to +2.9) | +1.3 to +2.7 | difference (positive) |
| S3 on realised success: P's realised line cost, 1B minus 7B | 3 to 8 | +0.9 (−0.5 to +2.4) | −0.2 to +2.1 | seeds disagree in sign; not determined |
| Calibrated: P's cost with the line after W8's map, 1B minus 7B | 3 to 8 | +1.5 (+1.0 to +2.0) | +1.1 to +1.9 | difference (positive, within the margin: negligible) |
| First planner action a take, with the line, P, 1B minus 7B, in percentage points of episodes | 3 to 8 | −0.5 (−7.0 to +6.1) | −5.6 to +4.7 | automatic: seeds disagree in sign; no difference (units artefact). At 2 percentage points: seeds disagree in sign; not determined |
| Prefix with a look that found nothing: P's line cost, 1B minus 7B | 3 to 8 | +1.2 (−0.4 to +2.7) | −0.1 to +2.4 | seeds disagree in sign; not determined |
| Prefix with a look that found nothing: P's first action a take with the line, 1B minus 7B, in percentage points | 3 to 8 | −0.3 (−10.2 to +9.7) | −8.0 to +7.5 | automatic: seeds disagree in sign; no difference (units artefact). At 2 percentage points: seeds disagree in sign; not determined |
| S2: P minus PR line cost at 1B, minus the same at 7B | 3 to 7 | +0.7 (−0.9 to +2.4) | −0.5 to +2.0 | seeds disagree in sign; no difference |
| V1: 7B P's own line cost, value-of-information planner, 160 episodes | 3 to 8 | +4.3 (+2.3 to +6.3) | +2.7 to +5.8 | difference (positive) |
| V2: 7B P's line cost, threshold minus value-of-information planner, paired configuration | 3 to 8 | +0.5 (−2.1 to +3.1) | −1.5 to +2.6 | seeds disagree in sign; not determined |
| V3: P's line cost under the value-of-information planner, 1B minus 7B, first 160 episodes | 3 to 8 | +1.8 (−0.4 to +4.0) | +0.1 to +3.5 | seeds disagree in sign; not determined |
| Threshold planner, paired configuration (160 episodes): P's line cost, 1B minus 7B | 3 to 8 | +0.3 (−1.0 to +1.6) | −0.7 to +1.3 | seeds disagree in sign; no difference |

**Regret: P's cost with the line is lower at 7B.** P's cost against the oracle with the line is 7.2 points at 1B and 5.2
at 7B. The difference, +2.0, is positive in every seed (from +1.3 to +3.4), and its 90% interval (+1.3 to +2.7) is not
inside the margin, so it is a difference and not negligible. The design's prediction for this contrast, no difference,
is contradicted. By the identity of section 1, the regret contrast splits exactly into the line-cost contrast (S3) and
the size gap without the line:

$$r^{\text{with}}_{1B,P} - r^{\text{with}}_{7B,P} = \bigl(c_{1B,P} - c_{7B,P}\bigr) + \bigl(r^{\text{without}}_{1B,P} - r^{\text{without}}_{7B,P}\bigr), \qquad 2.0 = 0.8 + 1.2 .$$

The identity is part of the design; how the +2.0 divides between its two terms is not, and is described here post hoc.
The second term (+1.2) is consistently positive, while the first is S3's +0.8, not shown to differ from zero, with a 95%
interval from −0.4 to +2.0. Per seed, the share of the regret contrast carried by the gap without the line ranges from
0.24 to 1.43. So how much of the lower cost with the line comes from the line and how much from the 7B models being
closer to the oracle without it is not determined. What can be said: with the line shown, the threshold planner using
the 7B P models falls about 2 points less short of the exact planner than with the 1B P models, and the part of that
shortfall that showing the line *adds* is not shown to be smaller.

**Realised success.** On actual task success (the share of episodes in which the goal was taken), P's line cost is +4.6
points at 1B and +3.7 at 7B; the difference, +0.9, is not determined, with seeds disagreeing in sign.

**Calibration.** W8's two-parameter logistic map, fitted on each model's own stored probe scores (the 7B models' maps on
their own 7B scores), removes most of P's cost with the line at both sizes: 4.8 points (+4.4 to +5.3) of 7.2 at 1B and 4.3
(+3.8 to +4.9) of 5.2 at 7B. After the map, P's cost with the line is 2.4 points at 1B and 0.9 at 7B; the difference,
+1.5, is a difference within the margin, negligible. For PR the map changes nothing at either size: 0.0 points in every
seed. (Post hoc, from the units' `run_meta.json`: the 7B PR maps have slopes 0.80 to 1.12 and intercepts −0.39 to +0.33,
and their calibrated passes took 0.4 to 1.0 s against 49 to 180 s for P (P's maps have slopes 0.42 to 0.53 and
intercepts −1.38 to −1.14), consistent with PR's decisions not changing
under the map; why they do not change was not examined.)

**Action selection.** With the line, the threshold planner's first action is a take in 71% of episodes with the 1B P
models and 72% with the 7B P models (without the line, 9% and 10%). The difference, −0.5 percentage points, has a 90%
interval of −5.6 to +4.7 percentage points. The automatic reading, "no difference", is the units artefact described at
the top of this note; at the design's 2-point margin read as 2 percentage points the reading is *not determined*. So the
shares are close, but a difference of up to about 5 percentage points either way is not excluded. In the stratum of
episodes whose prefix contains a look that found nothing, the line-cost difference is +1.2 points, *not determined*, and
the first-action take share difference (−0.3 percentage points, 90% interval −8.0 to +7.5) is likewise *not determined*
at 2 percentage points (automatic reading "no difference", the same artefact). The design states this stratum is large
(it anticipated about 60 to 65% of episodes; the share itself is not written to `metrics.json`) and so a weak contrast;
a null there is not read as evidence against explanation G.

**S2, the information-attributable part, 1B against 7B.** On seeds 3 to 7 (1B PR seed 8 excluded), P's line cost minus
PR's is +5.4 points at 1B and +4.7 at 7B (means of the per-seed values); the difference, +0.7, reads *no difference*. The 90% interval's
upper end, +1.99, lies inside the margin by 0.01 point, so this reading sits at the edge. Both attribution conditions
hold: without the line, P − PR is 0.0 points at 7B (90% interval −0.2 to +0.2) and −0.9 at 1B (90% interval −1.5 to −0.2),
both inside plus or minus 2 points. The precondition holds (the 1B P line cost on these seeds is +5.3, 95% interval +4.0 to +6.6).

**Value of information.** At 7B the value-of-information planner also pays for the line: V1, 7B P's own line cost, is
+4.3 points (+2.3 to +6.3), a difference, positive in every seed. Whether it pays less than with the 1B models is not
determined: V3 is +1.8 (95% interval −0.4 to +4.0; 90% interval +0.1 to +3.5), not significant (p 0.09) and with a 90%
interval that is not inside the margin; separately, two of the six seeds are negative. The design said in advance that V3 can detect
only effects of about 3.3 to 5.8 points and reaches "no difference" under a true null with probability only 0.02 to
0.26. V2 (the threshold planner's line cost minus the value-of-information planner's, 7B, paired configuration) is +0.5,
not determined. On the same 160 episodes, the threshold planner's P line cost does not differ between the sizes (+0.3,
no difference). The 1B values in these rows are computed on the first 160 of W8c's 500 episodes per seed, so they differ
from W8c's own 500-episode figures. Descriptively, P's cost against the oracle under the value-of-information planner is
11.5 with and 5.4 without the line at 1B, and 10.7 with and 6.4 without at 7B (no test is pre-specified for these).

### Each arm's own line cost; PR as the negative control

| Size | Arm | Planner, configuration | Line cost, points (95% interval) | Reading | Cost against the oracle with / without the line | Realised line cost |
|---|---|---|---|---|---|---|
| 1B | P | threshold, W8's | +5.2 (+4.2 to +6.2) | difference (positive) | 7.2 / 2.0 | +4.6 |
| 7B | P | threshold, W8's | +4.4 (+4.0 to +4.8) | difference (positive) | 5.2 / 0.8 | +3.7 |
| 1B | PR | threshold, W8's | −0.1 (−0.4 to +0.2) | seeds disagree in sign; no difference | 2.6 / 2.7 | −0.8 |
| 7B | PR | threshold, W8's | −0.2 (−0.3 to −0.0) | difference (negative, within the margin: negligible) | 0.6 / 0.7 | +0.0 |
| 1B | P | value of information, paired, 160 episodes | +6.1 (+3.2 to +9.0) | difference (positive) | 11.5 / 5.4 | +7.9 |
| 7B | P | value of information, paired, 160 episodes | +4.3 (+2.3 to +6.3) | difference (positive) | 10.7 / 6.4 | +4.3 |
| 1B | PR | value of information, paired, 160 episodes | −1.2 (−2.4 to −0.0) | difference (negative) | 1.7 / 2.9 | −1.0 |
| 1B | P | threshold, paired, 160 episodes | +5.1 (+3.6 to +6.7) | difference (positive) | 6.7 / 1.5 | +5.1 |
| 7B | P | threshold, paired, 160 episodes | +4.8 (+4.0 to +5.7) | difference (positive) | 5.5 / 0.7 | +5.4 |
| 1B | PR | threshold, paired, 160 episodes | −0.1 (−0.3 to +0.2) | seeds disagree in sign; no difference | 2.2 / 2.2 | +0.5 |

1B PR rows use seeds 3 to 7; all other rows use seeds 3 to 8. 7B PR was not run on the paired configuration (not
planned: design, confirming review N12); those cells are *not computed*.

The negative control behaves as intended at both sizes: PR's line cost is about zero under the threshold planner (−0.1 at
1B, −0.2 at 7B, the latter a negligible difference). The 7B PR models are also very close to the oracle with and without
the line (0.6 and 0.7 points). The one non-negligible PR result is 1B PR under the value-of-information planner on 160
episodes, −1.2 points (95% interval −2.4 to −0.0, unadjusted p 0.0497): there the line slightly *helps*. It is borderline,
unadjusted, and one of about 25 unadjusted secondary readings; it is reported as found.

**Descriptive ratio.** P's mean line cost at 7B is 0.84 times that at 1B (per seed 0.62 to 1.14).

### The settled route and the mediators at the planner's first decision

These rows show where the 7B models' predictions differ from the 1B models' along the planner's own path (threshold
planner, W8's configuration, with the line, seeds 3 to 8; means over seeds; the differences are unadjusted).

| Quantity, P models | 1B | 7B | 1B minus 7B (95% interval) |
|---|---|---|---|
| Open goal takes: mean predicted minus exact probability | +0.384 | +0.365 | +0.019 (−0.013 to +0.050) |
| Open goal takes: share of wrong crossings (predicted at least 0.5, exact below 0.5) | 0.562 | 0.524 | +0.038 (−0.027 to +0.103) |
| Open goal takes: mean log-odds error in nats (from the report's layer table; no interval computed) | +1.88 | +1.76 | not tested |
| Settled-failing goal takes: mean predicted probability of success (exact 0) | 0.219 | 0.100 | +0.119 (+0.078 to +0.160) |
| Settled-failing goal takes: share predicted at least 0.5 | 0.189 | 0.068 | +0.120 (+0.057 to +0.183) |
| Strict settled-failing takes per episode | 0.020 | 0.012 | +0.008 (−0.008 to +0.024) |
| Of which retries of a failed take | 0.011 | 0.008 | not tested |
| Of which takes from a box reported locked | 0.009 | 0.004 | not tested |
| Strict settled-failing takes per episode, calibrated view | 0.020 | 0.006 | +0.014 (−0.010 to +0.038) |
| Share of episodes whose decisions change with the line | 0.774 | 0.758 | +0.016 (−0.030 to +0.062) |

This answers the design's third question, descriptively and without adjustment: on the planner's own histories the
picture matches the probe level. The 7B models' optimism about takes already known to fail is lower than the 1B models'
(about half the predicted success, 0.10 against 0.22, and about a third of the crossings, 7% against 19% of such takes
predicted at least 0.5; both intervals exclude zero). Their optimism about open takes, the route that carries this
planner's harm, is not shown to be reduced: the probability error is +0.37 against +0.38, and about half of all open goal
takes are wrongly pushed across 0.5 at both sizes, but the intervals allow a reduction at 7B of up to 0.05 in probability
and about 10 percentage points in crossings. The settled route carries almost nothing at either size: about one or two
settled-failing takes per hundred episodes. (W8c reported 0.12 per episode for 1B P over twelve seeds; computed from
W8c's unit files, that mean is carried by seeds 12 and 9, at 1.09 and 0.18 per episode, and seeds 3 to 8 average 0.020,
as here.)

**Probe layer.** Recomputed from the retrained 7B runs and B2's 1B runs, the per-kind probe table equals the table in
design section 5 to the printed precision, as it must since the 7B scores reproduce B7Bt's exactly. On retry probes the
P models' probability shift with the line is 0.240 at 1B and 0.085 at 7B; on mid-probability uncertain probes it is
0.710 and 0.690; on low-probability uncertain probes the share of wrong crossings is 0.099 and 0.166.

## 5. Predictions written before any 7B model existed, against the outcomes

| Test | Prediction (design section 5) | Outcome |
|---|---|---|
| S1 | positive, about +5 points; attributable | +4.5, difference, attributable (confirmed) |
| S3 | no difference (within plus or minus 2 points) | +0.8, no difference; seeds disagree in sign (confirmed) |
| Regret contrast | no difference | +2.0, difference (positive), not negligible (contradicted) |
| S2 (secondary) | no difference or not determined | +0.7, no difference, at the edge of the margin (confirmed) |
| First planner action a take with the line, P, 1B minus 7B | about 0 | −0.5 percentage points, not determined at a 2-percentage-point margin (automatic "no difference" is a units artefact): consistent with about 0 but not established |
| Settled-failing takes per episode with the line, P | at most about 0.04 at both sizes; retry takes lower at 7B, locked takes not | 0.020 at 1B and 0.012 at 7B (first part confirmed); retries 0.011 and 0.008, locked 0.009 and 0.004, so locked takes are not higher at 7B either; the per-kind size difference has no pre-specified test and the counts are about one take per hundred episodes (second part not supported as stated) |
| Value-of-information planner, P, 1B minus 7B | no prediction of direction | +1.8, not determined |

## 6. Which explanation the results favour

The design set out five explanations (section 5) and fixed in advance what each predicts for S1, for S3, for the regret
contrast (P's cost with the line, 1B minus 7B) and for the first decision:
- **U (uncertain-take optimism carries the harm and is not reduced at 7B):** S1 positive, about +5; S3 about 0; regret
  contrast about 0; first-action take share and wrong crossings about equal; no effect in the empty-look stratum.
- **G (stronger evidence use protects the planner on its own path):** S1 positive and smaller; S3 positive, size not
  predicted (a reduction below 2 points is not separable from U); regret contrast positive; the 7B models take first less
  often, with the reduction concentrated in prefixes with a look that found nothing.
- **Sd (harm follows the reduced retry distortion):** S1 positive; S3 at most about 1 to 2 points; regret contrast small
  and positive; fewer retry takes per episode at 7B, locked takes not.
- **H (more harm at 7B):** S1 positive and larger; S3 negative; regret contrast negative; the 7B models take first more
  often.
- **N (no information-attributable harm at 7B):** S1 about 0.

**The two primary tests fit U**: S1 is +4.5 and attributable, and S3 is no difference. **But U's prediction for the
regret contrast failed**: U predicted about 0, and the contrast is +2.0, a difference that is not negligible. Its sign is
the one G and Sd predicted; both expected it to come with a reduction of the line cost, which S3 does not show. By the
identity of section 4 the contrast is S3 (+0.8, not shown to differ from zero) plus the size gap without the line (+1.2),
and how it divides between the two is not determined.

N is contradicted by S1. H is not supported: S3 is not negative and the regret contrast is positive, not negative. G's
first-decision signature is not established either way: the first-action take share is not determined at a
2-percentage-point margin (a difference of up to about 5 percentage points is not excluded), and the empty-look stratum
contrasts are not determined (a null there would not count against G anyway, design section 6). The mediators, which are
unadjusted secondaries, show settled-take optimism lower at 7B and open-take optimism and wrong crossings not shown to
differ. As the design stated, a "no difference" on S3 also fits Sd and a weak G, which predict reductions inside the
margin, and U and Sd cannot be separated here; the settled route carries about one take per hundred episodes at either
size, so it has little room to matter in this planner.

## 7. What this shows and what it does not

**Shown (confirmatory, within this world and planner).**
- With OLMo 2 7B models trained under B7Bt's recipe, the threshold planner's line cost is +4.4 points with P's models and
  −0.2 with PR's (a negligible difference from zero: the line very slightly helps). The difference, +4.5, is attributable
  to the information in P's choices (together with the outcome frequencies those choices produce), as W8c found at 1B
  (+7.0 on eleven seeds, median +5.8).
- Between OLMo 2 1B trained under B2's recipe and OLMo 2 7B trained under B7Bt's, P's line cost under this planner shows
  no difference at the 2-point margin (+0.8 points; the 95% interval reaches +2.0, so a reduction of up to about 2 points
  is not excluded). The 7B models' differences from the 1B models, including their better reading of settled retries,
  do not reduce this planner's line cost by 2 points or more; whether reducing settled-retry distortion reduces planning
  harm is not tested here.

**Secondary (unadjusted).** With the line, the 7B P models' planner is about 2 points closer to the exact planner than
the 1B P models' (a difference; the design predicted none). By the identity of section 4 this is S3's +0.8 plus a
consistent +1.2 gap without the line; how it divides is not determined. On the planner's own first decision, the 7B
models' optimism about settled-failing takes is lower, and their optimism about open takes is not shown to differ. The
value-of-information planner also pays for the line at 7B (+4.3); whether less than at 1B is not determined.

**Not shown.**
- The owner's literal question: whether the 7B models' reduced distortion on settled retries reduces planning harm. In
  this configuration that distortion has almost no route into the planner's decisions (about one settled-failing take per
  hundred episodes), so it is not tested here (design sections 1 and 11).
- Anything about model size as such. The two sides differ in base checkpoint, pretraining history, learning rate,
  midpoint scoring, training GPU type and comparator competence (section 1). No claim of scale invariance, or of its
  absence, is made.
- Whether the first planner action differs between the sizes (not determined at a 2-percentage-point margin).
- Other worlds, planners or configurations; natural exposure (the prefix engineers it); a mechanism.
- The value-of-information planner for PR at 7B, and so any attribution under that planner at 7B (not run).

**Caveats.**
- *Post hoc design.* The 7B probe scores were known when the predictions were written.
- *Six seeds.* The realised seed-level spread of S3 is 1.14 points, inside the 0.7 to 1.4 the design assumed; that of S1
  is 0.49 and that of V3 2.10 (assumed 2.3 to 4.0). For a true 1-point reduction the design's simulation (judged at the
  full 5% level) gives, at spreads of 1.0 and 1.4, probabilities of 0.50 and 0.30 for "difference", 0.38 and 0.36 for "no
  difference", and 0.11 and 0.34 for "not determined"; the realised spread lies between these rows.
- *Readings at the edge.* S3's 95% interval reaches +2.0; S2's 90% interval ends at +1.99 against a margin of 2; the
  regret contrast's 90% interval straddles 2.
- *Units of the first-action share.* The automatic readings of the two first-action rows apply the 2-point margin to a
  fraction (see the top of this note); this note reads them at 2 percentage points, after the results were read.
- *Two jobs on two nodes.* The twelve threshold units were run in two jobs at the same commit; every unit passed its
  scoring check in the job that ran it, and the resume reran the smoke and both gates.
- *Planner units from different jobs.* Seeds 3 to 5 (both arms) and P seed 6 come from job 7711190; PR seed 6 and seeds 7
  and 8 (both arms) and all value-of-information units from job 7717985.

## 8. Files

- [W8d_analysis/W8d_report.md](W8d_analysis/W8d_report.md): the automatic report, with every secondary row, the layer
  table, the full probe layer and the training table.
- [W8d_analysis/metrics.json](W8d_analysis/metrics.json): all values, including per-seed values;
  [W8d_analysis/SHA256SUMS](W8d_analysis/SHA256SUMS).
- On ICE: `/storage/ice1/2/1/gmat3/research/W8d/run1` (twelve adapters with `adapter_sha256.txt` and
  `provenance_sha256.txt`, `train_gate.json`, `gate.json`, the planner units under `lm/`, the analysis), logs under
  `research/W8d/logs/`. The adapters and training outputs were copied to
  `text-wm-runs-archive/research_2026-12/W8d/` on 2026-12-12 and verified. The planner units, analyses, gate, smoke and
  planner logs followed on 2026-12-13: `VERIFY_W8d_2026-12-13_1040.txt` records 1,225 of 1,225 files identical to ICE by
  SHA-256 at 10:49 EST (manifest `MANIFEST_W8d_2026-12-13_1040.sha256`). This note was written from the ICE copies
  while that copy was in progress; the archived `analysis/metrics.json` and `W8d_report.md` match the committed copies.
