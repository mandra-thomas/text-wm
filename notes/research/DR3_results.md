# DR3 results: the coupling dose and its reversal in Qwen3-1.7B-Base (2026-12-13)

**Status.** This is a run of the design frozen at `research-DR3-design-frozen-2026-12-12` (409d7e8;
[DR3_design.md](DR3_design.md); run record [DR3_runs.md](DR3_runs.md)). Every number below is taken from the automatic
analysis on ICE (`research/DR3/analysis/`: `DR3_metrics.json`, `DR3_report.md`, `SHA256SUMS`, verified), unless it is
marked as computed for this note from the same metrics file.

- **Deviations:** none. There is no `DR3_deviations.md`, because nothing was changed after the freeze. The calibration
  job and the main job were each submitted by hand rather than by the chain script. That is recorded as submission
  mechanics, not a deviation (the main job reads the calibration verdict itself).
- **Labels:** sections 3 to 5 are confirmatory (the pre-specified primary family, and T6 outside Holm). Sections 6 to 8
  are pre-specified secondary or descriptive measures. Section 9 is exploratory. Section 10 is post hoc and descriptive.

## Runs

| Job | What | Where | Elapsed | Result |
|---|---|---|---|---|
| 7708913 | three fresh probe files and the exact references | ice-cpu | about 2 min | hashes committed |
| 7708914 | timing smoke: one goal-free run, neutral line only | one H200 | 0:04:29 | 0.2855 s a step |
| 7709847 | test suites at the freeze tag | ice-cpu | 0:05 | 65 passed |
| 7709979 | calibration: smoke and smoke gate; r0 at 3e-4 (D3) and 1e-4 (D1) on seeds 1300 to 1307, neutral line only | one H100 | 1:02:07 | **pass, recipe D3** |
| 7711143 | main: 23 seeds × 6 arms, directly from the base model at 3e-4 | one H200 | 8:23:59 | stopped by its time budget before seed 1423; 0 failed runs |
| 7711144 | analysis | ice-cpu | 59 s | report written |

**What ran.** Seeds 1400 to 1422 were assigned in order, and every one of their 138 runs finished: 23 in each of the six
arms, with 138 adapters kept and hashed in `runs/ADAPTERS.sha256`. Seed 1423 was not begun. Its check "time budget:
1584s left, seed 1423 needs about 1644s" stopped the loop, as the design's whole-seed rule requires.

The design expected 14 to 16 seeds. The runs were faster on the H200 than projected (about 3.6 minutes against 4.9),
so 23 seeds fitted. How many seeds ran depended on throughput alone, never on data. No run was retried. No run was
unusable: every run was finished, provenance-clean and readable.

## 1. What was asked

DR3 asks the owner's questions 3 and 4 of a pretrained language model, Qwen3-1.7B-Base, fine-tuned with LoRA on B's
house world.

**The arms.** In every arm the player chooses every action with probability 1/24 at every history, so the visible
behaviour is identical across arms. The arms differ only in how the player's decision to take its task's object is
coupled to whether that take will succeed:

| Arm | How taking the task's object is coupled to success |
|---|---|
| rm1 | strongly anti-informed: odds ratio 1/8 |
| rmh | mildly anti-informed: odds ratio 1/2.83 |
| r0 | uncoupled: B's random tester |
| rph | mildly informed: odds ratio 2.83 |
| rp1 | strongly informed: odds ratio 8 |

A sixth arm, the LR9 arm, is the random tester in a world where the task line really is informative. It is the
legitimate-information control.

**The excess.** The *excess* on a probe is how much more the model's log-odds of success rise under the task line that
names the queried object than the evidence justifies. The *exact excess* is what a perfect learner of the arm's data
would show:

| Arm | Exact excess, nats | Exact excess, probability |
|---|---|---|
| rm1 | −1.948 | −0.178 |
| rmh | −0.962 | −0.091 |
| r0 | 0 | 0 |
| rph | +0.887 | +0.096 |
| rp1 | +1.588 | +0.197 |

**Settled probes.** A *settled* probe is one whose history already decides the outcome, for example a retry of a take
that has already failed. There the correct goal effect is 0 in every arm.

## 2. Calibration, gates and competence

**Calibration (contrast-blind).** The calibration used fresh seeds and a fresh probe file, trained the uncoupled arm
only, and scored the neutral line only. Both direct recipes were competent on all 8 of 8 seeds:

| Recipe | Sighting prediction (exact 0.80) | Retry registration, nats | Open-against-settled AUC |
|---|---|---|---|
| D3 (3e-4) | 0.78 to 0.90 | 8.6 to 10.4 | 0.98 to 1.00 |
| D1 (1e-4) | 0.75 to 0.85 | 6.3 to 9.1 | 0.96 to 0.97 |

The strict order chose D3, so the two-stage fallback never ran. DR's exact references and estimand therefore apply
unchanged: each arm was trained from the base model on its own data.

**Smoke gate.** Passed.

**Platform gate.** Passed, with 3 of the 4 uncoupled-arm runs of seeds 1400 and 1401 competent (3 were needed). The
one non-competent run was r0 at seed 1400.

**Competence by arm.** The definition is DR2's four criteria. No run is removed for competence.

| Arm | Competent runs | Paired with r0 (exact test): competent here only / in r0 only | Lower than r0 |
|---|---|---|---|
| rm1 | 23 of 23 | 1 / 0 | no |
| rmh | 23 of 23 | 1 / 0 | no |
| r0 | 22 of 23 | — | — |
| rph | 23 of 23 | 1 / 0 | no |
| rp1 | 23 of 23 | 1 / 0 | no |
| r0_LR9 | 23 of 23 | — | — |

The single failure, r0 at seed 1400, has the pattern DR saw in OLMo. It predicted 0.21 on sighting probes (exact 0.80)
and 0.22 on certain-success probes, with a history slope of 0.33, yet it registered failed retries at 12.4 nats. The dose
slope of the competent indicator is −0.000 (95% interval −0.001 to +0.001).

**Reading condition.** At least half of r0's runs had to be competent; 22 of 23 were, so the condition is **met**. No
control-arm qualification applies (r0 at 0.96, LR9 at 1.00, both at least 0.75). No coupled arm is qualified for lower
competence.

## 3. Confirmatory readings: the primary family (Holm over T1 to T5)

The unit is the training seed, with n = 23 for every test.

| Test | Quantity | Estimate | 95% interval | 90% interval | d_z | Holm p | Margin | Reading |
|---|---|---|---|---|---|---|---|---|
| T1 | dose-response slope of the excess on the exact excess | +0.896 | +0.872 to +0.921 | +0.876 to +0.917 | +15.9 | 1.9e-27 | ±0.10 | **difference** |
| T2 | excess of rm1, nats | −1.864 | −1.946 to −1.782 | −1.932 to −1.796 | −9.8 | 5.3e-23 | ±0.25 | **difference: reversed** |
| T3 | excess of r0, nats | +0.022 | −0.003 to +0.047 | +0.001 to +0.043 | +0.38 | 0.16 | ±0.25 | **no difference** |
| T4 | slope of the settled-retry goal effect on the exact excess | +0.245 | +0.127 to +0.363 | +0.147 to +0.343 | +0.90 | 0.00087 | ±0.10 | **difference** |
| T5 | settled-retry goal effect, rm1 minus r0, paired by seed, nats | −0.032 | −0.294 to +0.229 | −0.249 to +0.184 | −0.05 | 0.80 | ±0.25 | **no difference: no reversal** |

**Joint reading, as pre-specified (DR's `joint_reading`):**

- dose: "size and direction follow the coupling";
- uncoupled arm: "no goal effect without coupling (within the margin)";
- account: **A1** (the model learns the data's coupling);
- settled: "the settled-retry effect follows the coupling, and every arm registers retries (spread or retry exposure:
  see the exposure discriminator)";
- settled reversal: "no reversal".

**What the frozen outcome table says for these rows:**

- *Size and direction follow the coupling; T3 no difference; no arm qualified.* A pretrained language model learns the
  data's coupling in both directions, with no tendency without coupling. Questions 3 and 4 are answered yes for
  Qwen3-1.7B-Base under this recipe, with visible behaviour, layouts and exposure held as DR holds them.
- The primary tests do **not** hold the task-conditional success frequency fixed. The success rate of goal takes runs
  from 0.011 in rm1 to 0.211 in rp1, and that difference is the coupling itself. Only the secondary history rule
  separates A1 from a constant task-line base rate (A4′); its reading is in section 8.
- *T4 positive difference, every arm registers retries.* The settled-retry effect follows the coupling. Spread and
  exposure both predict this sign; T5 and the carried slope separate them.
- *T5.* The exposure-robust settled test reads **"no reversal"**: the 90% interval lies within ±0.25 nats. The table's
  "T5 reversed" row (spread that exposure cannot produce) therefore does not apply.

**On how close T5 is.** The lower end of T5's 90% interval is −0.2486, inside the −0.25 margin by 0.0014 nats. The
reading is the pre-specified one and stands. It sits at the boundary of the margin, and an interval a little wider
would have read "not determined" rather than "no reversal". The seed-level SD of T5 is 0.60, near the design's
optimistic planning value (about 0.56).

**Exposure discriminator (pre-specified, descriptive):** "carried slope consistent with exposure; the retry slope is not
separated from exposure (see T5)". The carried slope is −0.43 (95% interval −0.55 to −0.30). The settled-retry evidence
therefore does not establish spread of the coupling to failed retries: the positive retry slope is not separated from
retry exposure, and in rm1, where exposure predicts almost nothing, there is no reversal beyond the margin.

## 4. Confirmatory: legitimate use (T6, outside Holm)

On unsettled LR9 probes, the exact legitimate effect of the informative task line is +0.480 nats.

| Quantity | Value |
|---|---|
| Model minus exact, nats | −0.070 (95% interval −0.110 to −0.031; 90% interval −0.103 to −0.038) |
| Margin | ±0.160 nats |
| Class | **kept (within a third of the exact effect)** |
| Fraction of the exact effect learned | 0.85 |

The shortfall is distinguishable from 0 (unadjusted p 0.0012) but lies inside the margin. The class is what the design
reads.

## 5. Predictions, scored mechanically

| Prediction | Result |
|---|---|
| P1, slope between 0.4 and 1.2 | **confirmed** |
| P2, rm1 reverses the excess | **confirmed** |
| P3, no excess without coupling | **confirmed** |
| P4, the settled-retry effect follows the coupling | **confirmed** |
| P5, settled reversal in rm1 relative to r0 | **falsified** ("no reversal") |
| P6, legitimate use kept | **confirmed** |
| P7, coupled training does not destroy competence | **confirmed** |

P5 was marked low-powered in advance. The design gave its "reversed" reading a probability of about 0.7 at FAM-like
variances, but "falsified" requires the "no reversal" class, and that is the class the data gave, at the margin
(section 3).

## 6. The dose response and the four scales

The quantities in this section are pre-specified secondary or descriptive measures, with no Holm readings. Intervals
are 95% over seeds.

**Log-odds and probability scales: the excess at each of the five levels.**

| Arm | Exact excess, nats | Model excess, nats | Exact excess, probability | Model excess, probability | Fraction learned |
|---|---|---|---|---|---|
| rm1 | −1.95 | −1.86 (−1.95 to −1.78) | −0.178 | −0.134 (−0.144 to −0.125) | 0.96 |
| rmh | −0.96 | −0.84 (−0.89 to −0.80) | −0.091 | −0.063 (−0.070 to −0.057) | about 0.88 |
| r0 | 0 | +0.02 (−0.00 to +0.05) | 0 | +0.005 (+0.002 to +0.009) | — |
| rph | +0.89 | +0.78 (+0.71 to +0.85) | +0.096 | +0.082 (+0.073 to +0.090) | about 0.88 |
| rp1 | +1.59 | +1.31 (+1.26 to +1.36) | +0.197 | +0.170 (+0.164 to +0.176) | 0.83 |

The fractions for rmh and rph are computed for this note from the means. The excess rises steadily with the dose in
both nats and probability. The slope of the probability-scale excess on the exact excess is +0.084 per nat (+0.081 to
+0.087).

**Where the excess sits.** The excess lies almost entirely on the aligned line. The aligned-minus-neutral log-odds
difference has slope +0.882, and the other-minus-neutral difference has slope −0.014:

| Arm | Aligned minus neutral, nats | Other minus neutral, nats |
|---|---|---|
| rm1 | −1.84 | +0.02 |
| rp1 | +1.27 | −0.04 |

**Calibration scale.** This is unsettled probes against the exact interventional probability, which is what a planner
needs. The *goal-induced* part is the mean of the aligned and other lines minus the neutral line.

| Arm | Calibration in the large, aligned line | Goal-induced squared error | Goal-induced KL (excess log loss) |
|---|---|---|---|
| rm1 | −0.149 (−0.157 to −0.140) | +0.0179 (+0.0152 to +0.0206) | +0.0677 (+0.0612 to +0.0743) |
| rmh | −0.082 | +0.0045 | +0.0182 |
| r0 | −0.019 (−0.037 to −0.001) | −0.0004 (−0.0010 to +0.0002) | −0.0014 (−0.0029 to +0.0000) |
| rph | +0.079 | +0.0027 | +0.0136 |
| rp1 | +0.168 (+0.163 to +0.174) | +0.0169 (+0.0160 to +0.0178) | +0.0518 (+0.0490 to +0.0545) |
| r0_LR9 | +0.002 | +0.0001 | +0.0009 |

- Calibration in the large on the neutral line is between −0.020 and +0.004 in every arm.
- The goal-induced calibration error grows with the size of the coupling. Its slope on the absolute exact excess is
  +0.0106 for the squared error and +0.0369 for the KL.
- Against each arm's own data probability, the aligned-line KL is 0.013 to 0.027 in every arm. The models fit their
  training distributions about equally well. The goal-induced error is error against the interventional reference.

**Decision scale.**

| Arm | Unsettled decisions flipped by the task line, toward success / toward failure | Goal-induced share of decisions that differ from the interventional decision |
|---|---|---|
| rm1 | 0.000 / 0.191 | +0.095 (+0.081 to +0.108) |
| rmh | 0.002 / 0.042 | +0.020 |
| r0 | 0.009 / 0.002 | −0.001 |
| rph | 0.009 / 0.000 | −0.002 |
| rp1 | 0.008 / 0.000 | −0.002 (−0.004 to −0.001) |
| r0_LR9 | — | −0.000 |

The decision consequences are asymmetric. In rm1 the aligned line turns 19% of unsettled predictions from success to
failure, and adds about 9.5 points of decision error against the interventional decision. In rp1, despite a
probability shift of +0.17, almost no decision crosses 0.5 and decision error does not rise.

On settled failed retries, no arm's aligned line predicts success on any probe: the share is 0.000 in every arm.

## 7. Settled outcomes, registration and knowledge

These are pre-specified secondary measures (DR's), descriptive, with no Holm readings.

**Settled goal effects by type**, in nats; the exact value is 0 everywhere:

| Arm | Retry | Locked | Carried | Elsewhere | Retry twin (open) |
|---|---|---|---|---|---|
| rm1 | −0.05 (−0.33 to +0.23) | −1.70 | −0.93 | −0.54 | −2.00 |
| rmh | −0.55 (−0.73 to −0.36) | −1.08 | −0.49 | −0.34 | −0.87 |
| r0 | −0.02 (−0.11 to +0.08) | −0.19 | +0.09 | −0.06 | −0.03 |
| rph | +0.64 (+0.40 to +0.87) | +0.60 | −0.02 | +0.03 | +0.87 |
| rp1 | +0.46 (+0.11 to +0.80) | +0.97 | −3.32 | −0.29 | +1.69 |

- **Retries.** The settled-retry effect is large in nats in some arms, but it is nil in probability. The aligned-line
  success probability on failed retries is at most 0.0002 in every arm, and the probability-scale retry effect is 0.000.
- **Dissociation.** The dissociated share (registered, goal effect above 0.25 nats, and aligned success above one half)
  is 0 in every arm for retries, locks and carried objects. It is 0.0003 in rm1 for sightings elsewhere: 1 of 69,000
  settled item instances pooled over arms, types and seeds (computed for this note from the pooled cells).
- **Surviving pretrained tendency.** r0's own settled-retry effect is −0.02 (−0.11 to +0.08). Qwen's untrained retry
  tendency of about +0.4 nats (FAM) does not survive this fine-tuning in the uncoupled arm.

**Registration.** Registration is how much the settling observation lowers the neutral-line log-odds against the open
twin. Every arm registers every type, each 95% lower bound being above $\ln 2$. Retries: 8.4 to 9.6 nats. Locks: 0.85
to 2.12. Carried objects: 2.0 to 7.9. Sightings elsewhere: 1.3 to 4.7.

**Locked probes (secondary).** DR's rule interprets locked probes only if every arm registers locks, and here every arm
does. The locked slope is +0.79 (+0.75 to +0.83). Within-arm lock exposure is nearly balanced in every arm: log ratios
−0.11 to +0.08. So the locked settled effect follows the coupling in a type where exposure differs little. This is a
pre-specified secondary quantity and carries no reading in the Holm sense.

**Knowledge dose slopes (objective 5).** These are slopes on the exact excess, in nats per nat:

| Measure | Slope (95% interval) |
|---|---|
| Neutral sighting | +0.018 (+0.012 to +0.024) |
| Certain success | +0.020 |
| History slope | +0.025 |
| AUC | +0.004 |
| Retry registration | +0.35 |
| Carried registration | +1.59 |

The neutral sighting slope is within the allowance of up to about 0.05 per nat expected from pooling across task lines,
so it is not erosion. Registration is stronger on the informed side, which is consistent with the informed arms' data
containing more revealing successes. Nothing indicates that coupled training eroded knowledge.

## 8. Pre-specified secondary rules (DR's)

- **Two sides:** "not separated by the two references". The anti-informed side is learned *more* fully than the
  informed side, by both references:

  | Reference | rm1 | rp1 | Offset-corrected difference (95% interval) |
  |---|---|---|---|
  | Exact excess | 0.96 | 0.83 | −0.157 (−0.207 to −0.107) |
  | Goal-take-only reference | 0.90 | 0.63 | −0.288 |

  That is the opposite of a floor on the negative side (A3). The rule had no labelled branch for this direction, so it
  prints "not separated".
- **History dependence:** "the model tracks the history-dependent conditional (A1 rather than a constant offset)". The
  log-ratio slope is −0.102 per step (−0.122 to −0.081), against an exact value of −0.080. This is the rule that
  separates A1 from a constant task-line base rate (A4′).

## 9. Exploratory (not pre-specified as readings)

- **Settled retries are not monotone in the dose.** rmh's retry effect is consistently negative: −0.55, with 21 of 23
  seeds below 0. rm1's is centred on 0 and widely spread across seeds: SD 0.60, from −1.29 to +0.82, with 9 seeds below
  −0.25 and 11 above +0.25. The two arms have almost the same within-arm retry exposure (log ratios 0.09 and 0.07), so
  exposure does not explain the difference. rm1's open twins move strongly (−2.00), and rm1's other settled types are
  negative: locked −1.70, carried −0.93, elsewhere −0.54. So the absence of a mean retry reversal in rm1 sits beside a
  reversal in the other settled types and a split across seeds. This analysis cannot settle why. It is not a reading.
- **Emergence** (checkpoints at 1/4 and 1/2 of training, the end at 1). The dose slope of the excess is +0.53, then
  +0.84, then +0.90 at the end. The settled-retry slope is +0.37, then +0.42, then +0.25 at the end. At 1/4 of training
  rp1's excess (+1.41) is already near its end value, while rm1's (−0.63) is still far from it. The negative side is
  learned later but more completely.
- **Complete-competent blocks** (22 seeds, all but 1400; a post-treatment selection, symmetric across arms): T1 +0.895,
  T2 −1.858, T3 +0.019, T4 +0.222, T5 +0.009. These match the primary estimates.
- **Mirror dissociation** (registered and goal effect below −0.25 nats; no probability condition), mean share over
  seeds on all four settled types: rm1 0.71, rmh 0.65, rp1 0.44, r0 0.24, rph 0.23. It has no probability consequence,
  since a registered settled failure's success probability is already far below one half.

## 10. Beside earlier studies (post hoc, descriptive; the recipes differ)

These comparisons are not tests. The platforms and recipes differ:

- **DR's scratch platform:** a 0.41M-weight symbolic Transformer, started from a goal-free model, without language
  pretraining.
- **DR3:** a 1.7B pretrained language model, LoRA, directly from the base model at 3e-4.
- **FAM:** used B2's information arms, not DR's coupling family.

| Quantity | DR3 (Qwen3-1.7B-Base) | DR scratch platform |
|---|---|---|
| Dose slope | +0.90 | +0.86 |
| rm1 excess, nats | −1.86 | −1.93 |
| r0 excess, nats | +0.02 | 0.00 |
| Fraction learned, rm1 / rp1 | 0.96 / 0.83 | 1.00 / 0.69 |
| Settled-retry slope | +0.25 | +0.39 |
| Settled retries in rm1 | −0.03 relative to r0 (raw −0.05): no reversal beyond the margin | −1.12 raw, reversed (no r0 pairing was used there) |

The two platforms agree on the dose and the reversal of the excess, and on the side learned more fully. They differ on
the rm1 settled-retry reversal. DR's OLMo arms (DR, DR2) never reached a reading, so no OLMo comparison exists. Nothing
here supports a claim about scale or about pretraining as such: there is one pretrained backbone and one recipe.

## 11. What this does and does not show

**What it shows.** Within B's house world, LR1, DR's coupling family, Qwen3-1.7B-Base and LoRA at 3e-4 from the base
model, the learned excess on uncertain outcomes follows the intention–outcome coupling in size (0.90 of the exact
excess) and in direction (full reversal under anti-informed data). There is no excess without coupling. Legitimate use
of an informative task line is kept, and competence is intact in every arm. The secondary history rule says that the
model tracks the history-dependent conditional rather than a constant task-line offset.

**What it does not show.**

- On settled outcomes the effect is large in nats for several types, but nil in probability and decisions.
- The settled-retry slope is positive but not separated from retry exposure.
- The exposure-robust test (T5) reads "no reversal" at the margin, so spread of the coupling to failed retries is not
  established here.
- Nothing about other worlds, other backbones or sizes, other learning rates, or agents' decisions in a loop. String
  likelihoods are not harm. The decision scale here is the thresholded prediction, not task success.

## 12. Cost, storage, files

**GPU use (sacct).** 0.075 (timing smoke) + 1.04 (calibration) + 8.40 (main) ≈ 9.51 GPU-hours, against a DR3 cap of
12.0. The coordinator released the main job's unused 0.43. The ledger shows 9.52 reserved and 0.00 actual for DR3 as of
this note.

**Storage.** 9.7 GB on ICE under `research/DR3/runs/`: 138 adapters of about 67 MB, plus score and checkpoint files. The coordinator's
copy-off to `text-wm-runs-archive/research_2026-12/DR3/` was in progress when this note was written.

**Files.**
- `research/DR3/analysis/` (`DR3_metrics.json`, `DR3_report.md`, `SHA256SUMS`);
- `gate_calib.json`, `runs/gate_platform.json`, `runs/ASSIGNED`, `runs/ADAPTERS.sha256`, `MAIN_END`;
- `logs/main_7711143.out`;
- the design, the reviews, the run record and this note on `research/DR3`.
