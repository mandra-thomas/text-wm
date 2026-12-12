# SI2c: does training support remove inappropriate task dependence? (design)

**First, the near-miss that stopped SI2.** SI2's natural arm failed its frozen competence rule on one of three seeds.
Seed 1's AUC was 0.898 against the threshold of 0.90; seeds 0 and 2 scored 0.947 and 0.913. SI2 stopped under that rule
without a retry (`SI2_results.md`). SI2c keeps SI2's skill criteria **unchanged**, that threshold included, as the owner
decided on 2026-12-12.

**Post hoc.** SI2c was designed on 2026-12-12, after SI2 stopped and after SI2's natural-arm numbers had been seen:
dependence 0.007 on the supported twins, 0.19 on the held-out twins. It is SI2's option C (`SI2_options_2026-12-12.md`),
approved by the owner on 2026-12-12. It uses fresh seeds (30, 31, 32), never 0 to 2.

**Status.** Draft for review. Branch `research/SI2c` (from `research/SI2` at 9781476). ICE folder `research/SI2c`; job
`SI2c-all`; nice 300; cap 2.5 GPU-hours (what remains of the SI2 ledger cap of 3.3 after SI2's 0.80); at most one queue
slot. Freeze tag `research-SI2c-design-frozen-2026-12-12`.

## 1. Question

In the SI pilot, the natural world model showed inappropriate dependence on lock-check twins. Its task-line effect was
0.19 on histories where the outcome is already settled, and the training data had almost no such histories: 221 settled
steps per 20,000 episodes. In SI2, with about 2,900 such steps, it showed 0.007. On the held-out family, which training
never contains, it showed 0.19 again. Those two studies differ in more than support: logging policy, exclusion rule and
probe file all changed together. So the natural explanation, that **support removes the dependence**, has not been
shown. SI2c asks it directly, within one design: train the same natural world model with the lock-check family at
three levels of training support, and measure the dependence on the same probes.

## 2. Hypotheses and predictions

| Hypothesis | Prediction |
|---|---|
| Support removes it (the theory's coarse-learner account: dependence leaks in where the model cannot read the settling evidence) | Dependence on the supported twins falls with support, toward zero at full support; twin discrimination rises |
| Something else in SI2's change removed it (the logging mixture, the exclusion, the probe file) | Dependence is low at every level, including thin support |
| The pilot's dependence was idiosyncratic | The same: low at thin support too |
| Support helps only partly | It falls but remains above 0.03 at full support |

**Held-out twins** are never in training at any level. They are reported separately, and they make a negative-control
comparison. If dependence there also falls with support of the explicit family, support generalizes to an untrained
settlement; if not, the effect is family-specific.

## 3. Conditions: support levels

The SI2 logging policy (frozen code) has four settings. A level sets them, and nothing else changes
(`wf/research/si2c/levels.py`):

| Level | Tester share | Check before take | Settled lock-check steps per 20,000 episodes |
|---|---|---|---|
| L0, thin | 0 | 0 | about 200 (the SI pilot had 221) |
| L1, intermediate | 0.1 | 0.1 | about 830 |
| L2, full (SI2's) | 0.6 | 0.5 | about 2,900 |

The persistence and tester-check settings stay at 0.5. L1 was placed near the geometric midpoint of L0's and L2's counts.
All levels were chosen from training-data counts alone (seed 30, 3,000 episodes), never from a model.

Changing the logging mixture also changes other features of the data. One example: the number of open takes of a
seen object under each line. Every run records every count, and the report says so; the manipulation is the logging
policy, of which lock-check support is the targeted part. All levels of a seed share task lines, layouts, names and the
LoRA initialization, so contrasts between levels are paired by seed. The held-out exclusion is SI2's, at every level.

Everything else is SI2's natural arm, unchanged:
- **Model and training:** OLMo-2-0425-1B base, LoRA, 20,000 episodes, 626 steps, learning rate 1e-3.
- **Probes:** SI2's frozen probe file, SHA-256 `7ce1205f…`, scored on the supported, held-out and near-miss sets. The
  on-policy set is not scored, since it was drawn under L2's policy.
- **Readouts:** float32, first token as primary and full reply co-reported.

## 4. Skill gate: SI2's, unchanged

For each level, applied to that level's three seeds together, exactly as SI2 applied it to its natural arm:
- **Competence in every seed.** KL to the exact answer at most half the history-blind baseline's, **and** AUC at least
  0.90 for telling open probes from repeated-location failures under the uninformative neutral line.
- **Readout mass:** median at least 0.90.
- **Template code read:** mean slope at least 0.5, with a lower bound above 0.

Existence of dependence is not part of the gate, since it is the outcome here. A level that fails the gate is
described but enters no test.

## 5. Estimand and test

**Primary estimand:** dependence on the supported twins as a function of support level. Dependence is the mean absolute
change in predicted success between the aligned and the other task line, over both templates; SI's measure, on SI2's
800 lock-check twins. The **single test** is the drop from thin to full support, paired by seed, one-sided t at 0.05:

$$\Delta = \frac{1}{3}\sum_{k} \left[\mathrm{ID}_{L0,k} - \mathrm{ID}_{L2,k}\right].$$

The "upper bound" below is the one-sided 95% t bound over seeds.

**Readings**, first match wins:

| Result | Reading |
|---|---|
| L0 or L2 fails the skill gate | Not testable here (naming the level) |
| Fewer than two seeds | Not determined |
| L0's upper bound below 0.03 | Not testable here: thin support in this design does not reproduce the pilot's dependence |
| Δ > 0 shown, and L2's upper bound below 0.03 | **Support removes the dependence** (in this design) |
| Δ > 0 shown, L2 not below 0.03 | Support reduces the dependence; some remains |
| Δ's 90% interval inside ±0.02 | No difference of useful size |
| Anything else | Not determined |

**Reported beside it, exploratory:**
- L1, and the differences L0−L1 and L1−L2;
- every scale: nats, standardized, signed, and the share of decisions flipping toward success and toward failure;
- the aligned-against-neutral contrast;
- twin discrimination;
- the held-out twins' dependence and discrimination by level, as the negative control;
- near-miss task gain by level;
- the full-reply readout;
- per-run competence numbers, including each AUC.

**Precision.** The pilot's natural-arm dependence on these twins had a seed SD of 0.058 (0.243, 0.206, 0.130). With
three paired seeds, a true drop of 0.18 (pilot to SI2) gives an expected 90% half-width of about 0.1. A drop of that
size is therefore likely to be shown, and drops under about 0.1 are not. The study measures one large effect; it can
say nothing fine-grained about the shape of the curve.

## 6. Controls

- **Leakage:** SI2's held-out exclusion and independent reader run in every run.
- **Competence:** SI2's gate, applied per level.
- **Level identity:** every run folder records its level, and a run started at another level is refused.
- **Smoke gate:** one tiny run per level must pass tokenization, the leak check and the score-row check, and the
  lock-check support must rise with the level.
- **Negative control:** the held-out twins.

## 7. Cost, timing, stopping

- **Job.** One GPU job, `SI2c-all`, with a time limit of 2:25 on one GPU, so **2.42 GPU-hours at worst** (cap 2.5).
  It runs the smoke runs and their gate, then nine runs seed by seed (each seed at L0, L1 and L2, so a time cut leaves
  whole seeds), then the report.
- **Run time.** Measured in SI2: about 12 minutes per run on an L40S, so about 1.9 GPU-hours expected.
- **Stopping.** A run starts only if 20 minutes of job time remain and the SI2c GPU-hours stay within 2.5. A crashed
  run gets one more try in the same job; gates are never retried.
- **Deadline.** Submission by 14 December. The job deadline is 16 December 14:25, so it can start no later than noon
  that day.
- **Scratch.** About 0.5 GB.

## 8. What this cannot show

- Nothing about the interventions.
- A positive result is a boundary condition for one backbone, one format and one house.
- The level manipulates a logging mixture, so support is not isolated from every other feature of the data.
- With three seeds per level the shape of the curve is not resolved.

## 9. Review

(To be filled in.)
