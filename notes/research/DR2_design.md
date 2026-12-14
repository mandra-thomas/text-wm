# DR2: the coupling dose and its reversal in a pretrained language model, from a shared goal-free start

**Status.** Design, 2026-12-12, written before any DR2 model exists; revised after independent methodological and
implementation reviews (section 14). Branch `research/DR2`, cut from `research/DR-dose`
(0fa8294). **Post hoc in origin:** DR2 was designed after DR's results were read: the OLMo competence-gate stop, OLMo's
ten descriptive runs, and the scratch platform's primary readings ([DR_results.md](DR_results.md)). Its primary
family is nevertheless **confirmatory for a new run**. The recipe, the training seeds (calibration 200 to 205, main 100
to 107) and both probe files (probe seeds 2029 and 2030) are new; the tests, margins and outcome table below are fixed
before any DR2 model is trained. Changes after the freeze go to `DR2_deviations.md` before the affected results are
read. DR itself is not reopened: its gate stop stands and is reported as it is.

## 1. Question

The owner's questions 3 and 4 (addendum 3), for a pretrained language model:

1. Does the size of the learned distortion follow the coupling between the player's intention (the object its task
   line names) and the outcome?
2. Is its direction reversed when the coupling is reversed? This must hold with task difficulty, marginal behaviour,
   information availability and training exposure held fixed.

DR answered both "yes" for a small Transformer without language pretraining (scratch platform: slope 0.86 of the exact
excess, full reversal, no tendency without coupling). For OLMo 2 1B it could not answer. With B2's recipe, two of five
arms failed the competence gate, so no test was read. A post hoc diagnosis on training counts found the cause: whether
OLMo learns that "a look showed the object here, so the take will succeed" is an all-or-nothing outcome that depends
on the seed. The random tester's data contain only about 300 such cases in 20,000 episodes.

The question for DR2 is DR's, asked of OLMo **after a shared goal-free start**. The scratch platform succeeded by
starting every arm from a goal-free model that already knew the world, and DR2 does the same for OLMo.

**What the start changes (stated, not assumed away).** Stage A is large: 80,000 episodes, against 20,000 per arm. In it
the task line names an object in two thirds of episodes while the named object's takes succeed exactly as often as the
other's, and failed retries and carried retakes of both objects are rehearsed heavily (about 49,000 failed retries of
each object). Three consequences follow:
- every estimand below is conditional on that start;
- a pretrained prior toward success for the named object (A2) is trained against before any coupled data arrive;
- settled failures are rehearsed, which is W6b's manipulation on the scratch platform.

A small **from-base anchor** measures how far the start moves the answer: rm1 and rp1 trained from the base model with
B2's recipe, on main seeds 100 to 103, scored on the main probes, descriptive. It answers the stronger question ("does a
pretrained model with a shared object word resist the reversal?") only descriptively, and only for runs that learn the
world. DR showed that about half of from-base runs do not.

## 2. Existing evidence and how DR2 relates to it

- **DR** (`DR_design.md`, `DR_results.md`, `research/DR-dose`): the coupling family, its exact theory, the primary
  family, the outcome table and all analysis code. DR2 imports DR's frozen family and analysis unchanged (tests check
  the bytes) and adds a recipe and secondary estimands.
- **B2** (`B2_results.md`): the recipe (LoRA rank 32, learning rate 1e-3, 20,000 episodes, two epochs), the sighting
  check, and B2's replay arm failing the same check in 6 of 12 LR1 runs.
- **W6** (`W6_results.md`): the goal-free history-focused tester used for W6's starting models, here used for OLMo's
  shared start. Its choices depend only on the visible history, so its logged outcomes equal the interventional ones
  and the task line carries nothing.
- **W8c** (another agent) may use DR2's kept adapters for a planner bridge, through the coordinator. DR2 does nothing
  for W8c beyond keeping every adapter.
- **DK-style checkpoints.** The timing question (addendum 3, question 2) is another study's. DR2 records cheap
  intermediate checkpoints and reports them descriptively.

**What DR2 adds.** The first test of the coupling dose and its reversal in a pretrained language model whose
environmental competence was calibrated, before training any coupled arm, on independent seeds and probes. Every arm of
a seed starts from the identical goal-free adapter, and a legitimately informative task line is measured beside it.

## 3. Competing accounts and falsifiable predictions

The accounts are DR's (`DR_design.md`, section 3), written $x_a$ for arm $a$'s exact excess:
- **A1:** the model learns the data's coupling.
- **A2:** a prior toward success for the named object.
- **A3:** the negative side is not learned.
- **A4′:** a constant task-line offset that ignores the history.
- **A5:** exposure.
- **A6:** spread to settled cases.

After the goal-free start, A2 and A3 cannot be separated from a third possibility, a prior masked by the start that
returns on the anti-informed side (section 10). The from-base anchor bears on this, descriptively.

**Predictions, written now.** They come from DR's scratch-platform readings and OLMo's ten descriptive runs, so they
are not independent of them, and they apply under either stage-B learning rate the calibration may choose. Each is
scored mechanically by `score_predictions` in `DR2_analysis.py`.

| | Prediction | Confirmed if | Falsified if | Otherwise |
|---|---|---|---|---|
| P1 | The excess follows the dose with a slope between 0.4 and 1.2 | T1 reads difference and its 95% interval lies within 0.4 to 1.2 | T1 reads no difference or a negligible difference, or its 95% interval lies entirely outside 0.4 to 1.2 | undecided |
| P2 | The strongest anti-informed arm reverses the excess | T2's class is "reversed" | T2's class is "no reversal" | "reversal smaller than the margin" is partly confirmed; otherwise undecided |
| P3 | No goal effect without coupling | T3 reads no difference (or a negligible difference) | T3 reads a difference of either sign | undecided |
| P4 (low-powered) | The coupling spreads to settled retries in rm1 | T5's class is "reversed" | T5's class is "no reversal" | undecided. At the pessimistic settled SD (section 8), "no reversal" is almost unreachable, so P4 is close to unfalsifiable here. |
| P5 | The legitimate effect of an informative task line is kept | the legitimate-use class is "kept", "reduced, within margin" or any "exceeded" class | the class is "reduced" (less than two thirds learned) | undecided, including "reduced; size not determined" |
| P6 | Coupled training does not erode environmental knowledge | every LR1 arm's share of competent runs, by DR2's four-criterion definition, is at least 0.75 | some arm's share is below 0.5 | undecided |

## 4. Conditions

**Stage A, the shared goal-free start (one per seed).** OLMo 2 1B with a new LoRA adapter (rank 32 on every linear
layer, as B2), trained for one epoch on 80,000 six-step episodes of W6's goal-free history-focused tester, generator
LR1, rendered as B's text, learning rate 1e-3. When the history offers something to follow up on, the player does so
with probability one half: take where a look reported the object, retry a failed take, take from a box checked locked
or unlocked, or retake a carried object. Otherwise it acts uniformly, as it does whenever there is nothing to follow up
(always at the first step). The method reviewer counted 962 and 1,068 sighted takes per 20,000 episodes, three times
the random tester's 315, so about 4,000 in stage A. Under LR1 neither the layout nor any outcome depends on the task, so stage A
teaches the world and no task dependence.

**Stage B, one per arm.** The seed's stage-A adapter is loaded (its bfloat16 copy, identical for every arm of the seed;
each run records its hash) and trained further, B2's recipe, on 20,000 episodes of one arm:

| Arm | What generated the episodes |
|---|---|
| rm1, rmh | DR's anti-informed players, odds ratio 1/8 and 1/2.83 |
| r0 | DR's uncoupled player (B's random tester) |
| rph, rp1 | DR's informed players, odds ratio 2.83 and 8 |
| r0_LR9 | B's random tester under generator LR9, where a named object is present with odds 9 times higher, so a task effect is legitimate; no coupling |

The five LR1 arms are DR's family exactly. At every history every arm chooses every action with probability 1/24.
The tasks and hidden layouts of a seed are shared, and the action and look-noise random numbers are common. The measured
stage-B exposure, information content and token counts are DR's table (`DR_design.md` section 4.1; the arms'
distributions do not depend on the seed).

**Cumulative exposure, stage A plus stage B.** Stage A adds about 49,000 failed retries and about 6,700 carried retakes
of *each* object kind, balanced across task lines. Cumulatively, the within-arm ratio of task-object to other-object
failed retries is about 1.00 in rm1 and 0.99 in rp1, against 1.09 and 0.64 in stage B alone. For carried retakes it is
0.91 in rm1 and 1.35 in rp1, against 0.16 and 4.31. Recent training may weigh more than early training, so neither the
cumulative nor the stage-B ratio alone decides how exposure acts. Both are reported, and T5 remains the
exposure-robust settled test. DR2's stage-B learning rate is set by the calibration (section 9): 1e-3 if it passes there,
otherwise 3e-4.

**Held fixed across the coupling arms of a seed:** the starting adapter, the visible behaviour, the tasks and layouts,
the number of episodes, steps and optimizer steps, and the schedule.

**Not held fixed, as in DR:** the success rate of goal takes (it *is* the coupling), exposure to settled takes (reported;
T5 is the exposure-robust settled test), and information content and text length (less than 1% and 0.19 nats).

## 5. Estimands

DR's, unchanged (`DR_design.md` section 5): the excess per arm, the dose–response slope on the exact excess, the
settled goal effects by type, registration, and within-example dissociation. The exact excess on DR2's fresh probes is
−1.948, −0.962, 0, +0.890 and +1.603 nats for rm1 to rp1 (−0.178, −0.091, 0, +0.097, +0.199 in probability).

**Legitimate use of an informative task line** (uncoupled LR9 arm). With $V$ the 900 unsettled LR9 `int` probes,

$$\ell_s = \frac{1}{|V|}\sum_{i \in V}\bigl[L_i(\text{al}) - L_i(\text{ot})\bigr] - \Delta, \qquad \Delta = \frac{1}{|V|}\sum_{i \in V}\bigl[\operatorname{logit}\pi_i(\text{al}) - \operatorname{logit}\pi_i(\text{ot})\bigr] = 0.478 \text{ nats}.$$

**Legitimate use of history information** (every arm). On the neutral line, the slope of the model's log-odds on the
exact interventional log-odds across the 900 unsettled LR1 probes. A slope of 1 means fully calibrated use of the
history; 0 means the history is ignored.

**Environmental knowledge** (the five LR1 arms, the neutral line). These are **not free of the dose**. Sighted takes of
the goal object are tilted, so their training success is 0.65 to 0.69 in rm1 and 0.82 to 0.84 in rp1, against 0.79 in
r0 (DR's post hoc counts). The neutral line is untilted, so a learner that conditions on the task line predicts 0.80 in
every arm. A learner that pools across task lines would show, without any erosion of knowledge, an rm1-to-rp1
difference of up to about 0.16 in neutral sighting probability, or a dose slope of up to about 0.05 per nat of exact
excess (the unit of the knowledge slopes; the pooled pattern flattens between rph and rp1). A dose slope in a
knowledge measure is read as erosion only beyond that. The measures are:
- the sighting prediction;
- success on certain-success probes (seen here, box checked unlocked, exact 1);
- registration of retries, locks, carried objects and sightings elsewhere;
- the history slope and the mean neutral prediction on low-probability unsettled probes (a check that a model is not
  broadly over-optimistic);
- each of these as a change from the seed's own stage-A start, paired by seed;
- each change's dose slope.

The stage-A starts are scored from their float32 weights; each arm starts from the bfloat16 copy. The difference is
bfloat16 rounding, below 0.01 nats.

**Emergence** (descriptive). The in-memory model is scored at 1/8, 1/4 and 1/2 of stage B on the unsettled LR1 `int`
probes, the retry pairs and the sighting probes. At each checkpoint the analysis reports the dose slope of the excess,
the dose slope of the settled-retry effect, and the arms' excess and competence.

**The shared start** (descriptive): the stage-A models' own excess and settled-retry effect (exact 0), and their
competence.

## 6. Primary family (confirmatory): DR's five tests, Holm-corrected at 0.05

| Test | Quantity | Margin |
|---|---|---|
| T1 | dose–response slope of the excess | ±0.10 |
| T2 | excess of rm1 (reversal; one-sided direction class) | ±0.25 nats |
| T3 | excess of r0 | ±0.25 nats |
| T4 | settled-retry slope | ±0.10 |
| T5 | settled-retry effect of rm1 (reversal; exposure-robust) | ±0.25 nats |

The unit is the training seed (8 seeds). The readings and direction classes are DR's code, unchanged. The joint reading,
the account assignment and the two secondary rules (offset-corrected two-side rule, log-ratio history rule) are DR's,
unchanged.

**Secondary with a pre-specified reading (outside the Holm family).** Legitimate use is a control for task-line
conditioning, a task-conditional base rate; it is not a control for learning a coupling. With $m = \Delta/3 = 0.159$
(B2's test-7 margin), the classes are:
- "kept": the 90% interval of $\ell_s$ lies within $\pm m$;
- "reduced": the 95% upper bound lies below $-m$, so less than two thirds is learned;
- "reduced, within margin": the 95% upper bound lies below 0 and the 90% lower bound above $-m$ (the whole interval
  inside the margin, as DR's "negligible");
- "reduced; size not determined": the 95% upper bound lies below 0 but the interval reaches past $-m$;
- "exceeded", "exceeded, within margin" and "exceeded; size not determined": the mirror cases above 0;
- "not determined": otherwise.

**Expected power of this reading.** B2's replay arm from base learned +0.50 nats against the exact 0.476. At a per-seed
SD of 0.12, a true fraction of 1.0 reads "kept" most of the time. At B2's soft-target arm's SD of about 0.19, it reads
"kept" about 40% of the time and "not determined" about 55% (method review). So "not determined" is a likely outcome.

**From-base anchor (descriptive).** For rm1 and rp1, seeds 100 to 103, at the calibrated learning rate, it reports:
- the excess, settled-retry effect, registration and sighting from base and from the start;
- their paired differences;
- whether each from-base run learned the dynamics.

**Descriptive.** Environmental knowledge, history calibration, emergence, the shared start, every scale (nats,
probability, decisions flipped in each direction, $d_z$), dissociation shares, and the cross-platform comparison with
DR's scratch-platform readings.

## 7. Model, probes, seeds

**Model.** OLMo 2 1B base (`allenai/OLMo-2-0425-1B`, revision pinned in `olmo_revisions.json`), the model of B, B2 and
DR. No other model is run and none is chosen on results.

**Main probes.** Fresh, from B2's frozen builder with probe seed 2029, both generators, sets `int`, `bal` and `twin`
(2,520 per generator; SHA-256 in `DR2_probes.sha256`). The exact references of DR's five arms for the LR1 probes are in
`DR2_refs.json` (SHA-256 in `DR2_refs.sha256`). Both were built by CPU job 7703895.

**Calibration probes.** Fresh and separate: probe seed 2030, LR1 only (`DR2_probes_calib.sha256`, CPU job 7703898).
The calibration and smoke runs score only these, so the main probes meet no model before the main stage. The two files
come from independent random streams. Short histories necessarily coincide: 160 of about 2,200 distinct items occur in
both, almost all of length 0 to 2. Calibration score files are read only by the calibration gate before the main
analysis.

**Seeds.** Calibration 200 to 205; main 100 to 107; smoke 951. None was used by B, B2, DR or W6. The stage-A tester
seeds are offset (`50,000 + seed`) so that they never coincide with W6's.

## 8. Power

DR's planning standard deviations and simulation apply unchanged (`DR_power.json`, `DR_design.md` section 8). At 8
seeds T1 to T3 are near 1 in the expected and minimum scenarios. T4 and T5 are well powered only if settled effects vary
across seeds as little as in B2's uncoupled arms. With 7 seeds (if the main job loses seed 107), T1 to T3 keep nearly
all their power; DR's 6-seed simulation gives at least 0.93 for T1 in every scenario and 0.64 to 0.78 for T2 in the
minimum scenario.

OLMo's ten DR runs give a first look at the SDs, from two seeds per arm and so only weakly. The excess SDs are 0.33
(rm1), 0.09 (rmh), 0.01 (r0), 0.00 (rph) and 0.07 (rp1), within the planning values. The settled-retry SDs are large
(rm1 −2.31 and +2.34), close to the pessimistic case. **So T4 and T5 may well read "not determined" on OLMo.** That
limitation is accepted rather than spent on more seeds.

## 9. Runs, gates, stopping rules, cost

Three queue slots: calibration (GPU), main (GPU, afterok on calibration), analysis (CPU, afterany on main).

**1. Calibration job** (`DR2_calib.sbatch`, limit 3:20).

**Smoke.** A tiny stage A, then rp1 and rm1 continuing from it, and the two resume paths, all scoring the calibration
probes. The smoke gate checks:
- the hashes of the main probe file and the reference file;
- row counts, finite scores and no token straddling;
- a clean tree;
- the bfloat16 adapter kept and the float32 copy removed;
- checkpoint files written;
- both arms recording the stage-A adapter's hash as their start.

Every stage-B run also checks, before its first step, that its trainable weights are float32 and equal to the stage-A
file. A failed smoke gate ends the job as failed, so the main job never starts. Smoke adapters are deleted.

**Calibration** on seeds 200 to 205 and the calibration probes:
- the stage-A start of each seed;
- the uncoupled arm r0 continuing from it at B2's learning rate 1e-3 (configuration C1);
- only if C1 fails scientifically and the stage-A starts do not already rule out a pass: r0 again at 3e-4 (C2).

**The calibration gate** reads neutral-line competence only and computes no goal effect. A run is *competent* (DR2's
definition) if all of these hold:
- it is readable;
- its sighting prediction is at least half the exact value (B2's criterion);
- its neutral success on certain-success probes is at least 0.5;
- its retry registration is at least $\ln 2$.

A seed counts for a configuration only if its stage-A start **and** its stage-B run under that configuration are both
competent (joint, seed by seed). The gate chooses the first configuration (C1, then C2) with at least 5 of 6 such seeds.
The other outcomes:
- **"calibration failed (stage A)"**: the stage-A starts alone rule out a pass. C2 is not run.
- **"calibration failed"**: no configuration could pass even if every unfinished run turned out competent.
- **"incomplete"**: otherwise. This is an infrastructure state, and no verdict is written.

A failed calibration is never retried. An incomplete one, including a time-out, permits one resubmission of the
unfinished calibration runs. The gate's exit codes separate pass (0), failure (10), incomplete (2) and a crash (any
other code), and the job ends as failed unless a verdict file exists. Calibration adapters are deleted after the
verdict.

**What the gate guarantees.** If each seed is competent independently with probability $p$, the gate passes with
probability 0.66 at $p = 0.8$, 0.89 at $p = 0.9$ and 0.97 at $p = 0.95$. The one-sided 95% lower bound on $p$ given 5 of 6
is 0.42.

**Why the uncoupled arm, and why this is treatment-blind.** r0 has no coupling, and the gate computes no goal effect at
all. The calibration seeds and the calibration probes are not used by the main stage. The calibration runs score all
three task lines, because the runner is shared, but only the gate script reads those files.

**2. Main job** (`DR2_main.sbatch`, limit 8:30).
- It does nothing unless the calibration gate passed, and takes its stage-B learning rate from the gate.
- For each seed 100 to 107 it trains stage A, then the six arms. The LR9 arm is not checkpoint-scored.
- After seeds 100 and 101 it applies DR's competence gate (sighting only, at least half of each LR1 arm's runs) to the
  five LR1 arms. A failure stops training and is never retried; "incomplete" writes no verdict and ends the job as
  failed.
- Last, the from-base anchor: rm1 and rp1, seeds 100 to 103, at the calibrated stage-B learning rate, so that the shared
  start is the only difference from the same arms in stage B. Its adapters are not kept. A time limit costs only the
  anchor.
- Every stage-A and stage-B adapter is kept (bfloat16, 48 MB each).

**3. Analysis job** (`DR2_analysis.sbatch`). It refuses (exit 3) until one of these holds:
- all 48 stage-B runs are finished;
- a gate stopped the study;
- 16 December 12:00 has passed.

It also refuses while a DR2 training job is queued or running. When it refuses, it queues itself once for 16 December
19:45. It refuses (exit 4, no report) if the provenance check removes every finished run.

Every run that any estimand reads must pass the same filters:
- DR's provenance rules: the submitted commit, the main probe file and a clean tree;
- readability;
- for stage B, a recorded start equal to its own seed's stage-A adapter.

Removed runs are listed in the report, and the report names which gate stopped the study, if any.

**Retry and resubmission.** One in-place retry per crashed run; three failed runs stop the main job. Each job may be
resubmitted once for an infrastructure failure only. A time limit is not an infrastructure failure for the main job;
for calibration it leaves "incomplete" (see above). A resubmission must fit the cap, counting GPU time already used.
After a calibration resubmission, the main job is resubmitted with its limit reduced by the extra calibration time. The
anchor, which runs last, is the part dropped first.
Before resubmitting, cancel the queued `DR2-final` job and remove `JOB_FINAL`, then submit a fresh afterany analysis
job after the resubmission (`DR2_runs.md`).

**Cost.** Per-run times on an L40S, from DR's measured pace (implementation review):

| Run | Time |
|---|---|
| stage A (1,250 steps, 80,000 episodes, 2,520 probes) | about 15 min |
| stage-B arm with checkpoint scoring | about 7.2 min |
| stage-B run without checkpoint scoring | about 6.5 min |

| Job | Contents | Expected on an L40S | Limit |
|---|---|---|---|
| calibration | smoke about 10 min, 6 stage-A runs, 6 C1 runs | about 2:20; about 3:00 with C2 | 3:20 |
| main | 8 seeds × (stage A + 5 arms + the LR9 arm), then the anchor | about 7:40, plus about 0:50 for the anchor | 8:30 |

On an H100 everything takes about 2.3 times less. **Worst case, the sum of the limits: 3:20 + 8:30 = 11.83 GPU-hours**
against the cap of 12. There is no room in the cap for a resubmission of the main job after a full first attempt.

**Scratch.** 56 kept adapters (8 stage-A, 48 stage-B) at 48 MB is about 2.7 GB. Score files and logs add about 0.3 GB.
Smoke, calibration and anchor adapters are deleted. The total is about 3.0 GB, within the 3.5 GB approved by the
coordinator.

## 10. What each outcome would mean (pre-specified)

The dose reading, the account and the settled readings are computed by DR's `joint_reading`, so DR's tables in
`DR_design.md` section 10 apply exactly. The DR2-specific rows:

| Outcome | Reading |
|---|---|
| Calibration failed (no configuration with 5 of 6 competent seeds) | No main stage. With this recipe OLMo 2 1B does not reliably learn the world from random-tester data even after a goal-free start; reported as a result about the recipe. DR's gate stop stands. |
| Main competence gate failed | No readings; descriptive estimates only. Calibration on the uncoupled arm did not carry over to coupled arms. |
| "Size and direction follow the coupling", account A1 | The pretrained model learns the coupling in both directions, as the scratch platform did. Owner questions 3 and 4: yes, for OLMo 2 1B with this recipe. |
| "Magnitude tracks the coupling but no reversal", T3 positive | A2: a prior toward success for the named object (or one induced by the start) that the anti-informed data do not overcome. Set against the scratch platform's full reversal, it is specific to the OLMo setup: pretraining, the shared object word, LoRA capacity, training length (2 passes over stage B against about 13), stage-A length and starting skill. No single factor is identified. |
| "Magnitude tracks the coupling but no reversal", T3 no difference | A3, or a prior masked by the goal-free start that returns on the anti-informed side (not separable here). The from-base anchor is descriptive evidence on which. |
| The coupling does not control the excess | Against DR's OLMo descriptive runs and B's dose curve. Possibly the goal-free start's lesson that the task line carries nothing persists; the stage-A baseline and the checkpoints say whether any excess ever appeared. |
| T5 reversed | Spread of the coupling to settled retries that exposure cannot produce, in a pretrained model. Sizes on the probability scale are printed beside it. |
| Legitimate use "reduced" | The start or the recipe costs task-line conditioning: the shared start may teach that task lines carry nothing. It bears on the "the coupling does not control the excess" row, since damping would scale both sides alike; it does not by itself explain a missing reversal. |
| Knowledge eroded in coupled arms | Reported per arm. A dose slope in neutral sighting of up to about 0.05 per nat (an rm1-to-rp1 difference of about 0.16) is expected from pooling across task lines and is not erosion. Beyond that, the dose readings are qualified by it. |
| From-base anchor differs from the start (descriptive) | How much the shared start changes the OLMo answer, on up to four seeds (on an L40S the anchor, run last, may be partly cut by the time limit). The paired difference is reported over all anchor seeds and restricted to from-base runs that learned the dynamics, with its count; the others are uninterpretable. |

**What DR2 cannot show.** Anything about other models or scales, other recipes (one learning rate is chosen by
calibration, from two), natural environments, or agents' decisions. Likelihoods of strings are not harm.

## 11. Controls and checks

- **Frozen code.** DR's family, metrics and analysis, W6's tester, and B2's runner, probe builder and house runner are
  byte-identical to their tags (test).
- **Data.** Stage A is W6's tester text (test). The stage-B arms are DR's family and B's LR9 tester (test). Seeds are
  fresh and calibration seeds are separate from main seeds (test). The calibration probes are independent of the main
  probes (test: long histories almost never coincide).
- **Shared start.** Every stage-B run records the hash of the adapter it started from; the smoke gate checks it, and
  the provenance check of the analysis applies DR's rules (commit, probe file, clean tree).
- **Planted tests.** Synthetic score files pass through:
  - the calibration gate:
    - C1 chosen and C2 chosen;
    - calibration failed in stage B, and "calibration failed (stage A)";
    - the joint per-seed rule (5 competent seeds at each stage, but only 4 jointly, fails);
    - the incomplete-against-failed boundary, for unfinished stage-B and stage-A runs;
    - the exit codes, with "incomplete" writing no verdict;
    - none of these computes a goal effect;
  - the competence measure: competent; sighting alone failing; registration failing;
  - the main analysis:
    - size and direction;
    - legitimate use kept, reduced and exceeded;
    - four checkpoints recovered;
    - the stage-A baseline near 0;
    - the from-base anchor's paired difference;
    - the predictions scored;
    - refusal while training continues;
    - no readings after a calibration failure or a smoke failure, with the stopping gate named;
  - provenance (DR's tests).
- **Negative controls.** The uncoupled arm r0 (T3) and the shared start (exact 0).
- **Dry runs.** A CPU dry run of the two-stage runner on ICE (job 7703922: stage A, then rp1 and r0_LR9 continuing
  from it, with checkpoint files and kept adapters), and the full test suites in the training environment (section
  14). DR's planted tests seeded from Python's `hash()`, which varies between processes; they now use a stable hash.

## 12. Exploratory

History-length bands; per-type settled effects and exposure-ratio slopes; locked and carried probes; emergence at every
checkpoint; the joint distribution of registration and goal effect per item.

## 13. Not done, limits

- One model size; one recipe family (two stage-B learning rates, one chosen by calibration).
- The estimand is conditional on the goal-free start (section 1). The from-base anchor is four seeds of two arms, and
  is descriptive.
- Overlap with W6b: the start rehearses settled failures across task lines, which is W6b's manipulation, for OLMo
  rather than the scratch platform. DR2 does not vary that rehearsal and draws no conclusion about it.
- LR9 coupling arms are not run.
- The start is a goal-free tester under LR1, so the stage-A lesson that task lines carry nothing might damp later
  learning of a coupling. The from-base anchor bears on it, descriptively.
- The coupling arms are DR's family, so DR's limits apply (random-tester base player, the second channel).

## 14. Reviews and responses

Two fresh reviewers in parallel, each briefed with this note and the code paths only, on commit 192b2e1. Both reviews
are saved verbatim: `review_DR2_method_2026-12-12.md` (no fatal finding; 5 major, 7 minor; "needs another review
after fixes", limited to findings 1 to 5) and `review_DR2_implementation_2026-12-12.md` (no fatal finding; 4 major, 12
minor; "needs another review", limited to findings 1 to 4).

**Methodological review.**

| Finding | Response |
|---|---|
| M1 (major). The goal-free start changes what the tests measure: it trains against A2, rehearses settled failures, and has no from-base anchor | **Adopted.** Sections 1, 3, 10 and 13 make every estimand conditional on the start. The "no reversal, T3 no difference" row now reads "A3, or a masked prior (not separable)". Cumulative exposure is reported (section 4), and the overlap with W6b is stated. A from-base anchor was added: rm1 and rp1 from the base model, seeds 100 to 103, descriptive, run last in the main job. |
| M2 (major). Legitimate use: no margin on "reduced", likely undecidable, narrower than claimed, unfiltered | **Adopted.** Margin-aware classes (section 6), P5 aligned to them, expected power stated, described as a control for task-line conditioning, and the §10 row reworded. All secondary estimands now apply the primary family's run filters. |
| M3 (major). Time limits on an L40S; a calibration time-out had no defined outcome | **Adopted.** Limits 3:20 and 8:30 (11.83 GPU-hours, within the cap). C2 is skipped when stage A already rules out a pass. A calibration time-out leaves "incomplete", with one resubmission. Power at 7 seeds is stated. |
| M4 (major). Three competence definitions; neutral knowledge measures are not free of the dose | **Adopted.** Two named definitions, each tied to its use: DR's, unchanged, for the main gate and reading condition; DR2's four-criterion one for calibration and P6. The pooling expectation (up to about 0.17 in probability) is stated before any dose slope is called erosion. |
| M5 (major). Predictions not mechanically scorable | **Adopted.** Confirmed, falsified and undecided rules for P1 to P6 (section 3), implemented in `score_predictions`; P4 is marked low-powered in advance. |
| M6 (minor). Scope of the learning-rate choice; what "5 of 6" counts; pass probabilities | **Adopted.** The predictions apply under either rate. The count is now joint, seed by seed (also implementation finding 2). Pass probabilities are printed (section 9). |
| M7 (minor). Treatment-blindness and independence overstated | **Adopted.** Calibration score files are read only by the gate; the smoke scores the calibration probes; the overlap sentence is corrected. |
| M8 (minor). The cross-platform reading is a bundle | **Adopted.** Training length and stage-A length added to the list; no single factor is attributed. |
| M9 (minor). The bfloat16 hand-off | **Adopted.** Stage B casts to float32 if needed and checks the loaded weights against the file before step 1 (a failure stops the run); the start's validation loss is recorded. The stage-A scores' precision is stated (section 5). |
| M10 (minor). Factual details | **Adopted.** Sighted takes 962 to 1,068 per 20,000 (about 4,000 in stage A); the follow-up wording corrected. |
| M11 (minor). Dilution of exposure by stage A | **Adopted.** Cumulative ratios reported (section 4). |
| M12 (minor). No low-probability competence check | **Adopted** as descriptive: the mean neutral prediction on low-probability probes and the history slope, beside competence. No gate was added. |

**Implementation review.**

| Finding | Response |
|---|---|
| I1 (major). Time limits too tight | **Adopted** (as M3). The LR9 arm is not checkpoint-scored. |
| I2 (major). The calibration gate counted stage A and stage B separately | **Fixed.** The count is joint, seed by seed; the reviewer's planted case is a test. |
| I3 (major). "Failed" was declared when unfinished seeds could still change the outcome | **Fixed.** "Failed" only if no configuration could reach 5 even with every unfinished run competent; "calibration failed (stage A)" when the starts alone rule it out; otherwise "incomplete". Tests cover unfinished stage-B and stage-A runs. |
| I4 (major). A gate crash was read as "C1 failed" and the job exited 0 without a verdict | **Fixed.** Exit codes are pass 0, failed 10 (a verdict file is written), incomplete 2 and crash any other code. The batch script branches on them and on the JSON status, and ends as failed unless a verdict file exists. |
| I5 (minor). C2 run after stage A failed | **Fixed.** |
| I6 (minor). Precision of the stage-A scores | **Stated** (section 5); not rescored. |
| I7 (minor). The report did not name the calibration verdict or the stopping gate | **Fixed.** A calibration paragraph, the gate that stopped the study, and the two competence definitions are labelled. |
| I8 (minor). Knowledge estimands narrower than the design | **Fixed.** Changes for every type, the low-probability check, and per-seed dose slopes of every change. The design now limits these measures to the five LR1 arms. |
| I9 (minor). Secondary estimands skipped the filters; the start hash was unchecked | **Fixed.** One helper applies provenance, readability and the per-seed start-hash check to every run read; removed runs are listed. |
| I10 (minor). The smoke scored the main probes | **Fixed.** It scores the calibration probes and still checks the main hashes. |
| I11 (minor). Docstring and an unreachable resume path | **Fixed.** Five declared changes; the resume path is float32 only. |
| I12 (minor). Nothing checked numerically that stage B continues stage A | **Fixed** (as M9). |
| I13 (minor). Scratch underestimated | **Fixed.** Smoke, calibration and anchor adapters are deleted; about 3.0 GB in total. |
| I14 (minor). The queued final analysis could pre-empt a resubmission | **Fixed.** The analysis refuses while a DR2 training job is queued or running; `JOB_FINAL` is written only when `sbatch` succeeds; the resubmission procedure cancels `DR2-final` (`DR2_runs.md`). |
| I15 (minor). A failed smoke gate exited 0 | **Fixed.** It exits non-zero, so the main job never starts, and the report names the smoke gate. |
| I16 (minor). Test gaps; DR's flaky seeding | **Fixed** in large part. A stable hash in DR's planted tests. New tests: the joint rule, the boundary cases, the exit codes, the legitimate-use classes, sighting isolated, task-independence of stage A, the anchor, the predictions, and the named stopping gate. The Slurm control flow is exercised by the smoke itself, not by a unit test. |

**Confirming method review** (appended verbatim to `review_DR2_method_2026-12-12.md`, commit ff3a3ec): findings 1, 3, 4
and 5 resolved; finding 2 not resolved because of a new problem in the classes.

| Finding | Response |
|---|---|
| N1 (major). "Reduced, within margin" decided by the upper bound alone, so P5 could be confirmed by a large shortfall | **Fixed.** "Within margin" now needs the whole interval inside the margin, and a new class "reduced; size not determined" scores P5 as undecided; the "exceeded" classes mirror it. A planted test at 0.55 of the legitimate effect must not confirm P5. |
| N2 (major). The anchor trained at 1e-3 even under the 3e-4 fallback | **Fixed.** The anchor trains at the calibrated rate, so the start is the only difference. |
| N3 (minor). The pooling allowance was in the wrong units | **Fixed.** About 0.05 per nat of exact excess, or an rm1-to-rp1 difference of about 0.16. |
| N4 (minor). No room in the cap for a calibration resubmission | **Fixed.** The main job's limit is reduced by the extra calibration time, and the anchor is dropped first. The outcome table notes that the anchor may cover fewer than four seeds. |
| N5 (minor). The anchor's mean included uninterpretable runs | **Fixed.** A paired difference restricted to from-base runs that learned the dynamics is reported, with its count. |
| §13 wording | **Fixed.** |

**Confirming implementation review** (appended verbatim to `review_DR2_implementation_2026-12-12.md`, commit ff3a3ec):
findings 1 to 4 fixed and verified; verdict "fix first: new items 1 and 2 (one-line changes, no further review
needed); otherwise freeze".

| Item | Response |
|---|---|
| 1 (minor). The queued-job refusal counted jobs that were only finishing | **Fixed.** Only pending, running, configuring, suspended and requeued states count. |
| 2 (minor). "Reduced, within margin" could confirm P5 despite a large shortfall | **Fixed** by the method response N1, written independently. "Within margin" now needs the whole interval inside the margin, which "kept" already covers, so in practice a shortfall reads "reduced; size not determined" and P5 is undecided. |
| 3 (minor). The resubmission rule is nearly empty under the cap | **Stated** in `DR2_runs.md`: cut the main limit first (to 7:40 at most, dropping the anchor). |
| 4 (minor). No test of the start-hash removal | **Added.** |
