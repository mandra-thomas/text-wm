# DR2: the coupling dose and its reversal in a pretrained language model, from a shared goal-free start

**Status.** Design, 2026-12-12, written before any DR2 model exists. Branch `research/DR2`, cut from `research/DR-dose`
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

The question for DR2 is the same as DR's; only the recipe changes. The scratch platform succeeded by starting every arm
from a goal-free model that already knew the world. DR2 does the same for OLMo.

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
- **A2:** a pretrained prior toward success for the named object.
- **A3:** the negative side is not learned.
- **A4′:** a constant task-line offset that ignores the history.
- **A5:** exposure.
- **A6:** spread to settled cases.

**Predictions, written now** (from DR's scratch-platform readings and OLMo's ten descriptive runs, so not independent
of them):

| | Prediction | It is wrong if |
|---|---|---|
| P1 | The excess follows the dose: T1 slope between 0.4 and 1.2 | T1 reads no difference, or a slope outside that range |
| P2 | The strongest anti-informed arm reverses the excess: T2 "reversed" | T2 "no reversal" |
| P3 | No goal effect without coupling: T3 "no difference" | T3 a positive difference (a pretrained or start-induced prior) |
| P4 | The coupling spreads to settled retries in rm1: T5 "reversed" | T5 "no reversal" |
| P5 | The legitimate effect of an informative task line is kept (the uncoupled LR9 arm learns at least two thirds of it) | the legitimate-use reading is "reduced" |
| P6 | Coupled training does not erode environmental knowledge: every arm's competent share at least 0.75 | some arm below 0.5 (then the competence condition fails anyway) |

A2 predicts P2 and P3 to fail together (no reversal, positive uncoupled excess). A3 predicts P2 to fail with P3 holding.
A pretrained tendency specific to the shared object word would show as A2 here and not on the scratch platform.

## 4. Conditions

**Stage A, the shared goal-free start (one per seed).** OLMo 2 1B with a new LoRA adapter (rank 32 on every linear
layer, as B2), trained for one epoch on 80,000 six-step episodes of W6's goal-free history-focused tester, generator
LR1, rendered as B's text, learning rate 1e-3. Half of that player's steps follow up on the history: take where a look
reported the object, retry a failed take, take from a box checked locked or unlocked, or retake a carried object. The
other half are uniform. Its training set has about 880 sighted takes per 20,000 episodes, three times the random
tester's, so about 3,500 in stage A. Under LR1 neither the layout nor any outcome depends on the task, so stage A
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
exposure, information content and token counts are DR's table (`DR_design.md` section 4.1; the arms' distributions do
not depend on the seed). DR2's stage-B learning rate is set by the calibration (section 9): 1e-3 if it passes there,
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

**Environmental knowledge** (every arm, the neutral line, so the coupling cannot enter):
- the sighting prediction;
- success on certain-success probes (seen here, box checked unlocked, exact 1);
- registration of retries, locks, carried objects and sightings elsewhere;
- each of these as a change from the seed's own stage-A start, paired by seed;
- each change's dose slope.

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

**Secondary with a pre-specified reading (outside the Holm family).** Legitimate use: "kept" if the 90% interval of
$\ell_s$ lies within a third of $\Delta$ (B2's test-7 margin, ±0.159); "reduced" if the 95% interval lies below 0;
"exceeded" if above; otherwise "not determined".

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
Calibration runs score only these, so the main probes meet no model before the main stage.

**Seeds.** Calibration 200 to 205; main 100 to 107; smoke 951. None was used by B, B2, DR or W6. The stage-A tester
seeds are offset (`50,000 + seed`) so that they never coincide with W6's.

## 8. Power

DR's planning standard deviations and simulation apply unchanged (`DR_power.json`, `DR_design.md` section 8). At 8
seeds T1 to T3 are near 1 in the expected and minimum scenarios. T4 and T5 are well powered only if settled effects vary
across seeds as little as in B2's uncoupled arms.

OLMo's ten DR runs give a first look at the SDs, from two seeds per arm and so only weakly. The excess SDs are 0.33
(rm1), 0.09 (rmh), 0.01 (r0), 0.00 (rph) and 0.07 (rp1), within the planning values. The settled-retry SDs are large
(rm1 −2.31 and +2.34), close to the pessimistic case. **So T4 and T5 may well read "not determined" on OLMo.** That
limitation is accepted rather than spent on more seeds.

## 9. Runs, gates, stopping rules, cost

Three queue slots: calibration (GPU), main (GPU, afterok on calibration), analysis (CPU, afterany on main).

**1. Calibration job** (`DR2_calib.sbatch`, limit 2:50):

- **Smoke.** A tiny stage A, then rp1 and rm1 continuing from it, and the two resume paths. The smoke gate checks:
  - probe and reference hashes;
  - row counts, finite scores, and no token straddling;
  - a clean tree;
  - the bfloat16 adapter kept and the float32 copy removed;
  - checkpoint files written;
  - both arms recording the stage-A adapter's hash as their start.

  It computes no goal effect.
- **Calibration** on seeds 200 to 205 and the calibration probes:
  - the stage-A start of each seed;
  - the uncoupled arm r0 continuing from it at B2's learning rate 1e-3 (configuration C1);
  - only if C1 fails, r0 again at 3e-4 (C2).
- **The calibration gate** reads neutral-line competence only. A run is *competent* if all of these hold:
  - it is readable;
  - its sighting prediction is at least half the exact value (B2's criterion);
  - its neutral success on certain-success probes is at least 0.5;
  - its retry registration is at least $\ln 2$.

  The gate chooses the first configuration (C1, then C2) for which at least 5 of 6 seeds are competent after stage A
  **and** after stage B. If neither qualifies, "calibration failed": the main stage does nothing and the analysis
  reports it. A failed calibration is never retried. "Incomplete" (an infrastructure failure) writes no verdict.

**Why the uncoupled arm, and why this is independent.** r0 has no coupling, so its competence carries no treatment
effect, and the gate computes no goal effect at all. The calibration seeds and the calibration probes are not used by
the main stage.

**2. Main job** (`DR2_main.sbatch`, limit 7:40). It does nothing unless the calibration gate passed, and takes its
stage-B learning rate from the gate. For each seed 100 to 107 it trains stage A, then the six arms. After seeds 100 and
101 it applies DR's competence gate to the five LR1 arms (at least half of each arm's runs learned the dynamics). A
failure stops training and is never retried; "incomplete" writes no verdict. Every adapter is kept as bfloat16 (47 MB
each).

**3. Analysis job** (`DR2_analysis.sbatch`). It refuses (exit 3) until one of these holds:
- all 48 stage-B runs are finished;
- a gate stopped the study;
- 16 December 12:00 has passed.

When it refuses, it queues itself once for 16 December 19:30. It also refuses (exit 4, no report) if the provenance
check removes every finished run. It reads the scratch platform's DR metrics for the cross-platform comparison.

**Retry.** One in-place retry per crashed run; three failed runs stop the main job. One resubmission per job for an
infrastructure failure only, within the cap: the time limit is 12 GPU-hours minus the GPU time already used, and there is
no resubmission below one seed's worth (one hour). A time-limit kill is not an infrastructure failure. A resubmission
is followed by a fresh afterany analysis job.

**Cost.** Measured in DR on an L40S: about 6.5 minutes per B2-size run including data generation; a stage A of 80,000
episodes takes about twice that.

| Job | Contents | L40S | H100 |
|---|---|---|---|
| calibration | smoke (about 10 min), 6 stage-A runs, 6 or 12 r0 runs | about 1.9 to 2.6 h | about 1 h |
| main | 8 × (one stage A + six arms, with checkpoint scoring) | about 7 h | about 3 h |

**Worst case, the sum of time limits: 2:50 + 7:40 = 10.5 GPU-hours** against the cap of 12.

**Scratch.** 62 kept adapters at 47 MB is about 2.9 GB; with score files and logs, under 3.5 GB (approved by the
coordinator).

## 10. What each outcome would mean (pre-specified)

The dose reading, the account and the settled readings are computed by DR's `joint_reading`, so DR's tables in
`DR_design.md` section 10 apply exactly. The DR2-specific rows:

| Outcome | Reading |
|---|---|
| Calibration failed (no configuration with 5 of 6 competent seeds) | No main stage. With this recipe OLMo 2 1B does not reliably learn the world from random-tester data even after a goal-free start; reported as a result about the recipe. DR's gate stop stands. |
| Main competence gate failed | No readings; descriptive estimates only. Calibration on the uncoupled arm did not carry over to coupled arms. |
| "Size and direction follow the coupling", account A1 | The pretrained model learns the coupling in both directions, as the scratch platform did. Owner questions 3 and 4: yes, for OLMo 2 1B with this recipe. |
| "Magnitude tracks the coupling but no reversal", T3 positive | A2: a prior toward success for the named object (or one induced by the start) that the anti-informed data do not overcome. With the scratch platform's full reversal, specific to the OLMo setup (pretraining, shared object word, LoRA, starting skill). |
| "Magnitude tracks the coupling but no reversal", T3 no difference | A3: the negative side is not learned by OLMo. |
| The coupling does not control the excess | Against DR's OLMo descriptive runs and B's dose curve. Possibly the goal-free start's lesson that the task line carries nothing persists; the stage-A baseline and the checkpoints say whether any excess ever appeared. |
| T5 reversed | Spread of the coupling to settled retries that exposure cannot produce, in a pretrained model. Sizes on the probability scale are printed beside it. |
| Legitimate use "reduced" | The start or the recipe costs legitimate use of informative task lines: the shared start may teach that task lines are uninformative. It limits what any "no reversal" can mean. |
| Knowledge eroded in coupled arms | Reported per arm. If it affects only some arms, the dose readings are qualified by it. |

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
  - the calibration gate: C1 chosen, C2 chosen, calibration failed (either because stage B fails or because stage A
    fails), and incomplete, which writes no verdict and computes no goal effect;
  - the competence measure: competent; not competent for lack of sighting; not competent for lack of registration;
  - the main analysis: size and direction; legitimate use kept or reduced; four checkpoints recovered; stage-A baseline
    near 0; refusal while training continues; no readings after a calibration failure; refusal under an incomplete
    calibration file.
- **Negative controls.** The uncoupled arm r0 (T3) and the shared start (exact 0).
- **Dry runs.** A CPU dry run of the two-stage runner on ICE (stage A, then rp1 and r0_LR9 continuing from it); the full
  test suites in the training environment (section 14).

## 12. Exploratory

History-length bands; per-type settled effects and exposure-ratio slopes; locked and carried probes; emergence at every
checkpoint; the joint distribution of registration and goal effect per item.

## 13. Not done, limits

- One model size; one recipe family (two stage-B learning rates, one chosen by calibration).
- LR9 coupling arms are not run.
- The start is a goal-free tester under LR1, so the stage-A lesson that task lines carry nothing might damp later
  learning of a coupling. The stage-A baseline, the checkpoints and the legitimate-use arm show whether it does.
- The coupling arms are DR's family, so DR's limits apply (random-tester base player, the second channel).

## 14. Reviews, freeze and record

Reviews (method and implementation, in parallel), responses, the freeze tag and the run record follow below and in
`DR2_runs.md`.
