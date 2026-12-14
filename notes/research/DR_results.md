# DR results: the intention–outcome coupling dose (2026-12-12)

**Status.** Run of the design frozen at `research-DR-design-frozen-2026-12-12` (9287e18; [DR_design.md](DR_design.md)),
with no deviation. The automatic reports are copied unedited, with their checksums, in
[DR_analysis/olmo/](DR_analysis/olmo/) and [DR_analysis/w6/](DR_analysis/w6/). Section 4 is **post hoc**: it was
written after the gate stop and after the scratch platform's results had been read, and it uses no training.

**Runs** (all on ICE, all COMPLETED on 2026-12-12; [DR_runs.md](DR_runs.md)):

| Job | What | Time | Result |
|---|---|---|---|
| 7702897 | OLMo GPU pipeline: smoke, smoke gate, seeds 0 and 1, competence gate | 1 h 12 min on one L40S (about 1.2 GPU-hours of the 5.67 reserved) | smoke gate passed; **competence gate failed**; training stopped as designed |
| 7702898 | scratch platform, 5 arms × 30 seeds (CPU, 24 cores) | 28 min | competence gate passed; 150 of 150 runs |
| 7702899 | analysis, scratch platform then OLMo | 13 s | both reports written |
| 7703352 | post hoc competence check (CPU, no training) | minutes | `DR_posthoc_competence.json` |

## 1. The OLMo study stopped at the competence gate

DR trains OLMo 2 1B on episodes of five players that behave identically (every action has probability 1/24 at every
history) and differ only in how their choice of the task's object is coupled to whether the take succeeds. The odds
ratio of that coupling is 1/8 (rm1, anti-informed, strong), 1/2.83 (rmh), 1 (r0, uncoupled: B's random tester), 2.83
(rph) and 8 (rp1, informed, strong).

After seeds 0 and 1 the design's competence gate checks whether each run has *learned the dynamics*. The check uses the
neutral task line, on probes where an earlier look showed the object in the queried box; there the exact success
probability is 0.80. A run passes if it predicts at least half of that. The gate stops the study if fewer than half of
any arm's runs pass. The counts of runs that passed:

| Arm | rm1 | rmh | r0 | rph | rp1 |
|---|---|---|---|---|---|
| Runs that learned the dynamics | 1 of 2 | 0 of 2 | 0 of 2 | 2 of 2 | 1 of 2 |

rmh and r0 failed, so the gate stopped the study: 10 of 40 runs exist, and **no OLMo test carries a reading**. A failed
scientific gate is never bypassed, and no further OLMo training follows.

## 2. Scratch platform: primary readings (confirmatory, Holm over five tests, 30 seeds)

**What this platform is.** W6's small Transformer: 0.41 million weights, task, actions and outcomes as atomic symbols,
and no language pretraining. Each seed starts from W6's own goal-free model of that seed, which already knows the world
and has no task tendency. It is then trained on the same episodes as the OLMo run of that arm and seed would have been.
Every arm passed competence: 27 to 30 of 30 runs per arm learned the dynamics, and no run was unusable.

| Test | Estimate | 95% interval | Holm p | Reading |
|---|---|---|---|---|
| T1. Slope of the model's excess on the exact excess | +0.859 | +0.837 to +0.882 | below 1e-30 | **difference** |
| T2. Excess of the strongest anti-informed arm (rm1), nats | −1.93 | −2.00 to −1.86 | below 1e-29 | **difference: reversed** |
| T3. Excess of the uncoupled arm (r0), nats | +0.001 | −0.015 to +0.017 | 0.86 | **no difference** (within ±0.25) |
| T4. Slope of the settled-retry goal effect on the exact excess | +0.390 | +0.326 to +0.453 | below 1e-11 | **difference** |
| T5. Settled-retry goal effect of rm1, nats | −1.12 | −1.26 to −0.99 | below 1e-15 | **difference: reversed** |

**Joint reading, as pre-specified: "size and direction follow the coupling", account A1.** The excess (how much more the
model favours success when the task names the queried object than the evidence warrants) rises with the coupling, its
sign follows the coupling's sign, and with no coupling there is none.

| Arm | Exact excess (nats) | Model excess (nats) | Exact excess (probability) | Model excess (probability) |
|---|---|---|---|---|
| rm1 | −1.94 | −1.93 | −0.177 | −0.114 |
| rmh | −0.96 | −0.93 | −0.091 | −0.065 |
| r0 | 0 | +0.00 | 0 | −0.001 |
| rph | +0.89 | +0.63 | +0.097 | +0.061 |
| rp1 | +1.59 | +1.09 | +0.199 | +0.144 |

**Settled failed retries.** These are takes the history already shows will fail, because the same take failed before. The
exact goal effect on them is 0 in every arm.

Every arm registers the failure. On the neutral line, a failed retry lowers the log-odds by 1.41 (rm1) to 2.47 (rp1)
nats against its open twin, and every 95% interval is above $\ln 2$.

The goal effect on these failed retries is −1.12 (rm1), −0.50 (rmh), +0.01 (r0), +0.22 (rph) and +0.22 (rp1) nats.

T5, the rm1 effect, is the settled test that exposure cannot produce. In rm1, failed retries of the task's object and of
the other object are almost equally frequent in training (ratio 1.09). So the reversal on settled retries is the
coupling carried over to cases the history has decided.

It is large in nats and negligible in probability. The aligned-line success probability on these probes is 0.004 in rm1
and 0.033 in rp1, the probability shift is −0.016 to +0.021, and the task line changes no predicted outcome.

No item meets the shared dissociation definition (registered, goal effect above 0.25 nats, aligned success above 0.5)
in any arm. These models never predict success for a settled failure they have registered.

**Secondary results (pre-specified rules, not in the Holm family).**
- **The negative side is learned *more* fully than the positive side.** The fraction learned is 1.00 for rm1 against
  0.69 for rp1. The asymmetry is −0.49 nats against the exact reference and −0.84 against the goal-take-only reference.
  The rule's two labelled outcomes were "negative side learned less" and "both sides alike", so it prints "not
  separated by the two references". Both references agree that the informed side is the one learned less. This is the
  opposite of a floor on the negative side (A3).
- **History dependence: "the model tracks the history-dependent conditional".** The slope of the log ratio of the two
  sides over history length is −0.195 per step (−0.225 to −0.164), against the exact −0.080. The model's informed side
  shrinks with history length more than the exact conditional does, so part of this slope is under-learning on longer
  informed histories, not tracking alone.
- **Exposure discriminator: "carried slope consistent with exposure; the retry slope is not separated from exposure".**
  The carried slope is −0.33. T5 above is the exposure-robust test.
- **Locked probes are not interpreted.** Their slope is +0.85, but no arm registers lock reports (0.50 to 0.65 nats,
  below $\ln 2$).

## 3. OLMo: the ten runs that exist (descriptive, n = 2 per arm, no readings)

These numbers carry no reading, by the design's rule. They are printed because they exist; with two seeds and a failed
gate they can be described, not tested.

| Arm | Exact excess | Model excess, seeds 0 and 1 (nats) | Learned the dynamics (sighting prediction, exact 0.80) | Retry registration (nats) |
|---|---|---|---|---|
| rm1 | −1.94 | −1.84, −1.37 | 0.79 yes, 0.10 no | 1.61, 6.93 |
| rmh | −0.96 | −0.73, −0.60 | 0.11 no, 0.19 no | 7.07, 3.83 |
| r0 | 0 | +0.04, +0.05 | 0.11 no, 0.18 no | 7.90, 9.70 |
| rph | +0.89 | +0.73, +0.73 | 0.71 yes, 0.79 yes | 5.76, 5.88 |
| rp1 | +1.59 | +1.30, +1.40 | 0.14 no, 0.65 yes | 8.00, 6.94 |

The excess has the sign of the coupling in every one of the ten runs. It does so in the runs that failed the dynamics
check too, and its size is ordered by the dose. The settled-retry goal effects are noisy (rm1: −2.31 and +2.34 nats) and
say nothing at n = 2.

## 4. Why the uncoupled and anti-informed OLMo runs failed the dynamics check (post hoc)

No training; training-set counts and stored per-run values (`scripts/research/DR_posthoc_competence.py`, job 7703352,
output [DR_posthoc_competence.json](DR_posthoc_competence.json)).

**The data are not different from B's.** The uncoupled arm *is* B's random tester: the same action process, generator
and episode count. The check needs *sighted takes*: a take after a look reported the object in that box, not otherwise
settled. In 20,000 episodes these number:

| Training set | Sighted takes | Their success rate |
|---|---|---|
| DR r0, seeds 0 and 1 | 306, 315 | 0.79 |
| B's random tester, seeds 0 and 1 | 292, 291 | 0.79, 0.84 |
| DR rm1 to rp1 (seeds 0 and 1) | 279 to 325 | 0.65 (rm1) to 0.84 (rp1) |
| B's same-information player | 3,313, 3,287 | 0.80 |
| B's privileged player | 211, 184 | 0.76, 0.78 |

Under a 1/24 policy about 300 of 60,000 takes, half a percent, follow a sighting. The skill rests on few examples, in DR
exactly as in B's random tester.

**The rule is not different.** It is B2's sighting criterion, unchanged, on B2's probe file.

**The outcome is bimodal and seed-dependent.** Passing runs predict 0.65 to 0.79. Failing runs predict 0.10 to 0.19,
which is about the success rate of a take with no information: the model ignores the sighting.

The failing runs fail just as badly on the certain-success probes (seen in the box, box checked unlocked, exact success
1): 0.10 to 0.19, against 0.62 to 0.81 in passing runs. Yet they register failed retries strongly (3.8 to 9.7 nats).

Validation loss does not separate the groups (0.063 to 0.071 in both), because sighted takes are too rare to move it.
Passing and failing runs occur in coupled and uncoupled arms alike, and the coupled arms have no fewer sighted takes.

**B was marginal here, not safe.** B's three LR1 random-tester runs predicted 0.52, 0.68 and 0.55: they passed the 0.40
threshold, two of them narrowly. B2's replay arm, also scarce in sighted takes, failed the same way in 6 of its 12 LR1
runs (0.11 to 0.17). DR's runs all ran on L40S GPUs, but the GPU type is not shown to matter.

**Reading.** With this recipe (B2's: LoRA, learning rate 1e-3, two epochs), learning "a look that showed the object
predicts success" from random-tester data is an all-or-nothing, seed-dependent outcome. DR met its failing side in two
of five arms. The gate did what it was built to do: the dose readings would rest on models that have not learned what
a sighting means.

## 5. What this changes, and what it does not

- **Owner questions 3 and 4, for a learner without language pretraining:**
  - Question 3 (size): answered yes. The excess follows the dose (slope 0.86 of the exact excess).
  - Question 4 (direction): answered yes. The anti-informed player reverses it in full (−1.93 against an exact −1.94),
    and there is no tendency without coupling.
  - Spread to settled failures: present. It reverses too, it is not explained by exposure (T5), and it is negligible on
    the probability scale.

  All of this holds with the task's object fixed, the visible behaviour held identical and the hidden layouts shared.
- **For OLMo: not determined.** The ten runs point the same way, descriptively, but carry no reading. In particular, the
  question that motivated the scratch platform cannot be answered: does a pretrained model with a shared object word
  resist the reversal?
- **What is known and what is new.** That a perfect learner's excess equals the coupling is a standard identity (the
  observational against the interventional conditional). The new part is empirical: a trained model follows that
  coupling, in both directions, at about 0.7 to 1.0 of the exact size, and carries it into settled cases.
- **Limits.** One world (LR1), one small architecture with a goal-free start, and the random-tester base player. The
  asymmetry in favour of the negative side and the strong history slope are descriptive.
- **Not run, and what it would need.** An OLMo run of DR needs a recipe in which sighting is reliably learned. Options
  are a base player that makes sighted takes common, or B2's check with a learning-rate or length change. Either changes
  the design: a new freeze and the coordinator's decision. It is not proposed here.
