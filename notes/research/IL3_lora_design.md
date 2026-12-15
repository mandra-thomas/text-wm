# IL3 language-model pilot: the same loop with OLMo-2 1B and LoRA

**Status.** A pilot with few seeds, designed with IL3 (`IL3_design.md`) and before any result of IL3's main run was
read. It asks whether the feedback effect that the unlimited learner predicts can be seen at all in a language model
that passes a competence gate. It is not a test. W9v2's language-model main was never run and this does not replace it.

## 1. What is the same as IL3

The house, the collectors, the planner inside them, the deployed planner, the 600 probes, the exact references and the
five quantities are IL3's code, unchanged. Round k's collector plans on the previous round's model (feedback) or on the
start model in every round (frozen policy), and both loops of a seed share tasks, houses, random numbers and round 0.

## 2. What differs

- **Learner.** OLMo-2-0425-1B with one LoRA adapter (rank 32 on all linear layers, B2's recipe: AdamW, rate 0.001,
  batch 64, 3% warm-up then cosine). Text rendering and two-reply readout are B's: the log-probability of the full
  success reply minus that of the failure reply.
- **Start.** Per seed, the adapter is first trained on 10,000 goal-free tester episodes (2 passes). Every round starts
  again from that adapter and trains on the round's 5,000 episodes plus the rehearsal share, drawn from those 10,000.
- **Arms.** One collector, the mixed informed one, with rehearsal; feedback and frozen policy; 6 rounds. Plus one
  same-information round per seed, used only for the gate.
- **Late rounds** are 2 to 5 (an even number, because the unlimited learner alternates).

This collector is chosen because the unlimited learner predicts its largest feedback effect (section 4), so a pilot can
miss it only if the learner differs from the theory or is too noisy.

## 3. Gates and calibration

Read on the same-information collector's round 0, where the logged and the interventional probability coincide:
divergence from the model's own logged conditional at most 0.25 of the best constant's, on fresh takes of the same
collector and on the fixed probes; area under the curve of open takes against settled failures at least 0.90 on fresh
takes and on the probes under the naming and the explore line. A perfect learner scores ratio 0 and area 1; the
count-based learners of IL3's design (section 6) score at least 0.63 with areas below 0.5 from four times the episodes.
The ratio bound is looser than the small transformer's 0.15 because a round has a quarter of the episodes and because
half-precision scoring adds noise.

**Calibration, competence only** (seeds 910 and 911, round 0, no feedback run): three settings in a fixed order, rehearsal
share 0.25 with 2 passes, 0.25 with 4 passes, 0.5 with 4 passes. The first setting that passes at both seeds is used. If none
passes, the pilot stops and the stop is reported. In the main, a seed whose own gate run fails is shown and flagged, and
the pilot is then read as not interpretable.

**Scoring check.** 400 queries rescored in other batches must agree (median difference at most 0.25 nats, 95th
percentile at most 1.0, correlation at least 0.99; W8's rule).

## 4. Predictions

POPULATION

W6's result adds that settled failures may be given too much chance when the task names the object; with rehearsal this is
expected to be small in both loops.

**What will be reported:** every quantity for every round and both loops, the late difference with its interval and the
value for each seed. With this many seeds the interval is wide. Wording is limited to "in the predicted direction in x of n seeds".

## 5. Cost

COST
