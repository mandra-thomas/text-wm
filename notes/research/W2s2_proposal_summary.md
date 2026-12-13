# W2s2 presentation summary (post hoc; not approved; not frozen; nothing run)

Full design: `W2s2_design.md`. Reviews, saved verbatim: one methodological review, one implementation review and one
confirming implementation review, all dated 2026-12-13.

## Question

W2s trained OLMo-2-1B on two versions of the same transcripts, with no task line in training (the absent arm). In the
**broken** version, "an object type already listed is one whose take succeeds" was made untrue; in the **sham** version
it was kept. Breaking that link kept 0.49 (95% interval 0.32 to 0.66) of the absent arm's goal effect on 414 take
failures. The goal effect is the change in success log-odds when the test task line names the action's object rather
than another object.

That result cannot tell apart two explanations of the removed part:
- a shortcut learned from the transcripts;
- a pretrained link between a named object and success, which the broken data's counter-evidence overrides.

W2s2 repeats the broken and sham versions, at fresh seeds, in a world where all 96 object and receptacle names are
replaced by meaningless two-token codes. The codes are used everywhere: training text, items, and every evaluation line.
The question is whether a goal effect still appears and whether the broken version still removes it.

What W2s2 can and cannot conclude:
- **If the effect appears and the broken version removes it:** a route that needs no name-specific knowledge is
  sufficient for the effect. W2s2 cannot tell whether that route is a learned shortcut or a frame-level prior.
- **If the broken version does not remove it:** the explanation is a name-specific link, name-specific dynamics
  knowledge, or tokenization. These are not separated. The reading also requires a pre-specified mention manipulation
  check to pass.

## Calibration and gates (fixed before any coded run)

**Calibration runs.** Two runs at fresh seeds, trained on coded data with neither treatment version. They score the
neutral line only, so no treatment contrast can be computed from them.

**Competence gate.** Both calibration runs must pass four criteria:

| Criterion | What it measures | Threshold |
|---|---|---|
| C1 | A's rule (which even the untrained backbone passes) | as in A |
| C2 | separation of take successes from the 414 failures | area under the curve ≥ 0.90 |
| C2′ | separation of take successes from the 30 failures whose object was already named | area under the curve ≥ 0.90 |
| C3 | log-odds gap between successes and failures | ≥ 5 nats |

C2′ is the criterion the "already named" cue cannot pass. The thresholds come from references: trained natural runs
reach 0.996 to 1.000 and 15 to 22 nats; the untrained backbone reaches 0.67 to 0.69 and 0.8 nats.

If the competence gate fails, the result is reported as "not learned to the pre-specified level" and the study stops.
Nothing is relaxed or retried.

**Timing condition.** The calibration runs' measured slowdown must be at most 1.088 (minimal plan) or 1.116 (full plan).
These values are derived from the main job's own stop rule, so passing the condition guarantees that every planned pair
can finish.

**Data gate.** It passed on development runs at all 11 seeds. It checks that:
- coding commutes exactly with W2s's construction;
- the mention sets and cue tables equal the natural ones under the decoding map;
- coded texts contain only frame words and codes.

## Main design and test

The absent arm is trained on the broken and sham versions, both coded, seed by seed:
- **full version** (recommended): 9 pairs, seeds 16 to 24;
- **minimal version:** 6 pairs, seeds 16 to 21.

**One primary reading.** It has two steps:
1. **Existence.** The coded sham effect is "present" if its lower bound is above 0, and "absent" if it lies below 0.25
   nats and also below a relative margin.
2. **The kept fraction.** The fraction of the sham effect kept in the broken version gets a 95% Fieller interval and is
   read with W2s's thresholds of 1/3 and 2/3.

**Co-readings.** They qualify the interpretation:
- a mention manipulation check;
- the gap-normalized ratio;
- whether the broken runs still decide the 414 items.

**One secondary test.** Coded against natural kept fraction, with a delta-method interval and Welch degrees of freedom.
Its simulated false-difference rate is 0.04 to 0.05.

## Power (W2s's seed-level SDs)

**Full version, nine pairs.** When the coded sham effect is at least 0.6 nats:
- a true kept fraction of 1 reads "kept" with probability 0.71 to 0.98;
- a true kept fraction of 0.25 or less reads "removed" or "reduced" with probability 0.80 to 0.97;
- the wrong side essentially never occurs.

**What remains unsettled.** A true kept fraction of 0.5 mostly reads "size not determined".

**Existence.** With a true coded effect of 0, the reading is "absent" with probability 0.90.

**Minimal version.** It loses about a third of the power when the coded sham effect is 0.6 nats.

## Runtime and cost (measured, H100)

**Base timing.** W2s's job 7702518 ran the same runner, model and GPU type. An absent-arm run there took 466 to 471 s.

**Scaled to the coded world.** Coding raises training tokens by a factor of 1.066 and scoring tokens by 1.079, both
measured on CPU. That gives about 510 s per coded run. The calibration job, including the smoke, takes about 0.23
GPU-h.

| Version | Expected GPU-h | Ledger reservation | Time limits | Storage |
|---|---|---|---|---|
| Minimal | 2.0 | 2.42 | 0:25 + 2:00 | about 0.95 GB |
| Full (recommended) | 2.8 | 3.42 | 0:25 + 3:00 | about 1.4 GB |

If the calibration gate fails, about 0.23 GPU-h is spent.

**Queue and timing.** At most 3 jobs are queued at a time; `--nice=0`; `--deadline=2026-12-16T17:00`; the GPU is
constrained to H100 or H200.

## Decision gates, in order

| Step | What runs | What decides the next step |
|---|---|---|
| 1 | CPU data gate | the data gate must pass |
| 2 | calibration | the competence gate and the timing gate, then a smoke of the main path, which must pass its engineering gate |
| 3 | main runs | the stop rule; a status file records what finished |
| 4 | analysis | if planned runs are missing, the one resubmission is mandatory and is made before any reading exists |
