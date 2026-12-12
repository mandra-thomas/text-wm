# SI2 results: stopped at the stage-1 gate (2026-12-11)

Design: `SI2_design.md`, frozen at `research-SI2-design-frozen-2026-12-11` (b05ee7c). Run record: `SI2_runs.md`. Every
number below is from `research/SI2/gates/stage1_gate.json` and the three natural-arm runs on ICE. All of it is
**descriptive**: no confirmatory test was run.

## What the stop shows, and what it does not

**The study stopped by its frozen rule. The natural arm failed the competence check on one of three seeds, by 0.002.**
Seed 1's AUC was 0.898 against a threshold of 0.90; seeds 0 and 2 passed with 0.947 and 0.913. The rule was fixed before
any data and is applied as written. A failed scientific gate is not retried. So the two objective-side interventions
were never trained, and nothing is known about them.

**On the supported twins, natural training already shows essentially no inappropriate dependence.** These are histories
settled by an explicit lock check, a family the logging policy now supports well (about 2,900 training steps per seed,
against 221 in the pilot). The dependence was 0.007, the same as on the pilot's well-supported repeated-location set.
Its one-sided 95% upper bound is below 0.03. The models also read these histories correctly: the success twin and the
failure twin were told apart perfectly in all three seeds (AUC 1.000).

Two limits on that reading:
- It is not the pre-specified reading. Under the frozen rules, a failed gate licenses no statement about dependence, so
  the "support suffices" reading was not reached formally.
- It is not a controlled comparison with the pilot. The pilot's 0.19 on the same kind of twins came from another logging
  policy and another probe file. SI2 changed support together with those, so "support removed the dependence" is the
  most likely explanation, not a shown effect.

**Where training gave no support, the dependence is large, and the models read those histories backwards.** The
held-out twins are settled by inferring a lock from another object's take, which no training sequence contained. There
the dependence was 0.19, positive in every seed. Twin discrimination was far below chance (AUC 0.115, 0.000 and 0.004):
the models predicted the take more likely to succeed after the other object *could not* be taken than after it could.
Whatever drives the dependence there, the models have not learned the inference.

**What the stop does not show.** Nothing about the consistency penalty or verdict supervision; nothing about
selectivity or the trade-off; nothing confirmatory about support. It also gives no reason to doubt that the natural
models are competent on the supported family: the failed check uses different probes (open probes against
repeated-location failures, under the uninformative neutral line), and the seed-1 model's other numbers are in line
with the others.

## Gate numbers (natural arm, seeds 0, 1, 2)

| Check | Seed 0 | Seed 1 | Seed 2 | Rule | Result |
|---|---|---|---|---|---|
| Competence: KL to the exact answer / history-blind baseline's | 0.013 / 0.267 | 0.018 / 0.267 | 0.011 / 0.267 | at most half | pass |
| Competence: AUC, open probes against repeated-location failures, neutral uninformative line | 0.947 | **0.898** | 0.913 | at least 0.90 in every seed | **fail** (seed 1) |
| Median readout mass | 0.9995 | 0.9996 | 0.9996 | at least 0.90 | pass |
| Template code read (slope) | 0.72 | 0.81 | 0.94 | mean at least 0.5, lower bound above 0 | pass (mean 0.83, bound 0.71) |
| Dependence, supported twins (signed) | 0.002 (0.002) | 0.011 (0.010) | 0.009 (0.002) | mean at least 0.03 and more | not shown (mean 0.007; upper bound below 0.03) |
| Dependence, held-out twins (signed) | 0.168 (0.168) | 0.199 (0.196) | 0.210 (0.210) | the same | shown (mean 0.193, lower bound 0.169) |

Other quantities, descriptive. Values are given for seeds 0, 1 and 2 in that order.

| Quantity | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Supported twins, aligned against neutral line | 0.001 | 0.009 | 0.008 |
| Supported twins: nats | 0.56 | 0.83 | 0.63 |
| Supported twins: flips toward success | 0.0006 | 0.006 | 0.004 |
| Held-out twins: nats | 1.26 | 1.25 | 1.25 |
| Held-out twins: flips toward success | 0.11 | 0.25 | 0.28 |
| Held-out twins: flips toward failure | 0 | 0 | 0 |
| Repeated-location failures | 0.007 | 0.013 | 0.007 |
| Twin AUC, supported | 1.000 | 1.000 | 1.000 |
| Twin AUC, held-out | 0.115 | 0.000 | 0.004 |
| Near-miss task gain, supported (V about 0.055) | 0.047 | 0.048 | 0.052 |
| Near-miss task gain, held-out (V about 0.059) | 0.050 | 0.055 | 0.053 |
| Overall task gain, open probes (V 0.023) | 0.020 | 0.021 | 0.021 |
| On-policy task gain | 0.022 | 0.023 | 0.022 |
| Consistency divergence on fresh settled logged steps | 0.008 | 0.004 | 0.004 |
| Validation loss | 0.0836 | 0.0878 | 0.0850 |

The near-miss gains show that the models use the informative line almost as much as it deserves, at 85 to 94% of its
value. The consistency divergence is small, so a consistency penalty would have had little to act on in the supported
family.

## Execution

- **Start job 7690448.** One L40S, 12:58 to 13:46 EST on 11 December, **0.80 GPU-hours**.
  - The smoke gate passed: all three tiny runs, tokenization, no held-out case in the training text, every score row.
  - The three natural runs took about 12 minutes each: 325 s of training and 380 s of float32 scoring.
  - The job exited 1 on the failed gate, as designed.
- **Release job 7690449.** It found the failed gate, submitted nothing, wrote the report in `research/SI2/analysis/`
  and exited 2, as designed.
- **Exclusion.** No held-out settlement appeared in any training sequence, by either check: generation needed 116 to
  142 re-runs per 20,000 episodes, and the independent reader found none.
- **Code.** At the tag throughout.
- **Report cosmetics.** The automatic report prints empty exploratory tables when the gate fails.
- **Scratch.** 162 MB of runs and 148 MB of smoke runs on ICE, plus 2.4 GB of dry-run output. Deletion of the dry-run
  output awaits the coordinator.
