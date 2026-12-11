# Addendum to Workstream B's results: two findings that qualify how they may be read

**Status: post hoc.** Written 2026-12-11, after B's results ([B_results.md](B_results.md)) had been read, while designing B2. Nothing here was pre-specified, no test is added, and `B_results.md` is not changed. Numbers come from B's archived runs on OLMo 2 1B base (three seeds) through `scripts/research/B2_review_checks.py`, `B2_b_addendum_checks.py` and `B2_exposure.py`, with outputs in `B2_review_checks.json`, `B_addendum_checks_2026-12-11.json` and `B_exposure_seeds012.json`; a few are from B's own analysis files (`B_metrics.json`, `B_postprocess.json` in the archive). The first finding was raised by B2's methodological reviewer and then checked independently.

**In short.** B's two main results, the excess on *uncertain* outcomes (primary tests 1 and 2), stand. B's results on *settled* outcomes keep their numbers and readings, but mean less than the word "settled" suggests.

## Finding 1. Some "settled" histories are not settled for the models, and some runs did not learn the dynamics

A probe is settled when the history already decides that a take will fail. If a model has not learned to use that evidence, the outcome is still uncertain for it, and a task-line effect there may just be the known effect on uncertain outcomes.

**Lock reports are barely used.** The table gives predicted success under the neutral task line, as the range over three seeds. "Untouched" is a take from a box the history never mentions (exact value about 0.075). The exact value for locked and retry is 0.

| Generator | Arm | Untouched box | Box reported locked | Retry of a failed take |
|---|---|---|---|---|
| LR1 | random player | 0.064 to 0.068 | 0.047 to 0.061 | 0.0003 or less |
| LR1 | P, privileged | 0.065 to 0.097 | 0.037 to 0.070 | 0.005 to 0.041 |
| LR1 | PR, replayed | 0.051 to 0.076 | 0.045 to 0.066 | 0.026 to 0.031 |
| LR1 | S, same-information | 0.056 to 0.071 | 0.035 to 0.044 | 0.004 to 0.017 |
| LR1 | Q, soft targets | 0.051 to 0.057 | 0.051 to 0.059 | 0.040 to 0.052 |
| LR9 | random player | 0.068 to 0.071 | 0.015 to 0.057 | 0.0005 or less |
| LR9 | P, privileged | 0.063 to 0.110 | 0.034 to 0.066 | 0.015 to 0.047 |
| LR9 | PR, replayed | 0.069 to 0.081 | 0.061 to 0.070 | 0.006 to 0.047 |
| LR9 | S, same-information | 0.074 to 0.084 | 0.026 to 0.044 | 0.006 to 0.013 |
| LR9 | Q, soft targets | 0.054 to 0.075 | 0.061 to 0.071 | 0.052 to 0.083 |

Retries are read well by the random-player arm, partly by P, PR and S, and hardly at all by Q. The locked rows rest on 28 (LR1) and 15 (LR9) probes.

**Four PR and Q runs missed something more basic.** After a look has shown the object in the queried box, the exact probability of success is 0.80. PR seed 0 (0.15 at LR1, 0.11 at LR9) and Q seeds 1 and 2 at LR1 (0.13, 0.17) predict far less. All other P, PR, S and Q runs give 0.41 to 0.87.

## Finding 2. The arms saw very different numbers of failed retries

Section 2 of `B_results.md` calls P − PR "the clean contrast for the information structure: same actions, different information". The actions are the same, but their outcomes are not, so the training sets differ in how often the model saw a settled attempt fail. Retries of a failed take per 20,000 training episodes (regenerated; mean of B's seeds 0 to 2), by whether the task line names the object:

| Generator | P: named / other | PR: named / other | S: named / other |
|---|---|---|---|
| LR1 | 57 / 79 | 275 / 79 | 81 / 84 |
| LR9 | 31 / 78 | 388 / 79 | 83 / 77 |

A model that is surer of failure where it has seen more failures would lean toward success on named-object retries after training on P, and the other way after PR. **This exposure account predicts a positive P − PR, and, more weakly, a positive P − S, on retries, with no spread of the shortcut.** It also predicts the negative effect B found on carried objects, which P's episodes show failing far more often under the naming task line. The imbalance is itself a consequence of the player's information (an informed player rarely fails), so it is a possible route for the effect rather than an accident. Two facts limit it: PR's own retry effect is near 0 in B (−0.10 to +0.19 nats) despite its large imbalance, and the account predicts little for locked boxes, where takes are rare in every arm (6 to 31 per line).

## Are the two excess results on unsettled probes affected? No

Primary tests 1 and 2 found that training on P rather than PR adds 1.4 to 1.6 nats of unjustified task dependence where the outcome is uncertain. If failed retries in PR's data were the cause, the excess should depend on failed takes in the probe's history, and PR should show a negative excess. The first does not hold, and the second hardly does (95% intervals on three seeds):

| Unsettled probes whose history contains | LR1: P − PR (nats) | LR9: P − PR (nats) | PR alone, all six runs |
|---|---|---|---|
| nothing (empty history) | +4.57 (4.24 to 4.90) | +4.80 (4.63 to 4.97) | −0.32 to +0.03 |
| steps, but no failed take | +1.28 (0.62 to 1.94) | +0.91 (0.40 to 1.42) | −0.05 to +0.10 |
| a failed take of the other object only | +1.28 (0.90 to 1.66) | +0.90 (0.71 to 1.08) | −0.17 to +0.27 |
| a failed take of the queried object, elsewhere | +1.05 (0.40 to 1.71) | +1.27 (0.61 to 1.94) | −0.29 to +0.22 |

The excess is present with no failed take in sight, and with an empty history it is close to the value computed exactly from P's data (4.57 nats). PR is slightly negative there at LR9 in all three seeds (−0.14 to −0.32), small against 4.8. Over all unsettled probes it comes from P (+1.3 to +1.7) while PR stays near 0 (−0.17 to +0.11). It also appears against S (P − S: +1.43 and +1.37). And it does not rest on the PR run that failed to learn: without seed 0, the differences are +1.71 and +1.66 (LR1), +1.58 and +1.27 (LR9).

## Which of B's statements are qualified

| Statement in `B_results.md` | What changes |
|---|---|
| Section 2: P − PR is "the clean contrast for the information structure: same actions, different information" | Holds for unsettled probes. For settled probes, exposure to failed retries is a rival explanation. |
| Tests 3 and 4 (P − PR, settled): not determined | Unchanged. But a difference would not by itself have shown that the information structure causes it. |
| Test 5 (P − S, settled, LR9): difference | The difference stands. It should not be described as the shortcut spreading to cases the model knows are settled: exposure and unread evidence are both possible. |
| Test 8 (C − P, held-out locked type): not determined | Unchanged. But the test assumes the models know that a lock settles the take, and they mostly do not, so it may not have been able to show whether a principle transfers. (Arm C itself was not checked.) |
| Section 4: flagged PR and Q runs look like "seed-dependent extrapolation … rather than a training failure" | Qualified. Four of those runs failed to learn a basic rule. Their good fit on their own kind of episodes is weak evidence, because success is so rare there that a constant guess scores nearly as well. |
| Sections 6.2 and 9: effects on locked probes (+2.35, +3.19) and the pooled settled means | The numbers stand. The locked ones describe models that had not taken in the lock. |
| Sections 6.4 and 9: soft targets bring the settled effect to about 0 | Qualified. Q hardly reads the verdict on retries, so its small effect there is not evidence that it handles settled outcomes correctly. |
| Section 8, predictions 1, 3 and 7, on settled probes | The verdicts rest partly on probes whose evidence the models do not use. They should not be read as separating kinds of learner. |

**Not affected:** tests 1 and 2, as above; the dose curves and the fraction of the excess learned, on unsettled probes; test 7; and Q's removal of the excess on *unsettled* probes, which also holds in its LR9 seed 1 run, where Q had learned the dynamics (excess −0.21 nats).

**Not checked:** the Instruct runs, arms R, T, C, P5 and the mixtures, and the transfer probe sets.

B2 ([B2_design.md](B2_design.md)) is built to separate these explanations.
