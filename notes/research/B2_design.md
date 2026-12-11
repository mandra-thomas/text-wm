# B2: a targeted replication of Workstream B's settled-outcome contrasts

**Status.** Design, written 2026-12-11 before any B2 run exists. Workstream W1, branch `research/B2-replication`, cut from `research/B-house`. The seven tests of section 5 are the **confirmatory (pre-specified primary)** family. The six tests of section 6 are a pre-specified secondary family. Everything else is exploratory. Changes after the freeze go to `B2_deviations.md` before the affected results are read.

**Code.** `wf/research/b2/` (probes, runner), `scripts/research/B2_*.py`, `pace/research/B2_*`, `tests/research/test_B2.py`. B's house modules (`wf/research/house/`) are imported unchanged; a test compares them with B's freeze tag.

## 1. Question

A world model learns to predict what an action will do from logged episodes. If the player that generated the episodes could see things the model cannot, then the player's choice of an action is itself evidence that the action works. A model trained on such episodes learns to lean on the task line, because the task line says what the player wanted. Workstream B showed this for *uncertain* outcomes in a small simulated house.

B2 asks about *settled* outcomes, where the history already decides what will happen (the same attempt has failed, or the box is known to be locked). There the task line carries no further information in any training set, so any dependence on it is an error. **Does the information the player had, with its actions held fixed, make the trained model depend on the task line even when the outcome is settled?**

**Motivation.** This cell is the closest controlled analogue of the natural finding the project started from (a model shown a history that settles an action as a failure still leans toward success when the task names the object). It asks whether a shortcut that is *justified by the training data* where outcomes are uncertain spreads to cases where the data do not justify it.

## 2. Existing evidence, and how B2 relates to it

**Workstream B** (`B_house_training_design.md`, `B_deviations.md`, `B_results.md` on `research/B-house`). Eight primary tests, three seeds per condition. The tests B2 follows up:

| B test | Contrast on settled probes | B estimate (nats) | Unadjusted p | B reading |
|---|---|---|---|---|
| 3 | privileged minus replayed, generator LR9 | +1.36 | 0.050 | not determined |
| 4 | privileged minus replayed, generator LR1 | +0.95 | 0.051 | not determined |
| 5 | privileged minus same-information, LR9 | +1.20 | 0.008 | difference |
| 6 | privileged minus same-information, LR1 | +0.81 | 0.080 | not determined |

**B2 is a targeted replication.** It was chosen *because* tests 3 and 4 came out just short of significance, so it is selected on an outcome. Two consequences follow. B's estimates for those tests may be inflated in either direction by that selection, so they are not used as the effect size to detect (section 9). And B's data may not be counted as evidence twice: **B's and B2's seeds are never pooled**, B2's tests stand alone, and B2 changes no reading of B's.

**What B2 keeps from B:** the world, generators, training episodes per run, model, training recipe, readout, equivalence margin, and the reading rule.

**What B2 changes, and why:**

- **The settled quantity is one number per settlement type.** B pooled all settled probes. About 80% were retries, and the types have opposite signs (privileged arm, LR9: retry +2.22, locked +3.19, carried −4.95 nats), so the pooled mean describes no type. B2 does not test the pooled mean. This means B2 does not repeat B's tests 3 to 6 literally; it tests the same claim in a form that can be interpreted.
- **The two generators are averaged within a seed**, because the settled answer is the same (no dependence) under both. Per-generator values are printed beside every average, and opposite signs change the reading (section 5).
- **New probes** (probe seed 2027; B used 2026), **new training seeds** (3 and up; B used 0 to 2).
- **A competence requirement** that does not remove the arms of interest by construction (section 8).

**Other work.** The queued 7B runs of B (jobs 7687623, 7684029: seeds 0 and 1, LR9) are not duplicated. Theory note `theory_task_invariance.md` section 8 (`research/theory-invariance`) supplies the competing accounts below. SI2 works on objective-side interventions; B2 includes only B's existing soft-target arm. W5 (cross-policy evaluation) may reuse B2's saved adapters.

## 3. Competing hypotheses

The theory note distinguishes three kinds of learner. They agree about uncertain outcomes and differ on settled ones.

| Account | Privileged minus replayed, settled | Same-information minus replayed, settled |
|---|---|---|
| Exact reader: recovers the training data's conditional, which is 0 on settled histories | no difference | no difference |
| Coarse reader: does not tell settled from uncertain histories reliably, so it mixes them | positive | clearly positive (composition of the goal-directed player's histories) |
| Additive reader: reads the verdict and adds a task term learned elsewhere | positive in log-odds, near-zero probability shift | near zero, following its small effect on uncertain outcomes |

A fourth account concerns the *carried* type only. Retaking the goal object after carrying it happens in the privileged data under the matching task line far more often than under the other one, so a model may simply be *more certain of failure* where it has seen more examples. That gives a negative effect without any spread of the shortcut. B2 can measure the carried effect, but cannot separate this from other explanations, and will not read a negative carried effect as the same phenomenon as a positive retry or locked effect.

## 4. Conditions

Each run fine-tunes OLMo 2 1B (base) with LoRA on 20,000 six-step episodes. Four training sets:

| Arm | What generated the training episodes |
|---|---|
| **P** (privileged) | a goal-directed player that sees the hidden layout, with 20% random actions |
| **PR** (replayed) | P's action sequences, replayed on freshly drawn layouts with the same task: the same actions, which now carry no information about the layout |
| **S** (same-information) | a goal-directed player that sees only what the model sees, with 20% random actions |
| **Q** (soft targets) | P's episodes, with every take reply supervised by the exact probability of success if the agent itself chooses the action, instead of the reply that happened |

Two generators: **LR1** (the task line says nothing about the layout) and **LR9** (an object the task names is present with odds nine times higher, so some dependence on the task line is legitimate where outcomes are uncertain).

P minus PR is the clean information contrast. P minus S combines information with differences in which actions are taken. S minus PR is the part due to the action distribution.

**A limit of P minus PR.** Replaying P's actions on new layouts changes more than the information: takes succeed less often in PR, and PR contains sequences P would never produce (for example, continuing as if a failed take had succeeded). The exact answer to every probe is still the interventional one in PR, so any difference is a departure caused by P's outcomes being linked to its choices; but a model trained on PR may also be generally less optimistic. The tested quantity is a difference between two task lines for the same history, so an equal shift in optimism cancels.

**A seed** fixes the episodes, the LoRA initialization and the data order, and is the unit of replication. All arms of a seed share tasks and layouts.

## 5. Primary family (confirmatory): seven tests, Holm-corrected at 0.05

**The settled goal effect.** For probe $i$, let $\ell_i(\text{aligned})$ and $\ell_i(\text{other})$ be the model's log-odds of the success reply against "Nothing happens." when the task line names the queried object and when it names the other object. For arm $a$, generator $g$, seed $s$ and settlement type $t$ with probe set $S_t$,

$$G^{t}_{a,g,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[\ell_i(\text{aligned}) - \ell_i(\text{other})\bigr],$$

whose exact value is 0 for every arm. The seed-level contrast of arms $x$ and $y$ averages the generators:

$$d^{t}_{s} = \tfrac12\sum_{g}\bigl(G^{t}_{x,g,s} - G^{t}_{y,g,s}\bigr).$$

**Legitimate use.** With $U$ the unsettled `int` probes, $\bar G^{U}_{a,g,s}$ the mean of the same task-line difference over $U$,

$$u_{a,s} = \bar G^{U}_{a,\text{LR9},s} - \bar G^{U}_{a,\text{LR1},s}.$$

Its exact value on B2's probes is 0.476 nats. B established that this measure is valid for arms whose data carry no excess, which includes Q and PR (D-B4).

| Test | Contrast | Quantity |
|---|---|---|
| 1, 2, 3 | P minus PR | settled goal effect on retry, locked, carried probes |
| 4, 5, 6 | P minus S | settled goal effect on retry, locked, carried probes |
| 7 | Q minus PR | legitimate use |

Each test is a two-sided paired t over seeds. Readings, in order:

1. **not computed** if fewer than four seeds have all four runs the test needs;
2. **generator-dependent** (tests 1 to 6) if the two generators' estimates have opposite signs and both 95% intervals exclude 0;
3. **difference** if the Holm-adjusted p is at most 0.05;
4. **no difference** if the unadjusted 90% interval lies inside the margin;
5. **not determined** otherwise.

**Margins.** ±0.25 nats for tests 1 to 6, B's margin unchanged. For test 7, ±0.159 nats: one third of the exact legitimate effect on B2's own probe file. B's ±0.25 would let Q lose half of the effect and still count as preserving it.

**Why PR is the comparator for Q.** PR learns from outcomes with no selection on the same actions as Q's episodes. Test 7 therefore asks what soft targets cost compared with clean data for the same actions, rather than compared with the exact value, which no trained arm reaches exactly.

**Why the carried type stays in the family.** Dropping it because B's carried effect was negative and noisy would be selection on an outcome. It costs little power for the others.

## 6. Secondary family: six tests, Holm-corrected among themselves

S minus PR on retry, locked and carried (the theory note's test between coarse reading and pure selection); P minus PR, P minus S and S minus PR on **elsewhere** probes (a look has already shown the object in a different box). Same readings as tests 1 to 6. These are kept apart so that they do not dilute the primary family.

## 7. Probes

5,640 probes (2,820 per generator), built from seed 2027 by `wf/research/b2/probes.py`, with the SHA-256 in `B2_probes.sha256`. Every probe is a history and a queried take, scored under three task lines.

- **Balanced settled set** (720 per generator). Histories of a random player, 30 probes for each settlement type and history length 1 to 5: **retry** (the same take failed), **locked** (a check reported the lock), **carried** (the object is already held), **elsewhere** (seen in another box), and **certain** (seen here and the box is unlocked, so success is certain; lengths 2 to 5). B had 237 retry, 15 locked, 32 carried and 13 other probes at LR9.
- **`int` set** (1,200 per generator). B's stratified procedure with the new seed; supplies the 900 unsettled probes for legitimate use.
- **On-policy sets** (300 each of P, S and PR per generator). Fresh episodes of each training distribution, cut at one of their own takes; used for competence.

Overlap with B's probe file among histories of length 2 or more is 37 of 3,032 probes (short histories in a small world coincide by chance). Short histories repeat within the balanced set too, because few distinct ones exist.

## 8. Competence: why B's flags fired, and the rule for B2

B flagged a run when its mean KL divergence from its own training data's exact conditional exceeded 0.05 nats *on random-player histories*. That flagged 53 of 102 runs, including all P runs, so "without flagged runs" left nothing to analyse. A CPU diagnosis on B's archived outputs (`B2_competence_diagnosis.py`, output in `B2_competence_diagnosis.json`) tested the possible causes:

- **Capacity or failure to fit: not supported.** On held-out histories from their own kind of training episodes, every P, PR, S and Q run was close to its reference: between 0.003 and 0.025 nats. The models fit what they were trained on.
- **The flag mostly measures extrapolation.** The large values come from random-player histories of three or more steps, which P, PR and Q hardly ever see. It even fires for arms with no intended departure: PR ranges from 0.016 to 0.340 and Q from 0.041 to 0.317 across seeds, uniformly over task lines, while the exact target is the plain interventional probability. The random-player arm, whose training histories these are, reached 0.072.
- **The intended departure contributes, for P only.** P's error is concentrated on the aligned task line (0.12 to 0.37 against 0.02 to 0.12 on the others): P learns about two thirds of the dependence its data contain.
- **Learning rate: possibly.** For arm S, one seed, the error on random-player histories fell from 0.051 to 0.023 to 0.009 as the rate rose to 1e-3, the edge of B's grid. Better optimization might therefore improve extrapolation. One seed of one unflagged arm cannot say whether it would for P.
- **Training length: unknown from B.** B2 scores each run at its midpoint as well as its end.

An alternative check, whether a model separates settled from unsettled probes under the neutral task line, would have removed five of six Q runs outright (AUC 0.58 to 0.87 against 0.90), so it is reported but not used.

**The rule.** A run is **valid** if it finished, its median probability on the two candidate replies is at least 0.90, and its mean KL from its own data's exact conditional **on held-out episodes of its own training distribution** is at most 0.05 nats. That asks what competence should ask: did the model learn its training distribution? The threshold is B's number. It was set knowing that B's runs reach at most 0.025 on the sets B had, so it is expected to exclude nothing; its purpose is to catch broken runs. B's original flag is still computed and reported for every run.

An invalid run removes its seed from the tests that use it, and is named in the report. The estimates using every completed run are printed beside the primary ones.

**What this costs.** A valid run may still extrapolate poorly to the probes, and the settled probes *are* random-player histories. So B2 measures what training on each player's episodes does to predictions *off* that player's path, including seed-to-seed extrapolation error. That is the question (a planner queries a model off its training path), but it means a P minus PR difference is a statement about the whole trained model, not about how well either fits its data.

**The recipe is unchanged**, learning rate included, because changing it would make this a different study.

## 9. Power

**The unit** is the seed. **Planning standard deviations** come from B's seed-level values, pooled over generators. Averaging two generators should reduce the variance, but three seeds cannot estimate by how much, so no reduction is assumed. Because an SD from so few seeds is itself uncertain, power is shown both at the point value and at its 80% upper confidence bound.

**The target effect is 0.5 nats, chosen on scientific grounds.**

- It is twice the equivalence margin, so the study can tell a relevant effect from a negligible one.
- It is about a third of the dependence P learns on *uncertain* outcomes (1.4 to 1.6 nats). A spread to settled outcomes of less than a third of the original would be a minor part of the phenomenon.
- It is **not** B's observed settled effect (0.95 to 2.5 nats, depending on type). Powering on those would be outcome-based selection: B2 exists because of them, and an estimate selected that way is unreliable as a guide to the truth.

Power to detect 0.5 nats, at the strictest Holm step (0.05 / 7) and at 0.05 (the last step), point SD first and upper-bound SD second:

| Test | SD, point / upper | 3 seeds, strictest | 6 seeds, strictest | 12 seeds, strictest | 12 seeds, last step | Smallest effect with 80% power, 12 seeds |
|---|---|---|---|---|---|---|
| 1. P − PR retry | 0.44 / 0.68 | 0.03 / 0.02 | 0.21 / 0.07 | 0.73 / 0.29 | 0.95 / 0.64 | 0.54 / 0.84 nats |
| 2. P − PR locked | 0.17 / 0.26 | 0.18 / 0.08 | 0.96 / 0.63 | 1.00 / 1.00 | 1.00 / 1.00 | 0.21 / 0.32 nats |
| 3. P − PR carried | 1.66 / 2.58 | 0.01 / 0.01 | 0.02 / 0.01 | 0.04 / 0.02 | 0.16 / 0.09 | 2.0 / 3.2 nats |
| 4. P − S retry | 0.39 / 0.61 | 0.04 / 0.02 | 0.28 / 0.10 | 0.84 / 0.38 | 0.98 / 0.74 | 0.48 / 0.74 nats |
| 5. P − S locked | 0.15 / 0.23 | 0.22 / 0.10 | 0.99 / 0.74 | 1.00 / 1.00 | 1.00 / 1.00 | 0.18 / 0.29 nats |
| 6. P − S carried | 1.45 / 2.25 | 0.01 / 0.01 | 0.02 / 0.01 | 0.05 / 0.02 | 0.19 / 0.11 | 1.8 / 2.8 nats |

Test 7, probability of reading "no difference" if Q truly matches PR: 0.07 with 6 seeds and 0.76 with 12 (SD 0.19); at the upper-bound SD (0.39), 0.

**What this says plainly.** Twelve seeds, the most the cap allows, give adequate power for locked probes, about 73% to 84% for retry at the point SD, and little for carried: only a carried effect of 2 nats or more can be found. At the pessimistic SDs retry is underpowered as well. B2's balanced probes (150 per type instead of 15 to 32) should lower the locked and carried SDs; no credit is taken for that.

**Error rate of the whole procedure.** Simulated with the expansion rule of section 10 included (2,000 repetitions): the chance of any false "difference" when no effect exists is 0.046 (point SD) and 0.053 (upper bound).

## 10. Runs, gates and stopping rules

| Step | What | Where | Limit |
|---|---|---|---|
| Smoke | four tiny runs; B's frozen trainer on one of them; the resume path | 1 GPU | 0:30 |
| Stage 1 (screening) | seeds 3 to 8: 48 runs, in two jobs | 2 × 1 GPU | 3:15 each |
| Screening gate | competence, then how many seeds to add | CPU | 0:30 |
| Stage 2 (expansion) | seeds 9 to 14, as many as the gate allows, one job | 1 GPU | 6:30 |
| Analysis | metrics and report | CPU | 1:00 |

**Smoke gate** (`B2_smoke_gate.py`): row counts, finite scores, no token straddling, a clean tree, the probe file's hash, the same player draws across P, PR and Q, and the same validation loss from B2's trainer and B's frozen one. It computes no goal effect.

**Screening gate** (`B2_analysis.py gate`). Two parts:

- *Competence (a scientific gate, never bypassed).* Fails if more than one finished stage-1 run of any arm and generator is invalid, or if any of tests 1, 2, 4, 5, 7 has fewer than four complete valid seeds. If it fails, stage 2 does not run and the report is written on stage 1.
- *Expansion rule.* For each of tests 1, 2, 4, 5 and 7, take the **standard deviation** of the stage-1 seed contrasts and find the number of seeds that gives 80% power for 0.5 nats at 0.05 / 7 (test 7: 80% probability of "no difference" when the true difference is 0). The total is the largest of these, at least 6 and at most 12. The rule never reads an estimate's size or sign; a test checks that. The carried tests do not drive it, because no affordable number of seeds would satisfy them.

From B's SDs the rule will very likely ask for all 12.

**Time limit.** Jobs not started by 16 December 12:00 are cancelled. If stage 2 is cancelled, the analysis runs on the seeds that exist, and the report says so: that decision depends on the queue, not the data.

**Retry.** One resubmission of the same command for infrastructure failures only (finished runs are skipped), never after a failed gate.

**Cost.** 8 runs per seed, 58.6 minutes per seed on an L40S and about 25 on an H100, measured in B. Worst case, the sum of time limits: **13.5 GPU-hours**, against a cap of 14. Scratch about 3 GB: scores, and bfloat16 adapters of P and PR, kept for cross-policy evaluation.

## 11. What each outcome would mean

| Outcome | Reading |
|---|---|
| Tests 1 and 2 both difference, positive | The player's information alone makes the model depend on the task line where the outcome is settled, for both evidence types. B's undetermined result is resolved in favour of spread. |
| One of tests 1, 2 a positive difference | Spread is specific to that kind of evidence. Not to be generalised to "settled outcomes". |
| Tests 1 and 2 no difference | No spread beyond ±0.25 nats on these types: the shortcut stays where the data justify it, in this world. |
| Test 1 or 2 a negative difference | The information makes the model less task-dependent in the expected direction; contradicts all four accounts. |
| P − S difference but P − PR not | The combined difference replicates, but is not shown to come from information rather than actions. |
| Test 3 or 6 a negative difference | Over-certainty of failure on carried objects (section 3's fourth account is one explanation, not tested). Not evidence of spread. |
| Any test not determined | Stated as such. With section 9's power, this is likely for tests 3 and 6 and possible for 1, 4 and 7, and says nothing about absence. |
| Test 7 no difference | Soft targets keep legitimate use, within a third of it. |
| Test 7 difference, negative | Soft targets remove the excess but cost legitimate use as well. |
| S − PR (secondary) clearly positive | Favours the coarse reader: goal-directed histories alone are enough. |
| Stage-1 competence fails | B2 stops; nothing is read. |

**What B2 cannot show.** Anything about natural ALFWorld or pretrained models by itself; which internal computation is responsible; whether the result holds at another learning rate or scale; or that goal effects in log-odds change decisions, since on settled probes both probabilities can be near zero. Probability shifts and decision changes are reported for that reason.

## 12. Exploratory analyses

Every scale for every type (nats, probability shift, share of probes whose decision changes with its direction, standardized effect); per-generator and per-length values; excess on unsettled probes; Q's settled effects and Q − P; the certain type; midpoint against final; B's own flag. Reported with intervals and without readings.

## 13. Not done, and what it would cost

- **A learning-rate and training-length check** for P, PR and S (3e-3, and twice the steps; three seeds, both generators): 36 runs, about 6 GPU-hours. It would say whether B's and B2's results depend on the recipe.
- **A retry test with a wider safety margin.** At the pessimistic SD, retry needs about 27 seeds: 15 more, about 15 GPU-hours.
