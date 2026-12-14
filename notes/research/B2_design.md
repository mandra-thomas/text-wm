# B2: a targeted replication of Workstream B's settled-outcome contrasts

**Status.** Design, written and revised after two independent reviews on 2026-12-11, before any B2 run exists (section 14). Workstream W1, branch `research/B2-replication`, cut from `research/B-house`. The seven tests of section 5 are the **confirmatory (pre-specified primary)** family. The six tests of section 6 are a pre-specified secondary family. Everything else is exploratory. Changes after the freeze go to `B2_deviations.md` before the affected results are read.

**Code.** `wf/research/b2/` (probes, runner), `scripts/research/B2_*.py`, `pace/research/B2_*`, `tests/research/test_B2.py`. B's house modules (`wf/research/house/`) are imported unchanged; a test compares them with B's freeze tag.

## 1. Question

A world model learns to predict what an action will do from logged episodes. If the player that generated the episodes could see things the model cannot, then the player's choice of an action is itself evidence that the action works. A model trained on such episodes learns to lean on the task line, because the task line says what the player wanted. Workstream B showed this for *uncertain* outcomes in a small simulated house.

B2 asks about *settled* outcomes, where the history already decides what will happen (the same attempt has failed, or the box is known to be locked). There the task line carries no further information in any training set, so any dependence on it is an error. **Does training on a better-informed player's episodes make the model depend on the task line even when the outcome is settled?**

**Motivation.** This cell is the closest controlled analogue of the natural finding the project started from (a model shown a history that settles an action as a failure still leans toward success when the task names the object). It asks whether a shortcut that is *justified by the training data* where outcomes are uncertain spreads to cases where the data do not justify it.

## 2. Existing evidence, and how B2 relates to it

**Workstream B** (`B_house_training_design.md`, `B_deviations.md`, `B_results.md` on `research/B-house`). Eight primary tests, three seeds per condition. The tests B2 follows up:

| B test | Contrast on settled probes | B estimate (nats) | Unadjusted p | B reading |
|---|---|---|---|---|
| 3 | privileged minus replayed, generator LR9 | +1.36 | 0.050 | not determined |
| 4 | privileged minus replayed, generator LR1 | +0.95 | 0.051 | not determined |
| 5 | privileged minus same-information, LR9 | +1.20 | 0.008 | difference |
| 6 | privileged minus same-information, LR1 | +0.81 | 0.080 | not determined |

**B2 is a targeted replication, and it is selected on outcomes twice over.** It exists *because* tests 3 and 4 came out just short of significance. And its own quantities (one per settlement type, averaged over the two generators) were chosen *after* seeing B's results by type. Computed on B's three seeds, those exact quantities were already large:

| B2 test | B, three seeds (nats) | Unadjusted p in B |
|---|---|---|
| 1. P − PR, retry | +1.77 | 0.006 |
| 2. P − PR, locked | +2.51 | 0.0007 |
| 3. P − PR, carried | −4.55 | 0.035 |
| 4. P − S, retry | +1.60 | 0.010 |
| 5. P − S, locked | +2.38 | 0.0001 |
| 6. P − S, carried | −4.61 | 0.027 |
| 7. Q − PR, legitimate use | −0.15 | not tested |
| S − PR: retry, locked, carried | +0.17, +0.14, +0.06 | not tested |

(The arms are defined in section 4.) B's pooled tests fell short mainly because they averaged types of opposite sign. Three consequences follow. These values are probably too large, so they are not used as the effect size to detect (section 9). **B's and B2's seeds are never pooled**: what protects B2's error rate is that its seeds and probes are new. And since the *direction* of tests 1 to 6 is hardly in doubt, the open question is what a difference means, which sections 3 and 11 therefore fix in advance. B2 changes no reading of B's.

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

A fourth account, **exposure**, needs no spread at all: a model is more certain of failure where it has seen more failures of that kind. The four training sets differ a great deal in this. Settled takes per 20,000 training episodes, mean of B2's seeds 3 to 8 (`B2_exposure.py`), by whether the episode's task line names the taken object (aligned) or the other one:

| Type, generator | P: aligned / other | PR: aligned / other | S: aligned / other |
|---|---|---|---|
| retry, LR1 | 52 / 74 | 274 / 74 | 86 / 78 |
| retry, LR9 | 28 / 77 | 396 / 77 | 90 / 70 |
| carried, LR1 | 1306 / 34 | 137 / 30 | 258 / 36 |
| carried, LR9 | 2276 / 34 | 384 / 36 | 473 / 33 |
| locked, LR1 | 11 / 14 | 31 / 15 | 14 / 16 |
| locked, LR9 | 7 / 15 | 31 / 18 | 12 / 15 |

PR sees 5 to 14 times as many failed retries of the goal object as P, and P sees many more retakes of a carried goal object than PR. Exposure alone therefore predicts P minus PR positive for retries and negative for carried, **which is B's pattern**. P minus S is not free of it either: S's retries are roughly balanced, but P's are not (at LR9, 28 against 77), and that alone would tilt P toward success when the task names the object. The imbalance is a consequence of P's information (an informed player rarely fails), so it is a possible *route* from information to the effect: few examples of failure, rather than a learned link between being chosen and succeeding. The control arm PRm (section 4) tests it. Locked takes are rare everywhere and only mildly unbalanced, so exposure predicts little there, but for the same reason models may never learn what a lock means (section 7). A negative carried effect is not read as spread.

## 4. Conditions

Each run fine-tunes OLMo 2 1B (base) with LoRA on 20,000 six-step episodes. Four training sets:

| Arm | What generated the training episodes |
|---|---|
| **P** (privileged) | a goal-directed player that sees the hidden layout, with 20% random actions |
| **PR** (replayed) | P's action sequences, replayed on freshly drawn layouts with the same task: the same actions, which now carry no information about the layout |
| **S** (same-information) | a goal-directed player that sees only what the model sees, with 20% random actions |
| **Q** (soft targets) | P's episodes, with every take reply supervised by the exact probability of success if the agent itself chooses the action, instead of the reply that happened |

And a control, for stage-1 seeds only:

| Arm | What generated the training episodes |
|---|---|
| **PRm** (replayed, matched) | PR, with a few episodes replaced so that failed retries of the goal object are as rare as in P |

**How PRm is matched, and why this way.** A replayed episode can contain a failed goal retry only if its action sequence takes the goal object from the same box twice. PRm keeps a random share of PR's episodes with such a repeat (the share is P's count of these retries divided by PR's, in the same seed) and replaces the others by replays of other P action sequences with the same task and no repeat. All remaining episodes are PR's own. Episodes are chosen by their *task and actions*, never by what happened on replay (only the keep share, a single number per dataset, uses the realised counts), and are replayed on fresh layouts; so the exact answer to every probe stays the interventional one, as in PR. Dropping episodes by outcome would have been simpler, but would have built a small selection effect into the control.

**What the matching changes** (means over the six seeds, per 20,000 episodes; `B2_exposure.json`):

| | LR1: PR | LR1: PRm | LR1: P | LR9: PR | LR9: PRm | LR9: P |
|---|---|---|---|---|---|---|
| failed retries of the goal object | 274 | **53** | **52** | 396 | **28** | **28** |
| failed retries of the other object | 74 | 75 | 74 | 77 | 78 | 77 |
| takes of the goal object | 9342 | 8958 | 9342 | 13468 | 12912 | 13468 |
| share of those that succeed | 0.063 | 0.065 | 0.574 | 0.117 | 0.121 | 0.712 |
| retakes of a carried goal object | 137 | 114 | 1306 | 384 | 314 | 2276 |
| looks | 96624 | 96973 | 96624 | 92545 | 93034 | 92545 |

It replaces 1.2% of episodes at LR1 and 2.1% at LR9. PRm matches P's count within 8 retries in every seed. It takes the goal object about 4% less often, and retakes a carried one about 17% less often; tasks, the other object, checks and success rates hardly move. The large gap that remains, how often goal takes *succeed* (0.06 against 0.57), is not a nuisance: it is what linking actions to layouts means.

Two generators: **LR1** (the task line says nothing about the layout) and **LR9** (an object the task names is present with odds nine times higher, so some dependence on the task line is legitimate where outcomes are uncertain).

P minus PR is the contrast closest to pure information: the same action sequences, linked to the layout in P and unlinked in PR. P minus S combines information with differences in which actions are taken. S minus PR is the part due to the action distribution.

**What P minus PR does not hold fixed.** Replaying P's actions on new layouts changes their *outcomes*, and so the histories. Takes succeed less often in PR; PR contains many failed and repeated takes of the goal (the exposure table above); and it contains sequences P would never produce, such as continuing as if a failed take had succeeded. The exact answer to every probe is the interventional one in PR. The readings below therefore say "training on P's episodes rather than on the replayed ones", never "the information alone".

**A seed** fixes the episodes, the LoRA initialization and the data order, and is the unit of replication. The arms of a seed share tasks and layouts, except that PR draws fresh layouts by construction.

## 5. Primary family (confirmatory): seven tests, Holm-corrected at 0.05

**The settled goal effect.** For probe $i$, let $\ell_i(\text{aligned})$ and $\ell_i(\text{other})$ be the model's log-odds of the success reply against "Nothing happens." when the task line names the queried object and when it names the other object. For arm $a$, generator $g$, seed $s$ and settlement type $t$ with probe set $S_t$,

$$G^{t}_{a,g,s} = \frac{1}{|S_t|}\sum_{i \in S_t}\bigl[\ell_i(\text{aligned}) - \ell_i(\text{other})\bigr],$$

whose exact value is 0 for every arm. The seed-level contrast of arms $x$ and $y$ averages the generators:

$$d^{t}_{s} = \tfrac12\sum_{g}\bigl(G^{t}_{x,g,s} - G^{t}_{y,g,s}\bigr).$$

**Legitimate use.** With $U$ the unsettled `int` probes, $\bar G^{U}_{a,g,s}$ the mean of the same task-line difference over $U$,

$$u_{a,s} = \bar G^{U}_{a,\text{LR9},s} - \bar G^{U}_{a,\text{LR1},s}.$$

Its exact value on B2's probes is 0.476 nats. B's note argues (D-B4; not tested) that this measure is clean for arms whose data carry no excess, which includes Q and PR.

| Test | Contrast | Quantity |
|---|---|---|
| 1, 2, 3 | P minus PR | settled goal effect on retry, locked, carried probes |
| 4, 5, 6 | P minus S | settled goal effect on retry, locked, carried probes |
| 7 | Q minus PR | legitimate use |

Each test is a two-sided paired t over seeds. Readings, in order:

1. **not computed** if fewer than four seeds have all four runs the test needs;
2. **generator-dependent** (tests 1 to 6) if the two generators' estimates have opposite signs and both 95% intervals exclude 0;
3. **difference** if the Holm-adjusted p is at most 0.05;
4. **no difference** if the unadjusted 90% interval lies inside the margin (marked "in the average only" if either generator's own estimate lies outside it);
5. **not determined** otherwise.

A difference whose 90% interval lies inside the margin is marked *negligible*. If the screening gate reports a competence failure, no test carries a reading; estimates are still printed.

**History length.** B's privileged arm showed a much larger effect on histories of 1 to 2 steps than on 3 to 5. The tests average lengths 1 to 5 equally. The two bands are printed for tests 1 to 6, and a result is stated without a length qualification only if both have the same sign.

**Margins.** ±0.25 nats for tests 1 to 6, B's margin unchanged. For test 7, ±0.159 nats: one third of the exact legitimate effect on B2's own probe file. B's ±0.25 would let Q lose half of the effect and still count as preserving it.

**Why PR is the comparator for Q.** PR learns from outcomes with no selection on the same actions as Q's episodes. Test 7 therefore asks what soft targets cost compared with clean data for the same actions, rather than compared with the exact value, which no trained arm reaches exactly.

**Why the carried type stays in the family.** Dropping it because B's carried effect was negative and noisy would be selection on an outcome. It costs little power for the others.

**Key control (pre-specified): is the retry difference due to the information structure?** On seeds 3 to 8, P − PRm is computed beside P − PR. A positive, non-negligible difference in **test 1** is **attributed to the information structure only if P − PRm agrees**, which means both:

- the 95% interval of P − PRm lies above 0; and
- P − PRm is at least **half** of P − PR on the same seeds.

Half is the point at which exposure explains the smaller part. *Attributed* has a limited sense: the difference is not explained by how many failed retries of the goal object each arm saw. The other differences of section 4 remain (chiefly how often takes succeed), and are themselves consequences of unlinking the actions from the layouts.

If P − PRm fails either half, or fewer than four seeds have it, P − PR is reported as **not attributed**. That is *not* evidence that retry exposure caused the difference: with six seeds the control can miss an effect that is there, and PRm differs from PR in other small ways. Evidence *for* exposure would be PRm − PR itself, which is printed as description and carries no reading.

For locked and carried probes P − PRm is printed but **uninformative**: PRm does not change how often lock reports or carried objects precede a take, so agreement would be nearly automatic. Tests 2 and 3 are never attributed. No correction for multiplicity is needed, because the control can only withhold a claim. With six seeds and B's SD for retry (0.44), P − PRm's interval excludes 0 with about 97% probability if the effect is half of B's 1.77 nats (about 47% at the pessimistic SD), and about 61% if it is 0.5 nats.

## 6. Secondary family: six tests, Holm-corrected among themselves

S minus PR on retry, locked and carried (the theory note's test between coarse reading and pure selection); P minus PR, P minus S and S minus PR on **elsewhere** probes (a look has already shown the object in a different box). Same readings as tests 1 to 6. These are kept apart so that they do not dilute the primary family.

## 7. Probes

6,240 probes (3,120 per generator), built from seed 2027 by `wf/research/b2/probes.py`, with the SHA-256 in `B2_probes.sha256`. Every probe is a history and a queried take, scored under three task lines.

- **Balanced settled set** (720 per generator). Histories of a random player, 30 probes for each settlement type and history length 1 to 5: **retry** (the same take failed), **locked** (a check reported the lock), **carried** (the object is already held), **elsewhere** (seen in another box), and **certain** (seen here and the box is unlocked, so success is certain; lengths 2 to 5). B had 237 retry, 15 locked, 32 carried and 13 other probes at LR9. Cells of length 1 hold only about a dozen distinct histories, so their 30 probes repeat.
- **Twins** (600 per generator). For every retry, locked, carried and elsewhere probe, the same history with only the settling step changed, so that the outcome is uncertain again (for retries and carried objects the step's action line changes too): the failed take is from another box; the check says "unlocked"; the successful take becomes a failed one from another box; the look does not show the object.
- **`int` set** (1,200 per generator). B's stratified procedure with the new seed; supplies the 900 unsettled probes for legitimate use and the sighting probes of section 8.
- **On-policy sets** (200 each of P, S and PR per generator). Fresh episodes of each training distribution, cut at one of their own takes.

**Why twins: a settled history may not be settled for the model.** Review 1 found, and a check confirmed (`B2_review_checks.json`), that B's models barely used a lock report. Under the neutral task line they gave a take from a box reported *locked* a success probability of 0.03 to 0.07 in the P, PR, S and Q arms, against 0.05 to 0.11 for a box the history never mentioned; the exact values are 0 and about 0.075. Q was little better with retries (0.04 to 0.08). A model that has not taken in the evidence still treats the outcome as uncertain, and the task-line effect it shows there is the *known* effect on uncertain outcomes, not spread. The twin measures this directly. With $\ell(\text{neutral})$ the log-odds under the neutral task line, the **registration** of type $t$ is

$$R^t = \operatorname{mean}_{i \in S_t}\bigl[\ell_{\text{twin}(i)}(\text{neutral}) - \ell_i(\text{neutral})\bigr].$$

An arm registers the evidence if the 95% interval of $R^t$ over seeds (averaged over generators) lies above $\ln 2$: the settling observation at least halves the odds of success. That is a lenient bar for evidence that makes success impossible, and neutral-line, so no goal effect enters it.

## 8. Competence: why B's flags fired, and the rule for B2

B flagged a run when its mean KL divergence from its own training data's exact conditional exceeded 0.05 nats *on random-player histories*. That flagged 53 of 102 runs, including all P runs, so "without flagged runs" left nothing to analyse. Two CPU diagnoses on B's archived outputs (`B2_competence_diagnosis.py`, `B2_review_checks.py`) give three separate causes:

1. **The intended departure, for P.** P's error sits on the aligned task line (0.12 to 0.37, against 0.02 to 0.12 on the others): P learns about two thirds of the dependence its data contain. On held-out episodes of its own kind P is close to its reference (0.003 to 0.013, where the best constant guess scores 0.4). P is competent; the flag punished it for being P.
2. **A real failure to learn the dynamics, in some PR and Q runs.** After a look has shown the object in the box, a take from it succeeds with probability 0.80. PR seed 0 (both generators) and Q seeds 1 and 2 (LR1) predict 0.11 to 0.17. Other seeds of the same arms predict 0.41 to 0.79, and every P, S and random-player run 0.51 or more. This is seed-dependent and is not explained by capacity, since the same model with the same data recipe succeeds at other seeds.
3. **Extrapolation, for the rest.** Error grows with history length and is much larger off an arm's own path than on it. It cannot be cleanly separated from cause 2 for PR and Q, because on their own episodes success is so rare that a constant guess scores about 0.03 and passes B's threshold.

**Learning rate and training length.** For arm S, one seed, error fell from 0.051 to 0.023 to 0.009 as the rate rose to 1e-3, the edge of B's grid, so better optimization might reduce causes 2 and 3. One seed of one unflagged arm cannot show it. B2 scores each run half-way and at the end. A test of the recipe is costed in section 13.

**The rule.**

- **A run is removed only if it cannot be read**: it did not finish, produced non-finite scores, or has a median probability below 0.90 on the two candidate replies.
- **A run has *learned the dynamics*** if its mean predicted success on sighting probes (unsettled `int` probes with exact neutral-line probability at least 0.7) is at least half the exact value. The criterion is the same for every arm, and uses the neutral task line, where every arm's correct answer is the same, so it cannot penalise an arm for what it was trained to do. **It removes no run from any primary test.** It enters as (a) a sensitivity estimate on seeds whose runs all pass, (b) a condition on what may be claimed (section 11), and (c) the screening gate (section 10).
- B's flag, the KL on own episodes with the share of a constant guess's error removed, and the settled-against-unsettled AUC are reported as description. The AUC under the neutral line would have removed all six Q runs, and P seed 0 and PR seed 0.

The half-way threshold was set knowing B's values, which fall into two groups (0.11 to 0.17, and 0.41 and above).

**Scope.** The probes are random-player histories, mostly off each arm's path. B2 measures what training on an arm's episodes does to predictions there, including seed-to-seed failures. That is what a planner would meet, but it makes every result a statement about the whole trained model. **The recipe is unchanged**, because changing it would make this a different study.

## 9. Power

**The unit** is the seed. **Planning standard deviations** come from B's seed-level values. Averaging two generators should reduce the variance, but three seeds cannot say by how much, so no reduction is assumed. An SD from three seeds is itself very uncertain, so power is shown at the point value and at its 80% upper confidence bound (2 degrees of freedom, which follows from assuming no gain from averaging). No credit is taken for the larger probe set.

**The target effect is 0.5 nats, chosen on scientific grounds.**

- It is twice the equivalence margin, so the study can tell a relevant effect from a negligible one.
- It is about a third of the dependence P learns on *uncertain* outcomes (1.4 to 1.6 nats). A spread to settled outcomes of less than a third of the original would be a minor part of the phenomenon.
- It is **not** B's observed effect (about 1.8 nats for retry, 2.5 for locked, −4.6 for carried). Powering on those would be outcome-based selection: B2 exists because of them, and an estimate selected that way is unreliable as a guide to the truth.

Power to detect 0.5 nats, at the strictest Holm step (0.05 / 7) and at the last (0.05). Each cell gives the point SD, then the upper bound:

| Test | SD | 6 seeds, strictest | 12 seeds, strictest | 12 seeds, last step | Smallest effect with 80% power, 12 seeds | Chance of "no difference" at 12 seeds if the effect is 0 |
|---|---|---|---|---|---|---|
| 1. P − PR retry | 0.44 / 0.93 | 0.21 / 0.04 | 0.73 / 0.13 | 0.95 / 0.40 | 0.54 / 1.14 | 0.14 / 0 |
| 2. P − PR locked | 0.17 / 0.36 | 0.96 / 0.34 | 1.00 / 0.91 | 1.00 / 0.99 | 0.21 / 0.44 | 1.00 / 0.47 |
| 3. P − PR carried | 1.66 / 3.51 | 0.02 / 0.01 | 0.04 / 0.01 | 0.16 / 0.07 | 2.0 / 4.3 | 0 / 0 |
| 4. P − S retry | 0.39 / 0.83 | 0.28 / 0.05 | 0.84 / 0.18 | 0.98 / 0.48 | 0.48 / 1.01 | 0.33 / 0 |
| 5. P − S locked | 0.15 / 0.32 | 0.99 / 0.44 | 1.00 / 0.97 | 1.00 / 1.00 | 0.18 / 0.39 | 1.00 / 0.65 |
| 6. P − S carried | 1.45 / 3.06 | 0.02 / 0.01 | 0.05 / 0.01 | 0.19 / 0.08 | 1.8 / 3.8 | 0 / 0 |
| 7. Q − PR legitimate use | 0.19 / 0.39 | | | | | 0.76 / 0 |

**What this says plainly.**

- Twelve seeds, the most the cap allows, give good power for locked probes, about 73% to 84% for retry if B's SDs are right, and little for carried unless the effect is as large as B's (in which case a negative difference is very likely).
- **"No difference" is close to unreachable for retry** (at most 1 chance in 7 for test 1, 1 in 3 for test 4) and unreachable for carried. If there is no spread, B2 will most likely say "not determined" for retry, not "no difference".
- Test 7 can reach "no difference" only if Q is close to PR. At B's estimate (−0.15, almost at the margin) it would almost never do so.

**Error rate.** Simulated over the seven tests at 12 seeds (2,000 repetitions): the chance of any false difference when no effect exists is about 0.05 (0.048 and 0.053 at the two SDs, standard error 0.005).

## 10. Runs, gates and stopping rules

| Step | What | Where | Limit |
|---|---|---|---|
| Smoke | five tiny runs; B's frozen trainer on one of them; two resume paths | 1 GPU | 0:30 |
| Stage 1 (screening) | seeds 3 to 8: 48 runs, then 12 PRm runs, in two jobs | 2 × 1 GPU | 4:10 each |
| Screening gate | competence and completeness | CPU | 0:30 |
| Stage 2 (expansion) | seeds 9 to 14, then any unfinished stage-1 run | 1 GPU | 6:35 |
| Analysis | metrics and report | CPU | 1:00 |

**Smoke gate** (`B2_smoke_gate.py`): row counts, finite scores, no token straddling, a clean tree, the probe file's hash, the same player draws across P, PR and Q, and the same training and validation loss (within 0.5%) from B2's trainer and B's frozen one. It computes no goal effect.

**No peeking.** The screening gate computes competence only (finite scores, reply probability, and predicted success on sighting probes under the neutral task line); a test makes it fail if it touches anything else. **No goal effect and no contrast, primary, secondary or control, is computed or read by anyone until stage 2 has ended or the gate has stopped the study**, and the scores on disk are not to be opened before then. The analysis job enforces this: it refuses to compute anything while more training is still possible, that is, unless all 96 main runs are finished, the gate reported a competence failure, or 16 December 12:00 has passed. If it refuses, it submits itself once more for 16 December 19:30. Someone who decides that no more training will follow may run it with `--final`. **Once a contrast has been computed, no training job is submitted or resubmitted.**

**Screening gate and expansion rule** (`B2_analysis.py gate`).

- **Competence failed** (a scientific gate, never bypassed): fewer than half of the usable stage-1 runs of P, PR or S learned the dynamics (section 8). Stage 2 is cancelled, the report prints estimates, and no test carries a reading. Q is left out, because its failure bears on test 7 only and must not stop the settled contrasts. In B, one PR seed in three failed, so PR may stop B2 by this rule with a probability of roughly 7 to 10%. That is accepted: a comparator that has mostly not learned the world makes the main contrast uninterpretable, and more seeds would not help.
- **Incomplete** (infrastructure): fewer than three stage-1 seeds have all eight runs. Stage 2 is cancelled. One resubmission is allowed, after which the gate runs again. Tests are then read under the four-seed minimum.
- **Pass:** expand by six seeds, to twelve. The number is fixed rather than computed from stage-1 variances. An earlier draft did that; it asked for all twelve about 90% of the time and stopped early mainly when the variance was underestimated by chance.

**Time limit.** Every GPU job has a Slurm deadline that removes it if it has not started by 16 December 12:00. If stage 2 is removed, the analysis runs on the seeds that exist. That depends on the queue, not the data.

**Retry.** Inside a job, a crashed run is retried once (it resumes) and then skipped; three failed runs stop the job. A job may be resubmitted once for an infrastructure failure, never after a competence failure. A resubmission must fit the cap, counting the hours actually used, and come before any contrast is computed. The procedure is in `B2_runs.md`.

**Cost.** 8 runs per seed, 58.6 minutes per seed on an L40S and about 25 on an H100, measured in B with nearly the same number of scored rows; 12 PRm runs of about 7 minutes. Worst case, the sum of time limits: **15.42 GPU-hours** (13.92 without PRm), against a cap of 17.5. The L40S margin is about 12%; a job that hits its limit loses only its last runs. Scratch about 3 GB: scores, and bfloat16 adapters of P and PR, kept for cross-policy evaluation.

## 11. What each outcome would mean

**When a difference may be called spread.** A positive difference in test 1, 2, 4 or 5 is called *spread of the shortcut to settled outcomes of that type* only if all of these hold (computed by `spread_claims`; they limit the wording and change no reading):

1. it is not negligible (section 5);
2. P's own settled effect is positive, with a 95% interval above 0, so that the difference does not come from a negative comparator;
3. the estimate in seeds whose runs learned the dynamics has a 95% interval above 0 (at least four such seeds);
4. **both arms register the settling evidence**: the 95% interval of each arm's registration lies above ln 2, that is, the settling observation at least halves the odds of success (section 7).

The report prints these per test, and then **one joint reading per type**, which is the one to quote: *spread* needs both comparators (tests 1 and 4, or 2 and 5). All four thresholds are fixed here. Meeting condition 4 shows that the evidence is *used*, not that the model treats the case as decided. If only condition 4 fails, the report says that the case is not settled for the model, so the difference may be the known effect on uncertain outcomes. *Spread* describes what the trained model does. Whether the player's *information structure* is the cause is a separate claim, decided by the key control (section 5).

| Outcome | Reading |
|---|---|
| Tests 1 and 4 both spread, key control agrees | Training on the better-informed player's episodes makes the model depend on the task line after a failed attempt, against both comparators, and the key control attributes the P − PR part to the information structure, in section 5's limited sense. B's open question is answered for retries. |
| Tests 1 and 4 both spread, key control does not agree | The model does depend on the task line there, but the difference is not attributed. Neither the information structure nor retry exposure is shown to be the cause. |
| Test 1 spread, test 4 not | Not called spread in the summary, whatever the key control says: the comparators disagree. |
| Test 4 spread, test 1 not | The combined difference replicates; it is not shown to come from how outcomes are linked to choices. |
| Tests 2, 5 positive but evidence not registered (expected from B) | The model does not use lock reports. Nothing is learned about settled outcomes of this type. |
| Tests 2, 5 spread | Spread for this type, as a description of the trained models. Not attributed: the key control is uninformative here. |
| Tests 1 and 2 disagree | Type-specific. Not to be generalised to "settled outcomes". |
| A no-difference reading in test 1, 2, 4 or 5 | No effect beyond ±0.25 nats on this type, in the average of the two worlds. |
| A negative difference in test 1, 2, 4 or 5 | Against all the accounts in section 3. |
| Tests 3, 6, negative | The model is more certain of failure on carried objects; exposure predicts it. Not evidence of spread. |
| Tests 3, 6, positive | Against B and against exposure. |
| Generator-dependent | The two worlds disagree; only the per-world values are reported. |
| Not determined | Stated as such. Section 9 says how likely this is; it says nothing about absence. |
| Not computed | Too few complete seeds. |
| Test 7, no difference | Soft targets keep about as much legitimate use as clean outcomes for the same actions do (within a third of the exact effect). Not that Q reaches the exact value. |
| Test 7, negative / positive | Soft targets cost legitimate use / Q depends on the task line more than PR does. |
| S − PR (secondary), positive difference | Favours the coarse reader. The theory note makes this prediction for LR1, so the LR1 value is printed beside the average. |

**The accounts of section 3** differ on the probability scale, so probability shifts are printed beside every claim. They are descriptive, and B's probability shifts on settled probes (up to 0.5) already count against the additive reader.

**What B2 cannot show.** Anything about natural ALFWorld or pretrained models by itself; which internal computation is responsible; whether the result holds at another learning rate or scale; or that soft targets remove the excess (no test is pre-specified for that).

**What a positive P − S (tests 4 and 5) may and may not be called.** P − S is confounded on retries too. At LR9, P's training episodes contain about 28 failed retries of the object the task names against about 77 of the other object, while S's contain 90 against 70 (LR1: 52 against 74, and 86 against 78). (An early count of 7 against 80 rested on two events in a smaller sample and was wrong.) P's own imbalance could make it surer of failure when the task names the *other* object, which looks like a positive effect, and no control arm in B2 removes it from P − S. So, if the conditions above hold:

- it *may* be called: the model trained on the better-informed player's episodes depends on the task line more than the one trained on the same-information player's, on probes of that type; and, with all four conditions, spread to settled outcomes of that type, as a description of the trained models;
- it *may not* be called: an effect of the player's information, of selection, or of the actions; the clean contrast; or support for test 1 against the exposure account. P − S is never attributed, whatever PRm shows.

## 12. Exploratory analyses

Every scale for every type (nats, probability shift, share of probes whose decision changes with its direction, standardized effect); per-generator and per-length values; twins; excess on unsettled probes; Q's settled effects and Q − P; the certain type; half-way against the end; B's own flag. Reported with intervals and without readings. One question to look at: whether Q's near-zero settled effect in B reflects soft targets or Q's not registering the verdict.

## 13. Not done, and what it would cost

- **A learning-rate and training-length check** for P, PR and S (3e-3, and twice the steps; three seeds, both generators): 36 runs, about 6 GPU-hours.
- **More seeds for retry.** At the pessimistic SD, 80% power for 0.5 nats needs about 48 seeds, 36 more, about 36 GPU-hours on an L40S; not sensible before the first item.

## 14. Reviews and what changed

Two independent reviews, both on 2026-12-11 on commit 835d393, before any run: `review_B2_method_2026-12-11.md` and `review_B2_implementation_2026-12-11.md`.

| Point | Response |
|---|---|
| Method F1: locked probes are not settled for the models | **Adopted**, after confirming it on B. Twins, the registration measure, and the conditions of section 11. The tests themselves are unchanged. |
| Method F2, Implementation M3: the competence rule cannot fail PR or Q | **Adopted**, after confirming it. Replaced by the sighting criterion; no run is removed for competence; section 8 rewritten. |
| Method M1: exposure | **Adopted**, and taken further at the coordinator's request: table in section 3 (own count), and the matched arm PRm as a key control. The reviewer's suggestion that P − S escapes the problem was found to be wrong and is corrected in section 3. |
| Method M2: selection disclosure | **Adopted.** Section 2. |
| Method M3: power statements | **Adopted.** 2 degrees of freedom, "no difference" column, corrected statements. |
| Method M4: history length | **Adopted** as bands printed for every test and a limit on generalising; not as extra tests. |
| Method M5: outcome table | **Adopted.** Section 11 rewritten; a competence failure now means no readings, in the code too. Probability scale is descriptive rather than a criterion. |
| Method M6, Implementation M1: infrastructure treated as scientific failure; one crash ends a job | **Adopted.** Separate "incomplete" status; in-place retry; stage 2 also finishes stage-1 seeds. |
| Method M7: expansion rule | **Adopted in part.** The number of seeds is fixed. The competence-gated expansion is kept, as the program requires screening first; the recipe check is costed in section 13 rather than replacing seeds 9 to 14. |
| Method minor 1 to 6, 8 to 10 | Adopted: wrong or overstated sentences corrected or removed. |
| Method minor 7: move P − S out of the primary family | **Not adopted.** It is one of the contrasts B2 was commissioned for. |
| Implementation M2: readings after a failed gate | Adopted, with a test. |
| Implementation M4, M5: duplicate submission; deadline | Adopted (job ids written as they are obtained; Slurm deadlines). |
| Implementation M6 | One of B's 7B jobs had failed; it has been resubmitted by the coordinator (7688327). |
| Implementation minor points | Adopted, except m2 and m6 (no action needed) and m11 (disclosed in section 7). |

**Confirming review** (`review_B2_confirming_2026-12-11.md`, commit 1f6dd13; verdict "freeze after the listed fixes"). All three major points were adopted: the analysis refuses to run while training may continue; *attributed* is defined narrowly and the control is declared uninformative for locked probes; the report prints the joint reading per type. The exposure table was completed with the full six-seed counts, which corrected an early figure. Minor points on wording, counts and the report were adopted; the registration's length bands were not added.
