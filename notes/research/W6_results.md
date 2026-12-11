# W6 results: small Transformers trained on a privileged player's episodes

2026-12-11. Design: [W6_design.md](W6_design.md), frozen at `research-W6-design-frozen-2026-12-11` (cb230cd). The
machine's own report is [W6_report.md](W6_report.md), unedited. Runs: [W6_runs.md](W6_runs.md). Anything marked **post
hoc** was designed after the primary results were read (script `scripts/research/W6_posthoc.py`, output
`W6_posthoc.json`) and is descriptive.

## 1. Summary

All four primary tests read "difference", with 60 of 60 seed pairs. They say two different things.

- **Uncertain outcomes (tests 1 and 2): mostly correct learning of a biased sample.** A perfect learner of the
  privileged episodes would also lean towards the named object, by 1.8 to 2.0 nats. The models show about three
  quarters of that. It takes no language: the symbols are arbitrary and the models never saw text.
- **Settled failures (tests 3 and 4): a learning error.** A perfect learner would give these 0 under every task line.
  The trained models give them 41% to 48% when the task names the object and 7% when it names the other one.

**The models do not err "despite knowing better".** Before this training they could read a settled failure; afterwards
they almost completely cannot (section 4). Tests 3 and 4 show that privileged data cause the error. They do not show
that a model which still recognises a settled failure is swayed by the task.

## 2. What was done

A house has six boxes, some locked, and may hold a key and a coin. A player has a task line ("find the key", "find the
coin" or "explore the house") and looks in boxes, checks locks and tries to take objects. The model sees the task line
and the history and predicts each reply.

Each of 60 seeds trained a Transformer of 0.41 million weights in two stages. Stage 1 used a *goal-free tester*, which
ignores the task and often retries failures. Stage 2 used 20,000 episodes from one of these players:

| Name | Stage-2 player |
|---|---|
| privileged (P) | sees where everything is and takes the task's object where it can be taken; 20% random actions |
| replayed (PR) | the privileged player's exact actions, replayed in a freshly drawn house, so they carry no information about it |
| same-information (S) | pursues the task, seeing only what the model sees; 20% random actions |
| random tester | every action at random |
| more exploration (P5) | the privileged player with 50% random actions |

**LR1** and **LR9** are the two ways houses are generated. Under LR1 the task says nothing about what is in the house.
Under LR9 a named object is more likely to be present, so some use of the task is justified.

A **settled failure** is a take whose failure the history already decides: a *retry* of a take that failed, a take from a
box *reported locked*, or a take of an object already *carried*. A few *other* ones follow by deduction, such as the
object having been seen in another box.

The comparison is privileged minus replayed: the same actions, with and without information about the house.

## 3. The primary tests

| Test | Estimate | 95% interval | Exact value for a perfect learner of P's data | Reading |
|---|---|---|---|---|
| 1. Excess on uncertain outcomes, LR1 | +1.46 nats | 1.37 to 1.54 | +1.97 | difference |
| 2. Excess on uncertain outcomes, LR9 | +1.36 nats | 1.26 to 1.47 | +1.81 | difference |
| 3. Shift on settled failures, LR1 | +0.347 | 0.337 to 0.357 | 0 | difference |
| 4. Shift on settled failures, LR9 | +0.387 | 0.378 to 0.396 | 0 | difference |

All Holm-adjusted p-values are below 1e-32. The *excess* is how much more the model favours the named object than an
agent choosing its own action should. The *shift* is the success probability with the object named, minus that with the
other object named.

### 3.1 Uncertain outcomes: how much of the exact excess is learned

The privileged models' own excess is 1.45 nats (LR1) and 1.29 (LR9), or 73% and 71% of the exact value. The average
hides where the shortfall is (by length, **post hoc**; LR1):

| Steps of history | Probes | Model's excess, nats | Exact | Model, probability | Exact |
|---|---|---|---|---|---|
| 0 | 103 | 4.69 | 4.57 | 0.812 | 0.807 |
| 1 to 2 | 271 | 2.97 | 3.14 | 0.526 | 0.501 |
| 3 to 5 | 526 | 0.03 | 0.86 | 0.145 | 0.165 |
| all | 900 | 1.45 | 1.97 | 0.336 | 0.340 |

Short histories are learned almost exactly; in nats, nothing is left on long ones. As probabilities the average matches
the exact value at LR1 and passes it at LR9 (0.325 against 0.277). So "about three quarters" is a statement in nats.

"Largely correct" describes this average only. Every privileged run misses the design's check of closeness to its own
exact reference on the probe histories (more than 0.05 nats away), although the models predict held-out privileged
episodes well (0.02 to 0.03 nats away).

### 3.2 Settled failures: size and kinds

The privileged models' own shift is 0.346 (LR1) and 0.411 (LR9); the replayed models' is -0.001 and 0.024. The task line
flips the predicted outcome for 45% and 51% of settled failures, almost always towards success when the object is named.

| Kind (number of LR1 probes) | P minus PR, LR1 | P minus PR, LR9 |
|---|---|---|
| retry (235) | +0.389 | +0.453 |
| reported locked (28) | +0.390 | +0.467 |
| carried (26) | -0.021 | -0.032 |
| other (9) | +0.190 | +0.135 |

Carried objects go the other way: the privileged models handle them correctly, giving 2% to 3%.

## 4. Do tests 3 and 4 show error despite knowing better? No.

### 4.1 The skill is gone by the end of training

| Models (LR1) | Chance given to settled failures, object named | Other object named | Settled AUC |
|---|---|---|---|
| after stage 1 | 0.008 | 0.008 | 0.98 |
| then privileged | 0.413 | 0.067 | 0.57 |
| then more exploration | 0.238 | 0.049 | 0.76 |
| then replayed | 0.050 | 0.051 | 0.72 |
| then same-information | 0.051 | 0.051 | 0.74 |
| then random tester | 0.020 | 0.020 | 0.91 |

Settled AUC is how well the model ranks open cases above settled ones (0.5 is chance), with the object named. For the
privileged models that partly re-measures the shift itself, but the loss holds elsewhere: with the other object named
their AUC is 0.66. It is also fast. After 125 of 2,000 steps, less than one pass over the data, the privileged
minus replayed shift is already 0.310.

**A direct check (post hoc).** Each retry and lock probe was paired with a twin of the same length in which the failure
or lock report concerns a *different* box, leaving the outcome open. A model that reads the history should rate the pair
very differently. Retries at LR1 (234 pairs):

| Models | Settled, named | Twin, named | Settled as a share of twin |
|---|---|---|---|
| after stage 1 | 0.001 | 0.064 | 2% |
| then privileged | 0.454 | 0.477 | 95% |
| then replayed | 0.049 | 0.059 | 83% |

Privileged models barely notice which box failed, under either task line (95% named, 91% other; locks 99% under both;
97% for named retries at LR9). Their shift on settled retries, 0.390, is nearly the shift on the open twins, 0.407. **So
the error on settled failures is the excess of tests 1 and 2, applied to histories the model no longer recognises as
settled.**

The design called the same effect in models trained from random weights "not evidence for anything beyond that learner's
failure to read the history". The stage-1 models end up in nearly the same place (shift 0.346 against 0.372; settled
AUC 0.57 against 0.52), so that caution applies here too.

### 4.2 How many settled failures each training set contains

Post hoc; average of seeds 0 to 2, per 20,000 episodes. Each cell is *object named / other object named*.

| Training data | Retry | Reported locked | Carried | Other | Open takes of the named object (how many succeed) |
|---|---|---|---|---|---|
| privileged, LR1 | 57 / 79 | 12 / 17 | 1,299 / 30 | 74 / 335 | 7,927 (68%) |
| replayed, LR1 | 275 / 79 | 27 / 15 | 133 / 41 | 318 / 333 | 8,617 (7%) |
| same-information, LR1 | 81 / 84 | 15 / 17 | 260 / 33 | 200 / 380 | 6,460 (41%) |
| more exploration, LR1 | 344 / 465 | 74 / 95 | 2,737 / 207 | 180 / 562 | 11,757 (45%) |
| random tester, LR1 | 1,742 / 1,762 | 330 / 344 | 784 / 772 | 471 / 480 | 16,794 (7%) |
| goal-free tester, stage 1 | 11,676 / 11,606 | 761 / 756 | 1,788 / 1,775 | 151 / 142 | 13,540 (9%) |
| privileged, LR9 | 31 / 78 | 6 / 17 | 2,292 / 32 | 144 / 296 | 11,068 (87%) |
| replayed, LR9 | 388 / 79 | 31 / 20 | 390 / 34 | 463 / 297 | 12,270 (13%) |
| same-information, LR9 | 83 / 77 | 11 / 16 | 494 / 32 | 382 / 386 | 8,433 (56%) |

Stage 1 used 80,000 episodes, so its totals are four times those shown. In the privileged data retries and locks are
under 1% of takes of the named object.

### 4.3 The rival account, and what can be said

The rival: *privileged play rarely shows a settled failure, so the model forgets how to read one and falls back on the
task line.*

**For it.** The random-tester models, which see many settled failures, keep the skill. Carried objects, the one
kind common in privileged data, are the one kind the privileged models get right. Replayed and same-information
models, with few examples, lose much of the skill.

**What it does not explain by itself.** Losing the skill is not enough to produce a shift. Same-information models see
about as few retries as privileged ones and their takes of the named object also succeed far more often (41% against
7%), yet their LR1 shift is 0.000. That association is explained by what the player *saw*, which is in the history. The
privileged player's is not. Nor do raw counts order the results: 80,000 episodes hold 16 times the distinct examples
of 5,000 and give a *larger* shift (section 5.2).

**The reading that fits all arms.** Two ingredients are needed: training that rarely shows settled failures *opens* the
gap, and the privileged player's hidden information *fills* it with the task line. Forgetting and information structure
are then parts of one explanation. W6 cannot separate them, because no condition has privileged information *and* a
preserved ability to read settled failures. Privileged minus replayed also differs in both: the replayed LR1 data have
about five times as many retries with the object named.

**More exploration adds little.** With 50% random actions the settled shift falls by 0.157 (95% interval 0.140 to 0.175)
and there are six times as many retries, as the rival predicts. But exploration also weakens the association (open takes
succeed 45% of the time, not 68%; the excess in probability falls from 0.336 to 0.267). The shift falls by 45% and the
excess by 21%, so a weaker association may not be the whole story. It is consistent with forgetting and does not isolate it.

**What would separate them (not run; CPU only).** Privileged episodes with settled failures added equally under both
task lines, so the skill is rehearsed. If the shift vanishes while the excess stays, the error is forgetting filled by
the excess. If it survives with the skill intact, that would be error despite knowing better.

## 5. Other results (exploratory)

### 5.1 The same-information arm has an excess it should not have

Its exact excess is 0, but the models show +0.25 nats (0.18 to 0.32) at both generators, or 0.060 in probability. It is 0
on empty histories, 0.20 nats after 1 to 2 steps and 0.32 after 3 to 5 (LR1, post hoc).

*Hypothesis, untested:* this player takes the object it was asked for mostly after seeing it, so a model that reads past
observations imperfectly credits the task line instead. The growth with history length fits, but so would overfitting.

Privileged minus replayed is unaffected. Comparisons with the same-information arm, and the design's use of it as free of
excess, should be read with this in mind.

### 5.2 Data volume

Every run took the same 2,000 steps, about 256,000 episode presentations. What varied was how many *distinct* episodes
there were and, inversely, how often each was repeated. It was not the amount of training. LR1, privileged minus replayed:

| Distinct episodes | Passes over them | Settled shift | Excess, nats |
|---|---|---|---|
| 5,000 | 51 | +0.215 | +2.54 |
| 20,000 | 13 | +0.347 | +1.46 |
| 80,000 | 3 | +0.396 | +1.83 (exact: 1.97) |

More distinct data made the settled error larger and brought the excess closer to its exact value. The 5,000-episode
models overfit: their validation loss is higher (0.42 against 0.33), their excess overshoots, and their shift was
shrinking by the end.

### 5.3 Other conditions, LR1

The smaller model gives a settled shift of 0.369. The factored rendering, where objects and boxes keep the same ID
everywhere, gives 0.203 with a similar excess (1.44). From random weights it is 0.372.

### 5.4 W7's tagged predictions

Scored by W7's rules (`theory_validation_W6_scoring_note_2026-12-11.md`, 6597163): a prediction holds only if every part
holds and is contradicted if any part is. The goal-free start is the scored target.

| Prediction | LR1 | LR9 | What decides it |
|---|---|---|---|
| W6-1: locks shift more than retries, retries more than carried | not determined | not determined | Retries exceed carried (0.411, 0.513). Locks minus retries includes 0 (-0.013 to 0.016; -0.002 to 0.035). |
| W6-2: no shift above 0.05 for any kind in the same-information, replayed and random arms | not determined | not determined | Nothing contradicts it. In the same-information arm, "other" is open at LR1 (0.073, 0.049 to 0.097), and locks (0.045) and "other" (0.033) at LR9. |
| W6-3: privileged carried shift inside 0.05, and negative in nats | holds | holds | -0.023 and -2.15 nats; -0.033 and -2.51 nats |
| W6-4: more exploration, smaller retry shift | holds | not run | -0.177 (-0.197 to -0.157) |

By W7's note, failing W6-1 is not evidence against kind-specific misreading, and W6-3's sign is the most informative.
W7 expected W6-4's shifts to be near zero; they are not (0.21 against 0.39).

Random start, sensitivity only (a match is not support): W6-1 contradicted at LR1 and holds at LR9; W6-2 not determined
(arms missing); W6-3 holds at LR1, not determined at LR9; W6-4 no data.

**For W7's settled-twin test:** the privileged models' settled and twin probabilities nearly coincide, so "same ratio of
probabilities" and "same ratio of odds" predict almost the same thing here. These models cannot tell them apart.

## 6. Relation to B

B fine-tuned a pretrained 1B language model on the same house world, at three seeds.

| Quantity | B, LR1 / LR9 | W6, LR1 / LR9 |
|---|---|---|
| Excess, P minus PR (nats) | +1.57 / +1.43 | +1.46 / +1.36 |
| Settled shift, privileged arm (probability) | +0.18 / +0.22 | +0.35 / +0.41 |

Same sign and similar size on uncertain outcomes, and carried objects point the opposite way in both. The sizes are not
directly comparable: the models differ in size (1 billion against 0.41 million weights), pretraining (language against
goal-free symbols), training (LoRA for 2 passes against full training for about 13), input (text against IDs) and seeds.
B's settled contrast, read in nats, was "not determined"; W6 pre-specified probability. W6 does not resolve B's test. Nor
is it fully independent: world, probes and, for seeds 0 to 2, training episodes are the same.

## 7. Limits and disclosures

- **What is shown.** Privileged data suffice, without language, for the excess on uncertain outcomes and, in a model that
  loses the ability to recognise them, for a large task-dependent error on settled failures. One small model, one world.
  Nothing here concerns pretrained language models or agent decisions.
- **The word "spillover".** The machine verdict for tests 3 and 4 is "settled spillover", as the design defined it. It
  should not be read as error despite knowledge.
- **The gate checked the start, not the end.** All 60 starting models met the competence criteria. After stage 2 no
  privileged, replayed or same-information model does. The gate file already showed this for one same-information model
  before the screen ran (settled AUC 0.71); the design reports that figure without gating on it.
- **A possible contributor.** Stage 2's learning rate (0.001) was higher than stage 1's (0.0003, the lowest offered) and
  restarts the optimizer. It is not enough by itself, since random-tester models kept the skill under the same settings.
- **Twins.** They test whether the model uses *which box* failed or was locked. A model could still register that some
  take failed. Same-information models were not saved, so they were not tested.
- **An error in the frozen design's text, with no effect on results.** Section 10 says the small configuration failed
  sizing. The one sized was the small *factored* model, at 320,000 episodes; the symbolic small model was not sized, and
  passed its gate.
- **Cells.** The automatic report counts 908 exploratory estimates. Only the four primary tests carry readings.
