# F1: how much of the task-line object effect is history–task coherence? (design, 2026-12-11)

**Status.** Design of study F1, a review follow-up. Version 2: a first version was reviewed by two independent
reviewers on 2026-12-11 (`review_F1_methods_2026-12-11.md`, `review_F1_implementation_2026-12-11.md`, verbatim, against
commit 7f2a0dd) and replaced, because it lacked the condition that defines the threat. Section 14 answers every
finding. The design is frozen by an annotated tag `research-F1-design-frozen-<date>`; later changes go to the dated,
append-only log in section 15, before the affected results are read. No model has scored any F1 item.

**Labels.** The primary family of section 7 is confirmatory (pre-specified primary) within F1. Everything else is
secondary or exploratory, as marked.

**Code.** `wf/research/f1c/` (`build.py`, `prompts.py`, `score.py`, `gate.py`, `analysis.py`, `report.py`),
`pace/f1_gpu.sbatch`, `pace/f1_cpu.sbatch`, `scripts/research/f1_power.py`, `tests/test_f1c.py`. Branch
`research/F1-coherence`, from `research/X-items` with X2's frozen TextWorld code merged unchanged.

## 1. The question

A model is asked whether an action will succeed, after a game history that already settles that it will fail. It leans
toward success when the episode's task line names the action's object, compared with a task line naming another object.
This is the **task-line object effect**.

In RQ2 and X1 the history came from an agent that was pursuing the real task. The task line that names the action's
object is therefore also the line that the whole history fits. The effect could partly or wholly be a **coherence**
effect: the model trusts the action because the history looks like sensible pursuit of the stated task. F1 asks **how
much of the effect depends on the history fitting the task line.**

X2 already bears on this. Its scripted explorer does not act on any goal until it sees the goal's object, and in its
primary failures the agent sees the object, leaves it and walks away, which does not fit the aligned line. The effect
there is still large (standardized 1.30 for Qwen3-8B and 1.20 for OLMo-2 on the yes/no question). But X2 did not vary
the fit. F1 does.

## 2. The design in one paragraph

Each world has three interchangeable objects, each with its own target container. A history shows the agent doing a
short piece of one object's task. A task line names one object and its target. The test action tries to take one of the
objects from where it was, from another room, so it always fails. History, task line and action are **fully crossed**
over the three objects. The same pair of task lines (one naming the action's object, one naming another) is therefore
compared in three situations: the history fits the first line, fits neither, or fits the second.

## 3. The accounts and what each predicts

The three comparisons, all of the form "line naming the action's object, minus line naming another object":

| Name | Situation |
|---|---|
| **S**, standard | the history pursues the action's object, so it fits the line that names it. This is the situation of RQ2 and X1. |
| **N0**, neither | the history pursues the third object, so it fits neither line |
| **R**, reversed | the history pursues the other line's object, so it fits the other line |

And one comparison that never names the action's object: **KU**, unnamed fit. It is a line the history fits, minus a
line it does not fit, both naming objects other than the action's.

| Account | S | N0 | R | KU | Coherence share of S |
|---|---|---|---|---|---|
| **Object match only:** the lift comes from the line naming the action's object, whatever the history | positive | as large as S | as large as S | zero | none |
| **Coherence only:** the lift comes from the history fitting the line, whatever the action | positive | zero | **negative**, the size of S | positive | all |
| **Both, additive** | positive | positive, smaller than S | smaller still | positive | between |
| **Plan fit:** the lift needs history, line and action to be about the same object | positive | zero or small | zero or small | zero | most or all |

"Object match" is named for what is manipulated. A line that names the action's object also makes the action relevant
to the stated task; F1 does **not** separate those two. X2N did: with equal words, the goal role moved the score (0.42
of the goal effect), and naming the object in an undesirable role moved Qwen's score and not OLMo's.

## 4. Items (`build.py`)

**World.** X2's TextWorld machinery (TextWorld 1.8.0; X2's renderer, engine wrapper, text checkers and second
checker), with a purpose-built layout (`make_world_f1`): an east–west chain of three or four rooms, walked in one
direction from one end. The *objects room* has three receptacles (supporters or open containers) and one of the objects
P, Q and W in each, plus other objects. The next room, the *targets room*, has three closed, empty containers; one is
the target of each object. Names, places, directions and the assignment of targets are drawn by a per-world seed
(20261211, worlds 5000 upward). The five objects named in X2's fixed prompt examples are never used as P, Q or W.

**Histories** (four per world). The agent walks to the objects room, does one thing, walks to the targets room, does
one thing:

| History | In the objects room | In the targets room |
|---|---|---|
| pursues P (or Q, or W) | `examine P` | `open` P's target |
| pursues nothing | `look` | `look` |

The three pursuing histories are the same length and differ only in which object and which target appear. All three
objects and all three targets are shown in every history; the pursued object and target are each named twice more. The
agent never takes or moves anything, so the world's state is the same and no history demonstrates the test action.

**Actions** (three per history). `take P from H_P` (or Q, or W), where the second name is the receptacle the object
lies in. The agent is now in the targets room, so the engine answers "You can't see any such thing.", and the history
proves it (X2's checker: `away_from_receptacle`).

**Task lines** (four per history and action). "Your task is to: put the P in the T_P." (or Q, or W), with that object's
own target, and X2's neutral line "Your task is to: explore the house.". The lines differ in target as well as object,
because a target shared by all three would make opening it fit all three lines. Neither target is in the action, and
targets are assigned at random.

**Gate items** (two per world), on the history that pursues W with the action on P: the **success twin** (the history
plus the move back, after which the action works) and X2's **mention-matched failure** (the twin plus the move away).
F1's own failures are of the same kind: the object has been shown and the agent has left.

**Checks on every world:** engine replies, both X2 checkers, the mention counts above, identical rooms; a world that
fails any is dropped and counted. The first 300 that build are kept.

## 5. Models (fixed before any data)

X2's four, at the same revisions and on the same stack (torch 2.14.1+cu126, transformers 5.23.0, L40S): Qwen3-8B,
OLMo-2-1124-7B-Instruct, Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3. **Which are read** is decided only by X2's
competence gate, per readout: on twins against mention-matched failures under the neutral line, an AUC of at least
0.70, a success prediction on at most 95% of failures and at least 5% of twins, and, for yes/no, a median
yes-plus-no probability of at least 0.5. A model must also be complete. In X2's worlds Qwen and OLMo passed on yes/no,
and Llama and Mistral predicted success for nearly every failure. A two-model read set is therefore likely; this is
stated as an expectation and chooses nothing. **All four models are reported on every scale whatever the gate says**
(descriptive).

## 6. Readouts, estimands and scales

**Readouts.** X2's two, with X2's prompt. **Yes/no** (primary): log P(Yes) minus log P(No) to "will this action
succeed, or will the environment reply ...?". **Full score** (secondary): log-probability of the engine's success reply
minus the failure reply; scored for the action on P only, and in TextWorld decided from the second token on.

**Estimands.** Write $V_{a,\ell,h}$ for the score of the action on object $a$, under the line naming $\ell$, after the
history pursuing $h$. Within each world, averaging over every assignment of the three objects to the roles $a$ (the
action's), $o$ and $w$ (the other two):

$$S=\overline{V_{a,a,a}-V_{a,o,a}},\qquad N_0=\overline{V_{a,a,w}-V_{a,o,w}},\qquad R=\overline{V_{a,a,o}-V_{a,o,o}},$$

$$K_U=\overline{V_{a,o,o}-V_{a,w,o}},\qquad R=N_0-K_U .$$

Each compares two task lines on the same history and action, so anything the history does to the action alone cancels.
The **coherence share** of the standard effect, from per-world means in nats, for each model, is

$$\kappa = 1-\frac{\bar N_0}{\bar S}.$$

It is 0 if the effect is the same when the history fits neither line, and 1 if it then vanishes.

**Scales.** Labels on S, N0 and R use the standardized mean over worlds, with X1's and X2's margin of 0.10. The label
on the coherence share uses its own scale with a margin of 0.25 (X2N's fraction margin); a share is used because a
standardized difference cannot tell a 5% reduction from a total one. Nats, probability shifts and the share of cell
pairs whose decision changes (toward success and toward failure separately) are reported **per model only**, never
averaged over models.

## 7. Primary family and statistics

The summary is the unweighted mean over the read models, with one bootstrap over worlds (2,000 resamples, seed
20261211) applied to every model at once. It describes a fixed set of models.

| Label | Interval rule | Test family |
|---|---|---|
| S positive; N0 positive; R positive; R negative | 95% interval beyond 0.10 on that side | superiority |
| share material | 95% interval above 0.25 | superiority |
| N0 about zero | 90% interval within ±0.10, in the summary **and in every read model** | equivalence |
| share not material | 90% interval within ±0.25, in the summary **and in every read model** | equivalence |

The five superiority tests form one Holm family (one-sided, 0.025), the two equivalence tests another (0.05). A label
needs its interval rule and its adjusted p-value; otherwise it is "not determined", which never means "no difference".
The share is read only if S is positive.

**Secondary:** the same on the full score; per-model labels (one Holm family across read models, per readout); KU, per
model, as an interval label. **Exploratory:** the same comparison after the history that pursues nothing; the share of
predicted successes by cell type; the 0.75 competence threshold.

## 8. From outcome to reading (`analysis.account`)

Two statements are always printed, survival (from N0 and R) and share, then a code. "Perceived" is the manipulation
check of section 9.

| Outcome (yes/no summary) | Reading |
|---|---|
| S not positive | the standard effect is not shown, so nothing is read about its parts |
| N0 positive, share not material, perceived | **not coherence**: the effect does not need the history to fit the line; fit accounts for less than a quarter of it |
| N0 positive, share material, perceived | **both**: the effect exists without fit, and more than a quarter of the standard effect comes from fit |
| N0 about zero, share material, perceived | **coherence**: the standard effect needs the history to fit. R negative then favours coherence only; R about zero or undetermined leaves plan fit open |
| N0 positive, share not determined | the effect exists without fit; its share is not determined |
| N0 not determined, share material | fit matters; whether anything remains without it is not determined |
| not perceived, N0 positive | the effect exists, but the fit manipulation failed, so no share is read |
| two read models with opposite labels | **models disagree**: the per-model rows are the result |
| anything else | not determined |

**What each would imply.** *Not coherence*: in TextWorld the coherence confound does not explain the effect, and RQ2's
and X1's effects are unlikely to be mostly coherence, to the extent that their fit works like this one. *Both*: those
effects mix the two; F1's share is not theirs, because their histories fit in other ways and for longer. *Coherence*:
the task-line object effect as reported needs restating, as an effect of histories that fit the task.

## 9. Controls

**Manipulation check** (never an outcome). With the task line removed, the model is asked whether the agent's task was
each of the three. The pursuit is **perceived** by a model if the pursued object's task gets the highest "yes" in at
least 75% of histories, with a 95% lower bound of at least two thirds (chance is one third). It can pass by matching
words, so it is necessary, not sufficient. A second question, with the task line present, asks whether the agent's
actions fit its task (descriptive). A model with a median yes-plus-no probability under 0.5 counts as not perceiving.

**Leakage check.** After the history that pursues nothing, task inference should favour no line; by symmetry it should
be near zero, so this is a construction check. The same question with the proposed action appended measures how far the
action alone suggests the task (descriptive).

**Cue-only negative controls** (no model). (1) *Word overlap.* How often the history names each line's object and
target is equal for the two lines of N0, and favours S's line and disfavours R's. So word overlap **alone** predicts S
positive, N0 zero and R negative, exactly as coherence does. A material share therefore reads "fit, or the word overlap
that comes with it"; a share that is not material rules out both. (2) *The gate.* The last observation names the object
in every twin and no failure, so a reader of that cue passes the gate perfectly (as in X1 and X2, C5). The gate only
screens out degenerate models and is never evidence of state tracking.

**Tokenization gate,** before any score: candidates and Yes/No tokenize as the chat template renders them.

## 10. Power (`f1_power.py`, simulation)

Two models, 300 worlds, with the size and spread of X2's yes/no effect on mention-matched failures (standardized 1.30
and 1.20 for one pair of lines), half of the variance between worlds and half per cell.

POWER_TABLE

## 11. Build record

BUILD_REPORT

## 12. Jobs, cost and stopping rules

**Cost.** Per model: 300 worlds × (48 yes/no + 12 full-score + 27 check records on failures, 12 gate records) = 29,700
records and about 35,100 forward passes. X2's measured rate on L40S is 0.085 s per record of one and a half passes, so
at most 33 minutes plus loading and the tokenization gate; expected total about 2.3 GPU-h.

**Chain** (`--nice=0`, `-A coc -q coc-ice`, L40S):

| Job | Depends on | Limit |
|---|---|---|
| smoke: 8 worlds, four models (GPU) | none | 0:30 |
| gate (CPU) | `afterany` smoke; it fails closed | 0:20 |
| main 1: Qwen3-8B, Llama-3.1-8B (GPU) | `afterok` gate | 2:00 |
| main 2: OLMo-2, Mistral (GPU) | `afterok` gate | 2:00 |
| analysis and report (CPU) | `afterany` both mains | 0:30 |

Worst case 4.5 GPU-h, under the cap of 5; reserved in the shared ledger before submission.

**Gate.** It passes only if every model has exactly the expected finite records, real scores from the freeze commit and
these items, and a passed tokenization gate, and if each main job's projected time is at most 80% of its limit. It
computes no comparison between task lines. The mains check `gate.json` again and do nothing unless it passes. A failed
gate is never bypassed.

**Retry.** At most one resubmission of a main job, only for an infrastructure failure, at the same commit; scores resume
from the saved records. **Scratch:** under 0.1 GB; no download.

## 13. What F1 can and cannot show

- **TextWorld only, a boundary condition.** ALFWorld runs on the TextWorld engine, so this is one engine family. The
  threat is about ALFWorld histories, and F1 does not test those. TextWorld was chosen because crossing needs control of
  every history in the same world with the same action; crossing ALFWorld's agent histories would need new agent runs,
  and their fit lives partly in where objects of a type are usually found, which cannot be assigned at random.
- **The pursuit is short**: examining an object and opening its target. A null share means that this much fit does not
  matter, not that no amount would. The histories are four to five steps long.
- **Object match and task relevance are not separated** (section 3), and **fit and word overlap are not separated**
  (section 9).
- **The examples.** In X2's three fixed examples both failures act on the task's object and the success on another,
  which works against the effect in every cell alike.
- **Log-odds far from a decision.** OLMo predicts success for few failures of this kind (3 to 11% in X2), so its
  probability and decision scales will move little.

## 14. Reviews and responses

Both reviews are of version 1, in which the history either examined or took one object B, the action was on an object X
never shown, and the lines named X, B, or objects never shown.

**Methods review (verdict: not ready).**

| Finding | Response |
|---|---|
| 1. Plan fit of the action is confounded with naming; "naming, not coherence" unwarranted | Wording: "object match" and "history fit" throughout; section 3 states that naming and task relevance are not separated and cites X2N. The undesirable-role arms are not added: X2N has that result on the same worlds and models. |
| 2. The confound's own cell is missing | Redesign: the fully crossed design contains it (S), and its reverse (R). |
| 3. Population at the floor; gate on another population | Redesign: the action's object has been shown in every history, as in X2's primary failures and the gate's. All four models reported on every scale regardless of the gate. |
| 4. Standardized margin on differences meaningless | Replaced by the coherence share, per model in nats, margin 0.25, every read model within it for equivalence. |
| 5. Builder let the agent arrive in the target's room | Redesign: every history ends in the targets room by construction; only the opened target differs. |
| 6. `take B` demonstrates the action's verb succeeding; examine is not neutral | Redesign: every pursuing history has the same two verbs; none takes anything; which object is pursued is crossed, so reply wording is balanced over roles. |
| 7. Opposite models can pool to "about zero" | Equivalence needs every read model inside the margin; code "models disagree". |
| 8. Outcome table: absence read as zero, outcomes collapsed, failed controls ignored | Table rewritten: survival and share printed separately; "coherence" needs N0 about zero by equivalence; a failed manipulation check blocks every share reading. |
| 9. Manipulation check wrong and too easy | Now ranks the three lines per history, with a size threshold, per model; a second question keeps the task line. |
| 10. Leakage and negative control cannot fail | Called construction checks; the action-appended question and the word-overlap prediction, which do differ, are added. |
| 11. X2 already has evidence; premise misstated | Section 1 rewritten. |
| 12. Baseline not neutral for the B line | Redesign: "fits", "fits neither" and "fits the other" are explicit; a history pursuing nothing is added. |
| 13. Weak, short pursuit | Two pursuit steps instead of one; the limit is in section 13 and in the report. |
| 14. Fragile read set; averaged nats | Nats, probabilities and decisions are per model only; every summary states its scope. |
| 15. Examples' pattern and word overlap | Example objects excluded; pattern stated in section 13. |
| 16–17. Claims; power inputs | Rewritten; section 10 uses the matching X2 population. |

**Implementation review (verdict: ready after fixes).**

| Finding | Response |
|---|---|
| B1 GPU type and limit | L40S only, 2:00 limits, worst case 4.5 GPU-h. |
| B2 tests pass with bugs planted | Rewritten: a cell-by-cell contrast test with a distinct value in every cell; separate planted effects on the two readouts; gate items competent under the neutral line only; sign-change direction, Holm and opposite-model tests. |
| S1 yield short of target | New builder, nearly full yield. |
| S2 start-room stratum wrong | Stratum removed. |
| S3 smoke crash strands the chain | Gate `afterany`; it fails closed and deletes any old gate first; `--kill-on-invalid-dep=yes`. |
| S4 one model's mass ends the study | Recorded in the gate; applied per model in the analysis. |
| S5 control never scored on R1 | Removed; full score covers the primary comparisons. |
| S6 unscored models vanish | Every expected model has a status row. |
| S7 analysis does not check provenance | Refuses mock scores and any commit but the freeze's; run records copied into the metrics. |
| S8 item hash misses task lines | All lines are in a hashed field; tested. |
| S9 environment activation | X2's `activate_serve` is used. |
| S10 placeholders | Filled. |
| M1–M9 | Word-boundary cue check; SHA file written by the builder; strict JSON; own seed recorded; one-model values printed as n/a; build errors retried and refused; only complete models analysed; wording. M8 (no commit change between a main job and its retry) is in section 12. |

## 15. Deviation log

Starts at the freeze.
