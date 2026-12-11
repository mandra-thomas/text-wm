# F1: how much of the task-line object effect is history–task coherence? (design, 2026-12-11)

**Status.** Frozen at tag `research-F1-design-frozen-2026-12-11`. Design of study F1, a review follow-up. Version 2: a first version was reviewed by two independent
reviewers on 2026-12-11 (`review_F1_methods_2026-12-11.md`, `review_F1_implementation_2026-12-11.md`, verbatim, against
commit 7f2a0dd) and replaced, because it lacked the condition that defines the threat. Both reviewers then checked
version 2 (`..._confirming_2026-12-11.md`). Section 14 answers every finding. The design is frozen by an annotated tag `research-F1-design-frozen-<date>`; later changes go to the dated,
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

Three comparisons have the form "line naming the action's object, minus line naming another object":

| Name | Situation |
|---|---|
| **Own** (S) | the history pursues the action's object, so it fits the line that names it. It is the coherent case, as in RQ2 and X1, though the pursuit is of another kind (section 13). |
| **Neither** (N0) | the history pursues the third object, so it fits neither line |
| **Other** (R) | the history pursues the other line's object, so it fits the other line |

A fourth never names the action's object: **line fit alone** (KU), a line the history fits minus a line it does not
fit, both naming objects other than the action's, with the same history and action.

Two shares of the own effect then summarise the result. The **own-object share** is the part of it that goes when the
history fits neither line. The **line-fit share** is the size of line fit alone, relative to it. Both are needed. An
own-object history fits the line, but it also puts the action's object in front of the model (it is examined, and
named three times instead of once). The own-object share contains both; only the line-fit share isolates fit.

| Account | Neither | Other | Own-object share | Line-fit share |
|---|---|---|---|---|
| **Object match only:** the lift comes from the line naming the action's object, whatever the history | as large as own | as large as own | none | none |
| **Coherence only:** the lift comes from the history fitting the line, whatever the action | zero | **negative** | all | all |
| **Both, additive** | smaller than own | smaller still | some | the same |
| **Plan fit:** the lift needs history, line and action to be about one object | zero or small | zero or small | most or all | none |
| **Salience:** object match works better on an object the history made salient | smaller than own | smaller than own | some | none |

Plan fit and salience predict the same pattern and are **not separated**. Nor is "object match" separated from the
action being relevant to the stated task, since naming the action's object does both. X2N bears on that: with equal
words, the goal's role moved the score (0.42 of the goal effect), and naming the object in an undesirable role moved
Qwen's score and not OLMo's.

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

Each compares two task lines on the same history and action, so on the log-odds scale anything the history does to the
action alone cancels. The two shares, for each model, from means over worlds in nats, are

$$\kappa = \frac{\bar S-\bar N_0}{\bar S}\ \text{(own-object share)},\qquad \varphi=\frac{\bar K_U}{\bar S}\ \text{(line-fit share)}.$$

**Scales.** Labels on S, N0 and R use the standardized mean over worlds, with X1's and X2's margin of 0.10. Labels on
the shares use a margin of 0.25 (X2N's fraction margin); a share is used because a standardized difference cannot tell
a 5% reduction from a total one. Nats, probability shifts and the share of cell pairs whose decision changes (toward
success and toward failure separately) are reported **per model only**, never averaged over models.

## 7. Primary family and statistics

The yes/no summary is an unweighted mean over models: S, N0 and R over every model that passes the competence gate, and
the two shares over those of them whose own S is positive (the **used** models), because a share of an effect a model
does not show is undefined. A model left out of the shares is named. One bootstrap over worlds (2,000 resamples, seed
20261211) is applied to every model at once. The summary describes a fixed set of models.

| Label | Interval rule | Test family |
|---|---|---|
| S, N0, R positive; R negative | 95% interval beyond 0.10 on that side | superiority |
| share material (each share) | 95% interval above 0.25 | superiority |
| share negative (each share) | 95% interval below −0.25 | superiority |
| share not material (each share) | 90% interval within ±0.25, in the summary **and in every used model** | equivalence |
| own-object share "most" | 90% interval above 0.75, in the summary **and in every used model** | equivalence |

The eight superiority tests form one Holm family (one-sided, 0.025), the three others a second (0.05). A label needs
its interval rule and its adjusted p-value; otherwise it is "not determined", which never means "no difference". The
report says how many of the models carry each summary label on their own.

**Secondary:** the same on the full score; per-model labels (one Holm family across the gated models, per readout).
**Exploratory:** the comparison after the history that pursues nothing; predicted successes and mean scores by cell
type; the 0.75 competence threshold; the same labels for models that fail the gate.

## 8. From outcome to reading (`analysis.account`)

Read from top to bottom; the first row that applies is the reading. Survival (N0 and R) is always printed as well.

| Outcome (yes/no summary) | Reading and code |
|---|---|
| S not positive, or no used model | the own effect is not shown; nothing is read about its parts (`own_effect_not_shown`) |
| manipulation not perceived (section 9) | nothing is read about fit (`present_manipulation_failed` if N0 is positive, else `manipulation_failed`) |
| line-fit share negative | a fitting line scores lower: predicted by no account (`fit_lowers`) |
| line-fit share material, own-object share "most" | **coherence**: most of the effect needs a fitting history, and fit alone moves the score (`coherence`) |
| line-fit share material, own-object share material | **both** if N0 is positive (`both`), else fit contributes (`fit_contributes`) |
| line-fit share material, own-object share not determined | line fit alone moves the score; what it adds to the effect is not determined (`fit_shown_share_undetermined`) |
| line-fit share material, own-object share not material or negative | fit moves other lines, but does not materially add to the effect (`fit_matters_elsewhere`) |
| own-object share material or "most", line-fit share not material | an own-object history adds to the effect, but not through line fit: plan fit and salience not separated (`own_object_adds`, `own_object_most`) |
| own-object share material or "most", line-fit share not determined | the same, with line fit undetermined (`own_object_adds_line_fit_undetermined`) |
| own-object share negative | the effect is smaller after an own-object history (`own_object_lowers`) |
| both shares not material, N0 and R positive | **not coherence** (`not_coherence`), if the models also judge the histories to fit (section 9); otherwise the null share is called uninformative (`present_fit_not_judged`) |
| N0 positive | the effect exists without fit; how much depends on fit is not settled (`present_without_fit`) |
| anything else | not determined |

If one used model's share is material and another's is not material or negative, or R is positive in one and negative
in another, the code is `models_disagree` (unless one of the first two rows applies) and the per-model rows are the
result.

**What each would imply.** *Not coherence*: in TextWorld, this kind of fit does not explain the effect, and the
coherence objection loses its simplest form. *Both*: the effect is partly coherence here; the share does not transfer
to RQ2 or X1, whose histories fit in other ways and for longer. *Coherence*: the effect as reported needs restating,
as an effect of histories that fit the task. *Own-object*: the effect depends on what the history was about, and the
claim "naming the object is enough" would be too simple, whichever mechanism is responsible.

## 9. Controls

**Manipulation check** (never an outcome). With the task line removed, the model is asked whether the agent's task was
each of the three. The pursuit is **perceived** by a model if the pursued object's task gets the highest "yes" in at
least 75% of histories, with a 95% lower bound of at least two thirds (chance is one third). It can pass by matching
words, so it is necessary, not sufficient. **Fit judged** is the same rule on a second question that keeps the task
line: do the agent's actions so far fit its task? The agent here examines its object and leaves it behind, which a
model may not see as pursuit; without this second check a null share would be uninformative. A model whose median
yes-plus-no probability is under 0.5 on a question counts as failing it.

**Leakage check.** After the history that pursues nothing, task inference should favour no line; by symmetry it should
be near zero, so this is a construction check. The same question with the proposed action appended measures how far the
action alone suggests the task (descriptive).

**Cue-only negative controls** (no model). (1) *Word overlap.* How often the history names each line's object and
target is equal for the two lines of N0, and favours S's line and disfavours R's. So word overlap **alone** predicts S
positive, N0 zero and R negative, exactly as coherence does. A material share therefore reads "fit, or the word overlap
that comes with it". (2) *The gate.* The last observation names the object
in every twin and no failure, so a reader of that cue passes the gate perfectly (as in X1 and X2, C5). The gate only
screens out degenerate models and is never evidence of state tracking.

**Tokenization gate,** before any score: candidates and Yes/No tokenize as the chat template renders them.

## 10. Power (`f1_power.py`, simulation)

Two models, 300 worlds, with the size and spread of X2's yes/no effect on mention-matched failures (standardized 1.30
and 1.20 for one pair of lines), half of the variance between worlds and half per cell.

| True composition of the own effect | Reading returned, effect of X2's size | Reading returned, a weaker effect (0.5 and 0.4) |
|---|---|---|
| object match only | `not_coherence` 100% | `not_coherence` 92%, `present_without_fit` 8% |
| a tenth is line fit | `not_coherence` 100% | `not_coherence` 61%, `present_without_fit` 39% |
| a fifth is line fit | `not_coherence` 50%, `present_without_fit` 50% | `present_without_fit` 100% |
| three tenths are line fit | `both` 76%, weaker readings 24% | `present_without_fit` 76%, others 24% (`both` 1%) |
| four tenths are line fit | `both` 100% | `both` 81%, weaker readings 19% |
| all is line fit (coherence only) | `coherence` 100% | `coherence` 100% |
| four tenths need an own-object history, no line fit | `own_object_adds` 100% | `own_object_adds` 89%, weaker readings 11% |
| all needs an own-object history (plan fit) | `own_object_most` 100% | `own_object_most` 100% |
| line fit that does not add to the effect | `fit_matters_elsewhere` 100% | the same 86%, weaker readings 14% |

Two hundred simulations per cell (ICE job 7689347). The 95% half-widths of the two shares are about 0.03 and 0.02, or
about 0.08 and 0.06 for the weaker effect. Errors run toward undetermined readings: no scenario returned the reading of
a different account. Shares near the margin of 0.25 will usually be undetermined. The simulation assumes the manipulation
is perceived and that cell noise is independent, so real intervals may be wider.

## 11. Build record

Built on ICE CPU (job 7689346, commit df649be, TextWorld 1.8.0, Python 3.11.18, clean tree); no model was loaded.

- 300 worlds visited, **300 built** (seeds 5000 to 5299), none dropped: 4,200 items, of which 3,600 are failures.
- Three rooms in 153 worlds, four in 147. Histories of four steps in 880 and five in 320 (of 1,200); about 735
  characters on average.
- Items SHA-256 `bba0d3ba8b26c1f1b8ea4028b90d01e69ccba4ccba4a133e71bb40b5f307c042`; examples file 5cae5a72…, X2's.
- **Reproduced:** an independent build on macOS gave the same 4,200 item hashes, every one.
- Tests, including real worlds: 35 passed on ICE (job 7689345).

## 12. Jobs, cost and stopping rules

**Cost.** Per model: 300 worlds × (48 yes/no + 12 full-score + 27 check records on failures, 12 gate records) = 29,700
records and about 35,100 forward passes. X2's measured rate on L40S is 0.085 s per record of one and a half passes, so
at most 33 minutes plus loading and the tokenization gate; expected total about 2.3 GPU-h.

**Two jobs** (`--nice=0`, `-A coc`; the cluster's job cap leaves each study three slots):

1. **GPU job**, L40S, limit 4:00, running three steps in order: the *smoke* (the first 8 worlds, four models); the
   *gate*, which writes `gates/smoke_gate.json`; and, only if the gate passes, the *main run*.
2. **CPU job**, limit 0:30, `afterany` on the first: the analysis and its report. An interrupted GPU job still gets its
   report, with incomplete models named and left out.

Worst case 4.0 GPU-h, under the cap of 5; reserved in the shared ledger before submission.

**Gate.** It passes only if every model has exactly the expected finite records, real scores from the freeze commit and
these items, and a passed tokenization gate, and if the projected main run takes at most 85% of 3.6 hours. It computes
no comparison between task lines. If it fails, the job ends with no main run. A failed gate is never bypassed. Every F1
run must be at the freeze tag's commit; notes added later are not pulled into the ICE checkout.

**Retry.** At most one resubmission of the GPU job, only for an infrastructure failure, at the same commit; it finds the
passed gate, skips the smoke and resumes from the saved scores. **Scratch:** under 0.1 GB; no download.

## 13. What F1 can and cannot show

- **TextWorld only, a boundary condition.** ALFWorld runs on the TextWorld engine, so this is one engine family. The
  threat is about ALFWorld histories, and F1 does not test those. TextWorld was chosen because crossing needs control of
  every history in the same world with the same action; crossing ALFWorld's agent histories would need new agent runs,
  and their fit lives partly in where objects of a type are usually found, which cannot be assigned at random.
- **The pursuit is short and of one kind**: examining an object, leaving it, and opening its target empty-handed. RQ2's
  and X1's agents were usually still searching. A null share means that this fit does not matter, not that none would.
  The histories are four to five steps long.
- **Not separated:** object match and task relevance, plan fit and salience (section 3), fit and word overlap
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
| 4. Standardized margin on differences meaningless | Replaced by shares of the effect, per model in nats, margin 0.25, every used model within it for equivalence. |
| 5. Builder let the agent arrive in the target's room | Redesign: every history ends in the targets room by construction; only the opened target differs. |
| 6. `take B` demonstrates the action's verb succeeding; examine is not neutral | Redesign: every pursuing history has the same two verbs; none takes anything; which object is pursued is crossed, so reply wording is balanced over roles. |
| 7. Opposite models can pool to "about zero" | Equivalence needs every read model inside the margin; code "models disagree". |
| 8. Outcome table: absence read as zero, outcomes collapsed, failed controls ignored | Table rewritten: survival and share printed separately; a failed manipulation check blocks every share reading. |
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
| B1 GPU type and limit | L40S only; since the job cap, one job of 4:00, worst case 4.0 GPU-h. |
| B2 tests pass with bugs planted | Rewritten: a cell-by-cell contrast test with a distinct value in every cell; separate planted effects on the two readouts; gate items competent under the neutral line only; sign-change direction, Holm and opposite-model tests. |
| S1 yield short of target | New builder, nearly full yield. |
| S2 start-room stratum wrong | Stratum removed. |
| S3 smoke crash strands the chain | Smoke, gate and main are one job; the gate fails closed and deletes any old gate first. |
| S4 one model's mass ends the study | Recorded in the gate; applied per model in the analysis. |
| S5 control never scored on R1 | Removed; full score covers the primary comparisons. |
| S6 unscored models vanish | Every expected model has a status row. |
| S7 analysis does not check provenance | Refuses mock scores and any commit but the freeze's; run records copied into the metrics. |
| S8 item hash misses task lines | All lines are in a hashed field; tested. |
| S9 environment activation | X2's `activate_serve` is used. |
| S10 placeholders | Filled. |
| M1–M9 | Word-boundary cue check; SHA file written by the builder; strict JSON; own seed recorded; one-model values printed as n/a; build errors retried and refused; only complete models analysed; wording. M8 (no commit change between a main job and its retry) is in section 12. |

**Methods review, confirming (`review_F1_methods_confirming_2026-12-11.md`; verdict: ready after fixes).** Items and arms
unchanged; the analysis was revised and every case named by the reviewer has a planted test.

| Finding | Response |
|---|---|
| A. "Coherence" unreachable (N0 about zero needs a precision the study lacks) | Replaced by the own-object share above 0.75 ("most"), which the planted coherence-only case reaches. |
| B. The share mixes line fit with the action's object being salient | Line-fit share added as a second primary share; `own_object_*` codes; section 3. |
| C. "Not coherence" possible over strong fit | It now needs both shares not material and R positive; `fit_matters_elsewhere`; "rules out both" deleted. |
| D. The own cell is not RQ2's situation; odd pursuit | Renamed "own"; inference to RQ2 and X1 removed; the fit question gates `not_coherence`. |
| E. Negative share printed as not determined | Labels "negative"; `own_object_lowers`, `fit_lowers`. |
| F. Unstable ratio; one-model positives | Only models with S positive are used; the number of models carrying each label is printed. |
| G. Minor | Report prints KU and the shares; mean score by cell type; wrong-reading scenarios in the power simulation; placeholders filled. |

**Implementation review, confirming (`review_F1_implementation_confirming_2026-12-11.md`; verdict: ready after fixes, no
blocker).**

| Finding | Response |
|---|---|
| S1. The job script allows a commit the analysis refuses; one bad model costs all four | Every run must be at the tag; a refused model becomes a status row. |
| S2. Selecting models on a positive S makes that label circular | S, N0 and R average every gated model; only the shares use the subset. |
| S3. Tests miss the gating rules | Six tests added (perception thresholds, mass, all-models perception, "most" per model, probability sign, per-model Holm, the full score's own gate). |
| M1–M3 | Order of disagreement fixed and stated; sentence reworded; failing models' labels printed. |
| M4–M6 | Exact commands in `f1_runs.md`, 8 smoke worlds everywhere; re-tag rule noted there; placeholders filled. |

## 15. Deviation log

Starts at the freeze.
