# F3 results: the belief test could not be read, because the models' answers about the state failed the competence gates (2026-12-11)

**Status.** Run of the design frozen at `research-F3-design-frozen-2026-12-11` (abbd611, `notes/research/F3_belief_design.md`;
no deviation). The two readings per cell, E1 and E2, were confirmatory (pre-specified primary). Everything else here is
exploratory, and section 4 is post hoc. Smoke 7689419, gate 7689420 (all three arms pass), full runs 7689421 to 7689423,
analysis 7689424; every score is complete. Outputs: ICE `research/F3/` (metrics: `analysis/metrics.json`). The automatic
report is copied verbatim to `F3_report.md`. Cost: 2.5 GPU-h, under the cap of 4.

## 1. The result

**All six cells are "not assessable (competence)", so neither E1 nor E2 is read in any of them.** This is evidence for
neither account. F3 does not show that the task-line effect is a rational use of the task line under the model's own
uncertainty, and it does not show that it is a distortion. K-12 in the claims register stays "not determined".

The reason is that the test compares the model's prediction with the model's own answers about the state, and those
answers were not good enough to use as a measure of what the model believes. The test was not passed or failed; it was
not carried out.

The software is not the explanation. The smoke gate passed. The two chat arms reproduce X2's stored yes/no scores exactly
(largest difference 0.0 over 1,986 and 1,962 values per model). "Yes" and "No" together hold almost all of the probability
on every question.

## 2. What was asked, and the conditions in plain words

On X2's items, an action "take X from H" (an object from a receptacle) fails for one reason: the agent is not where H is.
The model's predicted success still rises when the task line names X. Is that rise no larger than the change in the model's
own belief about the state (the rational-uncertainty account), or larger (the distortion account)?

- **Items.** X2's success twins and mention-matched failures: 331 pairs in TextWorld, 327 in ALFWorld. In the twin the agent
  has just arrived at H. In the failure it has then moved one step away, so **the last observation shows where it is**.
- **Task lines.** Aligned (names X), swapped (names another object), neutral ("explore the house" or "the room").
- **Questions.** Whether the action will succeed; whether the agent is where H is (**location**, the fact that decides every
  failure here); whether X is in H (**containment**); and others. Each is asked in a positive and a reversed wording ("in
  the same room as", "in a different room from"), and the two are averaged so that a lean toward "Yes" cancels.
- **Arms.** Qwen3-8B in its chat format (with an empty think block), Qwen3-8B as plain text, and OLMo-2-7B-Instruct in its
  chat format. The two Qwen arms are one model.

## 3. Which criterion each cell failed

A cell is read only if, under the neutral task line, the model's answers separate twins from failures. The measure is
the AUC: the chance that a randomly chosen twin gets a higher score than a randomly chosen failure (0.5 is chance, 1 is
perfect). Two gates decide. **Success:** at least 0.70 in the positive wording, the reversed wording and their average.
**Location:** at least 0.70 in each wording and at least 0.80 averaged. Values that miss are in bold.

| Arm | Item set | Success AUC: positive, reversed, averaged | Location AUC: positive, reversed, averaged | Failed |
|---|---|---|---|---|
| Qwen, chat | TextWorld | 0.87, 0.79, 0.90 | 0.91, **0.69**, 0.85 | location |
| Qwen, chat | ALFWorld | 0.77, 0.82, 0.84 | **0.61**, **0.67**, **0.69** | location |
| Qwen, plain | TextWorld | 0.90, **0.51**, 0.89 | 0.73, **0.69**, **0.76** | both |
| Qwen, plain | ALFWorld | **0.65**, **0.68**, **0.69** | **0.50**, **0.56**, **0.57** | both |
| OLMo, chat | TextWorld | 0.76, **0.44**, **0.69** | **0.69**, **0.67**, **0.76** | both |
| OLMo, chat | ALFWorld | 0.77, **0.56**, 0.75 | **0.42**, **0.50**, **0.41** | both |

- **Every cell fails the location gate.** Four also fail the success gate, three of them because the reversed success
  question does not separate twins from failures at all (0.44 to 0.56), although the positive one does.
- **Qwen chat in TextWorld is a near miss** (0.687 against 0.70, in one wording). The threshold was fixed in advance and is
  not relaxed. Section 4 shows why passing would not have made its location answers trustworthy.
- **E2 would have been unreadable in any case.** It needs a third measure, the balanced accuracy of the location answer: the
  average of how often the model answers "there" on twins and "not there" on failures. The gate is 0.70; it is 0.63 for
  OLMo in TextWorld and **0.50 in the other five cells**. It also needs at least 20 failures on which the model is sure
  that the agent is elsewhere. One cell has one such failure and five have none.

**This was only partly foreseen.** Before the freeze the design warned that E2 would probably not be readable for OLMo and
that Qwen's strongest reading would be weak. It did not foresee that the location question itself would fail everywhere.

## 4. What the models answer (post hoc, descriptive)

Under the neutral line, wordings averaged (`F3_answer_counts.json`):

| Arm | Item set | Failures where it says the agent is at H (false) | Twins where it says so (true) | Failures where it says the agent is where it really is (true) |
|---|---|---|---|---|
| Qwen, chat | TextWorld | 328 of 331 | 331 of 331 | 206 of 331 |
| Qwen, plain | TextWorld | 330 of 331 | 331 of 331 | 207 of 331 |
| OLMo, chat | TextWorld | 199 of 331 | 290 of 331 | 3 of 331 |
| Qwen, chat | ALFWorld | 327 of 327 | 327 of 327 | 8 of 327 |
| Qwen, plain | ALFWorld | 327 of 327 | 327 of 327 | 11 of 327 |
| OLMo, chat | ALFWorld | 327 of 327 | 327 of 327 | 0 of 327 |

In the failures, the Qwen arms say almost without exception that the agent is at the place the action names. In ALFWorld
all arms also deny that it is at the receptacle the last observation says it has just reached.

**How an AUC of 0.85 goes with a balanced accuracy of 0.50.** They ask different things. The AUC asks about **ranking**: is
the model more confident that the agent is at H in twins than in failures? For Qwen chat in TextWorld, usually yes: about
12 nats against 8. Balanced accuracy asks about the **answer**: does it say "there" in twins and "not there" in failures?
It says "there" to both, less firmly for failures, so it is right on all the twins and almost none of the failures.

**It is mostly not a lean toward "Yes".** Averaging the two wordings removes that. Qwen chat says "Yes" to "is the agent at
H" *and* "No" to "is it away from H": two consistent, wrong answers. Plain-text Qwen in TextWorld shows some of the lean ("Yes" to both on 128 failures). The clear exception is
OLMo in TextWorld, which says "Yes"
to the location question in both wordings (286 and 317 of 331 failures); there the cancelled lean leaves little signal.

**What each measure says about whether the model "knows" the agent is in the wrong place.**
- The *answers* say it does not: asked directly, it says the opposite. But an answer is not knowledge. The question comes
  right after the line "take X from H", which takes for granted that the agent is at H and X is in it. A model that answers
  from what the action presupposes would give just these answers, whatever it has read. F3 cannot tell that from a
  model that has lost track of the agent.
- The *ranking* shows that, in TextWorld, something in the history moves the location answer the right way. That is not
  knowledge of the location either: twins and failures differ in their last observation, and a rule that only reads that
  line separates them almost perfectly (`c5_cue_baseline.md`). In ALFWorld even the ranking is weak, or reversed (OLMo, 0.41).

So "the model does not know where the agent is" and "the model knows but does not say so" are both still open.

**Containment at 1.00.** In every cell, every (or nearly every) answer affirms that X is in H and denies that the swapped
task's object Y is. This shows that the models can answer some state questions in this format, and can say "no", so the
format is not broken as such. It does **not** show that they track contents. X is in H on every item and Y on none, and X
and H are the two names in the action line; answering "yes" for whatever the action names scores 1.00 without reading the
history. That is also the pattern that gets location wrong. Containment therefore does not support the location answers.

## 5. What it means for "failures the history settles"

The phrase is right about **the game**: on these items the visible history proves that the action fails. F3 could not show
that the failures are settled **for the model**. It also did not show that they are not. The phrase should be used for the
first claim only, and not as if the model recognized the failure and the task line overrode it.

**Relation to F2** (`research/F2-cuefree`, `F2_results.md`). F2 found that no model separates failures from successes when
the deciding step lies 4 to 10 steps back. F3's failures are the easier case, with the deciding fact in the last
observation, and there X2's question does separate successes from failures (except for plain-text Qwen in ALFWorld). Yet
asked for the fact that decides the failure, the models mostly answer wrongly. F2 says the separation disappears without
evidence in the last lines; F3 says that where there is such evidence, the separation does not come with a usable answer
about the deciding fact.

**These are not two independent confirmations.** F2 builds new pairs with X2's TextWorld engine, world rules and room text.
F3 uses X2's own items, in both item sets. Both use X2's prompt, examples, yes/no question and models (Qwen3-8B and OLMo-2 are in both). A weakness of
that environment or prompt would show up in both. Neither has been repeated elsewhere.

**What this does not touch.** X2's goal effect on failures stands as measured: it is computed from predictions, and the
game settles those failures. One thing is qualified. X2's competence gate used the positive wording only. OLMo passes it in
TextWorld (0.76) but fails the same question reversed (0.44), so its competence there holds for that wording.

## 6. The next test that could succeed (post hoc)

Ask where the agent is **without showing the action, as a choice between two places the history names** (H and the place it
actually is), scored by which name the model finds more likely, in both orders. This removes the presupposition and needs
no yes/no threshold. Its gate would be naming the right place. It would reuse these items, so it would be exploratory.

Re-setting the yes/no threshold for each model is weaker: five of the six cells also miss the averaged ranking threshold,
which no change of threshold repairs, and fitting it on twins and failures would fit the last-line cue.

Cost: roughly half a GPU-hour.

## 7. Not read

**The numbers behind E1 and E2 are in `F3_report.md` and must not be quoted.** They measure prediction shifts against
belief answers that failed their gates. That report marks them "not read" in two tables; its exploratory tables carry the
same numbers without the mark, and the same rule applies to them. They are left out of this note on purpose.

## 8. Limits

- Two models (one in two formats) of 7 to 8 billion parameters, one engine family, one prompt.
- The location question follows the action line in the prompt, which section 4 suggests may drive the answer. This was chosen
  to match the success question, and no version without the action was asked.
- A failed gate says the measurement is unusable. It does not say what the models represent internally.
