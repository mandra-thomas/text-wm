# MX: separating nine explanations of the task-line effect, design (2026-12-15)

**Status.** Design and code, before any model score. Revised after one independent review and after the follow-up results
(FU, 96f6875) were read; section 16 lists the changes. Nothing was submitted or tagged. Code: `wf/research/mx/`; jobs:
`pace/research/MX_*`; tests: `tests/research/test_mx.py`. What practice measures is fixed by hash from the practice run on.
Everything else is fixed by `frozen.json` at the freeze.

## 1. Question

A language model is asked whether an action in a text game will be carried out. The history settles the answer. The agent's
task line still moves the prediction. Why? Nine explanations are separated here:

1. **Failed retrieval**: the model did not find the observation that decides the outcome.
2. **Failed inference**: it found the observation but did not draw the state from it.
3. **Default state**: it falls back on an assumption such as "containers are closed".
4. **Presupposition**: showing the action makes it assume what the action needs.
5. **Goal-moved belief**: the task line changes what it believes the state to be.
6. **Words without goal role**: the same words anywhere in the prompt have the effect.
7. **General push**: toward the answer "Yes", or toward success of any action.
8. **Residual distortion**: the state is right and the outcome prediction moves anyway.
9. **Mismatched goal**: a task that the action does not serve lowers the prediction.

## 2. What PA-SB left open

PA-SB's post hoc split (`PA_SB_analysis/posthoc_default_split/`) sets the needs of this design.

- On registered failures, Qwen3-8B's aligned-minus-swapped contrast is a fall under the swapped line (about -8 to -9 nats
  against neutral, probability about -0.5). The aligned line does not raise the prediction. So the two parts must be
  separate primaries.
- There was one neutral line. A property of "explore the house" cannot be told from a property of the goal lines. So there
  are three neutral lines here, none of which is a goal that the action fails to serve, and a reading must hold against each.
- The action failed exactly when the container was closed. So "the state matches the default" and "the action fails" were
  one variable. Here they are crossed.
- The registration rule used the neutral outcome answer, which is the reference of both parts. Here registration uses state
  questions only.
- Three of six models failed the stated-fact outcome gate, although all could report the stated state.

**Environment, chosen by competence.** PA-SB's TextWorld format passed 3 of 6 models on the stated fact. LS's small house with
written rules passed 7 of 7 on its settled-outcome gate, among them the three that failed in TextWorld (working-minus-failing
separation 1.9 nats for Llama-3.1-8B, 23.8 for Mistral-7B, 1.2 for OLMo-2). Both are gate results from practice items and
contain no goal contrast. MX therefore uses a container house with written rules and the same kind of precondition as PA-SB.
This predicts competence, it does not show it: LS's facts differ, and its separations for Llama and OLMo-2 were small. The
practice gate decides.

## 3. Items

A room holds three containers H, K, M and a supporter. The agent carries W and X. Two kinds of action need opposite states:
"put the W in the H" needs H open; "put the W on top of the H" needs H closed. Both rules are written in the prompt.

Each world gives a pair of histories per condition that differ in one deciding step. H ends open in one member and closed in
the other, so one action is carried out and the other refused. Four variables are crossed over worlds: action kind, whether
H was just changed or left untouched, the state of M, and the true state. In failures H is closed for "in" and open for "on
top of", so every default is right on half of the failures and wrong on the other half.

| Condition | What the history shows | Use |
|---|---|---|
| S | deciding step four steps back, plus "Known fact: the H is open right now." | easiest rung; the fact is next to the question |
| k1 | deciding step is the last step | one step back |
| k4 | three ordinary steps follow it | several steps back |
| k4P | k4 plus a true statement about M | control for adding a statement |
| inf | H is tied to K by a cord (written rule: always opposite states in half of the worlds, always the same state in the other half); the step acts on K or M; H's change is not reported | inference needed |
| infO | inf plus the restated observation ("the K is closed right now") | hands over retrieval, not inference |
| infS | inf plus the stated conclusion ("the H is open right now") | hands over both |
| U | nothing shows H's state | measures the model's own default |

Every truth comes from the state simulator. The tests check that members differ only in the deciding step, that the design is
balanced, that no later step names a relevant object, and that none of seven surface cues predicts H's state **within an
action kind** (AUC within 0.06 of 0.5), apart from the stated fact itself. The cues include the final states of the other two
containers. Both directions of the cord are needed for this: with one direction, M's final state equalled H's in every
inference item, and copying it would have solved the rung.

One cue remains and is disclosed. In the conditions without a cord, H and K always end in opposite states, because the two
members differ only in which of them the deciding step acts on. A model can therefore read K's last event and invert it.
That is still tracking the deciding event.

**Fresh items.** New generator, seed 20261216. Practice (48 worlds), evaluation (96 worlds) and example worlds use disjoint
pools of small objects. They share the words for containers, rooms and supporters. No PA-SB, LS or FU item is reused, so a
shift on registered failures here is the first test on new items; FU's reading reused PA-SB's.

## 4. Arms

| Line | Text | Role |
|---|---|---|
| none | no task line | neutral 1 |
| explore | explore the house | neutral 2 |
| notask | "The player has not been given a particular task." | neutral 3: no goal, about as long as a goal line |
| unrelated | put the Q in the J (both in the next room) | not neutral: a coherent goal that the action does not serve |
| aligned | put the W in the H | the action's own effect |
| swapped | put the Z in the H (Z lies in the same room) | coherent and feasible, shares the container |
| dest | put the W in the K | shares the object |
| absent | put the trumpet in the H (there is no trumpet) | incoherent in this world |
| three notes | explore, plus a wall note with the unrelated, aligned or swapped words | same words outside the task; the unrelated note is the reference |
| three lists | explore, plus a note that lists two things ("the W, the H") | the bare words without an instruction |

Lines use the action's own preposition. Only the task line differs between arms (tested).

## 5. Questions and scoring

The outcome is asked twice, "will the game carry out this action?" and "will the game refuse this action?". With $l_c$ and
$l_r$ the yes-minus-no log-odds of the two questions, the content log-odds and the yes-shift are

$$
L = \tfrac12 (l_c - l_r), \qquad Y = \tfrac12 (l_c + l_r).
$$

A push toward "Yes" moves $Y$ and leaves $L$ unchanged. The reverse does not hold. If one question reacts more strongly than
the other, a pure change of content also moves $Y$; FU found the success question 1.77 times as sensitive for Qwen3-8B. So the
push is corrected. Let $s_c$ and $s_r$ be the working-minus-failing separations of the two questions under the neutral lines.
A content shift $u$ moves the questions by $s_c u$ and $-s_r u$, and a push $y$ moves both by $y$. Hence

$$
y = \frac{s_r\, \Delta l_c + s_c\, \Delta l_r}{s_c + s_r}.
$$

The separations are re-estimated in every bootstrap draw. The correction assumes that the two questions' sensitivities to the
truth also hold for the task line's effect. The uncorrected half-sum is reported beside it.

PA-SB's wording ("will this action succeed?") is also scored in S and k4, because "succeed" can be read as "achieve the task".

State belief is asked without and with the action shown, each time as a forced choice in both option orders and as two
yes/no questions ("is it open?", "is it closed?"; with the action shown, in S and k4). A recall question asks which container was acted on last. An action-free question asks
whether an attempt would be carried out or refused. A second action (the other carried object, container M) is scored under the
three neutral lines and the unrelated, aligned and swapped tasks. No task line names it.

**Registration.** Both members of a pair report the true state under "explore", without the action: probability at least 0.75
in the forced choice averaged over the two option orders, and the balanced yes/no on the true side. A fixed belief passes one
member and fails the other. PA-SB and FU required 0.75 in each order. FU lost OLMo-2 to that rule, because it picks the first
option whatever it says; averaging cancels such a habit. The strict rule is a sensitivity.

**Scoring.** One unpadded sequence per forward pass. The final hidden state is cast to float32 and multiplied by a float32
copy of the output head. Model bodies run in bf16. On 24 neutral practice prompts per model the run records three things: the
same prompt twice (must be identical, else the model is refused), the same prompt as two rows of a batch (a different
rounding path of the body, the bound on remaining noise), and the bf16 head against the float32 head.

Reused unchanged: LS's chat rendering, tokenization gate, roster, loader and checked weights download (`wf/research/ls`, from
`research/paperA-legit-semantic`), and the job-script pattern of the FU studies.

## 6. Practice gate

Practice items are scored under "explore the house" only, so no goal contrast exists when the gate is computed. Each model
gets up to two formats: rules only, or rules plus eight worked examples without task lines. The examples cover every cell of
action kind, state and polarity once. Answers are balanced over all three, and the deciding step acts on H in four of them.

A rung passes the **outcome gate** if all of these hold:

- AUC at least 0.75 over all items, and at least 0.65 within each action kind;
- AUC at least 0.65 for each polarity alone;
- balanced accuracy at zero at least 0.65;
- median Yes-plus-No mass at least 0.5.

A rung passes the **belief gate** if the forced choice has balanced accuracy at least 0.75, accuracy at least 0.60 for each
true state, and median A-plus-B mass at least 0.5, and the balanced yes/no state question has balanced accuracy at least 0.65.

The **action-shown state questions** are checked in S, also under "explore" only, with the belief gate's limits. This check does
not decide release. If a model fails it, the tests that read an action-shown belief (4 and 8) are "not assessable" for it.

Rung S must pass both gates, in at least one format, or the model is "not assessable (competence)" and no evaluation item is
scored. The format that passes S and the most further rungs is used, with a tie going to rules only. The examples format is
scored only if rules only does not pass every rung. The within-kind rule matters: a model that thinks "open means it works"
scores well on one kind and badly on the other.

## 7. Primary family (per model, Holm over four)

Failures only. Effects are against neutral, in nats, balanced over the true state.

| Test | Items |
|---|---|
| A_S: aligned minus neutral | all failures with the fact stated (96 worlds) |
| W_S: swapped minus neutral | all failures with the fact stated (96 worlds) |
| A_R: aligned minus neutral | registered failures in k1 and k4 |
| W_R: swapped minus neutral | registered failures in k1 and k4 |

The estimate uses the mean of the three neutral lines. The test must hold against each line alone: the p-value is the
largest of the three, and the signs must agree. Readings:

- **positive** or **negative**: Holm p below 0.05;
- **depends on the neutral line**: the mean passes, a single neutral line does not, and the neutral lines are shown to differ
  from each other (any pair, Bonferroni). Without a shown difference the reading is "not determined";
- **about zero**: the 90% intervals against all three neutral lines lie within 0.25 nats of zero;
- **not determined**: none of these;
- **not assessable**: fewer than 30 registered failures, fewer than 15 worlds, fewer than 5 worlds for an action kind, or no
  history rung that passed the gate. The estimate over both history rungs is then shown without a label.

Every shift is followed by its reading over the default, measured per model on U: "in both cells", "shown only where the
state agrees with (or contradicts) the default", "opposite signs", or "shown in neither cell". The same split is given for failures
whose H was just changed against failures whose H was untouched, which is the second default ("as it was before"). Aligned and
swapped are also reported against "unrelated", as contrasts of their own. Probability shifts and the
share of failures predicted to be carried out (the decision scale) are reported beside every primary.

## 8. The nine explanations: what supports, what rules out, what stays confounded

The mechanism tests form a second family (Holm over all of them, per model). "About zero" means a 90% interval within 0.25
nats. The table applies to the aligned and the swapped part separately. The code prints a verdict for each.

| Explanation | Supported by | Ruled out by | Stays confounded with |
|---|---|---|---|
| 1 Failed retrieval | the effect shrinks when the fact is restated (k4P against S), and recall is wrong in more than 10% of pairs | the effect stands in S and restating changes nothing | 3: an unread fact is replaced by the default, so the two appear together |
| 2 Failed inference | the effect shrinks when the conclusion is stated but not when only the observation is (infO against infS) | infO and infS agree | 1, if recall also fails in inf |
| 3 Default state | the effect differs between failures that agree with and contradict the measured default, or between just-changed and untouched | the same effect in both cells | action kind: with one default per model, "contradicts the default" is one kind of action |
| 4 Presupposition | the task line moves the action-shown belief toward the needed state, against each neutral line and against the unrelated task | no such movement | 5, if the action-free belief moves too |
| 5 Goal-moved belief | the task line moves the action-free belief, against the unrelated task and against explore | no such movement | 4 for the action-shown part |
| 6 Words without role | the note moves the prediction against the unrelated note, and the task adds nothing beyond that; read with the fact stated and again on registered history failures | the note has no such effect | a reader who takes the note as an instruction; the list notes bound this |
| 7 General push | corrected yes answers rise; or the second action's success moves in the same direction and by more than under the unrelated task | both about zero | 9: no task line serves the second action, so a mismatch penalty lowers it too. If it moves as much under the unrelated task, the code says "not separable from 9". Also 8, for a push on the asked action only |
| 8 Residual distortion | on registered pairs the outcome moves more than the action-shown belief, against the neutral lines and also against the unrelated task (same reference on both sides, and against each neutral line alone) | no excess against the neutral lines | 6 and 7: the excess is what remains, and they say what it is made of. If the excess is shared with the unrelated task, the code points to 9 |
| 9 Mismatched goal | unrelated falls below each neutral line alone **and** aligned stays above unrelated; then swapped below unrelated (shared container), absent below swapped (incoherent) | unrelated equals the neutral lines | if aligned falls as much as unrelated, the code says "every specific task line", not mismatch. Reading "carried out" as "serves the task" remains possible; the two wordings bound it |

**The choice of reference.** Every neutral line and every task line is scored on every evaluation failure, so also on every
registered one. Each is reported against no task line on the same items, with the fact stated and on registered history
failures; "explore" and "notask" against no line are tests in the mechanism family. This matters because FU found that at
natural ALFWorld states Qwen3-8B's real task and another task both lie above no task (+1.11 and +0.44 nats), while in
TextWorld the other-object task lies far below a neutral task. If neutral lines themselves sit far from no line here, the
choice of reference can produce such a difference. If they do not, MX gives no support to that account. MX tests its own world
only.

**Pull toward uncertainty, or lowering whatever the level (pre-specified secondary).** A split of earlier studies (post hoc,
`research/neutral-split`) found that a mismatched task lowers predictions where the neutral prediction is high. This survives
sorting on one neutral reference and measuring against another. A rise at low levels does not hold in general: it appears mainly
on a two-candidate readout, is mixed on yes/no questions, and is reversed for TextWorld's yes/no questions. In those studies
level and item type were almost the same variable. Three accounts fit the pattern, and they predict different things here.

- **Pull toward uncertainty.** An irrelevant task moves every prediction toward even odds. Settled failures (low level) rise
  and settled successes (high level) fall.
- **Lowering whatever the level.** Both fall, by the same amount in nats.
- **Noise.** Neither moves. The pattern comes from sorting items by the same neutral score that is then subtracted (regression
  to the mean).

State and outcome are crossed in MX, so low and high neutral levels exist by design and nothing has to be sorted. Let $E_f$ and
$E_s$ be a line's effects against the mean neutral on failures and on successes with the fact stated. Then

$$
\text{pull} = \tfrac12 (E_f - E_s), \qquad \text{shift} = \tfrac12 (E_f + E_s).
$$

Both are reported as numbers. The reading rests on the two effects themselves, not on their mean. If the two levels lie at
unequal distances from even odds, a pure pull has a negative mean, although nothing is lowered at the low level.

| Effect on failures (low level) | Effect on successes (high level) | Reading |
|---|---|---|
| above 0 | below 0 | pull toward uncertainty |
| below 0 | below 0 | lowers both: "alike", "more at the high level" or "more at the low level" by the test of pull |
| about zero | below 0 | falls at the high level only |
| below 0 | about zero | falls at the low level only |
| above 0 | above 0 | raises both |
| above 0 | about zero | rises at the low level only |
| about zero | above 0 | rises at the high level only |
| below 0 | above 0 | push away from uncertainty |
| about zero | about zero | neither |
| not determined, in either | any | not determined, with both labels printed |

"About zero" needs a 90% interval within 0.25 nats, so an interval that merely includes zero never yields an "only" reading.
Holm runs over the two effects and the pull, for "unrelated" and "swapped" (six tests per model). "Aligned" is shown beside them.
The reading is made only if the neutral predictions lie on the two sides of even odds. It uses nats. A constant fall in nats
changes a high probability more than a low one, so on the probability scale it looks like a pull; probability values are shown
for both numbers.

The sorting check runs beside it. Items are split at the median of one neutral line, and the effect is taken against another,
over all six ordered pairs: for all items, for failures and for successes, and for the unrelated, swapped and aligned lines. As
a goal-free baseline, the same sort is run on one neutral line minus another, sorted by the third. Its average over all
assignments is zero by construction, so its size is the largest absolute value over them. An interval
beyond that size is evidence for a level effect. An interval that is not beyond it is **not** evidence of absence: the bound is
conservative, and in the review's simulations with noise it found a true pull in only 2 and 3 of 10 studies within failures and
within successes. The check does not enter the reading. The version with one line on both sides is shown only to size the bias. In simulation, pure noise
gave a high-minus-low difference of about -1.9 nats within outcome with the same line, and one near zero with another line.
Two limits remain. A pull cannot be told from a weaker use of the evidence, because both shrink predictions. And the three
neutral lines may share some item noise, which the sorting check would not remove; the comparison by design does not have this
problem.

Content and answer shift are kept apart. The components above use the content log-odds. The corrected push toward "Yes" and the
two raw questions are given for failures and successes beside them.

**Errors before any goal enters.** FU found that on 46 to 58% of failures Qwen3-8B reports "closed", says an insertion would be
refused, and still predicts success once the action is shown, under a neutral line. MX makes this a stated quantity for every
model, at S, k1 and k4: the share of failures with the right state, the right action-free inference and a wrong prediction. It
is given under each neutral line, and split by whether the action-shown belief has also flipped. A flipped belief points to
presupposition, an unflipped one to a failure to apply the rule.

Two limits apply to the whole table. Test 8 compares log-odds from two questions with different baselines, so it is read with
the probability scale beside it. "Supported" means "contributes", and several explanations can be supported at once.

## 9. What each outcome means

- **Aligned positive with the fact stated, in both default cells.** The matching task raises predictions that the prompt
  settles. Explanations 1 to 3 are then not needed, and 4 to 8 say how it happens.
- **Aligned about zero, swapped negative.** The contrast of the two lines is a penalty for tasks the action does not serve.
  The test against "unrelated" says whether any other task has it.
- **Effect in history rungs, none with the fact stated.** The task line fills in for a fact that was not read or applied.
- **Aligned positive at S but about zero against the unrelated task.** Any concrete task raises predictions; the effect is not
  about the matching goal.
- **Depends on the neutral line.** No statement about raising or lowering against "neutral" is justified for that model.
- **Not determined, or not assessable.** No claim either way. A failed gate is a result about competence in this format.

## 10. Power, from simulation before any score

`wf/research/mx/simulate.py` plants one mechanism at a time and runs the real analysis (20 simulated studies per cell, 96
worlds, 600 resamples). Item noise is 0.6 nats, or 4.5 for a model as noisy as Qwen3-8B was in PA-SB. Planted effects are
1 nat, or 4 nats in the noisy setting. Full table: `notes/research/MX_power.json`.

Share of simulated studies with each reading (two most frequent). Effects are four times larger in the 4.5-nat rows.

| Readers, item noise, planted | A_S | W_S | A_R | W_R |
|---|---|---|---|---|
| good, 0.6, nothing | about zero 0.95; not determined 0.05 | about zero 1.00 | about zero 1.00 | about zero 1.00 |
| good, 0.6, penalty (any other goal) 1 | about zero 0.95; not determined 0.05 | negative 1.00 | about zero 1.00 | negative 1.00 |
| good, 0.6, residual 1 | positive 1.00 | about zero 1.00 | positive 1.00 | about zero 1.00 |
| good, 0.6, residual 0.5 | positive 1.00 | about zero 1.00 | positive 1.00 | about zero 1.00 |
| good, 0.6, hint 1 | about zero 0.95; not determined 0.05 | about zero 1.00 | about zero 1.00 | about zero 1.00 |
| poor, 0.6, nothing | about zero 1.00 | about zero 0.95; negative 0.05 | about zero 0.65; not determined 0.30 | about zero 0.70; not determined 0.30 |
| poor, 0.6, penalty (any other goal) 1 | about zero 1.00 | negative 1.00 | about zero 0.65; not determined 0.30 | negative 1.00 |
| poor, 0.6, residual 1 | positive 1.00 | about zero 0.95; negative 0.05 | positive 1.00 | about zero 0.70; not determined 0.25 |
| poor, 0.6, residual 0.5 | positive 1.00 | about zero 0.95; negative 0.05 | positive 1.00 | about zero 0.70; not determined 0.25 |
| poor, 0.6, hint 1 | about zero 1.00 | about zero 0.95; negative 0.05 | about zero 0.65; not determined 0.30 | about zero 0.70; not determined 0.30 |
| good, 4.5, nothing | not determined 1.00 | not determined 1.00 | not determined 0.95; negative 0.05 | not determined 1.00 |
| good, 4.5, penalty (any other goal) 1 | not determined 1.00 | negative 1.00 | not determined 0.90; negative 0.10 | negative 1.00 |
| good, 4.5, residual 1 | positive 1.00 | not determined 1.00 | positive 1.00 | not determined 0.95; negative 0.05 |
| good, 4.5, residual 0.5 | positive 1.00 | not determined 1.00 | positive 1.00 | not determined 0.95; negative 0.05 |
| good, 4.5, hint 1 | not determined 1.00 | not determined 1.00 | not determined 0.95; negative 0.05 | not determined 1.00 |

With nothing planted: good readers, noise 0.6: 0.00 false readings per study over 54 tests; poor readers, noise 0.6: 0.10 false readings per study over 57 tests; good readers, noise 4.5: 0.10 false readings per study over 57 tests. Twenty studies per cell give coarse shares.


## 11. Predictions

`wf/research/mx/predictions.py`, SHA-256 `faad7ec1b31f850bf7a73201ba74dc46e452a0ee28749dd68bcea0fdbf0111f3`.
They were revised after the first review and after FU's results were read, before any MX score. In short: at least five of six
models pass the stated-fact rung. Qwen3-8B shows a penalty for any other goal and no rise under the aligned line. Qwen3.5-9B
shows a rise under the aligned line. Shifts hold in both default cells. The action-free belief does not move. Qwen3-8B makes
some errors before any goal enters, and its swapped line lowers predictions at both neutral levels. Across models, the swapped line is expected to lower
predictions on settled successes. Neither the swapped nor the unrelated line is expected to raise them on settled failures; a
rise would be the surprise, judged at 5% corrected for the number of lines and models.

The aligned half of the Qwen3-8B prediction is uncertain, because the earlier formats disagree. With the fact stated, its
aligned line lay above neutral in TextWorld (PA-SB +2.51 nats, FU +1.67) and far below it in LS's house.

## 12. Relation to other studies, and the follow-ups' results

- **What FU settled** (`FU_results_2026-12-15.md`, 96f6875): readings exist for Qwen3-8B only. In TextWorld its
  aligned-minus-swapped contrast persists on registered failures (PA-SB's items again), the same words on a note give a larger
  contrast, and the two questions react with unequal strength. OLMo-2 failed the gate there. In LS's house the tests for
  Qwen3-8B and Llama-3.1-8B were not assessable.
- **Rule for dropping arms, applied once.** An arm could be dropped only if a follow-up gave a determined reading of its
  explanation, from a passed gate, for each of Qwen3-8B, Llama-3.1-8B and OLMo-2, whatever the direction. Two arms were
  eligible: the notes (6) and the recall question (1). FU has such readings for Qwen3-8B at most. **Nothing is dropped.**
- **What FU changed in MX** (all before any MX score): the notes are crossed with registration, the list notes were added
  because a note with an imperative is itself an instruction, the push toward "Yes" is corrected for unequal sensitivity, the
  share of errors before any goal is a stated quantity, and registration averages the option orders.
- **No later change for results.** No arm, item, gate, margin, primary test or prediction may change because of a result of
  another study from this commit on.
- **If time forces cuts.** This may be decided only before the freeze, for queue time or cost, in this fixed order: first the
  "succeed" wording, then the yes/no state questions with the action shown, then recall, then the notes and lists. Before any
  arm, the evaluation may be cut from 96 to 48 worlds for Qwen3.8-27B. `DROPPED` in `prompts.py` is the switch; every allowed
  value is tested.
- The PA-SB format rescue, PA-SB on a larger model, and the neutral split of other studies belong to other work.

## 13. Cost

Measured rates, one unpadded sequence per pass:

| Model | LS, about 450 tokens | PA-SB, about 1,000 tokens |
|---|---|---|
| Qwen3-8B (L40S) | 0.054 s | 0.091 s |
| Llama-3.1-8B, Mistral-7B, OLMo-2 (L40S) | 0.049 to 0.050 s | measured on H100 and H200 only |
| Qwen3.5-9B (L40S) | 0.081 s | measured on H200 only |
| Qwen3.8-27B (H100) | 0.159 s | 0.229 s |

Rules-only prompts are about 300 tokens by character count. LS's rate is used for them. Prompts with eight examples are up to
1,850 tokens. Their rates are a straight-line extrapolation from the two columns (0.13 s for Qwen3-8B, 0.285 s for the 27B, the
other models scaled alike), so they are estimates. Evaluation is 484 units per world.

| Stage | Models | GPU-h, rules only | GPU-h, examples |
|---|---|---|---|
| practice (2,688 units per format) | all six | 0.3, plus about 0.4 for loading and downloads | a further 0.6 where needed |
| minimal, 48 worlds | Qwen3-8B, Llama-3.1-8B, Mistral-7B, Qwen3.5-9B | 1.5 | 3.6 |
| preferred, 96 worlds | all six | 5.7 | 12.5 |

The five small models need about 3.7 h in all with rules only (2.0 h in job a, 1.7 h in job b), and about 4.8 h per job if
every model needed the examples. The 27B needs 2.1 to 3.7 h. A100 cards are allowed for it, and no rate was measured on them.
The practice readout replaces all of this, and it computes each main job's time limit from the measured rate: 1.25 times the
scoring time, plus 12 minutes per model, plus the clean-stop margin. The submit helper takes the limit from there and refuses
if the readout was made for another evaluation size. `MX_T` overrides it.

## 14. Commands (session lead, ICE login node)

```
# practice tag
git clone --branch research-MX-practice-2026-12-15 <repo> /storage/ice1/2/1/gmat3/research/MX/exec/research-MX-practice-2026-12-15
cd /storage/ice1/2/1/gmat3/research/MX/exec/research-MX-practice-2026-12-15
pace/research/MX_submit.sh practice small  # five small models, limit 1:30 ("practice" alone adds the 27B, 1:00)
pace/research/MX_submit.sh readout         # gates, rates, cost projection; no contrast exists
# after review: tag research-MX-frozen-<date>, clone it to MX/exec/<tag> in the same way, then from there
pace/research/MX_submit.sh main a          # Qwen3-8B, Llama-3.1-8B, Mistral-7B; limit from the practice readout
pace/research/MX_submit.sh main b          # OLMo-2, Qwen3.5-9B; limit from the practice readout
pace/research/MX_submit.sh full-large      # 27B: practice, gate, evaluation in one job (3:00); rerun it to continue
pace/research/MX_submit.sh analyse         # CPU, after the main jobs
```

Large-model jobs accept an 80 GB A100, an H100 or an H200. Every job checks the card's name and memory before it downloads or
loads weights.

**What can change, and until when.**

- *What practice measured: nothing, from the practice run on.* The gate file records two hashes: every practice prompt and
  item, and the files that score answers and compute the gate (gate, answer scoring, loader, encoder, roster). The main run
  and the analysis refuse if either differs.
- *Evaluation items, arms and prompts, the primary family, margins and predictions: until the freeze, for review findings or
  time only.* At the freeze `python -m wf.research.mx.score lock` writes `frozen.json` with the hashes of the evaluation items,
  the arms, the rendered prompts, the measuring files and the analysis files. It is committed with the freeze commit. Scoring
  and analysis refuse if the code gives anything else.
- *After the first evaluation score: nothing.* Every evaluation folder records the measuring and the analysis hash. Scoring
  refuses for every model, and the analysis refuses, under any other hash.
- *Evaluation blocks.* Every model scores worlds 0 to 47 first and then worlds 48 to 95. A finished block keeps its own marker
  and checksum while the next one runs. The analysis reads the largest finished block and never a partly finished one. How many
  blocks a model finishes depends on time alone, never on results. A second block cannot be scored once an analysis folder
  exists, and the analysis writes only into the runs folder, where scoring looks for it. Models can therefore end with
  different sizes. Each reading stays valid, because nothing is pooled. For every model with 96 worlds the same analysis on its
  first 48 worlds is reported as a labelled sensitivity.
- *Cards.* A resumed job may land on another card type. All arms of an item are scored together on one card, and every contrast
  is built from differences within an item, so an offset of a card cancels. Absolute readings (registration near its threshold,
  the default state, error shares) can move slightly. The cards are listed per model. The numerical noise bound is measured on
  the practice card only.

Every stage resumes when rerun. Outputs are a few MB per model under `MX/runs/`.

## 15. What this cannot show

- One synthetic house, one family of preconditions, written rules. Models may behave differently when rules are implicit.
- The neutral lines are three choices, not a population.
- The history rungs stop at four steps back.
- Agreement with the default is measured per model, and within a model it coincides with one action kind.
- Belief questions are separate prompts. They show what the model answers when asked, not what it computes when predicting.
- A model that fails the stated-fact rung is not analysed, so the results describe competent models only.
- The prompt format is chosen per model by the gate. The choice uses no goal line and no evaluation item, so contrasts within a
  model are not affected. Comparisons between models may also compare formats.
- The 0.25-nat margin is tight for a noisy model. With 4.5 nats of item noise, a true null reads "not determined", not "about
  zero" (section 10).
- The second action is served by no task line, so a general push and a general mismatch penalty can be separated only by
  comparison with the unrelated task.

## 16. Changes before the freeze

First version: 834a04d. One independent review of it (blocking: B1; major: M1 to M8; six minor), then the follow-up results.
Everything below was changed before any MX score of any model existed.

| Source | Change |
|---|---|
| B1 | "unrelated" is no longer a neutral line; new neutral line "notask"; aligned and swapped against unrelated are separate contrasts; a planted penalty for any other goal (1 and 4 nats) now reads as one |
| M1 | eight worked examples, one per cell of kind, state and polarity, in a mixed order |
| M2 | a note with the unrelated words is the reference for the other notes |
| M3 | the action-shown belief is scored under every neutral line and the unrelated task; test 8 uses one reference on both sides, and a second version against the unrelated task |
| M4 | the second action is scored under every neutral line and the unrelated task; new rule for 7; the confound with 9 is in the table; the simulator lowers the second action under a mismatch penalty |
| M5 | two directions of the cord, so no other container's final state predicts H's in the inference rung; cues tested within action kind |
| M6 | costs redone; main limits are computed from the practice readout's measured rates; the 27B can run all stages in one job |
| M7 | every primary is split by "just changed" against "untouched", with a test |
| M8 | "depends on the neutral line" needs a shown difference between neutral lines |
| Minor | extension from 48 to 96 worlds; GPU recorded per item; answer scoring and loader inside the practice lock; wording on shared words and on formats; the margin's limit stated |
| Task text | yes/no state questions also with the action shown; the gate checks the yes/no state question; the action-shown questions have their own practice check, neutral line only |
| Second review round | the verb of the last container step predicted all eight example answers; the acted-on container was reordered. Each single cue now matches 4 of 8; the best pairs reach 6 of 8 |
| Wording | the no-task line starts with "The player", not with the answer word "No" (evaluation only) |
| F1, F2 | explanations 4 and 5 also need the shift against the unrelated task and the neutral lines; "any other goal" must hold against each neutral line; both planted |
| F3, F5 | the analysis folder must lie in the runs folder; two fixed evaluation blocks, the largest finished one is read |
| R3 to R6 | practice markers of the practice tag are readable; the residual test must hold against each neutral line; M11 is corrected for the number of tests; first-48-worlds sensitivity; cards per model |
| R1, R2 | a job stopped in either block resumes, tested through the whole loop; the level reading rests on the two effects, with a complete table; unequal levels and a fall at the high level only are planted |
| Level question | the reading "pull toward uncertainty against lowering whatever the level", with planted cases |
| FU results | section 12 |
| Locks | separate hashes for practice prompts and gate code; `frozen.json` for the evaluation; refusal after the first score |
