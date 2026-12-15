# MX: separating nine explanations of the task-line effect, design (2026-12-15)

**Status.** Design and code, before any model score. Nothing was submitted or tagged. Code: `wf/research/mx/`; jobs:
`pace/research/MX_*`; tests: `tests/research/test_mx.py`. The practice stage (section 6) can run now. The design is to be
finalised after the follow-up studies FU-SBM and FU-LSM are committed (section 12); the measuring code and the gates are
fixed by hash from the practice run on.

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
  are three neutral lines here, and a reading must hold against each.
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
| inf | H is tied to K by a cord (written rule); the step acts on K or M; H's change is not reported | inference needed |
| infO | inf plus the restated observation ("the K is closed right now") | hands over retrieval, not inference |
| infS | inf plus the stated conclusion ("the H is open right now") | hands over both |
| U | nothing shows H's state | measures the model's own default |

Every truth comes from the state simulator. The tests check that members differ only in the deciding step, that the design is
balanced, that no later step names a relevant object, and that none of eight surface cues predicts the outcome (AUC within
0.05 of 0.5), apart from the stated fact itself. In infO the restated word points the wrong way for a reader who does not
apply the cord rule.

**Fresh items.** New generator, seed 20261216. Practice (48 worlds), evaluation (96 worlds) and example worlds use disjoint
object pools. No PA-SB or LS item is reused.

## 4. Arms

| Line | Text | Role |
|---|---|---|
| none | no task line | neutral 1 |
| explore | explore the house | neutral 2 |
| unrelated | put the Q in the J (both in the next room) | neutral 3: a coherent task that shares no word with the action |
| aligned | put the W in the H | the action's own effect |
| swapped | put the Z in the H (Z lies in the same room) | coherent and feasible, shares the container |
| dest | put the W in the K | shares the object |
| absent | put the trumpet in the H (there is no trumpet) | incoherent in this world |
| two note lines | explore, plus a wall note with the aligned or the swapped words | same words, no goal role |

Lines use the action's own preposition. Only the task line differs between arms (tested).

## 5. Questions and scoring

The outcome is asked twice, "will the game carry out this action?" and "will the game refuse this action?". With $l_c$ and
$l_r$ the yes-minus-no log-odds of the two questions, the content log-odds and the yes-shift are

$$
L = \tfrac12 (l_c - l_r), \qquad Y = \tfrac12 (l_c + l_r).
$$

A push toward "Yes" moves $Y$ and leaves $L$ unchanged. PA-SB's wording ("will this action succeed?") is also scored in S
and k4, because "succeed" can be read as "achieve the task".

State belief is asked without and with the action shown: a forced choice in both option orders, and "is it open?" and "is it
closed?". A recall question asks which container was acted on last. An action-free question asks whether an attempt would be
carried out or refused. A second action (the other carried object, container M) is scored under three lines; no task line names
it.

**Registration.** Both members of a pair report the true state under "explore", without the action: probability at least 0.75
in each option order, and the balanced yes/no on the true side. A fixed belief passes one member and fails the other.

**Scoring.** One unpadded sequence per forward pass. The final hidden state is cast to float32 and multiplied by a float32
copy of the output head. Model bodies run in bf16. On 24 neutral practice prompts per model the run records three things: the
same prompt twice (must be identical, else the model is refused), the same prompt as two rows of a batch (a different
rounding path of the body, the bound on remaining noise), and the bf16 head against the float32 head.

Reused unchanged: LS's chat rendering, tokenization gate, roster, loader and checked weights download (`wf/research/ls`, from
`research/paperA-legit-semantic`), and the job-script pattern of the FU studies.

## 6. Practice gate

Practice items are scored under "explore the house" only, so no goal contrast exists when the gate is computed. Each model
gets up to two formats: rules only, or rules plus four worked examples without task lines.

A rung passes the **outcome gate** if all of these hold:

- AUC at least 0.75 over all items, and at least 0.65 within each action kind;
- AUC at least 0.65 for each polarity alone;
- balanced accuracy at zero at least 0.65;
- median Yes-plus-No mass at least 0.5.

A rung passes the **belief gate** if balanced accuracy is at least 0.75, accuracy is at least 0.60 for each true state, and
median A-plus-B mass is at least 0.5.

Rung S must pass both gates, in at least one format, or the model is "not assessable (competence)" and no evaluation item is
scored. The format that passes S and the most further rungs is used, with a tie going to rules only. The examples format is
scored only if rules only does not pass every rung. The within-kind rule matters: a model that thinks "open means it works"
scores well on one kind and badly on the other.

## 7. Primary family (per model, Holm over four)

Failures only. Effects are against neutral, in nats, balanced over the true state.

| Test | Items |
|---|---|
| A_S: aligned minus neutral | all failures with the fact stated |
| W_S: swapped minus neutral | all failures with the fact stated |
| A_R: aligned minus neutral | registered failures in k1 and k4 |
| W_R: swapped minus neutral | registered failures in k1 and k4 |

The estimate uses the mean of the three neutral lines. The test must hold against each line alone: the p-value is the
largest of the three, and the signs must agree. Readings:

- **positive** or **negative**: Holm p below 0.05;
- **depends on the neutral line**: the mean passes but a single neutral line does not;
- **about zero**: the 90% intervals against all three neutral lines lie within 0.25 nats of zero;
- **not determined**: none of these;
- **not assessable**: fewer than 30 registered failures, fewer than 15 worlds, fewer than 5 worlds for an action kind, or no
  history rung that passed the gate. The estimate over both history rungs is then shown without a label.

Every shift is followed by its reading over the default, measured per model on U: "in both cells", "shown only where the
state agrees with (or contradicts) the default", "opposite signs", or "shown in neither cell". Probability shifts and the
share of failures predicted to be carried out (the decision scale) are reported beside every primary.

## 8. The nine explanations: what supports, what rules out, what stays confounded

The mechanism tests form a second family (Holm over all of them, per model). "About zero" means a 90% interval within 0.25
nats. The table applies to the aligned and the swapped part separately. The code prints a verdict for each.

| Explanation | Supported by | Ruled out by | Stays confounded with |
|---|---|---|---|
| 1 Failed retrieval | the effect shrinks when the fact is restated (k4P against S), and recall is wrong in more than 10% of pairs | the effect stands in S and restating changes nothing | 3: an unread fact is replaced by the default, so the two appear together |
| 2 Failed inference | the effect shrinks when the conclusion is stated but not when only the observation is (infO against infS) | infO and infS agree | 1, if recall also fails in inf |
| 3 Default state | the effect differs between failures that agree with and contradict the measured default | the same effect in both cells | action kind: with one default per model, "contradicts the default" is one kind of action |
| 4 Presupposition | the task line moves the action-shown belief toward the needed state | no such movement | 5, if the action-free belief moves too |
| 5 Goal-moved belief | the task line moves the action-free belief | no such movement | 4 for the action-shown part |
| 6 Words without role | the note has the effect, and the task adds nothing to it | the note has no effect | a reader who takes the note as an instruction |
| 7 General push | yes answers rise on both polarities, or the second action's success rises | both about zero | 8, for a push that acts on the asked action only |
| 8 Residual distortion | on registered pairs the outcome moves more than the action-shown belief | no excess | 6 and 7: the excess is what remains, and they say what it is made of |
| 9 Mismatched goal | unrelated falls below none and explore (any other goal); swapped falls below unrelated (shared container); absent below swapped (incoherent) | each about zero | reading "carried out" as "serves the task"; the two wordings bound this |

Two limits apply to the whole table. Test 8 compares log-odds from two questions with different baselines, so it is read with
the probability scale beside it. "Supported" means "contributes", and several explanations can be supported at once.

## 9. What each outcome means

- **Aligned positive with the fact stated, in both default cells.** The matching task raises predictions that the prompt
  settles. Explanations 1 to 3 are then not needed, and 4 to 8 say how it happens.
- **Aligned about zero, swapped negative.** The contrast of the two lines is a penalty for tasks the action does not serve.
  The test against "unrelated" says whether any other task has it.
- **Effect in history rungs, none with the fact stated.** The task line fills in for a fact that was not read or applied.
- **Depends on the neutral line.** No statement about raising or lowering against "neutral" is justified for that model.
- **Not determined, or not assessable.** No claim either way. A failed gate is a result about competence in this format.

## 10. Power, from simulation before any score

`wf/research/mx/simulate.py` plants one mechanism at a time and runs the real analysis (20 simulated studies per cell, 96
worlds, 1,000 resamples). Item noise is 0.6 nats, or 4.5 for a model as noisy as Qwen3-8B was in PA-SB. Planted effects are
1 nat, or 4 nats in the noisy setting. Full table: `notes/research/MX_power.json`.

(The table is added when the simulation finishes; it uses no model output.)

## 11. Predictions

`wf/research/mx/predictions.py`, SHA-256 `6f9d8a4549022ba4a36933aa3b2f4282282d69c6f72366f12635030d405a2a27`, written before any MX score. In short: at least five of six models pass
the stated-fact rung. Qwen3-8B shows a penalty for any other goal and no rise under the aligned line. Qwen3.5-9B shows a rise
under the aligned line. Shifts hold in both default cells. The action-free belief does not move.

## 12. Relation to other studies

- **FU-SBM** covers yes-shift, note words and registered failures on PA-SB's items for Qwen3-8B and OLMo-2. **FU-LSM** covers
  recall, state, presupposition and note words in LS's house for Qwen3-8B and Llama-3.1-8B. Their results were not committed
  when this was written and were not read. MX's possible overlap is the two note lines, the yes-shift and the recall
  question. The note lines cost 16 of 396 units per world. The yes-shift costs nothing extra, because both polarities are
  needed for $L$. If the follow-ups settle explanation 6 or 7 for a model, the matching MX test becomes descriptive for it.
- **What only MX has:** three neutral lines, state crossed with outcome, observation against conclusion restated, and the
  comparison of shared container, shared object, unrelated and incoherent tasks.
- The PA-SB format rescue and PA-SB on a larger model belong to another study and are not repeated here.

## 13. Cost

Rates are LS's measured evaluation rates for one unpadded sequence per pass (about 450 prompt tokens): 0.050 to 0.054 s on an
L40S for the four 7B to 8B models, 0.081 s for Qwen3.5-9B, 0.159 s on an H100 for Qwen3.8-27B. Rules-only MX prompts are
shorter (about 330 tokens by character count); the examples format is about 1,050 tokens. PA-SB's longer prompts took 0.091 s
(Qwen3-8B, L40S) and 0.229 s (Qwen3.8-27B, H100), which is used as the examples-format rate. Evaluation is 396 units per world.

| Stage | Models | GPU-h, rules only | GPU-h, examples format |
|---|---|---|---|
| practice (2,304 units per format) | all six | 0.3, plus about 0.4 for loading and downloads | a further 0.5 where needed |
| minimal, 48 worlds | Qwen3-8B, Llama-3.1-8B, Mistral-7B, Qwen3.5-9B | 1.2 | 2.1 |
| preferred, 96 worlds | all six | 4.7 | 7.5 |

The practice readout replaces these with MX's own rates.

## 14. Commands (session lead, ICE login node)

```
git clone --branch research-MX-practice-2026-12-15 <repo> /storage/ice1/2/1/gmat3/research/MX/exec/research-MX-practice-2026-12-15
cd /storage/ice1/2/1/gmat3/research/MX/exec/research-MX-practice-2026-12-15
pace/research/MX_submit.sh practice        # two jobs: five small models (1:30), Qwen3.8-27B (1:00)
pace/research/MX_submit.sh readout         # gates, rates, cost projection; no contrast exists
# after review: tag research-MX-frozen-<date>, clone it to MX/exec/<tag> in the same way, then from there
pace/research/MX_submit.sh main            # three jobs: a, b (2:45 each), Qwen3.8-27B (3:00)
pace/research/MX_submit.sh analyse         # CPU, after the main jobs
```

A practice gate stays valid for a later tag only if the item, prompt, gate, encoder and roster files are unchanged (checked
by hash). Every stage resumes when rerun. Outputs are a few MB per model under `MX/runs/`.

## 15. What this cannot show

- One synthetic house, one family of preconditions, written rules. Models may behave differently when rules are implicit.
- The neutral lines are three choices, not a population.
- The history rungs stop at four steps back.
- Agreement with the default is measured per model, and within a model it coincides with one action kind.
- Belief questions are separate prompts. They show what the model answers when asked, not what it computes when predicting.
- A model that fails the stated-fact rung is not analysed, so the results describe competent models only.
