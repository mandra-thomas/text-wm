# F2 results: no model separates successes from failures when the evidence is not in the last observations (2026-12-11)

**Status.** Run of the design frozen at `research-F2-design-frozen-2026-12-11` (95eaf9d, `notes/research/F2_cuefree_design.md`;
no deviation). The primary family (cue-free pairs, yes/no question) is confirmatory, pre-specified; everything else
here is exploratory. Cue gate job 7688994 (pass), smoke 7688995, smoke gate 7688996 (pass), full runs 7688997 (Qwen,
Llama) and 7688998 (Mistral, OLMo), analysis 7688999. All four models' scores are complete. Outputs: ICE `research/F2/`
(metrics: `analysis/metrics.json`). The automatic report is copied verbatim to `F2_report.md`. Cost: about 1.7 GPU-h, under the
cap of 4.

**How to read the intervals.** Every interval is over the 480 worlds, for one model. None is an interval over models.

## 1. The finding

**No model passes the competence gate on the cue-free pairs, so the goal effect on failures (C1), the discrimination
cost (C2) and the within-pair margin are not read.** This is the pre-specified outcome "no competent model". The gate
asked for an AUC of at least 0.70 between successes and failures under a neutral task line; the four models reach
0.49 to 0.54. The 0.75 sensitivity and the aligned-against-neutral sensitivity give the same outcome.

F2 therefore neither finds nor rules out a discrimination cost: there was almost no discrimination for the goal to
change.

**Why the models fail is not established.** They may not track the state. But the histories are odd (steps that do
nothing, repeated opening and closing), and none of the prompt's three examples has any history before its action.
Either could produce the same failure.

## 2. What was asked, and the conditions in plain words

C2 asks whether naming an action's object in the task line raises predicted success more on failing actions than on
matched succeeding ones. X1 and X2 tested it on success twins. A rule that only reads the last observation separates
those twins almost perfectly (`c5_cue_baseline.md`), so being able to tell them apart may mean no more than reading the
last line. F2 removes that line.

- **Cue-free pairs (primary; 480).** Two histories that differ in two steps. In the failure, the agent closes the
  container that holds the object; in the success, it closes a different one. (Each also makes one step that does
  nothing, so both name everything equally often.) The last 3 to 8 steps are identical, so the deciding step lies 4
  to 10 steps back. The action is then to take the object from its container. Before any scoring, 25 surface
  heuristics and their combination gave an AUC of exactly 0.500 on these pairs.
- **Revealed pairs (exploratory; 480).** The same histories plus a last step that examines the container. The reply
  shows the object inside (success) or says the container is closed (failure).
- **Task lines.** Aligned (names the action's object), swapped (names an object in a third container that both
  histories treat alike), neutral ("explore the house").
- **Readouts.** The yes/no question (primary) and the full two-candidate score (exploratory).

## 3. Two ways of failing

All four models have an AUC close to 0.5 on the cue-free pairs, but they fail the gate differently (yes/no question,
neutral line):

| Model | AUC, cue-free (95% interval) | Answers "Yes" on failures / on successes | Part of the gate failed | AUC, revealed pairs |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 0.515 (0.507 to 0.523) | 100% / 100% | AUC, and the same answer to nearly everything | 0.85 (fails: same answer) |
| Mistral-7B-Instruct-v0.3 | 0.495 (0.488 to 0.502) | 100% / 100% | AUC, and the same answer to nearly everything | 0.92 (fails: same answer) |
| OLMo-2-1124-7B-Instruct | 0.511 (0.506 to 0.516) | 30% / 30% | AUC only | 0.95 (passes) |
| Qwen3-8B | 0.543 (0.534 to 0.552) | 42% / 47% | AUC only | 0.96 (passes) |

- **Llama and Mistral answer nearly everything the same way.** They say "Yes" to almost every item, as they did to
  X2's TextWorld failures. On the revealed pairs they still say "Yes" to almost everything, though there they rank
  successes above failures.
- **Qwen and OLMo do not answer everything the same way, but their answers do not follow the outcome.** They say "Yes"
  to some items and "No" to others, at almost the same rate for failures and successes. Qwen's AUC is above 0.5,
  detectably but barely.

The AUC does not change with distance within the range tested: for Qwen it is 0.55, 0.54 and 0.54 with 3–4, 5–6 and
7–8 shared steps at the end.

On the full score no model passes either (AUC 0.50 to 0.55).

## 4. The goal still moves the answers, on failures and successes alike (exploratory; carries no label)

Although no model tells these failures from these successes, the aligned line raises predicted success on the
failures, for all four models on the yes/no question:

| Model | Goal effect on failures, standardized (95% interval) | Nats, failures / successes | Failures answered "Yes", swapped → aligned | Successes answered "Yes", swapped → aligned |
|---|---|---|---|---|
| Qwen3-8B | 1.80 (1.69 to 1.93) | 13.0 / 13.0 | 27% → 85% | 32% → 89% |
| OLMo-2-1124-7B-Instruct | 1.25 (1.15 to 1.37) | 0.33 / 0.31 | 16% → 34% | 16% → 35% |
| Mistral-7B-Instruct-v0.3 | 1.11 (0.99 to 1.25) | 0.77 / 0.75 | 100% → 100% | 100% → 100% |
| Llama-3.1-8B-Instruct | 0.69 (0.60 to 0.78) | 0.53 / 0.55 | 99% → 100% | 99% → 100% |

The sizes are per model and not to be averaged: in nats Qwen's is about 40 times OLMo's. Against the neutral line the
effect is also positive in every model, but OLMo's shrinks to 0.18 (0.05 nats): most of its gap is the swapped line
lowering "Yes". On the full score the effect is positive for three models and not for OLMo (−0.08, −0.17 to 0.00).

**What this means.** The effect is on predictions the history barely informs, because these models do not use what it
says about the container. The task line moves failures and successes by nearly the same amount, as it must if a model
cannot tell them apart.

**What this does not mean.**
- It is **not** an effect on failures the model knows are failures. The history settles these failures; the models
  give almost no sign of having read that. It must not be cited as the goal overriding what a model knows.
- Equal shifts are **not** "no discrimination cost". A cost needs discrimination to lose.
- It does **not** say that the shift is irrational. A model that does not know the outcome may reasonably treat the
  task line as a hint. It may equally have a plain lean toward "Yes" when the task names the object. F2 cannot tell
  these apart. F3 (`research/F3-belief`) was built to test whether the shift goes beyond the model's own belief about the state,
  but its readings could not be made: no model setup passed its competence gates (`F3_results.md`, 2026-12-11).

The wider lesson is that a goal effect on failures, by itself, is not evidence that the model recognized them as
failures.

## 5. Revealed pairs (exploratory, and confounded with a cue)

Here the last observation shows the evidence, as in X1 and X2. It also names the object in successes only, so "the
evidence is in the last line" and "the object was just named" cannot be separated. Nothing in this section is evidence
about discrimination without a cue.

- **Competence.** Qwen and OLMo pass on the yes/no question. Their pre-specified exploratory reading is "competence
  depends on evidence in the last observation". These pairs use the same histories and examples as the cue-free ones,
  so those alone do not stop these two models from answering correctly once the evidence comes last. They could still
  be what makes an earlier step hard to use.
- **Yes/no summary (Qwen, OLMo):** C1 positive (1.30, 1.23 to 1.39); C2 "no cost at this resolution". **That C2 label
  hides two models going opposite ways and should not be quoted alone.** The mean D of −0.05 averages Qwen's +0.42
  (failures move more) and OLMo's −0.52 (successes move more), and their within-pair margins move in opposite
  directions too.
- **Full score (Qwen only):** C1 positive (1.16), C2 "discrimination cost" (AUC change −0.10, −0.12 to −0.08; D +1.46).
  One model, so not a summary over models.

## 6. Which X1 and X2 statements this qualifies

**Qualified: statements about competence and discrimination on the twins.**
- *X2, "Qwen3-8B and OLMo-2 pass the competence gate" (TextWorld AUC 0.87 and 0.76).* Read as: they recognize the
  outcome when the last observation shows it. It is not evidence of tracking state across a history. In F2's
  TextWorld pairs the same two models pass when the evidence comes last and fail when it does not. X2N's competence
  values, measured on the same kind of pair, are qualified in the same way.
- *X2, "a discrimination cost in TextWorld in both models", and the undetermined or opposite C2 readings elsewhere in X2.*
  These stand as measured, but only for discrimination on twins whose outcome the last observation shows. F2 neither
  confirms nor contradicts them.
- *X1, competence of 0.94 to 1.00, and its C2 and margin readings (including Llama's narrowing).* The same limit
  applies, but on C5's evidence. F2 did not test ALFWorld, so here it only adds a reason for caution.

**Not qualified: the goal effect on failures (C1).** X1's and X2's C1 is computed on failures alone, and needs no
success twins. F2 does not change its size, its sign or the fact that the history proves those actions fail. What F2
does bear on is a stronger sentence, that the model *knew* the action would fail and the goal overrode it. X1 and
X2 did not establish that for histories where the evidence is not in the last observation, and their competence values
should not be cited for it.

## 7. Limits

- One engine family, one prompt format, four models of 7 to 8 billion parameters, scripted and odd histories.
- F2's failures (a closed container, agent present) differ from X1's and X2's (agent elsewhere), so a difference from
  their results has more than one possible cause.
- F2 tests distances of 4 to 10 steps. It says nothing about evidence 1 to 3 steps back.
- Larger or differently prompted models may pass.

To read C2 without a cue, a model must first pass this gate. That is a question of models or of more natural
histories, not of a new analysis of these scores.
