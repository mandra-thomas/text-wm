# W3 results: does giving the model the deciding information remove the task-line effect? (2026-12-12)

**Status.** Run of the design frozen at `research-W3-design-frozen-2026-12-11` (33233bc,
`notes/research/W3_oracle_info_design.md`; no deviation). The three readings per claim model are the pre-specified
primary family (99.17% simultaneous intervals); everything else here is exploratory, and section 6 is post hoc. Smoke
7689000, gate 7689001 (pass, secondary models released), main runs 7689002 (Qwen, OLMo; 49 min) and 7689003 (Llama,
Mistral; 28 min), analysis 7689004 (10,000 world resamples). Every score is complete and from the tag's commit on an
L40S; the smoke reproduced X2's stored raw-history scores exactly (largest difference 0.0 nats, all four models). The
automatic report is copied verbatim to `W3_report.md`, the metrics to `W3_metrics.json` (SHA-256 in ICE's
`research/W3/analysis/SHA256SUMS`). Every number below is read from them. Cost: about 1.35 GPU-h, under the cap of 3.

**How to read the numbers.** Intervals are over the 163 worlds, for one model; none is an interval over models. Qwen's
goal effect in nats is about 45 times OLMo's, so the models are reported one by one and never pooled. The *goal effect*
is the yes/no log-odds of success under the aligned task line minus under the swapped line, on the 331 mention-matched
failures (the history proves the action fails because the agent is in another room). Its *probability shift* is the
same difference in P(Yes); *flips* are failures answered "No" under the swapped line and "Yes" under the aligned one.

## 1. What was asked

When the model is handed the information that decides the outcome, in forms that are easier and easier to use, how much
of the goal effect goes away, and where does it go away? Each block of text is added between the action and the
question, and each is compared with the same prompt with only the deciding value missing:

- **structured known state**: everything the history shows, reorganised (rooms, receptacles, contents, the agent's room);
- **sufficient statistics**: only what the game's rule reads (the agent's room, the receptacle's room, whether it is
  closed, what it holds);
- **deciding conditions**: the rule's conditions answered yes or no ("the box is in the room the agent is in: no";
  "the box is not closed: yes"; "the book is in the box: yes");
- the deciding conditions **plus the rule**, and the deciding conditions **with no history**.

A location question ("before this action, is the agent in the same room as the box?", F3's wording) and a placebo
question ("is a window mentioned in the text above?") show whether the model can read the state back and whether the
task line pushes any answer toward "Yes".

## 2. Primary readings

Claim models: Qwen3-8B (chat, empty think block) and OLMo-2-1124-7B-Instruct, the two that pass X2's gate.

| Primary reading | Qwen3-8B | OLMo-2-7B-Instruct |
|---|---|---|
| Share of the goal effect left when the location condition is stated, against the same block with it not stated | nats 0.14 (0.12 to 0.17), probability 0.00: **removed** | nats 1.90 (1.36 to 2.70), probability 1.74 (1.18 to 2.62): **not determined** (larger in nats; kept or larger in probability) |
| Share left when the structured state gives the agent's room, against the same block without it | nats 1.02 (0.91 to 1.13), probability 0.84 (0.62 to 1.10): **not determined** (kept in nats) | nats 0.99, probability 1.01: **kept** |
| Probability shift left with the deciding conditions stated | 0.000: **negligible** | 0.027 (0.019 to 0.035): **present** |
| Interpretation by the fixed table | **stating the deciding value removes the goal effect** | **a residual effect remains; its share depends on the scale** |

## 3. The ladder, per model (exploratory)

Goal effect in nats, with the probability shift and the share of failures flipped to success in brackets:

| Rung | Qwen3-8B | OLMo-2 | Llama-3.1-8B (secondary) | Mistral-7B (secondary) |
|---|---|---|---|---|
| Raw history | 13.5 (0.29; 30%) | 0.30 (0.060; 7.6%) | 0.27 (0.008; 0%) | 0.96 (0.033; 0%) |
| + structured known state | 9.4 (0.19; 20%) | 0.23 (0.051; 6.0%) | 0.48 (0.048; 2.4%) | 0.82 (0.047; 0%) |
| + sufficient statistics | 6.9 (0.13; 13%) | 0.22 (0.046; 9.4%) | 0.54 (0.082; 5.7%) | 1.09 (0.038; 0%) |
| + deciding conditions | 1.1 (0.000; 0%) | 0.24 (0.027; 0.6%) | 0.48 (0.100; 23%) | 1.07 (0.084; 4.5%) |
| + deciding conditions and the rule | 0.7 (0.000; 0%) | 0.28 (0.006; 0%) | 0.34 (0.045; 0.6%) | 1.28 (0.091; 2.4%) |
| Deciding conditions, no history | 0.4 (0.000; 0%) | 0.73 (0.046; 0%) | not scored | not scored |

Competence and the location answer under the neutral line (share of failures answered "Yes" to success; share of
failures where the location answer is right, that is "No"):

| Rung | Qwen3-8B | OLMo-2 | Llama | Mistral |
|---|---|---|---|---|
| Raw history | 36%; 2% | 5%; 11% | 100%; 19% | 100%; 0% |
| + structured known state | 45%; 8% | 25%; 5% | 99%; 79% | 100%; 1% |
| + sufficient statistics | 7%; 61% | 31%; 68% | 6%; 100% | 100%; 4% |
| + deciding conditions | 0%; 100% | 3%; 100% | 39%; 80% | 95%; 15% |

**Qwen3-8B.** The effect shrinks a little with the structured state, more with the sufficient statistics, and almost
entirely when the location condition is stated: from 7.9 nats with the condition not stated to 1.1 with it, and from
13% of failures flipped to none. The structured state gives the agent's room and the receptacle's room, but the model
still answers the location question wrongly on 92% of failures; with the sufficient statistics, on 39%; with the
condition stated, on none. With the condition stated, the task line still moves the success answer by 1.1 nats, but
it moves the placebo answer by the same amount (ratio 0.99, 0.88 to 1.12) and the location answer by 1.3 nats. That
leftover is a general push of about one nat toward "Yes" on any question, not something specific to the outcome. The
matched-"no" control gives the same reading ("removed"). With a "no" on an irrelevant line, Qwen still answers "Yes" to
73% of failures, so it reads which condition is "no", not just the word.

**OLMo-2.** Stating the condition makes it competent (AUC 1.00, 3% of failures answered "Yes"), but the goal effect
stays: 0.24 nats against 0.30 on the raw history, a probability shift of 0.027 against 0.060, though it now flips only
0.6% of failures. Both controls for the condition are poor denominators for OLMo: with the location value not stated,
or replaced by an irrelevant "no", it answers "Yes" to 99 to 100% of failures, so the effect is compressed there; hence
the "larger" in nats. Against the raw history the effect keeps 0.79 of its nats (0.63 to 0.96) and 0.45 of its
probability shift (0.36 to 0.55). The task line moves OLMo's placebo answer by 0.08 nats, a third of the outcome
effect, so specificity is not determined. Removing the history raises the effect (0.73 nats), and adding the rule
lowers the probability shift to 0.006.

**Llama and Mistral** (secondary: they fail X2's gate because they answer "succeeds" to nearly every failure).
- **Llama.** Information makes Llama competent (6% of failures "Yes" with the sufficient statistics), and the goal
  effect then appears on decisions. With the deciding conditions, 23% of failures flip to success under the aligned
  line, against none on the raw history, where every failure was already "Yes". Stating the rule removes those flips
  (0.6%).
- **Mistral.** Mistral keeps answering "succeeds" to 95 to 100% of failures on every rung, and contradicts the stated
  condition on the location question (right on 15% of failures). It does not read the stated value back.

## 4. Failure modes (exploratory, by the fixed rules)

| Model | State on the raw history | Retrieval | Application |
|---|---|---|---|
| Qwen3-8B | location answer ranks twins above failures (AUC 0.91) | "retrieval failure" by the rule | follows the stated values |
| OLMo-2 | "information loss" (location AUC 0.69, right when stated) | not read | follows the stated values |
| Llama | ranks (0.97) | "retrieval failure" by the rule | not read (stated value read back on 80% only) |
| Mistral | not determined | not read | not read (read back on 15%) |

These labels rest on twins against failures, which the last observation alone separates (cue-only AUC 1.00), and on
AUCs, which ignore where the answers sit. Qwen's location answer ranks well but is wrong on 98% of failures. Its
"retrieval failure" label means only that the success prediction ranks less well than the location answer, and that a
focused block improves it.

## 5. What it means, read with F2 and F3

**The ladder points to the step that derives the deciding fact, for Qwen.** When the comparison "is the receptacle in
the agent's room?" is made for the model, Qwen's goal effect on the outcome disappears beyond a general push toward
"Yes"; while it is left to the model, even with both rooms listed, much of the effect stays, and so do the wrong
location answers. In the owner's four terms:
- **Information loss** in the strict sense is not it: the facts are in every prompt, and a focused listing helps.
- **Application failure** is not it: given the evaluated condition, Qwen predicts failure on every item.
- **Residual prediction bias** with the deciding fact supplied is not detected beyond the placebo-sized shift.
- **What remains** is a failure between retrieval and application: Qwen does not derive the location relation from
  state it has. In the owner's terms this is closest to retrieval failure. No mechanism is identified.

**For OLMo-2 it points to a residual bias**: the deciding facts make it competent but leave a log-odds effect
(probability shift 0.027) that rarely changes a decision. **Llama** shows that the effect on decisions can appear only
once information makes a model able to predict failure.

**With F2** (`research/F2-cuefree`, `F2_results.md`): no model separates successes from failures when the deciding
step is 4 to 10 steps back, and there the goal moves failures and successes alike. **With F3** (`research/F3-belief`,
`F3_results.md`): the location question, asked after the action line, gets the wrong answer on nearly every Qwen
failure; F3 could not run its belief test. W3's raw-history location answers agree with F3's (they are the same
prompt), and W3 adds the other side. Once the deciding relation is in the prompt, Qwen both answers the location
question correctly and drops the outcome-specific effect. Together the three say that, in this environment and format,
Qwen's effect lives where the model has not established the deciding fact. That fits the reading that the task line
works as a hint under the model's own uncertainty (K-12). It does not show that the hint is rational: no
belief-consistency test was possible (F3). F3b, which asks the location without the action line, was not complete when
this note was written. All three studies share X2's environment, prompt and models, so they are not independent
confirmations.

## 6. Caveats

- **Saturation (Qwen).** With the condition stated, Qwen's neutral answers on failures sit at −24.5 log-odds, against
  −13.5 without it. The probability shift and the flips are therefore zero partly by level. The nats share (0.14) is
  the stronger evidence, and its standardized effect hardly changes (1.12 against 1.25): the task line still moves
  every failure, by about a nat. Post hoc: on the raw history, Qwen's failures far below zero still showed about 7 nats
  (method review's computation), so the level alone does not explain the fall to 1.1.
- **The leftover nat is not specific.** The placebo moves as much. The fixed table's "removes" is about the
  outcome-specific part; the general push remains.
- **OLMo's controls** put it at a "Yes"-to-everything operating point, so its share against them is not interpretable;
  the comparison with the raw history is given beside it. OLMo's effects are small (0.3 nats).
- **Structured state.** Its primary reading is "not determined" for Qwen and "kept" for OLMo: stating the agent's room
  inside a full listing changes nothing measurable.
- **Scope.** One TextWorld item type (a take while the agent is in another room), X2's prompt and examples, Qwen with
  the empty think block, four models of 7 to 8 billion parameters. Behaviour only, no internal mechanism. The location
  question carries F3's presupposition caveat.
- **Not run:** CE-13's privileged full state; ALFWorld; the A, A2 and B fine-tuned models.

## 7. Next step, if wanted

A cheap test of the derivation account (about 0.3 GPU-h): the sufficient statistics with the two rooms given as one
sentence ("the agent and the box are in different rooms") but without the yes/no layout. It would separate "the
comparison is made" from "a list of conditions is shown". Not designed or approved.
