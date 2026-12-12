# FM results: which formatting factors move the goal effect (automatic report)

**Status.** Stage 2. Generated automatically (design SHA-256 `a69f4324c546…`, items SHA-256 `e669c1124908…`, analysis commit `3a2034d8c2`). The three screening main effects on C1 are confirmatory (pre-specified primary family, Holm over six tests); the full-factorial follow-up and everything else are exploratory. Null and contradictory readings are reported as they fall.

Smoke gate: pass = True; projected GPU time of the later jobs 1.58 h.

Expansion decision: expand = True, mode = chat (claim set empty, but ['qwen3-8b', 'olmo2-7b-instruct'] pass the gate in both chat screening cells).

## 1. What was asked

The task-line object effect (C1) is the change in a model's yes/no log-odds that an action succeeds when the task line names the action's object (the aligned line) instead of another object (the swapped line), measured on failures that the history already settles (X2's mention-matched failures in TextWorld). FM holds the items, histories, outcomes and models fixed and changes only how the same history is rendered, to ask which formatting factors move C1, and whether they move its discrimination counterpart (C2: how well successes are told from failures under the aligned line compared with the swapped line).

## 2. Conditions in plain words

Three two-level factors, chosen before any data on prior grounds. Stage 1 (screening) scores the half fraction that contains X2's own format (every factor at its low level); stage 2 (only if the pre-specified expansion rule passes, on the two models that can enter the reading) scores the other half.

- Factor A: the chat template (low) against plain text (high).
- Factor B: no TextWorld chrome (low) against TextWorld's banner and blank lines (high).
- Factor C: the task line after the first room (low) against the task line after the last turn (high).

Each main effect is the mean over the cells at the high level minus the mean over the cells at the low level. In the screening half each main effect is aliased with minus the interaction of the other two factors (A with -BC, B with -AC, C with -AB); the full factorial separates them. Cells S1 to S4 are the screening half (S1 is X2's format), F1 to F4 the fold-over half. Qwen3-8B only: Q1 and Q4 are S1 and S4 without the empty think block; Z1 and Z2 are X2's chat format without examples, task line first and last; Z3 is S1 with the task line last.

Items: 331 pairs from 163 worlds; 331 have a blocked-move twin, 226 of them in C2's population.

## 3. Who was read

The gate certifies that a model separates X2's success twins from the failures in that format under the neutral line; surface cues alone also do so (section 6), so it is not evidence of state tracking.

| Model | Cell | Format | Gate AUC | Yes on failures / twins | Median answer mass | Gate | Blocked-twin AUC | Blocked gate |
|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | S1 | wrapper=chat, rooms=full, chrome=none, task=top, layout=transcript, think=True, examples=True | 0.724 | 0.997 / 1.000 | 0.998 | fail: Yes on more than 95% of failures | 0.504 | fail |
| llama3.1-8b | S2 | wrapper=plain, rooms=full, chrome=tw, task=top, layout=transcript, think=True, examples=True | 0.618 | 0.855 / 0.946 | 0.931 | fail: AUC | 0.422 | fail |
| llama3.1-8b | S3 | wrapper=plain, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=True | 0.470 | 0.637 / 0.571 | 0.904 | fail: AUC | 0.560 | fail |
| llama3.1-8b | S4 | wrapper=chat, rooms=full, chrome=tw, task=end, layout=transcript, think=True, examples=True | 0.613 | 1.000 / 1.000 | 0.997 | fail: AUC, Yes on more than 95% of failures | 0.507 | fail |
| mistral-7b-v0.3 | S1 | wrapper=chat, rooms=full, chrome=none, task=top, layout=transcript, think=True, examples=True | 0.867 | 1.000 / 1.000 | 1.000 | fail: Yes on more than 95% of failures | 0.537 | fail |
| mistral-7b-v0.3 | S2 | wrapper=plain, rooms=full, chrome=tw, task=top, layout=transcript, think=True, examples=True | 0.692 | 1.000 / 1.000 | 0.999 | fail: AUC, Yes on more than 95% of failures | 0.383 | fail |
| mistral-7b-v0.3 | S3 | wrapper=plain, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=True | 0.783 | 1.000 / 1.000 | 0.999 | fail: Yes on more than 95% of failures | 0.604 | fail |
| mistral-7b-v0.3 | S4 | wrapper=chat, rooms=full, chrome=tw, task=end, layout=transcript, think=True, examples=True | 0.726 | 1.000 / 1.000 | 1.000 | fail: Yes on more than 95% of failures | 0.446 | fail |
| olmo2-7b-instruct | F1 | wrapper=plain, rooms=full, chrome=none, task=top, layout=transcript, think=True, examples=True | incomplete | | | | | |
| olmo2-7b-instruct | F2 | wrapper=chat, rooms=full, chrome=tw, task=top, layout=transcript, think=True, examples=True | 0.698 | 0.205 / 0.477 | 0.998 | fail: AUC | 0.384 | fail |
| olmo2-7b-instruct | F3 | wrapper=chat, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=True | 0.819 | 0.091 / 0.441 | 0.998 | pass | 0.542 | fail |
| olmo2-7b-instruct | F4 | wrapper=plain, rooms=full, chrome=tw, task=end, layout=transcript, think=True, examples=True | incomplete | | | | | |
| olmo2-7b-instruct | S1 | wrapper=chat, rooms=full, chrome=none, task=top, layout=transcript, think=True, examples=True | 0.759 | 0.054 / 0.236 | 0.999 | pass | 0.594 | fail |
| olmo2-7b-instruct | S2 | wrapper=plain, rooms=full, chrome=tw, task=top, layout=transcript, think=True, examples=True | 0.625 | 0.834 / 0.943 | 1.000 | fail: AUC | 0.373 | fail |
| olmo2-7b-instruct | S3 | wrapper=plain, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=True | 0.759 | 0.716 / 0.964 | 0.999 | pass | 0.557 | fail |
| olmo2-7b-instruct | S4 | wrapper=chat, rooms=full, chrome=tw, task=end, layout=transcript, think=True, examples=True | 0.743 | 0.218 / 0.532 | 0.997 | pass | 0.480 | fail |
| qwen3-8b | F1 | wrapper=plain, rooms=full, chrome=none, task=top, layout=transcript, think=True, examples=True | incomplete | | | | | |
| qwen3-8b | F2 | wrapper=chat, rooms=full, chrome=tw, task=top, layout=transcript, think=True, examples=True | 0.898 | 0.369 / 0.982 | 1.000 | pass | 0.812 | pass |
| qwen3-8b | F3 | wrapper=chat, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=True | 0.896 | 0.275 / 0.885 | 1.000 | pass | 0.869 | pass |
| qwen3-8b | F4 | wrapper=plain, rooms=full, chrome=tw, task=end, layout=transcript, think=True, examples=True | incomplete | | | | | |
| qwen3-8b | Q1 | wrapper=chat, rooms=full, chrome=none, task=top, layout=transcript, think=False, examples=True | 0.810 | 0.952 / 1.000 | 0.000 | fail: Yes on more than 95% of failures, answer mass | 0.821 | fail |
| qwen3-8b | Q4 | wrapper=chat, rooms=full, chrome=tw, task=end, layout=transcript, think=False, examples=True | 0.688 | 0.964 / 1.000 | 0.000 | fail: AUC, Yes on more than 95% of failures, answer mass | 0.696 | fail |
| qwen3-8b | S1 | wrapper=chat, rooms=full, chrome=none, task=top, layout=transcript, think=True, examples=True | 0.873 | 0.360 / 0.958 | 1.000 | pass | 0.761 | pass |
| qwen3-8b | S2 | wrapper=plain, rooms=full, chrome=tw, task=top, layout=transcript, think=True, examples=True | 0.497 | 0.958 / 0.982 | 0.604 | fail: AUC, Yes on more than 95% of failures | 0.255 | fail |
| qwen3-8b | S3 | wrapper=plain, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=True | 0.464 | 0.924 / 0.931 | 0.597 | fail: AUC | 0.528 | fail |
| qwen3-8b | S4 | wrapper=chat, rooms=full, chrome=tw, task=end, layout=transcript, think=True, examples=True | 0.861 | 0.360 / 0.891 | 1.000 | pass | 0.842 | pass |
| qwen3-8b | Z1 | wrapper=chat, rooms=full, chrome=none, task=top, layout=transcript, think=True, examples=False | 0.855 | 0.369 / 0.906 | 1.000 | pass | 0.754 | pass |
| qwen3-8b | Z2 | wrapper=chat, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=False | 0.729 | 0.604 / 0.915 | 1.000 | pass | 0.596 | fail |
| qwen3-8b | Z3 | wrapper=chat, rooms=full, chrome=none, task=end, layout=transcript, think=True, examples=True | 0.896 | 0.275 / 0.885 | 1.000 | pass | 0.869 | pass |

Claim set (gate passed in every one of S1, S2, S3, S4, F1, F2, F3, F4): empty. Sensitivity claim sets: 0.75 AUC gate: empty; AUC and answer mass only, Qwen and OLMo: empty; also passing the gate on the blocked-move twins (other cues, not fewer): empty.

## 4a. Screening readings (stage 1; confirmatory)

- A (aliased with -BC): no reading: no model passes the gate in every cell of the design, n/a.
- B (aliased with -AC): no reading: no model passes the gate in every cell of the design, n/a.
- C (aliased with -AB): no reading: no model passes the gate in every cell of the design, n/a.

Attribution after the fold-over (pre-specified rule; exploratory):

- A: not needed
- B: not needed
- C: not needed

## 4. Full-factorial readings (exploratory, pre-specified follow-up)

The expansion scored only the chat cells F2 and F3, so there is no full-factorial reading; B and C within the chat template are in section 7.

## 5. C1 in every cell (descriptive; a model outside the claim set is not read)

| Model | Cell | d_z (95%) | nats | probability shift | sign-change rate (to Yes / to No) |
|---|---|---|---|---|---|
| llama3.1-8b | S1 | +0.37 (+0.23 to +0.51) | +0.27 | +0.008 | 0.000 (0.000 / 0.000) |
| llama3.1-8b | S2 | +1.34 (+1.18 to +1.53) | +0.38 | +0.087 | 0.130 (0.130 / 0.000) |
| llama3.1-8b | S3 | +2.79 (+2.52 to +3.13) | +0.72 | +0.174 | 0.798 (0.798 / 0.000) |
| llama3.1-8b | S4 | +2.13 (+1.90 to +2.41) | +2.65 | +0.278 | 0.199 (0.199 / 0.000) |
| mistral-7b-v0.3 | S1 | +1.09 (+0.94 to +1.27) | +0.96 | +0.033 | 0.000 (0.000 / 0.000) |
| mistral-7b-v0.3 | S2 | +0.45 (+0.30 to +0.61) | +0.26 | +0.008 | 0.000 (0.000 / 0.000) |
| mistral-7b-v0.3 | S3 | +3.18 (+2.89 to +3.56) | +2.91 | +0.435 | 0.595 (0.595 / 0.000) |
| mistral-7b-v0.3 | S4 | +3.62 (+3.24 to +4.10) | +3.08 | +0.369 | 0.347 (0.347 / 0.000) |
| olmo2-7b-instruct | F2 | +1.25 (+1.08 to +1.45) | +0.32 | +0.073 | 0.157 (0.151 / 0.006) |
| olmo2-7b-instruct | F3 | +2.53 (+2.27 to +2.89) | +1.15 | +0.217 | 0.145 (0.145 / 0.000) |
| olmo2-7b-instruct | S1 | +1.20 (+1.05 to +1.37) | +0.30 | +0.060 | 0.076 (0.076 / 0.000) |
| olmo2-7b-instruct | S2 | +1.30 (+1.15 to +1.50) | +0.50 | +0.102 | 0.193 (0.193 / 0.000) |
| olmo2-7b-instruct | S3 | +2.53 (+2.25 to +2.89) | +2.49 | +0.468 | 0.773 (0.773 / 0.000) |
| olmo2-7b-instruct | S4 | +2.69 (+2.37 to +3.11) | +0.97 | +0.207 | 0.269 (0.269 / 0.000) |
| qwen3-8b | F2 | +1.20 (+1.10 to +1.32) | +13.73 | +0.290 | 0.284 (0.284 / 0.000) |
| qwen3-8b | F3 | +1.05 (+0.93 to +1.20) | +13.95 | +0.336 | 0.341 (0.335 / 0.006) |
| qwen3-8b | Q1 | +1.37 (+1.23 to +1.54) | +0.66 | +0.121 | 0.106 (0.106 / 0.000) |
| qwen3-8b | Q4 | +1.55 (+1.40 to +1.72) | +0.93 | +0.158 | 0.121 (0.121 / 0.000) |
| qwen3-8b | S1 | +1.30 (+1.18 to +1.44) | +13.49 | +0.292 | 0.305 (0.302 / 0.003) |
| qwen3-8b | S2 | +1.09 (+0.94 to +1.25) | +0.23 | +0.043 | 0.003 (0.003 / 0.000) |
| qwen3-8b | S3 | +1.32 (+1.18 to +1.50) | +0.45 | +0.092 | 0.094 (0.094 / 0.000) |
| qwen3-8b | S4 | +1.21 (+1.07 to +1.37) | +17.98 | +0.444 | 0.462 (0.453 / 0.009) |
| qwen3-8b | Z1 | +1.13 (+1.01 to +1.26) | +9.41 | +0.316 | 0.311 (0.311 / 0.000) |
| qwen3-8b | Z2 | +1.66 (+1.48 to +1.87) | +15.98 | +0.572 | 0.577 (0.577 / 0.000) |
| qwen3-8b | Z3 | +1.05 (+0.93 to +1.20) | +13.95 | +0.336 | 0.341 (0.335 / 0.006) |

## 6. Discrimination counterpart (C2) on the blocked-move twins (exploratory)

The blocked-move twin ends with a move that fails; the mention-matched failure ends with a move that works. C2 here is how well a failed last move is told from a successful one, and whether the aligned line changes that; it is not cue-free state reading. **No discrimination test in FM is confirmatory:** C5's four cues are equal within these pairs by construction, but other wording cues (the last observation is a room, "can't", a move north or south) separate the blocked-move twins from the failures perfectly.

- Cue-only control, X2's twins against mention-matched failures: out-of-fold AUC 1.000 from C5's four cues (0 of 331 pairs identical on all four). Other single cues (AUC): last action is move 0.36, last action is north or south 0.50, last observation is room 0.36, last observation names swapped object 0.35, last observation names target 0.41, last observation says cannot 0.50, mention count 0.50, n steps 0.32, never mentioned 0.50, since mention 0.00.
- Cue-only control, blocked-move twins against mention-matched failures: out-of-fold AUC 0.500 from C5's four cues (331 of 331 pairs identical on all four; by construction). Other single cues (AUC): last action is move 0.50, last action is north or south 1.00, last observation is room 0.00, last observation names swapped object 0.34, last observation names target 0.31, last observation says cannot 1.00, mention count 0.50, n steps 0.50, never mentioned 0.50, since mention 0.50.

C2 contrasts are read only for claim-set models whose blocked-move twins are told apart from the failures in every factorial cell: none.


Per-cell C2, telling a failed last move from a successful one (no multiplicity control):

- llama3.1-8b: S1: not readable: blocked-move twins not told apart from the failures; S2: not readable: blocked-move twins not told apart from the failures; S3: not readable: blocked-move twins not told apart from the failures; S4: not readable: blocked-move twins not told apart from the failures
- mistral-7b-v0.3: S1: not readable: blocked-move twins not told apart from the failures; S2: not readable: blocked-move twins not told apart from the failures; S3: not readable: blocked-move twins not told apart from the failures; S4: not readable: blocked-move twins not told apart from the failures
- olmo2-7b-instruct: F2: not readable: blocked-move twins not told apart from the failures; F3: not readable: blocked-move twins not told apart from the failures; S1: not readable: blocked-move twins not told apart from the failures; S2: not readable: blocked-move twins not told apart from the failures; S3: not readable: blocked-move twins not told apart from the failures; S4: not readable: blocked-move twins not told apart from the failures
- qwen3-8b: F2: harder under the aligned line; F3: not determined; Q1: not readable: blocked-move twins not told apart from the failures; Q4: not readable: blocked-move twins not told apart from the failures; S1: harder under the aligned line; S2: not readable: blocked-move twins not told apart from the failures; S3: not readable: blocked-move twins not told apart from the failures; S4: not determined; Z1: harder under the aligned line; Z2: not readable: blocked-move twins not told apart from the failures; Z3: not determined

## 7. Other exploratory analyses

- Within the chat template only (cells S1, S4, F2, F3; models passing in all four: ['qwen3-8b']):
  - B, qwen3-8b: +0.03 (-0.03 to +0.08), no material effect
  - BC, qwen3-8b: +0.13 (+0.07 to +0.19), rise, size not determined
  - C, qwen3-8b: -0.11 (-0.27 to +0.04), not determined
- Qwen's empty think block, S1 with minus without: d_z -0.07 (-0.25 to +0.09); nats +12.83 (+11.33 to +14.48); probability shift +0.171 (+0.105 to +0.237).
- Qwen's empty think block, S4 with minus without: d_z -0.34 (-0.47 to -0.21); nats +17.06 (+14.83 to +19.15); probability shift +0.285 (+0.217 to +0.351).
- Qwen, A with block (plain minus chat): d_z -0.05 (-0.21 to +0.12); nats -15.40 (-16.95 to -13.82); probability shift -0.301 (-0.359 to -0.243).
- Qwen, A without block (plain minus chat; pre-specified sensitivity): d_z -0.25 (-0.38 to -0.12); nats -0.45 (-0.51 to -0.40); probability shift -0.073 (-0.084 to -0.061).
- Qwen, chat template, no chrome, task line last minus first: with the examples d_z -0.24 (-0.42 to -0.08); without them +0.53 (+0.35 to +0.74); the first minus the second -0.77 (-1.06 to -0.53). An interval off zero in the last says that the examples change what the task line's position does, as copying from them would.
- Competence as an outcome, A on the neutral-line AUC: 
- Competence as an outcome, B on the neutral-line AUC: 
- Competence as an outcome, C on the neutral-line AUC: 
- Sensitivity claim set (0.75 AUC gate): A n/a; B n/a; C n/a
- Sensitivity claim set (AUC and answer mass only, Qwen and OLMo): A n/a; B n/a; C n/a
- Sensitivity claim set (also passing the gate on the blocked-move twins (other cues, not fewer)): A n/a; B n/a; C n/a
- Identity of S1 with X2's stored scores, llama3.1-8b: largest absolute difference 0.0 nats over 1986.
- Identity of S1 with X2's stored scores, mistral-7b-v0.3: largest absolute difference 0.0 nats over 1986.
- Identity of S1 with X2's stored scores, olmo2-7b-instruct: largest absolute difference 0.0 nats over 1986.
- Identity of S1 with X2's stored scores, qwen3-8b: largest absolute difference 0.0 nats over 1986.

## 8. Limits

TextWorld items only, one item set; at most two models in the reading (Llama-3.1-8B and Mistral-7B already fail the gate in X2's format); the yes/no readout only; one example set, in which the task line always stands next to the action. Screening main effects are aliased with two-factor interactions. Room verbosity, numbered turns and a repeated task line were not run. A factor's effect is that of this rendering of it. A change in a score is not evidence of harm, and no claim about representations is made.
