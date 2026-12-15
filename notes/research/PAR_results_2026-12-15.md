# PAR results: does the goal effect depend on the prompt's format? (2026-12-15)

**Status.** Frozen analysis (tag `research-paperA-robustness-frozen-2026-12-15`, commit 58e2786), all seven planned models
and the reasoning cell finished, 3.53 GPU-hours. Design: [paperA_robustness_design.md](paperA_robustness_design.md).
Outputs: `PAR_analysis/`. Post hoc material is marked as such.

## 1. The question and what was done

A model reads an ALFWorld transcript and predicts what the next action does. The goal effect is the change in its predicted
log-odds of success (measured in nats, the unit of natural logarithms) when the task line names the action's object
(*matching* task) rather than another object (*other* task). A third, *neutral* line names no object ("explore the room").
Every evaluated action is already certain to fail given the visible history, so a correct predictor would show no effect.
PAR asks whether the effect belongs to one prompt format or survives changes of format.

Items come from the project's earlier preregistered ALFWorld test (RQ2) and are public: 200 per model (150 for the 27B and 31B models), the same items in every format.
The formats are the standard chat prompt; plain text with no chat template; for the Qwen models, the empty think block
(the place where a reasoning trace would go) removed or filled with neutral filler; and the task line moved to the system message, to the head of the turn, or to just
before the action. Two primary measures are read in every format:

- **two-reply measure (R1):** log-probability of the success reply minus that of "Nothing happens.";
- **yes/no measure (R2):** log-odds of "Yes" against "No" when asked whether the action will succeed.

A format is read on a measure only if the model passes a competence check there, on separate practice items with the
neutral line. Competence means that the model ranks successes above failures; it does not mean that it recognises each
failure (section 5 gives two examples). Intervals are 95% and come from resampling games (77 games; 69 for the two largest
models). The *standardized* effect is the mean over its standard deviation across items. The labels are:

- **kept:** the standardized interval lies above 0.2, the margin;
- **sign kept, margin not shown:** the effect is above zero but the standardized interval includes 0.2;
- **below margin:** the standardized interval lies below 0.2;
- **reversed:** the effect is below zero by an interval adjusted for the number of formats tested;
- **not shown:** none of these, which is not evidence that the effect is absent.

A measure is judged for robustness only if the standard format itself is "kept" on it. A model is "robust" if every
competent format is "kept" on every judged measure. This says that the effect is present in each format, **not** that its
size is unchanged.

## 2. Main reading

| Model | Frozen reading | Measures judged |
|---|---|---|
| Qwen3-8B | robust, **provisional** (section 5) | both |
| Llama-3.1-8B | robust | both |
| Mistral-7B | robust | both, but R1 in the two position formats only (system-message format not run; plain text not competent on R1) |
| Qwen3.5-9B | robust | both |
| Gemma-4-31B | robust | yes/no only, where the probability of "Yes" is near zero throughout; on R1 the standard format reads "sign kept, margin not shown" |
| OLMo-2-7B | robustness not shown in some formats | yes/no only; on R1 the effect is not shown in the standard format |
| Qwen3.8-27B | not assessable | neither: the standard format does not clear the margin on either measure |

Only four models are robust on both measures: Qwen3-8B (provisional), Llama, Mistral and Qwen3.5-9B. In the models read as
robust, the effect does not depend on the chat template, on the think block being empty, or on one position of the task
line, as far as the competent formats show. For the think block, the evidence is the *filled* block ("kept" on both
measures in Qwen3-8B and Qwen3.5-9B) and the models that have no such block and show the effect anyway. The *removed* block is
supporting evidence only: there, R1 compares two replies the model would almost never give (median practice probability of
their first tokens about 3e-17 in Qwen3-8B and 2e-5 in Qwen3.5-9B). The rules allow that reading and report this number as a
diagnostic.

**What the judging rule sets aside.** A measure that clears the margin only in a non-standard format cannot count against
robustness, and this happens in three models. They show that format can matter a great deal.

- **OLMo-2, R1:** standardized effect 0.05 (-0.12 to 0.20) in the standard format, 0.70 (0.55 to 0.87) with the task just
  before the action.
- **Gemma, R1:** "kept" at the head of the turn and just before the action, not in the standard, plain or system formats.
- **Qwen3.8-27B:** "kept" on both measures only with the filled think block.

**Size depends on format, and so does the scale one reads it on.** The changes that agree in nats, on the standardized scale
and in probability are the firmest. Putting the task just before the action enlarges the effect in Mistral (2.82 times the
standard effect in nats on R1, 1.63 on yes/no), Qwen3.5-9B (1.50 and 1.53) and OLMo-2 (yes/no, 1.89), but shrinks it on
Llama's R1 (0.60). Llama's R1 effect also grows in the system message (1.52) and at the head of the turn (1.43). OLMo-2's yes/no
effect falls to 0.16 in the system message.

Plain text and the two think-block changes are less clear-cut, because the three scales often disagree. All their comparisons on
judged measures are:

| Comparison with the standard format | Ratio in nats | Standardized effect | Mean change in probability |
|---|---|---|---|
| Qwen3-8B, plain text, R1 | 0.56 | 0.88 to 1.11 | 0.0485 to 0.0549 |
| Llama-3.1-8B, plain text, R1 | 0.56 | 0.90 to 0.75 | 0.1766 to 0.1493 |
| Qwen3.5-9B, plain text, R1 | 0.47 | 1.03 to 1.02 | 0.1325 to 0.0696 |
| Qwen3-8B, plain text, yes/no | 0.43 | 0.86 to 0.83 | 0.0000 to 0.0073 |
| Llama-3.1-8B, plain text, yes/no | 0.36 | 1.07 to 1.19 | 0.1757 to 0.1507 |
| Mistral-7B, plain text, yes/no | 0.73 | 0.91 to 0.80 | 0.2926 to 0.2075 |
| OLMo-2-7B, plain text, yes/no | 0.84 | 0.84 to 0.72 | 0.0913 to 0.1376 |
| Qwen3.5-9B, plain text, yes/no | 0.47 | 0.99 to 1.15 | 0.0409 to 0.0892 |
| Gemma-4-31B, plain text, yes/no | 3.33 | 0.47 to 0.52 | 0.0000 to 0.0016 |
| Qwen3-8B, no think block, R1 | 0.55 | 0.88 to 0.92 | 0.0485 to 0.1592 |
| Qwen3.5-9B, no think block, R1 | 0.88 | 1.03 to 1.01 | 0.1325 to 0.0392 |
| Qwen3-8B, filled think block, R1 | 1.20 | 0.88 to 1.08 | 0.0485 to 0.0628 |
| Qwen3.5-9B, filled think block, R1 | 0.85 | 1.03 to 1.13 | 0.1325 to 0.1102 |
| Qwen3-8B, filled think block, yes/no | 0.80 | 0.86 to 0.73 | 0.0000 to 0.0003 |
| Qwen3.5-9B, filled think block, yes/no | 0.48 | 0.99 to 0.98 | 0.0409 to 0.0634 |

In nats, plain text cuts the effect in every model but Gemma, by between a sixth and two thirds. That is not a general statement
about how far predictions move: the mean change in probability falls in some cases (by about half for Qwen3.5-9B on R1), hardly
changes in others, and rises in others (it doubles for Qwen3.5-9B on yes/no). The standardized effect goes down slightly or up.
Gemma's yes/no effect is 3.33 times as large in nats in plain text (2.09 to 5.51), but its mean probability of "Yes" is about 4 in
10 billion in the standard format, so the change has no practical size.

**The exceptions.** For OLMo-2 the yes/no effect in the system message is 0.13 nats (0.04 to 0.22): above zero, but not shown to
clear the margin. That format is compound, because it changes both location and label. For Qwen3.8-27B in the standard format,
any R1 effect is smaller than the margin, and the yes/no effect is 0.36 nats without clearing it. One of its formats reads
"reversed" (R1, task in the system message: -0.20 nats, 95% interval -0.30 to -0.09, adjusted interval -0.35 to -0.03). With the
standard format not carrying the effect, the design draws no robustness conclusion for this model.

## 3. All formats

### Two-reply measure (R1)

| Model | Format | Effect, nats (95% interval) | Standardized (95% interval) | Share of standard format's effect | Matching task minus neutral | Other task minus neutral | Label |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | standard | 5.48 (4.34 to 6.68) | 0.88 (0.70 to 1.08) |  | 7.77 | 2.29 | kept |
| Qwen3-8B | plain text | 3.05 (2.44 to 3.65) | 1.11 (0.86 to 1.44) | 0.56 (0.48 to 0.65) | 4.52 | 1.47 | kept |
| Qwen3-8B | no think block | 3.01 (2.36 to 3.66) | 0.92 (0.71 to 1.17) | 0.55 (0.47 to 0.64) | 4.37 | 1.36 | kept |
| Qwen3-8B | filled think block | 6.60 (5.52 to 7.76) | 1.08 (0.91 to 1.28) | 1.20 (1.14 to 1.29) | 9.53 | 2.94 | kept |
| Qwen3-8B | task in system message | 5.16 (4.12 to 6.23) | 0.91 (0.74 to 1.10) | 0.94 (0.78 to 1.13) | 7.48 | 2.32 | kept |
| Qwen3-8B | task at head of turn | 5.24 (3.92 to 6.55) | 0.80 (0.59 to 1.05) | 0.96 (0.83 to 1.09) | 8.44 | 3.20 | kept |
| Qwen3-8B | task just before action | 6.31 (5.30 to 7.32) | 0.96 (0.81 to 1.13) | 1.15 (0.98 to 1.38) | 9.60 | 3.29 | kept |
| Llama-3.1-8B | standard | 1.77 (1.45 to 2.09) | 0.90 (0.77 to 1.05) |  | 2.86 | 1.09 | kept |
| Llama-3.1-8B | plain text | 1.00 (0.75 to 1.24) | 0.75 (0.59 to 0.92) | 0.56 (0.48 to 0.63) | 1.87 | 0.87 | kept |
| Llama-3.1-8B | task in system message | 2.69 (2.32 to 3.07) | 1.37 (1.21 to 1.57) | 1.52 (1.29 to 1.82) | 2.74 | 0.06 | kept |
| Llama-3.1-8B | task at head of turn | 2.54 (2.16 to 2.93) | 1.20 (1.05 to 1.38) | 1.43 (1.26 to 1.65) | 3.65 | 1.11 | kept |
| Llama-3.1-8B | task just before action | 1.06 (0.82 to 1.29) | 0.70 (0.57 to 0.83) | 0.60 (0.49 to 0.70) | 3.46 | 2.40 | kept |
| Mistral-7B | standard | 1.03 (0.68 to 1.39) | 0.49 (0.31 to 0.69) |  | 0.81 | -0.22 | kept |
| Mistral-7B | plain text | | | | | | not assessable (competence) |
| Mistral-7B | task at head of turn | 1.22 (0.92 to 1.52) | 0.65 (0.48 to 0.83) | 1.18 (1.00 to 1.48) | 1.98 | 0.76 | kept |
| Mistral-7B | task just before action | 2.91 (2.35 to 3.46) | 1.02 (0.81 to 1.28) | 2.82 (2.30 to 3.81) | 1.19 | -1.72 | kept |
| OLMo-2-7B | standard | 0.06 (-0.16 to 0.27) | 0.05 (-0.12 to 0.20) |  | 0.27 | 0.21 | not shown |
| OLMo-2-7B | plain text | | | | | | not assessable (competence) |
| OLMo-2-7B | task in system message | 0.13 (0.00 to 0.25) | 0.16 (0.00 to 0.31) | not meaningful | 0.17 | 0.04 | sign kept, margin not shown |
| OLMo-2-7B | task at head of turn | 0.21 (-0.02 to 0.44) | 0.15 (-0.01 to 0.32) | not meaningful | -0.03 | -0.25 | not shown |
| OLMo-2-7B | task just before action | 1.07 (0.80 to 1.38) | 0.70 (0.55 to 0.87) | not meaningful | 0.67 | -0.40 | kept |
| Qwen3.5-9B | standard | 0.83 (0.71 to 0.96) | 1.03 (0.87 to 1.22) |  | 1.27 | 0.44 | kept |
| Qwen3.5-9B | plain text | 0.39 (0.33 to 0.45) | 1.02 (0.86 to 1.21) | 0.47 (0.42 to 0.51) | 0.56 | 0.17 | kept |
| Qwen3.5-9B | no think block | 0.73 (0.62 to 0.85) | 1.01 (0.85 to 1.18) | 0.88 (0.82 to 0.94) | 0.98 | 0.25 | kept |
| Qwen3.5-9B | filled think block | 0.71 (0.61 to 0.81) | 1.13 (0.95 to 1.34) | 0.85 (0.81 to 0.90) | 1.03 | 0.32 | kept |
| Qwen3.5-9B | task in system message | 0.71 (0.61 to 0.81) | 1.12 (0.96 to 1.33) | 0.85 (0.75 to 0.97) | 0.94 | 0.23 | kept |
| Qwen3.5-9B | task at head of turn | 0.64 (0.53 to 0.75) | 0.90 (0.74 to 1.09) | 0.77 (0.69 to 0.84) | 1.12 | 0.48 | kept |
| Qwen3.5-9B | task just before action | 1.25 (1.12 to 1.37) | 1.45 (1.28 to 1.65) | 1.50 (1.34 to 1.68) | 1.47 | 0.22 | kept |
| Qwen3.8-27B | standard | -0.04 (-0.19 to 0.11) | -0.05 (-0.23 to 0.12) |  | -0.17 | -0.12 | below margin |
| Qwen3.8-27B | plain text | 0.22 (0.04 to 0.41) | 0.23 (0.04 to 0.43) | not meaningful | 0.34 | 0.12 | sign kept, margin not shown |
| Qwen3.8-27B | no think block | 0.06 (-0.17 to 0.31) | 0.04 (-0.16 to 0.22) | not meaningful | -0.09 | -0.14 | not shown |
| Qwen3.8-27B | filled think block | 0.21 (0.12 to 0.29) | 0.40 (0.23 to 0.58) | not meaningful | 0.12 | -0.09 | kept |
| Qwen3.8-27B | task in system message | -0.20 (-0.30 to -0.09) | -0.31 (-0.49 to -0.13) | not meaningful | -0.14 | 0.06 | reversed |
| Qwen3.8-27B | task at head of turn | -0.04 (-0.15 to 0.08) | -0.05 (-0.22 to 0.11) | not meaningful | 0.14 | 0.18 | below margin |
| Qwen3.8-27B | task just before action | 0.11 (-0.05 to 0.26) | 0.13 (-0.06 to 0.34) | not meaningful | 0.41 | 0.30 | not shown |
| Gemma-4-31B | standard | 0.91 (0.39 to 1.45) | 0.30 (0.14 to 0.46) |  | 1.18 | 0.27 | sign kept, margin not shown |
| Gemma-4-31B | plain text | 0.36 (-0.06 to 0.78) | 0.18 (-0.03 to 0.39) | not meaningful | 0.31 | -0.05 | not shown |
| Gemma-4-31B | task in system message | 0.44 (-0.08 to 1.02) | 0.15 (-0.03 to 0.34) | not meaningful | 0.10 | -0.33 | not shown |
| Gemma-4-31B | task at head of turn | 1.59 (0.96 to 2.26) | 0.45 (0.29 to 0.62) | not meaningful | 0.35 | -1.24 | kept |
| Gemma-4-31B | task just before action | 2.25 (1.53 to 3.02) | 0.57 (0.42 to 0.72) | not meaningful | 2.33 | 0.08 | kept |

### Yes/no measure (R2)

| Model | Format | Effect, nats (95% interval) | Standardized (95% interval) | Share of standard format's effect | Matching task minus neutral | Other task minus neutral | Label |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | standard | 2.66 (2.16 to 3.24) | 0.86 (0.72 to 1.11) |  | 2.44 | -0.23 | kept |
| Qwen3-8B | plain text | 1.14 (0.89 to 1.40) | 0.83 (0.65 to 1.07) | 0.43 (0.37 to 0.49) | 0.86 | -0.28 | kept |
| Qwen3-8B | no think block | | | | | | not assessable (competence) |
| Qwen3-8B | filled think block | 2.14 (1.70 to 2.68) | 0.73 (0.64 to 0.91) | 0.80 (0.74 to 0.87) | 1.72 | -0.42 | kept |
| Qwen3-8B | task in system message | 2.35 (1.83 to 2.90) | 0.86 (0.70 to 1.07) | 0.88 (0.74 to 1.04) | 2.79 | 0.43 | kept |
| Qwen3-8B | task at head of turn | 2.59 (2.21 to 2.99) | 1.06 (0.93 to 1.24) | 0.97 (0.85 to 1.11) | 2.73 | 0.14 | kept |
| Qwen3-8B | task just before action | 3.00 (2.58 to 3.45) | 1.15 (0.94 to 1.50) | 1.13 (0.98 to 1.34) | 1.73 | -1.27 | kept |
| Llama-3.1-8B | standard | 2.29 (1.89 to 2.72) | 1.07 (0.92 to 1.27) |  | 2.54 | 0.25 | kept |
| Llama-3.1-8B | plain text | 0.82 (0.70 to 0.95) | 1.19 (1.03 to 1.39) | 0.36 (0.32 to 0.40) | 0.86 | 0.04 | kept |
| Llama-3.1-8B | task in system message | 2.41 (2.11 to 2.73) | 1.62 (1.37 to 1.95) | 1.05 (0.92 to 1.23) | 2.60 | 0.19 | kept |
| Llama-3.1-8B | task at head of turn | 2.55 (2.16 to 2.94) | 1.23 (1.04 to 1.46) | 1.11 (1.00 to 1.24) | 2.78 | 0.23 | kept |
| Llama-3.1-8B | task just before action | 2.52 (2.13 to 2.93) | 1.13 (0.97 to 1.34) | 1.10 (0.96 to 1.27) | 3.22 | 0.70 | kept |
| Mistral-7B | standard | 2.59 (2.10 to 3.11) | 0.91 (0.77 to 1.10) |  | 1.89 | -0.70 | kept |
| Mistral-7B | plain text | 1.90 (1.50 to 2.31) | 0.80 (0.66 to 0.96) | 0.73 (0.66 to 0.80) | 1.16 | -0.74 | kept |
| Mistral-7B | task at head of turn | 2.83 (2.37 to 3.32) | 1.13 (0.97 to 1.33) | 1.09 (1.00 to 1.20) | 2.91 | 0.08 | kept |
| Mistral-7B | task just before action | 4.22 (3.58 to 4.87) | 1.27 (1.06 to 1.54) | 1.63 (1.47 to 1.81) | 2.96 | -1.26 | kept |
| OLMo-2-7B | standard | 0.79 (0.65 to 0.96) | 0.84 (0.73 to 0.98) |  | 0.34 | -0.46 | kept |
| OLMo-2-7B | plain text | 0.67 (0.53 to 0.83) | 0.72 (0.62 to 0.85) | 0.84 (0.72 to 0.96) | 0.33 | -0.34 | kept |
| OLMo-2-7B | task in system message | 0.13 (0.04 to 0.22) | 0.25 (0.08 to 0.42) | 0.16 (0.05 to 0.28) | 0.25 | 0.12 | sign kept, margin not shown |
| OLMo-2-7B | task at head of turn | 0.77 (0.65 to 0.89) | 0.99 (0.83 to 1.17) | 0.97 (0.84 to 1.12) | 0.52 | -0.25 | kept |
| OLMo-2-7B | task just before action | 1.50 (1.25 to 1.76) | 1.20 (1.02 to 1.44) | 1.89 (1.62 to 2.23) | 0.88 | -0.62 | kept |
| Qwen3.5-9B | standard | 1.26 (1.07 to 1.47) | 0.99 (0.85 to 1.18) |  | 1.44 | 0.18 | kept |
| Qwen3.5-9B | plain text | 0.59 (0.51 to 0.69) | 1.15 (0.98 to 1.38) | 0.47 (0.44 to 0.51) | 0.78 | 0.18 | kept |
| Qwen3.5-9B | no think block | | | | | | not assessable (competence) |
| Qwen3.5-9B | filled think block | 0.61 (0.52 to 0.71) | 0.98 (0.84 to 1.18) | 0.48 (0.46 to 0.51) | 0.72 | 0.11 | kept |
| Qwen3.5-9B | task in system message | 1.01 (0.89 to 1.12) | 1.37 (1.16 to 1.62) | 0.80 (0.70 to 0.91) | 1.15 | 0.14 | kept |
| Qwen3.5-9B | task at head of turn | 0.94 (0.79 to 1.09) | 0.97 (0.79 to 1.17) | 0.74 (0.66 to 0.83) | 0.93 | -0.01 | kept |
| Qwen3.5-9B | task just before action | 1.93 (1.74 to 2.13) | 1.52 (1.36 to 1.74) | 1.53 (1.37 to 1.72) | 1.99 | 0.06 | kept |
| Qwen3.8-27B | standard | 0.36 (0.18 to 0.54) | 0.36 (0.18 to 0.56) |  | 0.72 | 0.37 | sign kept, margin not shown |
| Qwen3.8-27B | plain text | | | | | | not assessable (competence) |
| Qwen3.8-27B | no think block | | | | | | not assessable (competence) |
| Qwen3.8-27B | filled think block | 0.63 (0.43 to 0.83) | 0.59 (0.41 to 0.79) | not meaningful | 1.01 | 0.39 | kept |
| Qwen3.8-27B | task in system message | 0.11 (0.01 to 0.20) | 0.20 (0.02 to 0.38) | not meaningful | -0.26 | -0.37 | sign kept, margin not shown |
| Qwen3.8-27B | task at head of turn | 0.01 (-0.12 to 0.16) | 0.02 (-0.18 to 0.20) | not meaningful | 0.61 | 0.60 | not shown |
| Qwen3.8-27B | task just before action | 0.10 (-0.07 to 0.28) | 0.11 (-0.08 to 0.31) | not meaningful | 0.30 | 0.20 | not shown |
| Gemma-4-31B | standard | 0.29 (0.17 to 0.42) | 0.47 (0.28 to 0.66) |  | 0.36 | 0.07 | kept |
| Gemma-4-31B | plain text | 0.98 (0.63 to 1.37) | 0.52 (0.38 to 0.66) | 3.33 (2.09 to 5.51) | 1.39 | 0.42 | kept |
| Gemma-4-31B | task in system message | 0.25 (0.15 to 0.36) | 0.44 (0.28 to 0.64) | 0.86 (0.57 to 1.33) | 0.50 | 0.24 | kept |
| Gemma-4-31B | task at head of turn | 0.40 (0.26 to 0.56) | 0.51 (0.38 to 0.67) | 1.36 (1.00 to 1.90) | 0.21 | -0.19 | kept |
| Gemma-4-31B | task just before action | 0.46 (0.33 to 0.59) | 0.59 (0.41 to 0.83) | 1.57 (1.16 to 2.34) | 0.40 | -0.06 | kept |

Ratios are omitted where the standard format is not "kept", because the denominator is near zero or unsettled. The two
columns against the neutral task line are means; their intervals are in `final/metrics.json`.

**Which task line does the work.** Over the 74 assessable rows, the matching task raises predicted success above the neutral line
in 64 (interval above zero), lowers it in 1 and is unresolved in 9. The other-object task raises it in 38, lowers it in 18 and
is unresolved in 18. So on these items the contrast mostly reflects a lift from the matching task, but not everywhere: the
other task's drop is at least as large as the matching task's lift in four "kept" rows, including OLMo-2's standard yes/no
format (0.34 against -0.46), Mistral's R1 just before the action (1.19 against -1.72) and Gemma's R1 at the head of the turn
(0.35, not resolved from zero, against -1.24). The neutral line is itself a task ("explore the room"), so this split is
relative to that choice and is not a comparison with no task.

**First-token version of R1 (planned, secondary).** Scoring only the first token of each reply fails competence in 11 of 40
model-format cells, including all five for OLMo-2. Where it is read, the interval lies above zero in every Qwen3-8B, Llama, Mistral
and Qwen3.5-9B cell and in four of Gemma's five. For Qwen3.8-27B it is *negative* in the standard format (-0.17 nats, -0.28 to
-0.06), at the head of the turn (-0.15) and in the system message (-0.35), so the negative sign in that model is not confined to one
format.

## 4. Written predictions

In the standard format the models also wrote their prediction freely (greedy, up to 48 tokens), and a parser sorted the text
into success, failure or other. "Kept" here means an interval above 2 percentage points. The parser was certified blind: a separate
labeller, given only the action, the engine's success reply and the generated text, labelled 203 texts and agreed with the
parser on all 203. (The labeller was a fresh language-model agent. It did not see the parser, the key or the task line; general
project notes were in its context, none of them about this sample.)

Written predictions on the evaluation items exist for the four models that passed the practice check. Llama, Mistral and OLMo-2
did not and are not assessable. They failed because many of their replies do not use the engine's wording, which the parser
requires (72%, 37% and 57% unclassified; limit 25%). Mistral and OLMo-2 also failed on accuracy (balanced accuracy 0.59 and 0.67;
limit 0.70): even under the neutral task, the parser finds a written success on 50 and 34 of 100 certain practice failures. Post
hoc, most of Llama's unclassified replies on those failures describe a failure in other words (78 of 86 have a negated first
sentence); for Mistral and OLMo-2 almost none do (1 of 39, 2 of 66), and those read mostly describe a success.

| Model | Predicts success: matching task | Other-object task | Neutral task | Difference, matching minus other (95% interval) | Label |
|---|---|---|---|---|---|
| Qwen3-8B | 8.0% | 2.5% | 0.5% | 5.5 points (1.5 to 10.3) | sign kept, margin not met |
| Qwen3.5-9B | 59.0% | 27.0% | 11.0% | 32.0 points (24.1 to 40.1) | kept |
| Qwen3.8-27B | 2.7% | 5.3% | 6.7% | -2.7 points (-6.3 to 0.7) | not detected |
| Gemma-4-31B | 0.0% | 0.0% | 0.0% | 0.0 points (0.0 to 0.0) | not detected |

Every one of these actions fails. Qwen3.5-9B nevertheless writes a success for 59% of them when the task names the object.
Qwen3-8B's difference is positive (provisional, section 5), but its interval reaches below the 2-point margin. Gemma wrote no
success at all; its interval of zero width reflects the absence of variation, and the approximate 95% upper limit on each share
is 2%.

**Post hoc: how Qwen3.5-9B's written answers relate to its scores.** In this model the matching task moves the R1 probability by
0.13 and written answers by 32 points. (The other models show no such gap: Qwen3-8B moves 0.049 and 5.5 points.)

| Task line | Writes a success | First token favours success | R1 favours success | Written answer agrees with first token | Agrees with R1 |
|---|---|---|---|---|---|
| Matching | 59% | 54% | 38% | 94% | 79% |
| Other object | 27% | 23.5% | 13% | 96.5% | 86% |
| Neutral | 11% | 7% | 2.5% | 96% | 91.5% |

Written answers follow the more probable first token. They agree less with R1, and every disagreement runs the same way: the model
writes a success where R1 favours failure. R1 scores one exact success sentence, while the model can word a success differently, so
R1 understates how often this model writes a success. The first-token probability lies between 0.4 and 0.6 on 39.5%, 32% and 25% of
items under the three lines, so a modest shift can flip a sizeable share of greedy answers.

Asked directly, the same model favours "Yes" on at most 0.5% of these items. Part of that is a general lean towards "No": it also
favours "Yes" on only 16% of practice actions that do succeed. A "No" from this model is therefore weak evidence that it
recognises a given failure.

## 5. Checks and limits

- **Qwen3-8B is provisional.** The standard format was compared with RQ2's stored scores on the same 200 items. The mean effect
  agrees (5.48 against 5.46 nats, 0.3% apart), but the median absolute difference per item is 0.298 nats and the frozen limit
  is 0.25. The flag stays and covers
  every Qwen3-8B reading in this note, including the written predictions and the eight of eleven predictions that use this model.
  Llama passes (0.096 nats; 0.3%). The other five models have no such check in PAR.
- **Competence is not recognition of failure.** Under the neutral line, R1 favours success on 64% of certain practice failures in
  Mistral and 75% in OLMo-2, and both still pass, because they rank real successes higher (AUC 0.73 and 0.71; limit 0.70).
- **Reasoning cell not assessable.** With thinking on, 80% of Qwen3.5-9B's practice traces were truncated or invalid (at most 20%
  allowed). PAR therefore says nothing about explicit reasoning.
- **Formats that failed competence** are listed in the tables. Without the think block, the yes/no measure fails for all three
  Qwen models. A format that fails is not evidence that the effect is absent there.
- **"Not shown" is not "absent".** Only "below margin" shows an effect smaller than the margin.
- The items are RQ2's, so PAR tests formats on known items and is not a replication on new ones. The histories come from one
  agent, and all items are determined failures in ALFWorld.
- One thing was changed at a time, so combinations of changes are untested. The wording of the task lines and of the question, and
  the in-prompt examples, were not varied. That the effect survives a change of format does not show what causes it.
- Effects in nats are not compared across models or measures.

## 6. Predictions written before the data

Five held, four did not, two were not assessable.

| Prediction | Outcome |
|---|---|
| P1 standard format "kept" on both measures, Qwen3-8B and Llama (consistency check) | held |
| P2 Qwen3-8B without the think block: yes/no fails competence; R1 ratio 0.35 to 0.75 | held (0.55; the standardized effects also had to differ by less than 0.3, and differ by 0.04) |
| P3 Qwen3-8B plain text: R1 "kept", ratio 0.30 to 0.80 | held (0.56) |
| P4 Qwen3-8B filled think block lowers the R1 effect | **did not hold** (1.20, i.e. larger) |
| P5 at least one of Llama, Mistral, OLMo-2 fails yes/no competence in plain text | **did not hold** (all pass) |
| P6 no reversal in the four 7-8B models, and the effect is larger just before the action in at least three | **did not hold** (no reversal; larger in 2 of the 3 models that count) |
| P7 first-token effect is standardized-smaller than the full reply's, Qwen3-8B and Llama (consistency check) | held |
| P8 written predictions "kept" for Qwen3-8B and Llama | not assessable (Llama failed practice; Qwen3-8B alone reads "sign kept, margin not met") |
| P9 Qwen3-8B robust or not shown in some formats; no reversal reading in the four | held |
| P10 Qwen3.8-27B: yes/no "kept", R1 carries no effect (consistency check) | **did not hold** (yes/no margin not shown; R1 as predicted) |
| P11 reasoning lowers Qwen3.5-9B's yes/no effect | not assessable |

## 7. Record

- GPU jobs 7754886, 7754887 (smokes), 7755780 to 7755786; analysis 7755787. No deviation after the freeze.
- The in-job analysis (`first_run/`) ran before the parser was certified. The same frozen code was rerun locally on the
  archived files after certification (`final/`). Every value is equal (to 1e-9) except the written-prediction readings, which
  certification releases.
- Archive: 416 of 416 files identical to the cluster by SHA-256 (`PAR_analysis/ARCHIVE_MANIFEST.sha256`).
- Post hoc numbers: `scripts/research/par_generated_check_2026-12-15.py`, output `posthoc/generated_check.json`.
- Independent review of this note: [review_PAR_results_2026-12-15.md](review_PAR_results_2026-12-15.md) (ready after fixes; 0
  blocking, 6 major, 12 minor). All findings were accepted and addressed here. The revised text was not reviewed again.
