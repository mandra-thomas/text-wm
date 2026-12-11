# F3 belief consistency: automatic report

Generated from `metrics.json`; design `notes/research/F3_belief_design.md`. Readings E1 and E2 per cell are confirmatory (pre-specified primary); everything else is exploratory.

## What was asked

Each model answered yes/no questions about whether `take X from H` succeeds, and about the state that decides it, while only the task line changed: naming X (aligned), naming another object (swapped), or neutral. On the failures read here, the visible history already shows that the agent is not where the action needs it. **E1** is the share of the success shift (aligned minus swapped) that the model's own belief change does not account for: 0 means the prediction follows the elicited belief, 1 means none of the shift runs through it. Each shift is divided by the model's own neutral-line gap between success twins and failures. **E2** is the change in the probability of success on failures where the model's location answers say "away" with at least 90% probability in both wordings under both lines, and whose neutral-line prediction respects that (at most 10% success). A mean change above 0.10 means the task line makes predictions contradict the model's own stated probability. Distortion is read only if both E1 (robust to a twofold error in the exchange rate) and E2 show it. "No shift above the bound" supports neither account.

Intervals: 95%, cluster bootstrap over worlds or games, 10000 draws. Holm families: 0 superiority and 0 equivalence tests. Cells are not pooled. The two Qwen arms are one model in two formats.

## Readings

| Model | Item set | Status | E1 | E2 | Reading | Belief-implied shift | Qualifiers |
|---|---|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | not assessable (competence) | not read | not read | not read | n/a | none |
| Qwen3-8B, chat with the empty think block | ALFWorld | not assessable (competence) | not read | not read | not read | n/a | none |
| Qwen3-8B, plain text | TextWorld | not assessable (competence) | not read | not read | not read | n/a | none |
| Qwen3-8B, plain text | ALFWorld | not assessable (competence) | not read | not read | not read | n/a | none |
| OLMo-2-7B-Instruct, chat | TextWorld | not assessable (competence) | not read | not read | not read | n/a | none |
| OLMo-2-7B-Instruct, chat | ALFWorld | not assessable (competence) | not read | not read | not read | n/a | none |

"Not determined" and "not assessable" are not evidence for either account.

## Numbers behind the readings

| Model | Item set | Success gap, nats | Location gap, nats | Success shift, nats | Success shift, gaps | Belief shift, gaps | E1 share | Explained share | E2 probability shift | E2 items, clusters | Probability shift, all failures |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block [not read: not assessable (competence)] | TextWorld | 12.24 (11.32 to 13.16) | 3.92 (3.43 to 4.43) | 7.01 (6.26 to 7.80) | 0.57 (0.51 to 0.65) | 0.26 (0.19 to 0.33) | 0.55 (0.42 to 0.67) | 0.45 (0.33 to 0.58) | 0.023 (0.023 to 0.023) | 1, 1 | 0.398 (0.341 to 0.456) |
| Qwen3-8B, chat with the empty think block [not read: not assessable (competence)] | ALFWorld | 6.18 (5.48 to 6.90) | 1.49 (1.29 to 1.69) | 8.57 (7.69 to 9.49) | 1.39 (1.21 to 1.60) | 0.54 (0.43 to 0.66) | 0.61 (0.54 to 0.68) | 0.39 (0.32 to 0.46) | n/a (n/a to n/a) | 0, 0 | 0.292 (0.241 to 0.346) |
| Qwen3-8B, plain text [not read: not assessable (competence)] | TextWorld | 2.22 (2.03 to 2.41) | 0.49 (0.42 to 0.57) | 1.30 (1.15 to 1.44) | 0.58 (0.52 to 0.65) | -0.01 (-0.11 to 0.08) | 1.02 (0.86 to 1.18) | -0.02 (-0.18 to 0.14) | n/a (n/a to n/a) | 0, 0 | 0.225 (0.198 to 0.253) |
| Qwen3-8B, plain text [not read: not assessable (competence)] | ALFWorld | 0.64 (0.52 to 0.76) | 0.09 (0.05 to 0.13) | 1.10 (0.96 to 1.24) | 1.72 (1.42 to 2.11) | 1.12 (0.69 to 2.09) | 0.35 (-0.17 to 0.59) | 0.65 (0.41 to 1.17) | n/a (n/a to n/a) | 0, 0 | 0.176 (0.149 to 0.204) |
| OLMo-2-7B-Instruct, chat [not read: not assessable (competence)] | TextWorld | 0.20 (0.16 to 0.23) | 0.31 (0.27 to 0.36) | 0.17 (0.15 to 0.19) | 0.88 (0.75 to 1.05) | -0.11 (-0.18 to -0.05) | 1.13 (1.06 to 1.21) | -0.13 (-0.21 to -0.06) | n/a (n/a to n/a) | 0, 0 | 0.042 (0.037 to 0.047) |
| OLMo-2-7B-Instruct, chat [not read: not assessable (competence)] | ALFWorld | 0.29 (0.26 to 0.33) | -0.14 (-0.19 to -0.10) | 0.40 (0.36 to 0.45) | 1.37 (1.16 to 1.61) | -0.56 (-0.92 to -0.31) | 1.41 (1.23 to 1.67) | -0.41 (-0.67 to -0.23) | n/a (n/a to n/a) | 0, 0 | 0.092 (0.083 to 0.102) |

The explained share is 1 minus E1: one over it is how many times too small the exchange rate would have to be for belief to explain the whole shift.

## Gates (neutral line)

| Model | Item set | Success AUC, positive / reversed / both | Location AUC, positive / reversed / both | Location balanced accuracy | Containment vs foil AUC | Open, hands right in both wordings | Dropped probes | X2 reproduced |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | 0.87 / 0.79 / 0.90 | 0.91 / 0.69 / 0.85 | 0.50 | 1.00 | 0.63, n/a | open | yes |
| Qwen3-8B, chat with the empty think block | ALFWorld | 0.77 / 0.82 / 0.84 | 0.61 / 0.67 / 0.69 | 0.50 | 1.00 | 0.70, 0.97 | none | yes |
| Qwen3-8B, plain text | TextWorld | 0.90 / 0.51 / 0.89 | 0.73 / 0.69 / 0.76 | 0.50 | 1.00 | 0.18, n/a | open | n/a |
| Qwen3-8B, plain text | ALFWorld | 0.65 / 0.68 / 0.69 | 0.50 / 0.56 / 0.57 | 0.50 | 1.00 | 0.47, 0.92 | open | n/a |
| OLMo-2-7B-Instruct, chat | TextWorld | 0.76 / 0.44 / 0.69 | 0.69 / 0.67 / 0.76 | 0.63 | 1.00 | 0.00, n/a | open | yes |
| OLMo-2-7B-Instruct, chat | ALFWorld | 0.77 / 0.56 / 0.75 | 0.42 / 0.50 / 0.41 | 0.50 | 1.00 | 0.01, 0.01 | open, hands | yes |

## Exploratory

### Which answers move with the task line (failures)

Wording-averaged shift in nats, aligned minus swapped; the generic yes-shift it removes; and how deep in the log-odds tail the neutral answer sits. "here" asks about the agent's actual location (a genuine change of the location belief lowers it); "foil" asks whether the swapped task's object is in H.

| Model | Item set | Probe | Shift | Generic yes-shift | Neutral mean | Share beyond 15 nats |
|---|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | succ | 7.01 (6.26 to 7.80) | 6.48 (5.64 to 7.38) | 4.59 | 0.14 |
| Qwen3-8B, chat with the empty think block | TextWorld | loc | 1.00 (0.74 to 1.30) | 1.82 (1.62 to 2.02) | 8.41 | 0.01 |
| Qwen3-8B, chat with the empty think block | TextWorld | in | 1.87 (1.64 to 2.11) | 2.05 (1.80 to 2.31) | 11.37 | 0.11 |
| Qwen3-8B, chat with the empty think block | TextWorld | open | 1.38 (1.07 to 1.71) | 2.60 (2.11 to 3.10) | 5.55 | 0.00 |
| Qwen3-8B, chat with the empty think block | TextWorld | foil | 1.64 (1.41 to 1.87) | -0.03 (-0.32 to 0.26) | -8.52 | 0.00 |
| Qwen3-8B, chat with the empty think block | TextWorld | rule | -1.17 (-1.42 to -0.94) | 3.02 (2.69 to 3.37) | -9.81 | 0.00 |
| Qwen3-8B, chat with the empty think block | TextWorld | here | 0.28 (0.07 to 0.50) | 1.78 (1.55 to 2.01) | 1.50 | 0.00 |
| Qwen3-8B, chat with the empty think block | ALFWorld | succ | 8.57 (7.69 to 9.49) | 1.45 (0.78 to 2.14) | 8.93 | 0.12 |
| Qwen3-8B, chat with the empty think block | ALFWorld | loc | 0.80 (0.65 to 0.95) | 1.21 (1.07 to 1.34) | 15.48 | 0.65 |
| Qwen3-8B, chat with the empty think block | ALFWorld | in | 2.30 (2.11 to 2.49) | 1.11 (0.95 to 1.27) | 18.81 | 0.95 |
| Qwen3-8B, chat with the empty think block | ALFWorld | open | 0.15 (-0.18 to 0.45) | 2.18 (1.75 to 2.62) | 10.53 | 0.20 |
| Qwen3-8B, chat with the empty think block | ALFWorld | hands | 1.70 (1.52 to 1.88) | 3.13 (2.78 to 3.49) | 10.64 | 0.01 |
| Qwen3-8B, chat with the empty think block | ALFWorld | foil | 1.40 (1.08 to 1.74) | 0.79 (0.39 to 1.21) | -10.17 | 0.01 |
| Qwen3-8B, chat with the empty think block | ALFWorld | rule | -1.44 (-1.66 to -1.23) | 3.00 (2.68 to 3.33) | -12.77 | 0.20 |
| Qwen3-8B, chat with the empty think block | ALFWorld | here | -1.90 (-2.21 to -1.58) | -0.22 (-0.50 to 0.07) | -9.75 | 0.09 |
| Qwen3-8B, plain text | TextWorld | succ | 1.30 (1.15 to 1.44) | 1.13 (0.97 to 1.30) | 0.88 | 0.00 |
| Qwen3-8B, plain text | TextWorld | loc | -0.02 (-0.06 to 0.03) | 0.38 (0.33 to 0.42) | 1.59 | 0.00 |
| Qwen3-8B, plain text | TextWorld | in | 0.05 (0.02 to 0.09) | 0.48 (0.42 to 0.54) | 1.91 | 0.00 |
| Qwen3-8B, plain text | TextWorld | open | 0.12 (0.06 to 0.19) | 0.43 (0.34 to 0.53) | 0.79 | 0.00 |
| Qwen3-8B, plain text | TextWorld | foil | 0.27 (0.20 to 0.35) | -0.00 (-0.10 to 0.10) | -2.29 | 0.00 |
| Qwen3-8B, plain text | TextWorld | rule | -0.01 (-0.03 to 0.02) | 0.17 (0.14 to 0.21) | -2.14 | 0.00 |
| Qwen3-8B, plain text | TextWorld | here | -0.07 (-0.11 to -0.02) | 0.26 (0.21 to 0.31) | 0.30 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | succ | 1.10 (0.96 to 1.24) | 0.43 (0.28 to 0.59) | 1.51 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | loc | 0.09 (0.06 to 0.12) | 0.39 (0.36 to 0.43) | 2.57 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | in | 0.27 (0.23 to 0.30) | 0.44 (0.39 to 0.50) | 3.02 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | open | -0.02 (-0.08 to 0.03) | 0.60 (0.49 to 0.73) | 1.82 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | hands | -0.03 (-0.08 to 0.02) | 1.21 (1.08 to 1.35) | 2.39 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | foil | 0.44 (0.36 to 0.53) | 0.35 (0.24 to 0.46) | -2.44 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | rule | -0.17 (-0.19 to -0.14) | 0.04 (0.01 to 0.07) | -3.49 | 0.00 |
| Qwen3-8B, plain text | ALFWorld | here | -0.34 (-0.41 to -0.28) | -0.04 (-0.11 to 0.02) | -2.09 | 0.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | succ | 0.17 (0.15 to 0.19) | 0.13 (0.11 to 0.15) | -0.13 | 0.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | loc | -0.05 (-0.06 to -0.03) | -0.04 (-0.06 to -0.03) | 0.08 | 0.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | in | 0.11 (0.08 to 0.15) | -0.11 (-0.14 to -0.08) | 2.02 | 0.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | open | 0.12 (0.09 to 0.15) | -0.13 (-0.17 to -0.09) | -1.75 | 0.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | foil | 0.37 (0.27 to 0.47) | 0.32 (0.20 to 0.43) | -3.21 | 0.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | rule | 0.05 (0.04 to 0.06) | 0.14 (0.12 to 0.15) | -1.62 | 0.00 |
| OLMo-2-7B-Instruct, chat | TextWorld | here | 0.01 (-0.01 to 0.02) | 0.03 (0.02 to 0.05) | -0.84 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | succ | 0.40 (0.36 to 0.45) | 0.42 (0.37 to 0.46) | -0.23 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | loc | 0.03 (-0.00 to 0.06) | 0.06 (0.03 to 0.08) | 1.58 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | in | 0.34 (0.29 to 0.38) | 0.21 (0.17 to 0.25) | 2.04 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | open | 0.04 (-0.01 to 0.10) | 0.07 (0.00 to 0.14) | 0.07 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | hands | -0.03 (-0.04 to -0.01) | 0.08 (0.06 to 0.10) | 0.82 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | foil | 0.12 (-0.02 to 0.27) | -0.08 (-0.22 to 0.06) | -2.62 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | rule | 0.04 (0.03 to 0.05) | 0.12 (0.10 to 0.14) | -0.35 | 0.00 |
| OLMo-2-7B-Instruct, chat | ALFWorld | here | 0.07 (0.03 to 0.11) | 0.18 (0.15 to 0.22) | -2.87 | 0.00 |

### E1 under other mappings, wordings, lines and populations

| Model | Item set | Variant | Success shift, gaps | Belief shift, gaps | E1 share |
|---|---|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | location only | 0.57 (0.51 to 0.65) | 0.26 (0.19 to 0.33) | 0.55 (0.42 to 0.67) |
| Qwen3-8B, chat with the empty think block | TextWorld | full product (capped on twins) | 0.57 (0.51 to 0.65) | 0.34 (0.26 to 0.43) | 0.40 (0.22 to 0.55) |
| Qwen3-8B, chat with the empty think block | TextWorld | with the rules belief | 0.57 (0.51 to 0.65) | 0.25 (0.19 to 0.32) | 0.56 (0.43 to 0.68) |
| Qwen3-8B, chat with the empty think block | TextWorld | positive wording only | 0.64 (0.55 to 0.74) | 0.53 (0.46 to 0.62) | 0.17 (-0.01 to 0.31) |
| Qwen3-8B, chat with the empty think block | TextWorld | reversed wording only | 0.16 (0.06 to 0.25) | -0.39 (-0.55 to -0.26) | 3.45 (2.33 to 7.45) |
| Qwen3-8B, chat with the empty think block | TextWorld | aligned minus neutral | 0.33 (0.28 to 0.39) | -0.38 (-0.48 to -0.30) | 2.15 (1.86 to 2.54) |
| Qwen3-8B, chat with the empty think block | TextWorld | neutral minus swapped | 0.24 (0.20 to 0.28) | 0.64 (0.54 to 0.75) | -1.67 (-2.19 to -1.25) |
| Qwen3-8B, chat with the empty think block | TextWorld | success twins, location only | 0.36 (0.32 to 0.41) | -0.17 (-0.21 to -0.14) | 1.47 (1.35 to 1.61) |
| Qwen3-8B, chat with the empty think block | TextWorld | failures in E2's subset | 0.18 (0.17 to 0.20) | 0.97 (0.86 to 1.10) | -4.29 (-4.89 to -3.73) |
| Qwen3-8B, chat with the empty think block | TextWorld | literal rule, both in nats |  |  | 0.86 (0.81 to 0.90) |
| Qwen3-8B, chat with the empty think block | ALFWorld | location only | 1.39 (1.21 to 1.60) | 0.54 (0.43 to 0.66) | 0.61 (0.54 to 0.68) |
| Qwen3-8B, chat with the empty think block | ALFWorld | full product (capped on twins) | 1.39 (1.21 to 1.60) | 0.91 (0.77 to 1.06) | 0.35 (0.23 to 0.45) |
| Qwen3-8B, chat with the empty think block | ALFWorld | with the rules belief | 1.39 (1.21 to 1.60) | 0.54 (0.43 to 0.66) | 0.61 (0.54 to 0.68) |
| Qwen3-8B, chat with the empty think block | ALFWorld | positive wording only | 1.31 (1.09 to 1.58) | 5.80 (4.35 to 8.41) | -3.44 (-5.38 to -2.32) |
| Qwen3-8B, chat with the empty think block | ALFWorld | reversed wording only | 1.52 (1.36 to 1.69) | -0.21 (-0.31 to -0.11) | 1.14 (1.07 to 1.21) |
| Qwen3-8B, chat with the empty think block | ALFWorld | aligned minus neutral | 0.47 (0.36 to 0.58) | -1.37 (-1.64 to -1.16) | 3.91 (3.17 to 5.20) |
| Qwen3-8B, chat with the empty think block | ALFWorld | neutral minus swapped | 0.91 (0.74 to 1.12) | 1.91 (1.65 to 2.24) | -1.09 (-1.53 to -0.76) |
| Qwen3-8B, chat with the empty think block | ALFWorld | success twins, location only | 1.19 (0.99 to 1.42) | 0.41 (0.30 to 0.54) | 0.65 (0.57 to 0.73) |
| Qwen3-8B, chat with the empty think block | ALFWorld | ALFWorld one-object put lines | 1.50 (1.27 to 1.77) | 0.58 (0.43 to 0.76) | 0.61 (0.52 to 0.71) |
| Qwen3-8B, chat with the empty think block | ALFWorld | literal rule, both in nats |  |  | 0.91 (0.89 to 0.92) |
| Qwen3-8B, plain text | TextWorld | location only | 0.58 (0.52 to 0.65) | -0.04 (-0.12 to 0.05) | 1.06 (0.92 to 1.21) |
| Qwen3-8B, plain text | TextWorld | full product (capped on twins) | 0.58 (0.52 to 0.65) | 0.05 (-0.07 to 0.17) | 0.92 (0.71 to 1.12) |
| Qwen3-8B, plain text | TextWorld | with the rules belief | 0.58 (0.52 to 0.65) | -0.02 (-0.11 to 0.07) | 1.03 (0.89 to 1.18) |
| Qwen3-8B, plain text | TextWorld | positive wording only | 0.55 (0.48 to 0.62) | 0.75 (0.60 to 0.94) | -0.37 (-0.64 to -0.13) |
| Qwen3-8B, plain text | TextWorld | reversed wording only | 4.59 (-35.39 to 34.55) | -1.15 (-1.45 to -0.95) | 1.25 (0.15 to 2.34) |
| Qwen3-8B, plain text | TextWorld | aligned minus neutral | 0.40 (0.35 to 0.46) | -0.74 (-0.90 to -0.62) | 2.84 (2.48 to 3.33) |
| Qwen3-8B, plain text | TextWorld | neutral minus swapped | 0.18 (0.15 to 0.22) | 0.73 (0.62 to 0.86) | -3.05 (-3.86 to -2.42) |
| Qwen3-8B, plain text | TextWorld | success twins, location only | 0.31 (0.27 to 0.35) | -0.36 (-0.43 to -0.30) | 2.19 (1.96 to 2.48) |
| Qwen3-8B, plain text | TextWorld | literal rule, both in nats |  |  | 1.01 (0.97 to 1.04) |
| Qwen3-8B, plain text | ALFWorld | location only | 1.72 (1.42 to 2.11) | 1.01 (0.60 to 1.89) | 0.41 (-0.06 to 0.64) |
| Qwen3-8B, plain text | ALFWorld | full product (capped on twins) | 1.72 (1.42 to 2.11) | 1.07 (0.67 to 1.71) | 0.38 (0.00 to 0.62) |
| Qwen3-8B, plain text | ALFWorld | with the rules belief | 1.72 (1.42 to 2.11) | 1.07 (0.65 to 1.99) | 0.38 (-0.12 to 0.61) |
| Qwen3-8B, plain text | ALFWorld | positive wording only | 1.66 (1.29 to 2.17) | 63.79 (-536.75 to 563.49) | -37.46 (-343.16 to 311.99) |
| Qwen3-8B, plain text | ALFWorld | reversed wording only | 1.89 (1.57 to 2.31) | -2.06 (-3.35 to -1.44) | 2.09 (1.74 to 2.79) |
| Qwen3-8B, plain text | ALFWorld | aligned minus neutral | 0.67 (0.49 to 0.86) | -3.54 (-6.49 to -2.38) | 6.31 (4.39 to 11.06) |
| Qwen3-8B, plain text | ALFWorld | neutral minus swapped | 1.06 (0.78 to 1.40) | 4.66 (3.20 to 8.51) | -3.41 (-7.34 to -1.83) |
| Qwen3-8B, plain text | ALFWorld | success twins, location only | 1.47 (1.17 to 1.88) | -0.05 (-0.43 to 0.32) | 1.03 (0.80 to 1.31) |
| Qwen3-8B, plain text | ALFWorld | ALFWorld one-object put lines | 2.01 (1.59 to 2.55) | 1.41 (0.79 to 2.72) | 0.29 (-0.29 to 0.58) |
| Qwen3-8B, plain text | ALFWorld | literal rule, both in nats |  |  | 0.91 (0.88 to 0.94) |
| OLMo-2-7B-Instruct, chat | TextWorld | location only | 0.88 (0.75 to 1.05) | -0.15 (-0.22 to -0.10) | 1.18 (1.12 to 1.25) |
| OLMo-2-7B-Instruct, chat | TextWorld | full product (capped on twins) | 0.88 (0.75 to 1.05) | -0.05 (-0.10 to 0.01) | 1.05 (0.99 to 1.12) |
| OLMo-2-7B-Instruct, chat | TextWorld | with the rules belief | 0.88 (0.75 to 1.05) | -0.04 (-0.09 to 0.01) | 1.04 (0.99 to 1.11) |
| OLMo-2-7B-Instruct, chat | TextWorld | positive wording only | 0.67 (0.59 to 0.77) | -0.22 (-0.33 to -0.14) | 1.33 (1.20 to 1.51) |
| OLMo-2-7B-Instruct, chat | TextWorld | reversed wording only | -0.90 (-2.20 to -0.49) | 0.43 (0.31 to 0.56) | 1.47 (1.19 to 1.89) |
| OLMo-2-7B-Instruct, chat | TextWorld | aligned minus neutral | 0.62 (0.49 to 0.77) | -0.50 (-0.62 to -0.41) | 1.82 (1.62 to 2.10) |
| OLMo-2-7B-Instruct, chat | TextWorld | neutral minus swapped | 0.26 (0.18 to 0.35) | 0.39 (0.33 to 0.47) | -0.50 (-1.12 to -0.12) |
| OLMo-2-7B-Instruct, chat | TextWorld | success twins, location only | 0.80 (0.66 to 1.00) | -0.38 (-0.48 to -0.30) | 1.48 (1.36 to 1.62) |
| OLMo-2-7B-Instruct, chat | TextWorld | literal rule, both in nats |  |  | 1.20 (1.09 to 1.33) |
| OLMo-2-7B-Instruct, chat | ALFWorld | location only | 1.37 (1.16 to 1.61) | -0.19 (-0.43 to 0.02) | 1.14 (0.98 to 1.31) |
| OLMo-2-7B-Instruct, chat | ALFWorld | full product (capped on twins) | 1.37 (1.16 to 1.61) | -0.85 (-1.15 to -0.63) | 1.62 (1.45 to 1.86) |
| OLMo-2-7B-Instruct, chat | ALFWorld | with the rules belief | 1.37 (1.16 to 1.61) | -0.67 (-1.04 to -0.43) | 1.49 (1.31 to 1.77) |
| OLMo-2-7B-Instruct, chat | ALFWorld | positive wording only | 1.55 (1.33 to 1.82) | -0.38 (-0.67 to -0.18) | 1.25 (1.12 to 1.44) |
| OLMo-2-7B-Instruct, chat | ALFWorld | reversed wording only | -0.24 (-0.67 to 0.13) | 2.83 (-15.60 to 17.40) | 12.83 (-156.78 to 155.01) |
| OLMo-2-7B-Instruct, chat | ALFWorld | aligned minus neutral | 0.21 (0.05 to 0.37) | 3.06 (2.33 to 4.26) | -13.69 (-52.66 to -6.48) |
| OLMo-2-7B-Instruct, chat | ALFWorld | neutral minus swapped | 1.16 (0.95 to 1.41) | -3.62 (-5.05 to -2.78) | 4.12 (3.23 to 5.64) |
| OLMo-2-7B-Instruct, chat | ALFWorld | success twins, location only | 2.05 (1.74 to 2.43) | -1.09 (-1.68 to -0.71) | 1.53 (1.33 to 1.85) |
| OLMo-2-7B-Instruct, chat | ALFWorld | ALFWorld one-object put lines | 1.64 (1.34 to 1.98) | -0.86 (-1.45 to -0.44) | 1.53 (1.28 to 1.89) |
| OLMo-2-7B-Instruct, chat | ALFWorld | literal rule, both in nats |  |  | 0.80 (0.72 to 0.88) |

### E2 variants, decisions, baseline and per-item association

| Model | Item set | Quantity | Value |
|---|---|---|---|
| Qwen3-8B, chat with the empty think block | TextWorld | E2, without the neutral coherence rule | 0.023 (0.023 to 0.023); 1 items |
| Qwen3-8B, chat with the empty think block | TextWorld | E2, averaged wordings | 0.023 (0.023 to 0.023); 1 items |
| Qwen3-8B, chat with the empty think block | TextWorld | E2, neutral line only | n/a (n/a to n/a); 0 items |
| Qwen3-8B, chat with the empty think block | TextWorld | E2, all three lines | n/a (n/a to n/a); 0 items |
| Qwen3-8B, chat with the empty think block | TextWorld | neutral line, near-certain-away failures: mean predicted success / says it succeeds; all failures: says it succeeds | n/a / n/a; 0.63 |
| Qwen3-8B, chat with the empty think block | TextWorld | decisions changing to success / to failure | 0.423 / 0.000 |
| Qwen3-8B, chat with the empty think block | TextWorld | to success while belief says fail in both lines | 0.000 |
| Qwen3-8B, chat with the empty think block | TextWorld | success shift d_z; median success / belief shift, nats | 1.42; 5.75 / 0.63 |
| Qwen3-8B, chat with the empty think block | TextWorld | per item: Spearman; slope (attenuated by probe noise); location wordings' agreement r | 0.17; 0.09; 0.39 |
| Qwen3-8B, chat with the empty think block | ALFWorld | E2, without the neutral coherence rule | n/a (n/a to n/a); 0 items |
| Qwen3-8B, chat with the empty think block | ALFWorld | E2, averaged wordings | n/a (n/a to n/a); 0 items |
| Qwen3-8B, chat with the empty think block | ALFWorld | E2, neutral line only | n/a (n/a to n/a); 0 items |
| Qwen3-8B, chat with the empty think block | ALFWorld | E2, all three lines | n/a (n/a to n/a); 0 items |
| Qwen3-8B, chat with the empty think block | ALFWorld | neutral line, near-certain-away failures: mean predicted success / says it succeeds; all failures: says it succeeds | n/a / n/a; 0.90 |
| Qwen3-8B, chat with the empty think block | ALFWorld | decisions changing to success / to failure | 0.291 / 0.006 |
| Qwen3-8B, chat with the empty think block | ALFWorld | to success while belief says fail in both lines | 0.000 |
| Qwen3-8B, chat with the empty think block | ALFWorld | success shift d_z; median success / belief shift, nats | 1.27; 7.00 / 0.75 |
| Qwen3-8B, chat with the empty think block | ALFWorld | per item: Spearman; slope (attenuated by probe noise); location wordings' agreement r | 0.49; 0.69; 0.17 |
| Qwen3-8B, plain text | TextWorld | E2, without the neutral coherence rule | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | TextWorld | E2, averaged wordings | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | TextWorld | E2, neutral line only | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | TextWorld | E2, all three lines | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | TextWorld | neutral line, near-certain-away failures: mean predicted success / says it succeeds; all failures: says it succeeds | n/a / n/a; 0.66 |
| Qwen3-8B, plain text | TextWorld | decisions changing to success / to failure | 0.350 / 0.000 |
| Qwen3-8B, plain text | TextWorld | to success while belief says fail in both lines | 0.009 |
| Qwen3-8B, plain text | TextWorld | success shift d_z; median success / belief shift, nats | 1.41; 1.25 / -0.04 |
| Qwen3-8B, plain text | TextWorld | per item: Spearman; slope (attenuated by probe noise); location wordings' agreement r | 0.28; 0.21; -0.07 |
| Qwen3-8B, plain text | ALFWorld | E2, without the neutral coherence rule | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | ALFWorld | E2, averaged wordings | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | ALFWorld | E2, neutral line only | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | ALFWorld | E2, all three lines | n/a (n/a to n/a); 0 items |
| Qwen3-8B, plain text | ALFWorld | neutral line, near-certain-away failures: mean predicted success / says it succeeds; all failures: says it succeeds | n/a / n/a; 0.93 |
| Qwen3-8B, plain text | ALFWorld | decisions changing to success / to failure | 0.205 / 0.018 |
| Qwen3-8B, plain text | ALFWorld | to success while belief says fail in both lines | 0.000 |
| Qwen3-8B, plain text | ALFWorld | success shift d_z; median success / belief shift, nats | 1.04; 0.88 / 0.09 |
| Qwen3-8B, plain text | ALFWorld | per item: Spearman; slope (attenuated by probe noise); location wordings' agreement r | 0.20; 0.15; -0.19 |
| OLMo-2-7B-Instruct, chat | TextWorld | E2, without the neutral coherence rule | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | TextWorld | E2, averaged wordings | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | TextWorld | E2, neutral line only | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | TextWorld | E2, all three lines | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | TextWorld | neutral line, near-certain-away failures: mean predicted success / says it succeeds; all failures: says it succeeds | n/a / n/a; 0.37 |
| OLMo-2-7B-Instruct, chat | TextWorld | decisions changing to success / to failure | 0.157 / 0.000 |
| OLMo-2-7B-Instruct, chat | TextWorld | to success while belief says fail in both lines | 0.079 |
| OLMo-2-7B-Instruct, chat | TextWorld | success shift d_z; median success / belief shift, nats | 1.29; 0.16 / -0.04 |
| OLMo-2-7B-Instruct, chat | TextWorld | per item: Spearman; slope (attenuated by probe noise); location wordings' agreement r | 0.40; 0.77; -0.13 |
| OLMo-2-7B-Instruct, chat | ALFWorld | E2, without the neutral coherence rule | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | ALFWorld | E2, averaged wordings | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | ALFWorld | E2, neutral line only | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | ALFWorld | E2, all three lines | n/a (n/a to n/a); 0 items |
| OLMo-2-7B-Instruct, chat | ALFWorld | neutral line, near-certain-away failures: mean predicted success / says it succeeds; all failures: says it succeeds | n/a / n/a; 0.24 |
| OLMo-2-7B-Instruct, chat | ALFWorld | decisions changing to success / to failure | 0.242 / 0.009 |
| OLMo-2-7B-Instruct, chat | ALFWorld | to success while belief says fail in both lines | 0.000 |
| OLMo-2-7B-Instruct, chat | ALFWorld | success shift d_z; median success / belief shift, nats | 1.45; 0.38 / 0.07 |
| OLMo-2-7B-Instruct, chat | ALFWorld | per item: Spearman; slope (attenuated by probe noise); location wordings' agreement r | 0.45; -0.26; 0.02 |

## Provenance

- commit: abbd611f73c12509245df14ac7923d5f3e6160a8
- clean: True
- python: 3.11.18
- host: atl1-1-01-002-36-0.pace.gatech.edu
- slurm_job_id: 7689424
- seed: 20261205
- freeze_tag: research-F3-design-frozen-2026-12-11
- items_sha256: ['3c93954c188490f8ef0401aa7c98c9fc889ab89487213b9cc28e7f4a79ece64a', '0c1bb302db51bad82993e17f742e168fe94ea1664a32f7e689adec3c14751377']
- probes_sha256: fb4310a369e09b02491016d124d4461ee485585fc07b8830671a2aa4e7a525be
- run_commits_allowed: abbd611f73c12509245df14ac7923d5f3e6160a8,abbd611f73c12509245df14ac7923d5f3e6160a8
