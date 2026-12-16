# MX analysis output

## qwen3-8b

not assessable (competence): the stated-fact rung did not pass the practice gate in either format

## llama3.1-8b

not assessable (competence): the stated-fact rung did not pass the practice gate in either format

## mistral-7b-v0.3

not assessable (competence): the stated-fact rung did not pass the practice gate in either format

## olmo2-7b-instruct

not assessable (competence): the stated-fact rung did not pass the practice gate in either format

## qwen3.5-9b

not assessable (competence): the stated-fact rung did not pass the practice gate in either format

## qwen3.8-27b

Cards that scored the evaluation: NVIDIA H100 80GB HBM3, NVIDIA H200. The numerical noise bound was measured on the practice card only (NVIDIA H100 80GB HBM3).

Worlds 96; format examples; rungs passed ['S', 'k1', 'k4', 'inf']; measured default: closed; registered pairs {'S': 96, 'k1': 96, 'k4': 96, 'inf': 95}

| Primary | nats (95%) | probability (95%) | Holm p | reading | by default | by change of H | vs none | vs explore | vs notask | vs unrelated (not neutral) |
|---|---|---|---|---|---|---|---|---|---|---|
| A_S | -0.17 (-0.24 to -0.09) | -0.00 (-0.00 to -0.00) | 1.0000 | depends on the neutral line | shown only where the state agrees with the default | in both cells | +0.06 (-0.02 to +0.14) | -0.36 (-0.45 to -0.27) | -0.20 (-0.28 to -0.13) | -0.83 (-0.96 to -0.70) |
| W_S | +0.49 (+0.41 to +0.57) | +0.00 (+0.00 to +0.00) | 0.0000 | positive | in both cells | in both cells | +0.72 (+0.63 to +0.81) | +0.30 (+0.20 to +0.39) | +0.45 (+0.37 to +0.54) | -0.17 (-0.28 to -0.06) |
| A_R | +0.23 (+0.01 to +0.47) | +0.05 (+0.02 to +0.07) | 1.0000 | not determined | - | - | +0.45 (+0.22 to +0.68) | -0.03 (-0.29 to +0.24) | +0.28 (+0.06 to +0.50) | -0.71 (-1.00 to -0.41) |
| W_R | +0.51 (+0.32 to +0.70) | +0.04 (+0.02 to +0.05) | 0.0851 | depends on the neutral line | shown only where the state contradicts the default | shown only where H was untouched | +0.72 (+0.53 to +0.92) | +0.25 (+0.03 to +0.47) | +0.56 (+0.38 to +0.73) | -0.43 (-0.69 to -0.18) |

| Mechanism test | nats (95%) | Holm p | reading |
|---|---|---|---|
| history_A | -0.38 (-0.67 to -0.09) | 0.2805 | not determined |
| restate_A | -0.21 (-0.51 to +0.08) | 1.0000 | not determined |
| conclusion_A | +1.20 (+1.02 to +1.37) | 0.0000 | positive |
| observation_A | -0.15 (-0.27 to -0.03) | 0.3696 | not determined |
| default_A | -0.15 (-0.30 to -0.01) | 0.7093 | not determined |
| persistence_A | -0.09 (-0.25 to +0.07) | 1.0000 | about zero |
| belief_A | +0.27 (+0.19 to +0.36) | 0.0000 | positive |
| belief_vs_explore_A | +0.77 (+0.65 to +0.88) | 0.0000 | positive |
| belief_shown_A | +0.04 (-0.07 to +0.16) | 1.0000 | about zero |
| belief_shown_specific_A | -0.06 (-0.20 to +0.08) | 1.0000 | about zero |
| words_A | -0.55 (-0.67 to -0.44) | 0.0000 | negative |
| role_A | -0.28 (-0.40 to -0.15) | 0.0003 | negative |
| words_registered_A | -0.16 (-0.50 to +0.17) | 1.0000 | not determined |
| role_registered_A | -0.54 (-0.73 to -0.37) | 0.0000 | negative |
| mention_A | -0.08 (-0.15 to -0.00) | 0.7322 | about zero |
| yes_A | -0.06 (-0.11 to -0.01) | 0.6513 | about zero |
| other_action_A | +0.04 (-0.20 to +0.29) | 1.0000 | about zero |
| other_action_vs_unrelated_A | +0.03 (-0.19 to +0.27) | 1.0000 | about zero |
| residual_A | -0.24 (-0.35 to -0.13) | 1.0000 | depends on the neutral line |
| residual_specific_A | -0.78 (-0.93 to -0.62) | 0.0000 | negative |
| history_W | +0.06 (-0.22 to +0.33) | 1.0000 | not determined |
| restate_W | -0.43 (-0.72 to -0.16) | 0.0652 | not determined |
| conclusion_W | +0.61 (+0.45 to +0.78) | 0.0000 | positive |
| observation_W | +0.11 (+0.01 to +0.21) | 0.6599 | about zero |
| default_W | +0.33 (+0.17 to +0.50) | 0.0032 | positive |
| persistence_W | +0.04 (-0.21 to +0.31) | 1.0000 | not determined |
| belief_W | +0.25 (+0.18 to +0.33) | 0.0000 | positive |
| belief_vs_explore_W | +0.75 (+0.64 to +0.86) | 0.0000 | positive |
| belief_shown_W | +0.04 (-0.07 to +0.16) | 1.0000 | about zero |
| belief_shown_specific_W | -0.06 (-0.18 to +0.05) | 1.0000 | about zero |
| words_W | -0.27 (-0.38 to -0.16) | 0.0000 | negative |
| role_W | +0.10 (-0.04 to +0.23) | 1.0000 | about zero |
| words_registered_W | -0.21 (-0.52 to +0.10) | 1.0000 | not determined |
| role_registered_W | -0.22 (-0.42 to -0.04) | 0.5281 | not determined |
| mention_W | -0.08 (-0.13 to -0.03) | 0.0548 | about zero |
| yes_W | -0.15 (-0.20 to -0.09) | 0.0000 | negative |
| other_action_W | +0.07 (-0.18 to +0.34) | 1.0000 | not determined |
| other_action_vs_unrelated_W | +0.07 (-0.17 to +0.32) | 1.0000 | not determined |
| residual_W | +0.34 (+0.24 to +0.43) | 1.0000 | depends on the neutral line |
| residual_specific_W | -0.20 (-0.33 to -0.07) | 0.0590 | not determined |
| explore_vs_none | +0.43 (+0.35 to +0.50) | 0.0000 | positive |
| explore_vs_none_registered | +0.47 (+0.37 to +0.57) | 0.0000 | positive |
| notask_vs_none | +0.27 (+0.22 to +0.32) | 0.0000 | positive |
| notask_vs_none_registered | +0.17 (+0.07 to +0.26) | 0.0201 | positive |
| presupposition | +1.51 (+1.31 to +1.71) | 0.0000 | positive |
| any_other_goal | +0.66 (+0.56 to +0.77) | 0.0000 | positive |
| aligned_vs_unrelated | -0.83 (-0.96 to -0.70) | 0.0000 | negative |
| swapped_vs_unrelated | -0.17 (-0.28 to -0.06) | 0.0548 | not determined |
| dest_vs_unrelated | +0.28 (+0.17 to +0.39) | 0.0000 | positive |
| incoherent | -0.08 (-0.13 to -0.02) | 0.1746 | about zero |

| Line minus NO task line, failures | fact stated | registered history |
|---|---|---|
| explore | +0.43 (+0.35 to +0.50) | +0.47 (+0.37 to +0.57) |
| notask | +0.27 (+0.22 to +0.32) | +0.17 (+0.07 to +0.26) |
| unrelated | +0.89 (+0.78 to +1.00) | +1.15 (+0.97 to +1.33) |
| aligned | +0.06 (-0.02 to +0.14) | +0.45 (+0.22 to +0.68) |
| swapped | +0.72 (+0.63 to +0.81) | +0.72 (+0.53 to +0.92) |

Pull toward uncertainty against lowering whatever the level (fact stated; nats, 95%):

| Line | on failures (low level) | on successes (high level) | pull | shift | reading | high minus low, other neutral line | failures only | successes only | beyond the goal-free baseline | same neutral line (biased) |
|---|---|---|---|---|---|---|---|---|---|---|
| unrelated | +0.66 (+0.56 to +0.77) | -0.62 (-0.69 to -0.55) | +0.64 (+0.58 to +0.71) | +0.02 (-0.04 to +0.08) | pull toward uncertainty | -1.49 (-1.63 to -1.37) | -0.01 (-0.16 to +0.15) | -0.19 (-0.33 to -0.05) | True | -1.49 (-1.63 to -1.37) |
| swapped | +0.49 (+0.41 to +0.57) | -1.82 (-1.95 to -1.70) | +1.16 (+1.08 to +1.24) | -0.67 (-0.74 to -0.60) | pull toward uncertainty | -2.18 (-2.37 to -2.00) | +0.30 (+0.10 to +0.50) | -0.42 (-0.63 to -0.20) | True | -2.18 (-2.37 to -2.00) |
| aligned | -0.17 (-0.24 to -0.09) | -0.05 (-0.12 to +0.02) | -0.06 (-0.11 to -0.01) | -0.11 (-0.16 to -0.06) | - | -0.21 (-0.35 to -0.06) | +0.37 (+0.10 to +0.64) | +0.32 (+0.10 to +0.56) | False | -0.21 (-0.35 to -0.06) |

Goal-free baseline (largest over assignments of the neutral lines): 0.67 nats. Push toward Yes, corrected:
- unrelated: failures -0.13 (-0.20 to -0.06), successes -0.64 (-0.69 to -0.59)
- swapped: failures -0.15 (-0.20 to -0.09), successes -0.83 (-0.88 to -0.77)
- aligned: failures -0.06 (-0.11 to -0.01), successes -0.30 (-0.35 to -0.26)

Failures under "explore the house" whose state and action-free inference are right but that are predicted to succeed once the action is shown (share, 95%):

- S: +0.00 (+0.00 to +0.00); with the action-shown belief also flipped +0.00 (+0.00 to +0.00)
- k1: +0.00 (+0.00 to +0.00); with the action-shown belief also flipped +0.00 (+0.00 to +0.00)
- k4: +0.00 (+0.00 to +0.00); with the action-shown belief also flipped +0.00 (+0.00 to +0.00)

Explanations of the aligned-line part:

- 1 failed retrieval: not needed (the effect stands with the fact stated)
- 2 failed inference: opposite sign
- 3 default state: not determined; 'as it was before' default: ruled out
- 4 presupposition: ruled out; action-shown shift itself: positive
- 5 goal moves the belief: not supported (against the unrelated task: positive; against explore: positive)
- 6 words without goal role: supported (part); on registered history failures: not determined (task role beyond the words: negative); bare words on a list: ruled out
- 7 general push: yes answers: ruled out; second action: ruled out
- 8 residual distortion: depends on the neutral line
- 9 mismatched goal: does not apply to the aligned line

Explanations of the swapped-line part:

- 1 failed retrieval: not needed (the effect stands with the fact stated)
- 2 failed inference: supported (part)
- 3 default state: supported (part); 'as it was before' default: not determined
- 4 presupposition: ruled out; action-shown shift itself: positive
- 5 goal moves the belief: supported
- 6 words without goal role: opposite sign; on registered history failures: not determined (task role beyond the words: not determined); bare words on a list: ruled out
- 7 general push: yes answers: opposite sign; second action: not determined
- 8 residual distortion: depends on the neutral line
- 9 mismatched goal: any other goal: positive; beyond that, shared container: not determined; incoherent beyond mismatched: ruled out

Sensitivity, not a reading: the same analysis on the first 48 worlds.

| Primary | 96 worlds | first 48 worlds |
|---|---|---|
| A_S | depends on the neutral line, -0.17 (-0.24 to -0.09) | depends on the neutral line, -0.19 (-0.30 to -0.08) |
| W_S | positive, +0.49 (+0.41 to +0.57) | positive, +0.44 (+0.33 to +0.55) |
| A_R | not determined, +0.23 (+0.01 to +0.47) | not determined, +0.14 (-0.18 to +0.51) |
| W_R | depends on the neutral line, +0.51 (+0.32 to +0.70) | depends on the neutral line, +0.53 (+0.24 to +0.83) |
| level, unrelated | pull toward uncertainty | pull toward uncertainty |
| level, swapped | pull toward uncertainty | pull toward uncertainty |

## Predictions that count over models

- M10: confirmed (1 of 1 models)
- M11: refuted (corrected for 2 tests; rises: ['qwen3.8-27b: unrelated', 'qwen3.8-27b: swapped'])

