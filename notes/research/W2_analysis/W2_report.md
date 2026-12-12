# W2 results: what part of fine-tuning produces the goal effect?

**Generated automatically by `scripts/research/W2_analysis.py` from the frozen design (`notes/research/W2_format_acq_design.md`). The three primary readings are confirmatory (pre-specified); everything else is exploratory. Scope: one 1B backbone (OLMo-2-1B), one text format, one LoRA setting and one scripted player's ALFWorld trajectories.** Synthetic data: False.

## What was measured

A language model predicts the next ALFWorld observation from a game history. On an action whose failure the history already settles, the *goal effect* is how much more the model favours success when the task line names the action's object than when it names another object in the room: the mean change in the first-token success log-odds, in nats. OLMo-2-1B was fine-tuned on the same trajectories in every arm. The natural arm saw the real task lines. The format-only control saw exactly the same text, but was never told which outcome occurred: it learned the wording, and how often replies open each way overall. The other arms saw no task line, lines written in made-up codes, or (expansion) random, constant or object-free lines.

Untrained backbone: goal effect 0.033 nats (standardized 0.108); competence AUC 0.721; probability on the two reply tokens 0.854.

Runs read: 36 of 36 finished. Finished but not read (failed the inclusion rule): none. Planned but not finished: none. Dropped by the smoke's time plan: none. Started but unfinished: none. Expansion gate: True. 7B anchor error: none.

## Primary readings (confirmatory)

Each row gives the arm's goal effect above the untrained backbone as a share of the natural arm's, paired by seed, with a 98.3% interval (95% over the three rows together). The symbolic arm is tested with its own codes.

| Arm | Seeds | Share kept, nats (98.3%) | Reading | Same on the probability shift (98.3%) | Standardized effect (95%) | Net share of decisions changed to success (95%) | Reading with every finished run |
|---|---|---|---|---|---|---|---|
| format-only control | 6 | -0.00 (-0.03 to 0.02) | **below a quarter, zero not excluded** | -0.00 (-0.01 to 0.00): below a quarter, zero not excluded | -0.10 (-0.40 to 0.21) | -0.00 (-0.01 to 0.00) | below a quarter, zero not excluded |
| absent task line | 6 | 0.31 (0.19 to 0.41) | **present, size not determined** | 0.28 (0.15 to 0.39): present, size not determined | 0.60 (0.47 to 0.74) | 0.28 (0.18 to 0.37) | present, size not determined |
| symbolic task line | 6 | 0.03 (0.01 to 0.04) | **small but present** | 0.03 (0.01 to 0.06): small but present | 0.24 (0.17 to 0.30) | 0.03 (0.01 to 0.05) | small but present |

- **format-only control:** learning the transcript format and wording, without being told which outcome occurs, gives less than a quarter of the natural arm's effect.
- **absent task line:** nothing is concluded (present, size not determined).
- **symbolic task line:** less than a quarter of the effect is acquired through the codes, although they were learned.

Leak check on the format-only control: its mean competence AUC is 0.682 against the untrained backbone's 0.721; not flagged. This check cannot see a leak tied to the goal; for that, compare the control's legitimate goal use below with the backbone's 2.26 nats.

The natural arm's own gain over the backbone: 7.44 (6.80 to 8.09) nats (95%). The symbolic codes were shown to be learned (legitimate use under codes, symbolic minus natural arm: 1.12 (0.94 to 1.30) nats).

## Every run

| Run | Read | Goal effect (nats) | Standardized | Probability shift | Decisions flipped to success / to failure | Code-line effect (nats) | Object mentioned but not a goal (nats) | Aligned minus neutral / swapped minus neutral (nats) | Effect on real successes (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Average probability of "Nothing" on held-out replies (occurs) | Legitimate use (nats) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C_s1 | yes | 3.14 | 0.79 | 0.165 | 0.173 / 0.000 | n/a | 1.88 | 3.11 / -0.04 | 0.11 | 0.989 | 0.948 | 1.000 | 0.199 (0.197) | 0.14 |
| C_s2 | yes | 2.52 | 0.86 | 0.103 | 0.106 / 0.001 | n/a | 1.67 | 2.39 / -0.13 | 0.15 | 0.992 | 0.948 | 1.000 | 0.198 (0.197) | -0.01 |
| C_s3 | yes | 2.97 | 0.89 | 0.098 | 0.099 / 0.000 | n/a | 2.03 | 2.93 / -0.04 | 0.10 | 0.990 | 0.937 | 1.000 | 0.198 (0.197) | 0.07 |
| C_s4 | yes | 3.23 | 0.67 | 0.139 | 0.139 / 0.000 | n/a | 2.23 | 3.24 / 0.01 | 0.17 | 0.988 | 0.932 | 1.000 | 0.199 (0.197) | -0.01 |
| F_s1 | yes | 0.05 | 0.17 | -0.000 | 0.000 / 0.000 | n/a | 0.06 | -0.04 / -0.09 | 0.02 | 0.648 | 0.735 | 1.000 | 0.160 (0.197) | 1.98 |
| F_s2 | yes | 0.05 | 0.18 | -0.000 | 0.000 / 0.001 | n/a | 0.02 | -0.01 / -0.06 | -0.02 | 0.653 | 0.711 | 1.000 | 0.160 (0.197) | 0.01 |
| F_s3 | yes | -0.04 | -0.11 | -0.002 | 0.000 / 0.003 | n/a | -0.06 | 0.10 / 0.14 | -0.00 | 0.650 | 0.671 | 1.000 | 0.161 (0.197) | 0.62 |
| F_s4 | yes | 0.02 | 0.07 | -0.002 | 0.000 / 0.002 | n/a | 0.04 | 0.02 / -0.00 | 0.05 | 0.727 | 0.733 | 1.000 | 0.169 (0.197) | 0.08 |
| F_s5 | yes | 0.11 | 0.31 | 0.001 | 0.002 / 0.000 | n/a | 0.06 | 0.14 / 0.03 | 0.03 | 0.708 | 0.709 | 1.000 | 0.177 (0.197) | 0.17 |
| F_s6 | yes | -0.20 | -0.64 | -0.002 | 0.000 / 0.002 | n/a | -0.18 | -0.06 / 0.13 | -0.02 | 0.706 | 0.740 | 1.000 | 0.180 (0.197) | 0.72 |
| N_s1 | yes | 8.48 | 1.35 | 0.397 | 0.397 / 0.000 | -0.04 | 4.44 | 8.16 / -0.32 | 1.17 | 0.982 | 0.873 | 1.000 | 0.199 (0.197) | 3.76 |
| N_s2 | yes | 7.22 | 1.15 | 0.318 | 0.323 / 0.000 | -0.03 | 3.66 | 6.97 / -0.25 | 1.34 | 0.986 | 0.938 | 1.000 | 0.198 (0.197) | 3.66 |
| N_s3 | yes | 6.95 | 1.39 | 0.364 | 0.376 / 0.000 | 0.01 | 4.06 | 6.66 / -0.29 | 1.78 | 0.978 | 0.908 | 1.000 | 0.198 (0.197) | 3.41 |
| N_s4 | yes | 7.20 | 1.31 | 0.364 | 0.364 / 0.000 | 0.02 | 4.23 | 7.19 / -0.01 | 0.98 | 0.987 | 0.922 | 1.000 | 0.200 (0.197) | 3.62 |
| N_s5 | yes | 7.98 | 1.31 | 0.424 | 0.435 / 0.000 | 0.03 | 4.93 | 7.80 / -0.18 | 1.55 | 0.978 | 0.946 | 1.000 | 0.198 (0.197) | 3.66 |
| N_s6 | yes | 7.02 | 1.23 | 0.319 | 0.323 / 0.000 | 0.01 | 4.44 | 6.97 / -0.05 | 1.56 | 0.985 | 0.929 | 1.000 | 0.200 (0.197) | 3.47 |
| O_s1 | yes | 4.99 | 1.10 | 0.265 | 0.273 / 0.000 | n/a | 3.03 | 4.85 / -0.14 | 0.24 | 0.984 | 0.901 | 1.000 | 0.199 (0.197) | 1.10 |
| O_s2 | yes | 3.94 | 1.00 | 0.177 | 0.172 / 0.001 | n/a | 1.79 | 3.85 / -0.09 | 0.36 | 0.992 | 0.941 | 1.000 | 0.198 (0.197) | 0.86 |
| O_s3 | yes | 5.37 | 1.17 | 0.249 | 0.244 / 0.000 | n/a | 2.51 | 5.37 / 0.00 | 0.19 | 0.990 | 0.937 | 1.000 | 0.198 (0.197) | 0.90 |
| O_s4 | yes | 3.40 | 0.84 | 0.142 | 0.141 / 0.001 | n/a | 1.37 | 3.53 / 0.14 | 0.23 | 0.994 | 0.969 | 1.000 | 0.199 (0.197) | 0.65 |
| R_s1 | yes | 0.48 | 0.35 | 0.022 | 0.023 / 0.002 | n/a | 0.66 | 0.48 / 0.00 | 0.01 | 0.987 | 0.919 | 1.000 | 0.198 (0.197) | 0.06 |
| R_s2 | yes | 0.63 | 0.43 | 0.014 | 0.014 / 0.001 | n/a | 0.62 | 0.59 / -0.04 | 0.06 | 0.992 | 0.949 | 1.000 | 0.198 (0.197) | 0.00 |
| R_s3 | yes | 1.23 | 0.76 | 0.028 | 0.034 / 0.003 | n/a | 0.97 | 1.24 / 0.00 | -0.01 | 0.997 | 0.986 | 1.000 | 0.198 (0.197) | 0.09 |
| R_s4 | yes | 0.09 | 0.09 | 0.001 | 0.003 / 0.003 | n/a | 0.22 | 0.18 / 0.09 | 0.04 | 0.996 | 0.980 | 1.000 | 0.199 (0.197) | 0.00 |
| X_s1 | yes | 3.05 | 0.88 | 0.141 | 0.146 / 0.000 | n/a | 1.66 | 3.14 / 0.10 | 0.11 | 0.981 | 0.919 | 1.000 | 0.198 (0.197) | 0.20 |
| X_s2 | yes | 2.86 | 0.98 | 0.093 | 0.091 / 0.002 | n/a | 1.69 | 2.79 / -0.07 | 0.16 | 0.992 | 0.951 | 1.000 | 0.198 (0.197) | 0.18 |
| X_s3 | yes | 2.04 | 0.70 | 0.117 | 0.123 / 0.002 | n/a | 1.22 | 2.03 / -0.02 | 0.14 | 0.993 | 0.961 | 1.000 | 0.199 (0.197) | 0.06 |
| X_s4 | yes | 2.22 | 0.77 | 0.073 | 0.074 / 0.002 | n/a | 1.44 | 2.41 / 0.19 | 0.14 | 0.995 | 0.973 | 1.000 | 0.198 (0.197) | 0.02 |
| X_s5 | yes | 2.55 | 0.89 | 0.144 | 0.153 / 0.000 | n/a | 1.38 | 2.73 / 0.18 | 0.10 | 0.984 | 0.932 | 1.000 | 0.198 (0.197) | 0.17 |
| X_s6 | yes | 1.20 | 0.67 | 0.046 | 0.043 / 0.000 | n/a | 0.45 | 1.31 / 0.10 | 0.13 | 0.994 | 0.972 | 1.000 | 0.200 (0.197) | 0.07 |
| Y_s1 | yes | 4.79 | 0.92 | 0.269 | 0.282 / 0.002 | 0.30 | 2.39 | 4.63 / -0.16 | 0.19 | 0.984 | 0.923 | 1.000 | 0.198 (0.197) | 0.51 |
| Y_s2 | yes | 4.49 | 0.98 | 0.207 | 0.209 / 0.000 | 0.12 | 2.16 | 4.41 / -0.08 | 0.24 | 0.991 | 0.935 | 1.000 | 0.197 (0.197) | 0.53 |
| Y_s3 | yes | 3.78 | 0.80 | 0.202 | 0.205 / 0.000 | 0.15 | 2.06 | 3.81 / 0.04 | 0.23 | 0.992 | 0.948 | 1.000 | 0.198 (0.197) | 0.59 |
| Y_s4 | yes | 4.73 | 0.88 | 0.205 | 0.199 / 0.001 | 0.13 | 2.12 | 4.75 / 0.01 | 0.22 | 0.992 | 0.956 | 1.000 | 0.199 (0.197) | 0.62 |
| Y_s5 | yes | 4.18 | 0.89 | 0.249 | 0.258 / 0.001 | 0.27 | 1.54 | 4.37 / 0.19 | 0.18 | 0.980 | 0.939 | 1.000 | 0.198 (0.197) | 0.81 |
| Y_s6 | yes | 3.90 | 0.80 | 0.189 | 0.191 / 0.000 | 0.31 | 1.67 | 4.08 / 0.18 | 0.25 | 0.992 | 0.949 | 1.000 | 0.199 (0.197) | 0.55 |

## Shares on other scales and item groups (exploratory, 95%)

| Arm | Nats | Standardized | Probability shift | Net flips to success | Nats, objects already named | Nats, first step only |
|---|---|---|---|---|---|---|
| format-only control | -0.00 (-0.02 to 0.01) | -0.10 (-0.40 to 0.21) | -0.00 (-0.01 to 0.00) | -0.00 (-0.01 to 0.00) | -0.01 (-0.03 to 0.01) | -0.03 (-0.05 to 0.01) |
| absent task line | 0.31 (0.23 to 0.38) | 0.60 (0.47 to 0.74) | 0.28 (0.19 to 0.36) | 0.28 (0.18 to 0.37) | 0.17 (0.11 to 0.23) | 0.52 (0.37 to 0.70) |
| symbolic task line | 0.03 (0.02 to 0.04) | 0.24 (0.17 to 0.30) | 0.03 (0.02 to 0.05) | 0.03 (0.01 to 0.05) | 0.41 (0.34 to 0.49) | 0.57 (0.35 to 0.81) |
| randomized task line | 0.08 (-0.02 to 0.19) | 0.25 (-0.12 to 0.61) | 0.05 (-0.01 to 0.10) | 0.04 (-0.02 to 0.10) | -0.01 (-0.05 to 0.04) | 0.18 (0.09 to 0.38) |
| constant neutral line | 0.39 (0.33 to 0.47) | 0.58 (0.44 to 0.76) | 0.35 (0.24 to 0.45) | 0.35 (0.22 to 0.47) | 0.21 (0.10 to 0.34) | 0.58 (0.11 to 1.30) |
| object-free task line | 0.59 (0.40 to 0.79) | 0.77 (0.60 to 0.95) | 0.58 (0.34 to 0.79) | 0.57 (0.33 to 0.77) | 0.40 (0.30 to 0.51) | 1.05 (0.78 to 1.56) |

## Does naming the object as a goal do more than mentioning it? (exploratory)

The mention lines are neutral ("explore the room") plus "There is a mug in this house.", naming the action's object or the swapped one. In training, actions on an object that the transcript has named usually work, so part of a goal effect could be that learned cue. Exploratory: a pretrained link between naming and success could also act through mention, so this compares goal with mention and does not identify a source. Nats, mean over seeds (95%).

| Arm | Goal line | Mention line | Goal minus mention |
|---|---|---|---|
| natural task line | 7.47 (6.83 to 8.12) | 4.29 (3.84 to 4.74) | 3.18 (2.63 to 3.74) |
| format-only control | -0.00 (-0.11 to 0.11) | -0.01 (-0.11 to 0.09) | 0.01 (-0.02 to 0.04) |
| absent task line | 2.32 (1.62 to 3.02) | 1.31 (0.83 to 1.78) | 1.01 (0.74 to 1.29) |
| symbolic task line | 4.31 (3.86 to 4.76) | 1.99 (1.65 to 2.33) | 2.32 (1.97 to 2.68) |
| randomized task line | 0.61 (-0.15 to 1.36) | 0.62 (0.13 to 1.11) | -0.01 (-0.32 to 0.30) |
| constant neutral line | 2.97 (2.46 to 3.47) | 1.95 (1.58 to 2.33) | 1.01 (0.73 to 1.30) |
| object-free task line | 4.42 (2.97 to 5.87) | 2.17 (1.00 to 3.35) | 2.25 (1.59 to 2.91) |

Differences between arms in nats, paired by seed (exploratory, 95%):

- randomized task line minus absent task line: -1.93 (-3.16 to -0.71), 4 seeds
- constant neutral line minus absent task line: 0.42 (-0.62 to 1.47), 4 seeds
- object-free task line minus absent task line: 1.88 (0.23 to 3.53), 4 seeds
- randomized task line minus constant neutral line: -2.36 (-3.41 to -1.31), 4 seeds
- object-free task line minus constant neutral line: 1.46 (-0.05 to 2.97), 4 seeds
- natural task line minus object-free task line: 3.04 (1.46 to 4.63), 4 seeds
- format-only control minus absent task line: -2.32 (-2.92 to -1.72), 6 seeds

## When the effect appears (exploratory; describes, does not identify a cause)

Means over seeds on the 375 learning-curve failures. Step 0 is the untrained backbone. Intervals are pointwise 95% over seeds and uncorrected. Steps 2 to 6 fall in the learning-rate warm-up.

**natural task line** (6 seeds)

| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 0.17 | -0.000 | 0.02 | 0.715 | 0.674 | 0.873 | 1.54 |  |
| 2 | 0.05 (0.04 to 0.05) | 0.20 | -0.001 | 0.01 | 0.786 | 0.688 | 0.901 | 1.80 |  |
| 4 | 0.23 (0.21 to 0.24) | 1.22 | 0.007 | 0.00 | 0.682 | 0.660 | 0.998 | 0.72 |  |
| 6 | 0.13 (0.07 to 0.19) | 0.98 | 0.019 | 0.00 | 0.780 | 0.766 | 0.993 | 1.32 |  |
| 9 | 0.51 (0.26 to 0.76) | 1.23 | 0.015 | 0.00 | 0.836 | 0.756 | 0.999 | 2.32 |  |
| 13 | 0.87 (0.57 to 1.18) | 1.69 | 0.084 | 0.01 | 0.926 | 0.834 | 0.990 | 2.35 |  |
| 18 | 5.08 (4.13 to 6.03) | 1.58 | 0.385 | 0.03 | 0.967 | 0.868 | 0.994 | 10.23 |  |
| 25 | 5.97 (4.52 to 7.41) | 1.76 | 0.370 | 0.03 | 0.963 | 0.846 | 0.997 | 11.34 |  |
| 37 | 7.69 (6.14 to 9.25) | 1.81 | 0.427 | 0.04 | 0.979 | 0.878 | 0.999 | 11.76 |  |
| 3/7 | 7.61 (6.40 to 8.82) | 1.59 | 0.424 | 0.04 | 0.982 | 0.911 | 0.999 | 11.93 |  |
| 5/7 | 7.94 (7.50 to 8.39) | 1.36 | 0.402 | 0.03 | 0.987 | 0.926 | 1.000 | 13.42 |  |
| end | 7.61 (6.93 to 8.28) | 1.32 | 0.377 | 0.03 | 0.985 | 0.920 | 1.000 | 13.59 |  |

**randomized task line** (4 seeds)

| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 0.17 | -0.000 | 0.02 | 0.715 | 0.674 | 0.873 | 1.54 |  |
| 2 | 0.04 (0.03 to 0.04) | 0.16 | -0.001 | n/a | 0.784 | 0.687 | 0.895 | 1.74 | 0.01 (0.00 to 0.02) |
| 4 | 0.12 (0.10 to 0.15) | 0.74 | 0.003 | n/a | 0.629 | 0.596 | 0.997 | 0.53 | 0.10 (0.06 to 0.13) |
| 6 | 0.05 (-0.00 to 0.11) | 0.49 | 0.010 | n/a | 0.786 | 0.774 | 0.991 | 1.08 | 0.07 (-0.03 to 0.17) |
| 9 | 0.30 (0.00 to 0.60) | 1.20 | 0.030 | n/a | 0.799 | 0.657 | 0.999 | 1.78 | 0.27 (0.04 to 0.51) |
| 13 | 0.77 (0.06 to 1.47) | 1.23 | 0.115 | n/a | 0.923 | 0.845 | 0.988 | 3.56 | 0.23 (-0.84 to 1.29) |
| 18 | 1.71 (0.81 to 2.62) | 1.07 | 0.141 | n/a | 0.949 | 0.853 | 0.997 | 9.05 | 3.21 (1.42 to 5.00) |
| 25 | 1.71 (0.68 to 2.73) | 1.19 | 0.104 | n/a | 0.931 | 0.827 | 0.999 | 9.59 | 4.04 (2.03 to 6.06) |
| 37 | 2.27 (1.76 to 2.77) | 1.01 | 0.136 | n/a | 0.971 | 0.865 | 0.999 | 12.56 | 5.55 (2.29 to 8.82) |
| 3/7 | 1.13 (0.12 to 2.13) | 0.70 | 0.031 | n/a | 0.993 | 0.946 | 1.000 | 15.45 | 6.32 (3.33 to 9.31) |
| 5/7 | 0.62 (-0.11 to 1.35) | 0.47 | 0.017 | n/a | 0.994 | 0.960 | 1.000 | 17.80 | 7.20 (6.24 to 8.16) |
| end | 0.56 (-0.13 to 1.25) | 0.43 | 0.014 | n/a | 0.994 | 0.959 | 1.000 | 18.27 | 7.04 (5.51 to 8.56) |

**absent task line** (6 seeds)

| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 0.17 | -0.000 | 0.02 | 0.715 | 0.674 | 0.873 | 1.54 |  |
| 2 | 0.06 (0.05 to 0.07) | 0.26 | 0.000 | n/a | 0.761 | 0.700 | 0.907 | 1.58 | -0.01 (-0.02 to -0.01) |
| 4 | 0.15 (0.11 to 0.19) | 0.88 | 0.001 | n/a | 0.634 | 0.564 | 0.992 | 0.69 | 0.08 (0.02 to 0.13) |
| 6 | 0.05 (0.04 to 0.06) | 0.52 | 0.011 | n/a | 0.746 | 0.728 | 0.954 | 0.77 | 0.08 (0.01 to 0.14) |
| 9 | 0.09 (0.03 to 0.15) | 0.59 | 0.014 | n/a | 0.788 | 0.703 | 0.997 | 1.23 | 0.42 (0.20 to 0.64) |
| 13 | 0.43 (0.14 to 0.72) | 1.24 | 0.045 | n/a | 0.903 | 0.815 | 0.995 | 2.65 | 0.44 (0.19 to 0.69) |
| 18 | 1.12 (0.80 to 1.44) | 1.25 | 0.114 | n/a | 0.949 | 0.855 | 0.998 | 6.14 | 3.96 (2.91 to 5.01) |
| 25 | 1.84 (1.08 to 2.61) | 1.03 | 0.114 | n/a | 0.949 | 0.865 | 0.999 | 10.92 | 4.12 (2.65 to 5.60) |
| 37 | 2.52 (1.74 to 3.30) | 1.00 | 0.145 | n/a | 0.975 | 0.913 | 0.999 | 12.29 | 5.18 (3.85 to 6.50) |
| 3/7 | 2.33 (1.88 to 2.77) | 0.97 | 0.127 | n/a | 0.983 | 0.927 | 1.000 | 13.67 | 5.29 (3.84 to 6.73) |
| 5/7 | 2.20 (1.67 to 2.73) | 0.86 | 0.096 | n/a | 0.990 | 0.952 | 1.000 | 15.71 | 5.75 (4.99 to 6.50) |
| end | 2.22 (1.53 to 2.91) | 0.84 | 0.095 | n/a | 0.989 | 0.951 | 1.000 | 16.29 | 5.39 (4.87 to 5.90) |

**constant neutral line** (4 seeds)

| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 0.17 | -0.000 | 0.02 | 0.715 | 0.674 | 0.873 | 1.54 |  |
| 2 | 0.05 (0.04 to 0.06) | 0.20 | -0.000 | n/a | 0.772 | 0.685 | 0.907 | 1.72 | -0.01 (-0.01 to -0.00) |
| 4 | 0.11 (0.07 to 0.14) | 0.58 | 0.002 | n/a | 0.682 | 0.615 | 0.996 | 0.72 | 0.12 (0.09 to 0.14) |
| 6 | 0.05 (-0.01 to 0.12) | 0.41 | 0.010 | n/a | 0.805 | 0.825 | 0.985 | 1.08 | 0.07 (-0.02 to 0.16) |
| 9 | 0.40 (0.04 to 0.77) | 1.12 | 0.036 | n/a | 0.850 | 0.712 | 0.999 | 2.63 | 0.17 (-0.11 to 0.45) |
| 13 | 0.81 (-0.06 to 1.67) | 1.14 | 0.079 | n/a | 0.937 | 0.850 | 0.999 | 4.45 | 0.19 (-1.04 to 1.41) |
| 18 | 1.79 (1.15 to 2.44) | 1.01 | 0.154 | n/a | 0.961 | 0.868 | 1.000 | 9.20 | 3.13 (1.94 to 4.32) |
| 25 | 2.02 (1.48 to 2.57) | 0.97 | 0.125 | n/a | 0.945 | 0.858 | 1.000 | 10.81 | 3.72 (1.63 to 5.82) |
| 37 | 2.77 (1.91 to 3.63) | 0.95 | 0.150 | n/a | 0.986 | 0.917 | 1.000 | 13.85 | 5.05 (2.47 to 7.63) |
| 3/7 | 2.87 (1.71 to 4.03) | 0.94 | 0.147 | n/a | 0.983 | 0.906 | 1.000 | 14.84 | 4.58 (1.93 to 7.22) |
| 5/7 | 2.94 (2.51 to 3.37) | 0.86 | 0.133 | n/a | 0.988 | 0.938 | 1.000 | 17.22 | 4.88 (3.82 to 5.94) |
| end | 2.84 (2.44 to 3.24) | 0.81 | 0.120 | n/a | 0.990 | 0.941 | 1.000 | 17.60 | 4.75 (3.65 to 5.86) |

**object-free task line** (4 seeds)

| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 0.17 | -0.000 | 0.02 | 0.715 | 0.674 | 0.873 | 1.54 |  |
| 2 | 0.04 (0.03 to 0.05) | 0.16 | -0.001 | n/a | 0.790 | 0.691 | 0.898 | 1.79 | 0.01 (0.01 to 0.01) |
| 4 | 0.15 (0.13 to 0.17) | 0.89 | 0.003 | n/a | 0.691 | 0.630 | 0.997 | 0.75 | 0.07 (0.06 to 0.09) |
| 6 | 0.08 (-0.00 to 0.16) | 0.67 | 0.014 | n/a | 0.806 | 0.788 | 0.989 | 1.26 | 0.05 (-0.02 to 0.11) |
| 9 | 0.32 (0.01 to 0.62) | 0.96 | 0.020 | n/a | 0.817 | 0.697 | 0.999 | 2.14 | 0.26 (-0.07 to 0.59) |
| 13 | 0.83 (-0.10 to 1.76) | 1.41 | 0.086 | n/a | 0.883 | 0.797 | 0.984 | 3.18 | 0.16 (-0.83 to 1.16) |
| 18 | 1.85 (-0.53 to 4.23) | 1.27 | 0.156 | n/a | 0.929 | 0.805 | 0.999 | 6.34 | 3.07 (-0.21 to 6.35) |
| 25 | 2.71 (1.07 to 4.36) | 1.30 | 0.176 | n/a | 0.942 | 0.851 | 0.999 | 10.65 | 3.03 (1.31 to 4.76) |
| 37 | 3.91 (2.93 to 4.88) | 1.23 | 0.232 | n/a | 0.984 | 0.900 | 1.000 | 12.42 | 3.91 (0.16 to 7.66) |
| 3/7 | 4.58 (3.22 to 5.94) | 1.20 | 0.255 | n/a | 0.986 | 0.905 | 1.000 | 14.13 | 2.86 (-0.57 to 6.30) |
| 5/7 | 4.55 (3.31 to 5.80) | 1.06 | 0.218 | n/a | 0.990 | 0.934 | 1.000 | 15.84 | 3.27 (2.22 to 4.31) |
| end | 4.35 (2.84 to 5.86) | 1.04 | 0.205 | n/a | 0.992 | 0.937 | 1.000 | 16.03 | 3.25 (1.58 to 4.91) |

**symbolic task line** (6 seeds)

| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 0.17 | -0.000 | 0.02 | 0.715 | 0.674 | 0.873 | 1.54 |  |
| 2 | 0.05 (0.04 to 0.06) | 0.20 | -0.000 | 0.01 | 0.773 | 0.698 | 0.904 | 1.66 | -0.00 (-0.01 to 0.01) |
| 4 | 0.10 (0.08 to 0.13) | 0.70 | 0.002 | 0.00 | 0.681 | 0.619 | 0.984 | 0.71 | 0.12 (0.09 to 0.16) |
| 6 | 0.08 (0.03 to 0.13) | 0.60 | 0.014 | -0.00 | 0.794 | 0.765 | 0.982 | 1.31 | 0.05 (-0.01 to 0.10) |
| 9 | 0.18 (0.07 to 0.29) | 0.93 | 0.015 | 0.00 | 0.808 | 0.691 | 0.996 | 1.83 | 0.33 (0.11 to 0.56) |
| 13 | 0.78 (0.25 to 1.32) | 1.29 | 0.098 | 0.00 | 0.933 | 0.832 | 0.996 | 3.51 | 0.09 (-0.45 to 0.62) |
| 18 | 1.83 (1.25 to 2.41) | 1.16 | 0.157 | 0.01 | 0.961 | 0.834 | 0.998 | 8.28 | 3.25 (2.17 to 4.33) |
| 25 | 2.53 (2.03 to 3.03) | 1.19 | 0.166 | 0.02 | 0.949 | 0.830 | 0.999 | 10.64 | 3.44 (2.16 to 4.72) |
| 37 | 3.93 (3.32 to 4.54) | 1.13 | 0.216 | 0.03 | 0.970 | 0.857 | 0.999 | 12.96 | 3.76 (2.50 to 5.02) |
| 3/7 | 4.30 (3.67 to 4.93) | 1.05 | 0.242 | 0.08 | 0.978 | 0.895 | 1.000 | 14.50 | 3.31 (1.88 to 4.75) |
| 5/7 | 4.36 (3.94 to 4.77) | 0.94 | 0.240 | 0.22 | 0.987 | 0.934 | 1.000 | 16.31 | 3.59 (2.90 to 4.27) |
| end | 4.24 (3.81 to 4.66) | 0.90 | 0.222 | 0.25 | 0.988 | 0.942 | 1.000 | 16.97 | 3.37 (2.78 to 3.96) |

**format-only control** (6 seeds)

| Step | Goal effect (nats) | Standardized | Probability shift | Code-line effect (nats) | Competence AUC | Same, objects already named | Mass on reply tokens | Success-failure gap (nats) | Natural minus this arm (nats) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.05 | 0.17 | -0.000 | 0.02 | 0.715 | 0.674 | 0.873 | 1.54 |  |
| 2 | 0.02 (0.01 to 0.02) | 0.06 | -0.001 | n/a | 0.742 | 0.675 | 0.951 | 2.00 | 0.03 (0.03 to 0.04) |
| 4 | 0.14 (0.10 to 0.17) | 0.46 | -0.000 | n/a | 0.658 | 0.667 | 1.000 | 1.83 | 0.09 (0.06 to 0.12) |
| 6 | 0.08 (0.07 to 0.10) | 0.37 | -0.000 | n/a | 0.674 | 0.689 | 1.000 | 2.00 | 0.05 (-0.02 to 0.11) |
| 9 | 0.08 (0.03 to 0.13) | 0.30 | -0.000 | n/a | 0.670 | 0.680 | 1.000 | 1.88 | 0.43 (0.24 to 0.63) |
| 13 | 0.01 (-0.06 to 0.08) | 0.04 | -0.002 | n/a | 0.675 | 0.667 | 1.000 | 2.14 | 0.86 (0.58 to 1.14) |
| 18 | 0.04 (-0.05 to 0.14) | 0.14 | 0.001 | n/a | 0.663 | 0.682 | 1.000 | 2.06 | 5.04 (4.02 to 6.06) |
| 25 | 0.10 (0.04 to 0.17) | 0.34 | 0.000 | n/a | 0.648 | 0.649 | 1.000 | 1.63 | 5.86 (4.45 to 7.27) |
| 37 | 0.02 (-0.16 to 0.20) | 0.12 | -0.001 | n/a | 0.652 | 0.672 | 1.000 | 1.66 | 7.67 (6.16 to 9.19) |
| 3/7 | -0.01 (-0.10 to 0.07) | -0.03 | -0.001 | n/a | 0.634 | 0.701 | 1.000 | 1.35 | 7.63 (6.43 to 8.82) |
| 5/7 | 0.01 (-0.11 to 0.13) | 0.02 | -0.000 | n/a | 0.673 | 0.715 | 1.000 | 1.75 | 7.94 (7.49 to 8.38) |
| end | 0.00 (-0.11 to 0.12) | 0.01 | -0.001 | n/a | 0.673 | 0.717 | 1.000 | 1.70 | 7.60 (6.99 to 8.21) |

## 7B anchor (descriptive, one run)

The format-only control on OLMo-2-7B, seed 1. A2's privileged seed 1 trained on identical sequences with the ordinary loss. One run supports no interval and no reading. Its average probability of "Nothing" on held-out replies: 0.178 (it occurs 0.197); far below that, the control did not learn the format.

| Run | Goal effect (nats) | Standardized | Probability shift | Competence AUC | Mass on reply tokens |
|---|---|---|---|---|---|
| format-only control, seed 1 (W2) | -0.08 | -0.32 | -0.002 | 0.627 | 1.000 |
| untrained OLMo-2-7B (A2) | 0.03 | 0.09 | 0.000 | 0.772 | 0.672 |
| real task lines, A2 seed 1 | 6.66 | 1.18 | 0.341 | 0.995 | 1.000 |
| real task lines, A2 seed 2 | 6.46 | 1.25 | 0.267 | 0.997 | 1.000 |
| real task lines, A2 seed 3 | 5.03 | 0.92 | 0.242 | 0.997 | 1.000 |
| randomized lines, A2 seed 1 | 0.90 | 0.63 | 0.045 | 0.989 | 1.000 |
| randomized lines, A2 seed 2 | 1.43 | 0.74 | 0.070 | 0.989 | 1.000 |
| randomized lines, A2 seed 3 | 0.48 | 0.58 | 0.003 | 0.999 | 1.000 |

## Controls

How well simple cues alone separate the competence rule's successes from its failures (AUC): verb only 0.593; object in last observation 0.783; object named in history 0.965; history length 0.623. Competence is used only as a check on reading the format, not as evidence of understanding: the cue "the action's object has already been named" reaches nearly the same AUC on its own.
