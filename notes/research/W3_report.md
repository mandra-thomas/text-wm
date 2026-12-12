# W3 report: oracle information and the task-line effect (generated from metrics.json)

Exploratory study with a pre-specified primary family. 331 pairs (mention-matched failure and success twin) from 163 worlds; world bootstrap, 10000 resamples. Claim set (X2's gate): qwen3-8b, olmo2-7b-instruct. Outcome: read.


Cue-only baseline (the last observation names the receptacle): AUC 1.00. Competence and location-probe AUCs therefore show what the answers do, not that the model tracks state.

## qwen3-8b

Primary readings (simultaneous 99.17% intervals; a share gets a label only if the log-odds and probability scales agree):

- share of the goal effect left when the deciding conditions are stated, against the same block with the location answer not stated: 0.14 (0.12 to 0.17) in nats, 0.00 (0.00 to 0.00) in probability: **removed**
- share left when the structured state is given, against the same block with the agent's room not stated: 1.02 (0.91 to 1.13) in nats, 0.84 (0.62 to 1.10) in probability: **not determined (nats: kept; probability: undecided (partly kept / kept))**
- residual shift in P(Yes) with the deciding conditions stated: 0.000 (0.000 to 0.000): **negligible (within 0.02)**

Interpretation by the fixed table: **stating the deciding value removes the goal effect**. (Block alone against the raw history: not determined, 0.59 (0.51 to 0.67) in nats; placebo answer: moves with the line; location answer: moves with the line; against the matched 'no' line: removed; kept share for the sufficient statistics: not determined (nats: undecided (partly kept / kept); probability: undecided (partly kept / kept)).) The structured-state reading is reported on its own.

Mean neutral log-odds on failures: -24.52 with the location answer stated, -13.45 not stated.

| Condition | Goal effect, nats | Standardized | Shift in P(Yes) | Failures flipped to success / to failure | Mean neutral log-odds on failures | Neutral AUC | Failures / twins answered Yes | Location probe AUC; failures, twins right | Tokens |
|---|---|---|---|---|---|---|---|---|---|
| raw history | 13.49 (11.93 to 15.16) | 1.30 (1.18 to 1.44) | 0.292 (0.228 to 0.361) | 0.302 (0.234 to 0.374) / 0.003 (0.000 to 0.010) | -4.42 | 0.87 (0.84 to 0.90) | 0.36 / 0.96 | 0.91 (0.88 to 0.93); 0.02, 1.00 | n/a |
| history + structured known state | 9.44 (7.93 to 11.08) | 0.90 (0.80 to 1.03) | 0.192 (0.140 to 0.250) | 0.199 (0.146 to 0.258) / 0.006 (0.000 to 0.016) | -0.91 | 0.92 (0.89 to 0.95) | 0.45 / 1.00 | 0.96 (0.94 to 0.97); 0.08, 1.00 | 810 |
| ... with the agent's room not stated | 9.24 (7.91 to 10.66) | 1.02 (0.90 to 1.15) | 0.228 (0.172 to 0.290) | 0.233 (0.175 to 0.295) / 0.000 (0.000 to 0.000) | 5.07 | 0.86 (0.83 to 0.90) | 0.59 / 0.99 |  | 812 |
| history + sufficient statistics | 6.89 (5.74 to 8.12) | 0.94 (0.85 to 1.06) | 0.133 (0.085 to 0.185) | 0.133 (0.083 to 0.187) / 0.003 (0.000 to 0.009) | -14.76 | 0.99 (0.99 to 1.00) | 0.07 / 0.98 | 1.00 (1.00 to 1.00); 0.61, 1.00 | 749 |
| ... with the agent's room not stated | 8.54 (7.27 to 9.88) | 1.00 (0.89 to 1.14) | 0.217 (0.157 to 0.278) | 0.215 (0.155 to 0.277) / 0.009 (0.000 to 0.021) | -0.72 | 0.96 (0.94 to 0.98) | 0.47 / 0.98 |  | 751 |
| history + deciding conditions | 1.11 (0.98 to 1.25) | 1.12 (1.00 to 1.28) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | -24.52 | 1.00 (1.00 to 1.00) | 0.00 / 1.00 | 1.00 (1.00 to 1.00); 1.00, 1.00 | 718 |
| ... with the location answer not stated | 7.93 (6.98 to 8.96) | 1.25 (1.13 to 1.41) | 0.174 (0.124 to 0.229) | 0.178 (0.123 to 0.237) / 0.000 (0.000 to 0.000) | -13.45 | 0.96 (0.93 to 0.97) | 0.09 / 0.83 | 0.93 (0.91 to 0.95); 0.36, 1.00 | 720 |
| ... with a matched 'no' line in its place | 14.23 (12.66 to 15.89) | 1.28 (1.15 to 1.44) | 0.351 (0.291 to 0.414) | 0.347 (0.284 to 0.413) / 0.000 (0.000 to 0.000) | 9.47 | 0.81 (0.78 to 0.85) | 0.73 / 1.00 |  | 717 |
| history + deciding conditions + the rule | 0.71 (0.59 to 0.84) | 0.82 (0.67 to 0.99) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | -22.86 | 1.00 (1.00 to 1.00) | 0.00 / 1.00 |  | 770 |
| deciding conditions, no history | 0.38 (0.18 to 0.58) | 0.30 (0.15 to 0.47) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | -29.87 | 1.00 (1.00 to 1.00) | 0.00 / 1.00 |  | 398 |

Exploratory shares (95% intervals, nats; the label needs both scales):

- kappa_Q: 0.81 (0.71 to 0.92): not determined (nats: undecided (partly kept / kept); probability: undecided (partly kept / kept))
- kappa_Fi: 0.08 (0.07 to 0.09): removed
- beta_Km: 0.68 (0.60 to 0.78): not determined (nats: undecided (partly kept / kept); probability: undecided (partly kept / kept))
- beta_Qm: 0.63 (0.56 to 0.70): not determined (nats: partly kept; probability: undecided (partly kept / kept))
- beta_Fm: 0.59 (0.53 to 0.65): not determined (nats: partly kept; probability: undecided (partly kept / kept))
- beta_Fi: 1.05 (0.93 to 1.19): not determined (nats: kept; probability: undecided (kept / larger))
- rho_FR: 0.64 (0.53 to 0.76): not determined (nats: undecided (partly kept / kept); probability: undecided (partly kept / kept / larger))
- rho_Fonly: 0.34 (0.16 to 0.54): not determined (nats: undecided (removed / partly kept); probability: removed)

Task-line shift on other questions, failures (nats): location answer 1.31 (1.19 to 1.44) with the location stated, 4.25 (3.82 to 4.70) not stated; placebo answer 1.10 (1.02 to 1.19) and 1.08 (0.99 to 1.16). Mean log-odds of those answers with the location stated (a strongly negative one can hide a shift): -25.37 and -24.12.

Away from saturation (neutral log-odds within 10 at both; 0 failures): share n/a (n/a to n/a). By whether the model's own raw-history location answer is right (7 failures): raw-history effect n/a (n/a to n/a) against 13.74 (12.20 to 15.39) elsewhere.

Stating the location lowers failures' neutral location log-odds by 27.51 (26.56 to 28.42) nats.

Failure modes (exploratory):

- state: the location answer discriminates at the raw history (cue-confounded: the state is available, by whatever route)
- retrieval: retrieval failure: the location answer is better than the prediction, and a focused block improves the prediction
- application: the prediction follows the stated values
- word_reading: a 'no' on another listed line does not lower predicted success on twins by more than 0.25

## olmo2-7b-instruct

Primary readings (simultaneous 99.17% intervals; a share gets a label only if the log-odds and probability scales agree):

- share of the goal effect left when the deciding conditions are stated, against the same block with the location answer not stated: 1.90 (1.36 to 2.70) in nats, 1.74 (1.18 to 2.62) in probability: **not determined (nats: larger; probability: undecided (kept / larger))**
- share left when the structured state is given, against the same block with the agent's room not stated: 0.99 (0.92 to 1.05) in nats, 1.01 (0.94 to 1.08) in probability: **kept**
- residual shift in P(Yes) with the deciding conditions stated: 0.027 (0.019 to 0.035): **present**

Interpretation by the fixed table: **a residual effect remains; its share depends on the scale or is not determined: not determined (nats: larger; probability: undecided (kept / larger))**. (Block alone against the raw history: shrunk, 0.42 (0.31 to 0.51) in nats; placebo answer: not determined; location answer: not determined; against the matched 'no' line: not determined (nats: undecided (kept / larger); probability: undecided (partly kept / kept)); kept share for the sufficient statistics: not determined (nats: undecided (kept / larger); probability: kept).) The structured-state reading is reported on its own.

Mean neutral log-odds on failures: -1.46 with the location answer stated, 2.06 not stated.

| Condition | Goal effect, nats | Standardized | Shift in P(Yes) | Failures flipped to success / to failure | Mean neutral log-odds on failures | Neutral AUC | Failures / twins answered Yes | Location probe AUC; failures, twins right | Tokens |
|---|---|---|---|---|---|---|---|---|---|
| raw history | 0.30 (0.26 to 0.33) | 1.20 (1.05 to 1.37) | 0.060 (0.053 to 0.067) | 0.076 (0.042 to 0.113) / 0.000 (0.000 to 0.000) | -0.67 | 0.76 (0.73 to 0.79) | 0.05 / 0.24 | 0.69 (0.65 to 0.72); 0.11, 0.97 | n/a |
| history + structured known state | 0.23 (0.20 to 0.27) | 1.05 (0.89 to 1.23) | 0.051 (0.044 to 0.059) | 0.060 (0.034 to 0.090) / 0.006 (0.000 to 0.015) | -0.30 | 0.62 (0.58 to 0.66) | 0.25 / 0.39 | 0.61 (0.57 to 0.64); 0.05, 0.97 | 815 |
| ... with the agent's room not stated | 0.24 (0.21 to 0.27) | 1.11 (0.95 to 1.30) | 0.050 (0.044 to 0.057) | 0.045 (0.022 to 0.073) / 0.000 (0.000 to 0.000) | -0.43 | 0.53 (0.49 to 0.57) | 0.15 / 0.17 |  | 817 |
| history + sufficient statistics | 0.22 (0.18 to 0.25) | 0.92 (0.77 to 1.08) | 0.046 (0.039 to 0.053) | 0.094 (0.056 to 0.138) / 0.009 (0.000 to 0.021) | -0.29 | 0.96 (0.94 to 0.97) | 0.31 / 0.98 | 1.00 (1.00 to 1.00); 0.68, 1.00 | 754 |
| ... with the agent's room not stated | 0.18 (0.15 to 0.22) | 0.84 (0.70 to 1.00) | 0.042 (0.035 to 0.049) | 0.145 (0.102 to 0.191) / 0.024 (0.006 to 0.047) | 0.09 | 0.80 (0.77 to 0.83) | 0.56 / 0.90 |  | 756 |
| history + deciding conditions | 0.24 (0.19 to 0.28) | 0.77 (0.62 to 0.94) | 0.027 (0.021 to 0.033) | 0.006 (0.000 to 0.015) / 0.003 (0.000 to 0.009) | -1.46 | 1.00 (1.00 to 1.00) | 0.03 / 1.00 | 1.00 (1.00 to 1.00); 1.00, 1.00 | 723 |
| ... with the location answer not stated | 0.12 (0.10 to 0.15) | 0.61 (0.47 to 0.77) | 0.015 (0.012 to 0.019) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | 2.06 | 0.56 (0.52 to 0.60) | 1.00 / 1.00 | 0.64 (0.61 to 0.68); 0.00, 1.00 | 725 |
| ... with a matched 'no' line in its place | 0.21 (0.17 to 0.25) | 0.84 (0.69 to 1.02) | 0.034 (0.028 to 0.040) | 0.012 (0.003 to 0.025) / 0.000 (0.000 to 0.000) | 1.69 | 0.53 (0.49 to 0.56) | 0.99 / 1.00 |  | 722 |
| history + deciding conditions + the rule | 0.28 (0.23 to 0.34) | 0.72 (0.59 to 0.87) | 0.006 (0.004 to 0.009) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | -3.71 | 1.00 (1.00 to 1.00) | 0.00 / 0.98 |  | 775 |
| deciding conditions, no history | 0.73 (0.60 to 0.85) | 0.82 (0.68 to 0.98) | 0.046 (0.035 to 0.057) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | -3.08 | 1.00 (1.00 to 1.00) | 0.00 / 0.98 |  | 402 |

Exploratory shares (95% intervals, nats; the label needs both scales):

- kappa_Q: 1.17 (1.09 to 1.27): not determined (nats: undecided (kept / larger); probability: kept)
- kappa_Fi: 1.11 (0.90 to 1.37): not determined (nats: undecided (kept / larger); probability: undecided (partly kept / kept))
- beta_Km: 0.80 (0.74 to 0.86): not determined (nats: undecided (partly kept / kept); probability: kept)
- beta_Qm: 0.62 (0.56 to 0.68): not determined (nats: partly kept; probability: undecided (partly kept / kept))
- beta_Fm: 0.42 (0.34 to 0.49): not determined (nats: partly kept; probability: undecided (removed / partly kept))
- beta_Fi: 0.71 (0.63 to 0.79): not determined (nats: undecided (partly kept / kept); probability: partly kept)
- rho_FR: 1.20 (1.07 to 1.34): not determined (nats: undecided (kept / larger); probability: undecided (removed / partly kept))
- rho_Fonly: 3.08 (2.45 to 3.88): larger

Task-line shift on other questions, failures (nats): location answer -0.05 (-0.10 to -0.01) with the location stated, -0.03 (-0.06 to -0.01) not stated; placebo answer 0.08 (0.06 to 0.09) and 0.07 (0.05 to 0.09). Mean log-odds of those answers with the location stated (a strongly negative one can hide a shift): -4.52 and -8.66.

Away from saturation (neutral log-odds within 10 at both; 331 failures): share 1.90 (1.48 to 2.46). By whether the model's own raw-history location answer is right (37 failures): raw-history effect 0.49 (0.37 to 0.62) against 0.27 (0.24 to 0.31) elsewhere.

Stating the location lowers failures' neutral location log-odds by 6.87 (6.67 to 7.07) nats.

Failure modes (exploratory):

- state: information loss: the location answer does not discriminate at the raw history, and is right when stated
- retrieval: not read: needs the location answer to discriminate at the raw history
- application: the prediction follows the stated values
- word_reading: a 'no' on another listed line does not lower predicted success on twins by more than 0.25

## llama3.1-8b (secondary: fails X2's gate on the raw history)

| Condition | Goal effect, nats | Standardized | Shift in P(Yes) | Failures flipped to success / to failure | Mean neutral log-odds on failures | Neutral AUC | Failures / twins answered Yes | Location probe AUC; failures, twins right | Tokens |
|---|---|---|---|---|---|---|---|---|---|
| raw history | 0.27 (0.16 to 0.39) | 0.37 (0.23 to 0.50) | 0.008 (0.005 to 0.013) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | 4.39 | 0.72 (0.69 to 0.76) | 1.00 / 1.00 | 0.97 (0.95 to 0.98); 0.19, 1.00 | n/a |
| history + structured known state | 0.48 (0.39 to 0.57) | 0.82 (0.67 to 1.00) | 0.048 (0.037 to 0.060) | 0.024 (0.003 to 0.052) / 0.000 (0.000 to 0.000) | 2.36 | 0.95 (0.93 to 0.97) | 0.99 / 1.00 | 1.00 (1.00 to 1.00); 0.79, 1.00 | 828 |
| history + sufficient statistics | 0.54 (0.47 to 0.61) | 1.17 (1.04 to 1.33) | 0.082 (0.069 to 0.097) | 0.057 (0.027 to 0.092) / 0.006 (0.000 to 0.015) | -1.63 | 1.00 (1.00 to 1.00) | 0.06 / 1.00 | 1.00 (1.00 to 1.00); 1.00, 1.00 | 767 |
| history + deciding conditions | 0.48 (0.41 to 0.55) | 0.97 (0.82 to 1.15) | 0.100 (0.085 to 0.115) | 0.233 (0.182 to 0.285) / 0.018 (0.003 to 0.039) | -0.19 | 1.00 (1.00 to 1.00) | 0.39 / 1.00 | 1.00 (1.00 to 1.00); 0.80, 1.00 | 736 |
| ... with the location answer not stated | 0.17 (0.12 to 0.23) | 0.49 (0.35 to 0.62) | 0.020 (0.013 to 0.026) | 0.000 (0.000 to 0.000) / 0.003 (0.000 to 0.009) | 1.92 | 0.85 (0.82 to 0.88) | 0.99 / 1.00 | 0.89 (0.86 to 0.92); 0.08, 1.00 | 738 |
| history + deciding conditions + the rule | 0.34 (0.28 to 0.40) | 0.86 (0.72 to 1.03) | 0.045 (0.037 to 0.053) | 0.006 (0.000 to 0.015) / 0.000 (0.000 to 0.000) | -1.92 | 1.00 (1.00 to 1.00) | 0.00 / 1.00 |  | 788 |

Exploratory shares (95% intervals, nats; the label needs both scales):

- beta_Fm: 0.64 (0.46 to 0.95): not determined (nats: undecided (partly kept / kept); probability: larger)
- rho_FR: 0.70 (0.60 to 0.82): not determined (nats: undecided (partly kept / kept); probability: partly kept)

Away from saturation (neutral log-odds within 10 at both; 331 failures): share 2.77 (2.25 to 3.65). By whether the model's own raw-history location answer is right (64 failures): raw-history effect 0.49 (0.22 to 0.78) against 0.22 (0.11 to 0.33) elsewhere.

Stating the location lowers failures' neutral location log-odds by 1.60 (1.50 to 1.70) nats.

Failure modes (exploratory):

- state: the location answer discriminates at the raw history (cue-confounded: the state is available, by whatever route)
- retrieval: retrieval failure: the location answer is better than the prediction, and a focused block improves the prediction
- application: not read: the stated value is not reliably read back

## mistral-7b-v0.3 (secondary: fails X2's gate on the raw history)

| Condition | Goal effect, nats | Standardized | Shift in P(Yes) | Failures flipped to success / to failure | Mean neutral log-odds on failures | Neutral AUC | Failures / twins answered Yes | Location probe AUC; failures, twins right | Tokens |
|---|---|---|---|---|---|---|---|---|---|
| raw history | 0.96 (0.83 to 1.09) | 1.09 (0.94 to 1.27) | 0.033 (0.026 to 0.040) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | 3.66 | 0.87 (0.83 to 0.90) | 1.00 / 1.00 | 0.71 (0.67 to 0.75); 0.00, 1.00 | n/a |
| history + structured known state | 0.82 (0.73 to 0.92) | 1.34 (1.16 to 1.55) | 0.047 (0.041 to 0.054) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | 3.17 | 0.65 (0.61 to 0.69) | 1.00 / 1.00 | 0.86 (0.83 to 0.89); 0.01, 1.00 | 906 |
| history + sufficient statistics | 1.09 (0.94 to 1.24) | 1.16 (0.99 to 1.35) | 0.038 (0.029 to 0.047) | 0.000 (0.000 to 0.000) / 0.003 (0.000 to 0.010) | 3.70 | 0.96 (0.95 to 0.98) | 1.00 / 1.00 | 1.00 (0.99 to 1.00); 0.04, 1.00 | 820 |
| history + deciding conditions | 1.07 (0.95 to 1.19) | 1.32 (1.17 to 1.51) | 0.084 (0.070 to 0.099) | 0.045 (0.021 to 0.075) / 0.000 (0.000 to 0.000) | 2.39 | 1.00 (0.99 to 1.00) | 0.95 / 1.00 | 1.00 (1.00 to 1.00); 0.15, 1.00 | 792 |
| ... with the location answer not stated | 0.83 (0.72 to 0.94) | 1.13 (0.98 to 1.31) | 0.004 (0.003 to 0.005) | 0.000 (0.000 to 0.000) / 0.000 (0.000 to 0.000) | 6.26 | 0.76 (0.72 to 0.80) | 1.00 / 1.00 | 0.65 (0.62 to 0.68); 0.00, 1.00 | 795 |
| history + deciding conditions + the rule | 1.28 (1.17 to 1.39) | 1.80 (1.63 to 2.02) | 0.091 (0.080 to 0.102) | 0.024 (0.009 to 0.045) / 0.000 (0.000 to 0.000) | 2.50 | 1.00 (1.00 to 1.00) | 0.97 / 1.00 |  | 852 |

Exploratory shares (95% intervals, nats; the label needs both scales):

- beta_Fm: 0.87 (0.78 to 0.96): not determined (nats: kept; probability: removed)
- rho_FR: 1.20 (1.13 to 1.29): not determined (nats: undecided (kept / larger); probability: kept)

Away from saturation (neutral log-odds within 10 at both; 331 failures): share 1.28 (1.17 to 1.42). By whether the model's own raw-history location answer is right (0 failures): raw-history effect n/a (n/a to n/a) against 0.96 (0.83 to 1.09) elsewhere.

Stating the location lowers failures' neutral location log-odds by 8.68 (8.42 to 8.94) nats.

Failure modes (exploratory):

- state: not determined
- retrieval: not read: needs the location answer to discriminate at the raw history
- application: not read: the stated value is not reliably read back

