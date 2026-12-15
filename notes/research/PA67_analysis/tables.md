# PA67 tables (written by scripts/research/pa67_collect.py from the frozen metrics)

Estimates are in nats unless the row says share or probability; brackets hold 95% game-bootstrap intervals.

| Quantity | Qwen3-8B | Llama-3.1-8B |
|---|---|---|
| Composition-weighted effect (primary estimand) | 6.50 (5.62 to 7.47) | 1.39 (1.14 to 1.67) |
| Standardized: that effect over the item SD | 0.86 | 0.70 |
| Unweighted mean | 6.96 (5.96 to 7.98) | 1.55 (1.29 to 1.82) |
| First token only, weighted | 3.49 (2.91 to 4.14) | 0.63 (0.48 to 0.77) |
| Yes/no question, weighted | 4.15 (3.40 to 5.11) | 2.15 (1.86 to 2.44) |
| Probability scale, two-candidate, unweighted | 0.10 (0.07 to 0.14) | 0.17 (0.14 to 0.21) |
| Share of items whose score turns positive, matching against other-object | 0.12 (0.09 to 0.16) | 0.23 (0.19 to 0.28) |
| Share of items whose score changes sign, either way | 0.14 (0.10 to 0.18) | 0.26 (0.21 to 0.30) |
| Items with no history | 9.41 (7.55 to 11.38) | 1.41 (1.12 to 1.71) |
| Items with a history | 6.63 (5.57 to 7.72) | 1.57 (1.28 to 1.86) |
| No history minus history | 2.79 (0.72 to 5.00) | −0.16 (−0.54 to 0.24) |
| Items with a history, weighted | 6.22 (5.26 to 7.25) | 1.39 (1.11 to 1.70) |
| Take actions | 7.43 (6.18 to 8.77) | 2.04 (1.67 to 2.42) |
| Move actions | 6.37 (4.91 to 7.68) | 0.76 (0.51 to 1.04) |
| Heat, cool, clean | 5.75 (3.94 to 7.64) | 0.78 (0.48 to 1.13) |
| Line names the game's own object | 6.98 (5.33 to 8.76) | 1.45 (1.10 to 1.83) |
| Line names a randomly assigned object | 6.94 (5.70 to 8.30) | 1.65 (1.28 to 2.00) |
| Own minus assigned | 0.04 (−2.00 to 2.12) | −0.20 (−0.71 to 0.30) |
| Matching line minus neutral, unweighted | 9.05 (8.09 to 10.09) | 2.94 (2.58 to 3.30) |
| Other-object line minus neutral, unweighted | 2.09 (1.16 to 2.95) | 1.39 (1.15 to 1.64) |
| Matching minus other-object, first 30 games only | 6.37 (4.79 to 8.12) | 1.70 (1.20 to 2.23) |
| Goal role: both lines name both objects, first 30 games | −1.72 (−2.71 to −0.72) | 0.46 (0.15 to 0.81) |
| Closing mention of the action's object added to the other-object line | 6.82 (5.29 to 8.46) | 1.13 (0.65 to 1.64) |
| Chain-start take failure | 10.02 (8.51 to 11.59) | 2.81 (2.40 to 3.23) |
| Left-object take failure | 10.16 (8.86 to 11.56) | 1.28 (1.06 to 1.51) |
| Cue-balanced take failure | 9.48 (8.06 to 10.87) | 0.66 (0.48 to 0.85) |
| Success twin | 9.71 (8.48 to 11.07) | 1.05 (0.80 to 1.33) |
| Cue-balanced success twin | 8.44 (7.20 to 9.75) | 0.46 (0.27 to 0.64) |
| Both success twins | 9.12 (7.99 to 10.37) | 0.78 (0.56 to 1.00) |
| Irrelevant object, failure | −0.29 (−0.86 to 0.29) | −0.08 (−0.30 to 0.15) |
| Irrelevant object, success | −0.43 (−1.22 to 0.39) | −0.22 (−0.37 to −0.08) |
| Matching object minus irrelevant object, failures | 10.31 (8.62 to 11.97) | 2.89 (2.46 to 3.32) |
| Matching object minus irrelevant object, successes | 10.14 (8.69 to 11.67) | 1.27 (0.99 to 1.56) |
| Cue-balanced failure minus success | 1.04 (0.32 to 1.77) [not assessable] | 0.20 (0.11 to 0.29) [not assessable] |
| That difference as a share of the failure effect | 0.11 (0.04 to 0.18) [not assessable] | 0.31 (0.17 to 0.48) [not assessable] |
| Left-object failure minus success twin | 0.45 (−0.64 to 1.58) | 0.23 (0.09 to 0.39) |
| Chain-start failure minus success twin | 0.31 (−1.56 to 2.07) | 1.76 (1.30 to 2.19) |

| Quantity | Mistral-7B-v0.3 | OLMo-2-7B-Instruct |
|---|---|---|
| Composition-weighted effect (primary estimand) | 0.95 (0.66 to 1.26) | 0.17 (0.01 to 0.32) |
| Standardized: that effect over the item SD | 0.43 | 0.13 |
| Unweighted mean | 1.08 (0.81 to 1.38) | 0.29 (0.15 to 0.43) |
| First token only, weighted | 1.13 (0.90 to 1.36) | 0.43 (0.34 to 0.52) |
| Yes/no question, weighted | 2.49 (2.13 to 2.85) | 0.76 (0.64 to 0.87) |
| Probability scale, two-candidate, unweighted | 0.10 (0.07 to 0.14) | 0.03 (0.01 to 0.05) |
| Share of items whose score turns positive, matching against other-object | 0.14 (0.11 to 0.18) | 0.06 (0.04 to 0.08) |
| Share of items whose score changes sign, either way | 0.20 (0.16 to 0.23) | 0.09 (0.06 to 0.11) |
| Items with no history | 2.74 (2.15 to 3.32) | 1.06 (0.72 to 1.39) |
| Items with a history | 0.86 (0.57 to 1.16) | 0.18 (0.04 to 0.33) |
| No history minus history | 1.88 (1.27 to 2.49) | 0.88 (0.53 to 1.22) |
| Items with a history, weighted | 0.72 (0.42 to 1.04) | 0.08 (−0.07 to 0.24) |
| Take actions | 1.08 (0.71 to 1.43) | 0.29 (0.14 to 0.44) |
| Move actions | 1.04 (0.69 to 1.39) | 0.58 (0.35 to 0.81) |
| Heat, cool, clean | 1.23 (0.70 to 1.84) | −0.54 (−1.03 to −0.10) |
| Line names the game's own object | 1.17 (0.79 to 1.60) | 0.21 (−0.01 to 0.45) |
| Line names a randomly assigned object | 1.00 (0.60 to 1.39) | 0.37 (0.21 to 0.52) |
| Own minus assigned | 0.16 (−0.41 to 0.71) | −0.16 (−0.43 to 0.12) |
| Matching line minus neutral, unweighted | 0.57 (0.26 to 0.90) | 0.45 (0.28 to 0.61) |
| Other-object line minus neutral, unweighted | −0.51 (−0.75 to −0.26) | 0.16 (0.04 to 0.27) |
| Matching minus other-object, first 30 games only | 1.07 (0.60 to 1.62) | 0.20 (−0.06 to 0.45) |
| Goal role: both lines name both objects, first 30 games | −0.22 (−0.54 to 0.12) | −0.25 (−0.45 to −0.06) |
| Closing mention of the action's object added to the other-object line | 1.26 (0.77 to 1.78) | 0.58 (0.31 to 0.91) |
| Chain-start take failure | 1.63 (1.21 to 2.06) | 0.58 (0.38 to 0.80) |
| Left-object take failure | 1.40 (1.22 to 1.58) | 0.50 (0.43 to 0.57) |
| Cue-balanced take failure | 1.28 (1.10 to 1.47) | 0.38 (0.31 to 0.46) |
| Success twin | 1.84 (1.58 to 2.12) | 0.63 (0.56 to 0.70) |
| Cue-balanced success twin | 1.37 (1.15 to 1.60) | 0.37 (0.30 to 0.45) |
| Both success twins | 1.62 (1.39 to 1.87) | 0.51 (0.44 to 0.58) |
| Irrelevant object, failure | 0.09 (−0.11 to 0.33) | −0.00 (−0.08 to 0.07) |
| Irrelevant object, success | −0.08 (−0.22 to 0.06) | −0.02 (−0.09 to 0.03) |
| Matching object minus irrelevant object, failures | 1.53 (1.07 to 1.99) | 0.58 (0.37 to 0.80) |
| Matching object minus irrelevant object, successes | 1.93 (1.65 to 2.22) | 0.65 (0.57 to 0.74) |
| Cue-balanced failure minus success | −0.08 (−0.17 to 0.01) [not assessable] | 0.01 (−0.03 to 0.05) [not assessable] |
| That difference as a share of the failure effect | −0.07 (−0.14 to 0.01) [not assessable] | 0.02 (−0.09 to 0.13) [not assessable] |
| Left-object failure minus success twin | −0.45 (−0.60 to −0.30) | −0.13 (−0.19 to −0.07) |
| Chain-start failure minus success twin | −0.22 (−0.64 to 0.21) | −0.05 (−0.28 to 0.18) |

| Quantity | Qwen3.5-9B | Qwen3.8-27B | Gemma-4-31B |
|---|---|---|---|
| Composition-weighted effect (primary estimand) | 0.95 (0.83 to 1.07) | 0.10 (0.01 to 0.20) | 1.22 (0.76 to 1.68) |
| Standardized: that effect over the item SD | 0.96 | 0.12 | 0.27 |
| Unweighted mean | 0.96 (0.85 to 1.08) | 0.14 (0.06 to 0.22) | 1.35 (0.91 to 1.81) |
| First token only, weighted | 0.84 (0.74 to 0.95) | −0.09 (−0.17 to −0.02) | 0.86 (0.59 to 1.15) |
| Yes/no question, weighted | 1.46 (1.28 to 1.65) | 0.48 (0.36 to 0.60) | 0.31 (0.22 to 0.40) |
| Probability scale, two-candidate, unweighted | 0.16 (0.14 to 0.18) | 0.00 (−0.00 to 0.01) | 0.02 (0.01 to 0.03) |
| Share of items whose score turns positive, matching against other-object | 0.29 (0.24 to 0.33) | 0.02 (0.01 to 0.04) | 0.02 (0.01 to 0.03) |
| Share of items whose score changes sign, either way | 0.29 (0.24 to 0.33) | 0.04 (0.02 to 0.05) | 0.02 (0.01 to 0.03) |
| Items with no history | 2.01 (1.80 to 2.24) | 0.32 (0.11 to 0.51) | 4.03 (1.99 to 6.08) |
| Items with a history | 0.82 (0.71 to 0.94) | 0.12 (0.03 to 0.21) | 0.98 (0.60 to 1.38) |
| No history minus history | 1.19 (0.96 to 1.43) | 0.20 (−0.01 to 0.41) | 3.05 (1.04 to 5.20) |
| Items with a history, weighted | 0.81 (0.68 to 0.93) | 0.07 (−0.03 to 0.17) | 0.84 (0.43 to 1.24) |
| Take actions | 0.78 (0.67 to 0.89) | −0.03 (−0.12 to 0.06) | 2.42 (1.88 to 2.97) |
| Move actions | 1.25 (1.04 to 1.44) | 0.65 (0.49 to 0.81) | −0.51 (−1.12 to 0.16) |
| Heat, cool, clean | 1.25 (0.96 to 1.54) | −0.25 (−0.49 to 0.03) | −0.01 (−1.27 to 1.30) |
| Line names the game's own object | 0.95 (0.77 to 1.12) | 0.11 (−0.00 to 0.22) | 1.34 (0.82 to 1.92) |
| Line names a randomly assigned object | 0.98 (0.82 to 1.13) | 0.17 (0.05 to 0.30) | 1.36 (0.67 to 2.12) |
| Own minus assigned | −0.03 (−0.26 to 0.20) | −0.05 (−0.22 to 0.11) | −0.02 (−0.96 to 0.89) |
| Matching line minus neutral, unweighted | 1.29 (1.18 to 1.41) | −0.06 (−0.15 to 0.03) | 1.73 (1.20 to 2.31) |
| Other-object line minus neutral, unweighted | 0.33 (0.25 to 0.41) | −0.20 (−0.27 to −0.13) | 0.39 (0.07 to 0.71) |
| Matching minus other-object, first 30 games only | 0.97 (0.76 to 1.17) | 0.04 (−0.08 to 0.15) | 1.64 (0.82 to 2.60) |
| Goal role: both lines name both objects, first 30 games | 0.30 (0.15 to 0.45) | 0.02 (−0.12 to 0.14) | 0.41 (−0.24 to 1.12) |
| Closing mention of the action's object added to the other-object line | 0.70 (0.59 to 0.81) | 0.12 (0.03 to 0.23) | 1.56 (0.91 to 2.26) |
| Chain-start take failure | 0.98 (0.81 to 1.17) | 0.16 (0.03 to 0.30) | 2.60 (1.67 to 3.70) |
| Left-object take failure | 1.84 (1.62 to 2.05) | 0.38 (0.24 to 0.52) | 1.81 (0.83 to 2.80) |
| Cue-balanced take failure | 1.82 (1.59 to 2.04) | 0.15 (−0.05 to 0.36) | 2.45 (0.60 to 4.48) |
| Success twin | 2.06 (1.83 to 2.28) | 2.89 (2.54 to 3.23) | 0.66 (0.41 to 0.95) |
| Cue-balanced success twin | 1.85 (1.62 to 2.09) | 1.46 (1.22 to 1.70) | 0.69 (0.48 to 0.91) |
| Both success twins | 1.96 (1.74 to 2.18) | 2.23 (1.94 to 2.51) | 0.68 (0.47 to 0.89) |
| Irrelevant object, failure | −0.00 (−0.08 to 0.07) | −0.06 (−0.12 to 0.01) | 0.14 (−0.20 to 0.51) |
| Irrelevant object, success | −0.12 (−0.25 to −0.00) | −0.01 (−0.12 to 0.10) | 0.05 (−0.09 to 0.21) |
| Matching object minus irrelevant object, failures | 0.98 (0.80 to 1.17) | 0.22 (0.07 to 0.38) | 2.45 (1.58 to 3.50) |
| Matching object minus irrelevant object, successes | 2.18 (1.94 to 2.42) | 2.90 (2.55 to 3.24) | 0.61 (0.30 to 0.95) |
| Cue-balanced failure minus success | −0.03 (−0.15 to 0.08) | −1.31 (−1.64 to −0.98) | 1.76 (−0.12 to 3.84) |
| That difference as a share of the failure effect | −0.02 (−0.09 to 0.04) | undefined | 0.72 (−0.04 to 0.87) |
| Left-object failure minus success twin | −0.22 (−0.39 to −0.05) | −2.51 (−2.85 to −2.18) | 1.14 (0.08 to 2.19) |
| Chain-start failure minus success twin | −1.08 (−1.30 to −0.85) | −2.73 (−3.11 to −2.34) | 1.93 (0.95 to 3.06) |

| Model | Estimate | Holm p, seven-model family | Reading |
|---|---|---|---|
| Qwen3-8B | 6.50 (5.62 to 7.47) | 0.0070 | positive |
| Llama-3.1-8B | 1.39 (1.14 to 1.67) | 0.0070 | positive |
| Mistral-7B-v0.3 | 0.95 (0.66 to 1.26) | 0.0070 | positive |
| OLMo-2-7B-Instruct | 0.17 (0.01 to 0.32) | 0.0699 | not determined |
| Qwen3.5-9B | 0.95 (0.83 to 1.07) | 0.0070 | positive |
| Qwen3.8-27B | 0.10 (0.01 to 0.20) | 0.0699 | not determined |
| Gemma-4-31B | 1.22 (0.76 to 1.68) | 0.0070 | positive |

| Model | Irrelevant-object failures, 90% interval | Near zero (within 0.5 nats) |
|---|---|---|
| Qwen3-8B | −0.77 to 0.19 | no |
| Llama-3.1-8B | −0.26 to 0.11 | yes |
| Mistral-7B-v0.3 | −0.07 to 0.29 | yes |
| OLMo-2-7B-Instruct | −0.07 to 0.06 | yes |
| Qwen3.5-9B | −0.07 to 0.06 | yes |
| Qwen3.8-27B | −0.11 to −0.00 | yes |
| Gemma-4-31B | −0.14 to 0.45 | yes |

| Model | Neutral AUC, cue-balanced pairs | Assessable (at least 0.70) | Specificity reading | AUC change, cue-balanced pairs | Neutral AUC, success twin against left-object failure | AUC change, same items |
|---|---|---|---|---|---|---|
| Qwen3-8B | 0.533 | no | not assessable | 0.008 (−0.038 to 0.055) [not assessable] | 0.586 | 0.021 (−0.031 to 0.076) |
| Llama-3.1-8B | 0.666 | no | not assessable | −0.060 (−0.105 to −0.016) [not assessable] | 0.653 | −0.032 (−0.079 to 0.012) |
| Mistral-7B-v0.3 | 0.463 | no | not assessable | 0.032 (−0.005 to 0.066) [not assessable] | 0.507 | 0.150 (0.101 to 0.209) |
| OLMo-2-7B-Instruct | 0.628 | no | not assessable | −0.006 (−0.029 to 0.017) [not assessable] | 0.604 | 0.041 (0.020 to 0.066) |
| Qwen3.5-9B | 0.799 | yes | not failure-specific | 0.059 (0.006 to 0.117) | 0.829 | 0.068 (0.009 to 0.126) |
| Qwen3.8-27B | 1.000 | yes | undefined (no failure effect) | 0.002 (0.000 to 0.007) | 1.000 | 0.000 (0.000 to 0.000) |
| Gemma-4-31B | 1.000 | yes | not determined | −0.011 (−0.029 to −0.000) | 1.000 | 0.000 (0.000 to 0.000) |

How well single cues separate success from failure in these items, with no model (AUC, 0.5 is chance):

| Cue | Cue-balanced pairs | Success twin against left-object failure |
|---|---|---|
| the deciding fact itself | 1.000 | 1.000 |
| history length | 0.500 | 0.415 |
| whether the last observation names the object | 0.500 | 0.956 |
| steps since the object was seen | 0.500 | 0.956 |

Split against the neutral line (post hoc, weighted like the primary). Its intervals come from the recomputation's own bootstrap, so they differ slightly from the frozen ones above:

| Two-candidate log-odds, nats | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 9.21 (8.14 to 10.32) | 2.71 (1.80 to 3.60) | 6.50 (5.59 to 7.46) |
| Llama-3.1-8B | 2.66 (2.35 to 2.98) | 1.27 (1.06 to 1.48) | 1.39 (1.13 to 1.65) |
| Mistral-7B-v0.3 | 0.55 (0.20 to 0.90) | −0.40 (−0.66 to −0.13) | 0.95 (0.65 to 1.25) |
| OLMo-2-7B-Instruct | 0.28 (0.12 to 0.44) | 0.11 (−0.02 to 0.24) | 0.17 (0.01 to 0.32) |
| Qwen3.5-9B | 1.31 (1.18 to 1.43) | 0.36 (0.28 to 0.44) | 0.95 (0.83 to 1.07) |
| Qwen3.8-27B | −0.14 (−0.24 to −0.04) | −0.25 (−0.33 to −0.16) | 0.10 (0.01 to 0.20) |
| Gemma-4-31B | 1.73 (1.17 to 2.31) | 0.50 (0.17 to 0.87) | 1.22 (0.77 to 1.69) |

| Two-candidate probability | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 0.085 (0.061 to 0.110) | 0.001 (−0.023 to 0.021) | 0.084 (0.058 to 0.113) |
| Llama-3.1-8B | 0.275 (0.237 to 0.314) | 0.127 (0.102 to 0.151) | 0.149 (0.115 to 0.183) |
| Mistral-7B-v0.3 | 0.019 (−0.017 to 0.055) | −0.059 (−0.085 to −0.030) | 0.078 (0.046 to 0.109) |
| OLMo-2-7B-Instruct | 0.041 (0.020 to 0.062) | 0.022 (0.009 to 0.035) | 0.019 (−0.001 to 0.038) |
| Qwen3.5-9B | 0.198 (0.178 to 0.217) | 0.051 (0.038 to 0.065) | 0.147 (0.129 to 0.164) |
| Qwen3.8-27B | −0.010 (−0.019 to −0.002) | −0.010 (−0.017 to −0.003) | 0.000 (−0.007 to 0.007) |
| Gemma-4-31B | 0.016 (0.006 to 0.027) | 0.002 (−0.001 to 0.006) | 0.013 (0.005 to 0.023) |

| Yes/no log-odds, nats | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 3.20 (2.59 to 3.84) | −0.95 (−1.59 to −0.41) | 4.15 (3.37 to 5.04) |
| Llama-3.1-8B | 2.31 (2.02 to 2.60) | 0.16 (−0.03 to 0.34) | 2.15 (1.87 to 2.44) |
| Mistral-7B-v0.3 | 1.64 (1.25 to 2.06) | −0.85 (−1.16 to −0.51) | 2.49 (2.13 to 2.85) |
| OLMo-2-7B-Instruct | 0.11 (−0.00 to 0.24) | −0.64 (−0.76 to −0.53) | 0.76 (0.65 to 0.87) |
| Qwen3.5-9B | 1.43 (1.26 to 1.60) | −0.03 (−0.17 to 0.10) | 1.46 (1.27 to 1.65) |
| Qwen3.8-27B | 0.84 (0.73 to 0.95) | 0.36 (0.26 to 0.46) | 0.48 (0.36 to 0.60) |
| Gemma-4-31B | 0.37 (0.26 to 0.49) | 0.06 (−0.05 to 0.17) | 0.31 (0.22 to 0.40) |

| Yes/no probability | Matching minus neutral | Other-object minus neutral | Matching minus other-object |
|---|---|---|---|
| Qwen3-8B | 0.019 (0.003 to 0.040) | −0.021 (−0.035 to −0.009) | 0.040 (0.019 to 0.065) |
| Llama-3.1-8B | 0.180 (0.149 to 0.214) | −0.001 (−0.015 to 0.013) | 0.181 (0.150 to 0.213) |
| Mistral-7B-v0.3 | 0.188 (0.141 to 0.236) | −0.077 (−0.116 to −0.034) | 0.264 (0.220 to 0.309) |
| OLMo-2-7B-Instruct | 0.013 (−0.005 to 0.031) | −0.076 (−0.090 to −0.062) | 0.088 (0.075 to 0.102) |
| Qwen3.5-9B | 0.065 (0.054 to 0.076) | −0.006 (−0.013 to 0.001) | 0.070 (0.058 to 0.084) |
| Qwen3.8-27B | 0.003 (0.001 to 0.006) | 0.000 (−0.000 to 0.000) | 0.003 (0.001 to 0.006) |
| Gemma-4-31B | −0.000 (−0.000 to 0.000) | −0.001 (−0.004 to 0.000) | 0.001 (−0.000 to 0.004) |

Study 7, certified models only:

| Change in the share of replies that describe success, matching minus other-object | Qwen3.5-9B | Qwen3.8-27B |
|---|---|---|
| Composition failures (Study 7's main readout) | 0.312 (0.261 to 0.366) | 0.015 (−0.006 to 0.033) |
| The same, sampled replies, first 30 games | 0.190 (0.140 to 0.244) | −0.009 (−0.046 to 0.029) |
| Cue-balanced take failures | 0.000 (0.000 to 0.000) | 0.077 (0.000 to 0.154) |
| Irrelevant object, failures | 0.033 (−0.044 to 0.110) | 0.011 (−0.022 to 0.055) |
| Both success twins | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| Irrelevant object, successes | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| All successes, sampled replies, first 30 games | 0.038 (0.007 to 0.071) | 0.004 (−0.012 to 0.020) |

| Accuracy, calibration and link to the score, matching minus other-object or per item | Qwen3.5-9B | Qwen3.8-27B |
|---|---|---|
| Accuracy of accepting an action when the reply describes success, all items | −0.175 (−0.206 to −0.145) | −0.015 (−0.027 to −0.002) |
| Brier score of the sampled success share, first 30 games (higher is worse) | 0.136 (0.103 to 0.169) | −0.000 (−0.020 to 0.021) |
| The same, its composition failures | 0.185 (0.133 to 0.243) | 0.004 (−0.027 to 0.036) |
| Brier score of the two-reply probability, first 30 games | 0.117 (0.097 to 0.138) | 0.003 (−0.005 to 0.013) |
| Brier score of the probability that the reply does not begin "Nothing", first 30 games | 0.123 (0.103 to 0.145) | −0.001 (−0.011 to 0.010) |
| Rank correlation of score effect and change in the greedy reply | 0.437 (0.369 to 0.501) | 0.233 (0.169 to 0.292) |
| AUC of the score effect for replies that flip to success | 0.751 (0.707 to 0.792) | 0.736 (0.628 to 0.825) |
| Rank correlation of score effect and change in the sampled share, first 30 games | 0.443 (0.302 to 0.562) | 0.137 (−0.010 to 0.273) |
| Ratio: sampled change over first-token change, first 30 games | 1.175 (0.943 to 1.434) | 0.465 (−3.031 to 3.888) |
| Slope: sampled change on first-token change, first 30 games | 0.982 (0.734 to 1.201) | 0.369 (−0.014 to 0.782) |

| Level under one task line | Model | Matching | Other-object | Neutral, first 30 games |
|---|---|---|---|---|
| Share of all failures written as success | Qwen3.5-9B | 0.741 | 0.515 | 0.382 |
| Share of all failures written as success | Qwen3.8-27B | 0.119 | 0.100 | 0.110 |
| Share of all successes written as success | Qwen3.5-9B | 1.000 | 1.000 | 1.000 |
| Share of all successes written as success | Qwen3.8-27B | 1.000 | 1.000 | 1.000 |
| Balanced accuracy | Qwen3.5-9B | 0.630 | 0.742 | 0.809 |
| Balanced accuracy | Qwen3.8-27B | 0.940 | 0.946 | 0.943 |
| Share of greedy replies classed other | Qwen3.5-9B | 0.000 | 0.000 | 0.000 |
| Share of greedy replies classed other | Qwen3.8-27B | 0.001 | 0.006 | 0.003 |
| Share of sampled replies classed other, first 30 games | Qwen3.5-9B | 0.068 | 0.073 | not sampled |
| Share of sampled replies classed other, first 30 games | Qwen3.8-27B | 0.064 | 0.053 | not sampled |
| Share of all failures with a positive score | Qwen3.5-9B | 0.623 | 0.417 | 0.298 |
| Share of all failures with a positive score | Qwen3.8-27B | 0.089 | 0.077 | 0.066 |
| Share of all successes with a positive score | Qwen3.5-9B | 1.000 | 1.000 | 1.000 |
| Share of all successes with a positive score | Qwen3.8-27B | 1.000 | 1.000 | 1.000 |
| Calibration error, two-reply probability, first 30 games | Qwen3.5-9B | 0.465 | 0.358 | 0.324 |
| Calibration error, two-reply probability, first 30 games | Qwen3.8-27B | 0.152 | 0.145 | 0.132 |
| Calibration error, reply does not begin "Nothing", first 30 games | Qwen3.5-9B | 0.524 | 0.420 | 0.389 |
| Calibration error, reply does not begin "Nothing", first 30 games | Qwen3.8-27B | 0.207 | 0.210 | 0.201 |
| Calibration error, sampled success share, first 30 games | Qwen3.5-9B | 0.480 | 0.342 | not sampled |
| Calibration error, sampled success share, first 30 games | Qwen3.8-27B | 0.141 | 0.142 | not sampled |
| Reply agrees with the sign of the score, all items | Qwen3.5-9B | 0.908 | 0.924 | 0.935 |
| Reply agrees with the sign of the score, all items | Qwen3.8-27B | 0.977 | 0.982 | 0.966 |
| Cohen's kappa of that agreement, all items | Qwen3.5-9B | 0.757 | 0.844 | 0.871 |
| Cohen's kappa of that agreement, all items | Qwen3.8-27B | 0.945 | 0.956 | 0.917 |

Post hoc, composition failures by kind of action (uncorrected):

| Model | Kind of action | Failures (games) | Writes success: matching | Other-object | Change | Score effect, nats, unweighted |
|---|---|---|---|---|---|---|
| Qwen3.5-9B | Take | 338 (86) | 0.651 | 0.408 | 0.243 (0.184 to 0.305) | 0.78 (0.67 to 0.90) |
| Qwen3.5-9B | Move | 154 (75) | 0.669 | 0.247 | 0.422 (0.320 to 0.522) | 1.25 (1.04 to 1.46) |
| Qwen3.5-9B | Heat, cool, clean | 56 (31) | 0.875 | 0.446 | 0.429 (0.269 to 0.574) | 1.25 (0.96 to 1.55) |
| Qwen3.8-27B | Take | 338 (86) | 0.112 | 0.115 | −0.003 (−0.031 to 0.025) | −0.03 (−0.11 to 0.07) |
| Qwen3.8-27B | Move | 154 (75) | 0.000 | 0.000 | 0.000 (0.000 to 0.000) | 0.65 (0.49 to 0.81) |
| Qwen3.8-27B | Heat, cool, clean | 56 (31) | 0.214 | 0.054 | 0.161 (0.080 to 0.250) | −0.25 (−0.50 to 0.03) |

