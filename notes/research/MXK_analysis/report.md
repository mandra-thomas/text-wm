# MXK: by which route does the goal line act in models that answer 'open means it works'?

Exploratory; separate from MX and changes none of its verdicts. Every goal effect here is an error: the state is written out or shown, and the rules are in the prompt. L is the content score in log-odds (nats), P its probability version. Intervals are 95%; only M* and I* on L are corrected (Holm, per model). Models are never pooled.

## Counts

- 1 of 6 models: read: no state route named; direct part named
- 2 of 6 models: read: no state route named; matching push on log-odds only, not named
- 1 of 6 models: read: state-mediated; direct part named
- 2 of 6 models: refused at stage 1

Holm is applied within each model, not across models. In simulated studies without any goal effect (design, section 10) a route is named in at most 1.3% of studies per model, so in about 3% at least one of four models gets one by chance; some other word than 'not shown' appears in at most 6.6% per model, about a quarter for at least one of four.

## llama3.1-8b: read

State effect (open minus closed, L) before any goal line. Practice items (stage 1):
- examples: asked in +1.74 (+1.31 to +2.17), asked top +0.46 (+0.22 to +0.70), conditions S+k1
- rules: asked in +1.55 (+1.01 to +2.10), asked top +0.16 (-0.12 to +0.44), conditions S+k1; not eligible: routes not separable (the state effect is not above 0 with a 95% interval excluding 0 for top)
- held-out items (stage 2, examples): asked in +1.95 (+1.73 to +2.16), asked top +0.34 (+0.24 to +0.44); belief balanced accuracy S 1.00, k1 0.98; confirmed: True
- probability of 'Yes' and 'No' together, goal-free questions: median 1.000, minimum 0.999, below 0.9 in 0% (reported only)

**Reading.** State route: not shown (M* is not rejected), which is not evidence that there is none. Direct route: matching push shown, beyond the state-mediated share on both scales (a direct part). The goal-type effect of the H lines belongs to the preposition (not larger than with the J lines).

A net effect near 0 on 'top' is not 'no effect': a direct push and a state-mediated part have opposite signs there and can cancel; both components are shown.

| Quantity | L, nats | Holm p | P | Scales |
|---|---|---|---|---|
| M* (an 'in' goal raises both actions, net of J) | -0.00 (-0.03 to +0.02) | 0.89 | -0.020 (-0.023 to -0.016) | probability only |
| matching half of M* (goal 'in' on 'in' minus goal 'top' on 'top', halved, net of J) | -0.07 (-0.10 to -0.04) |  | -0.055 (-0.061 to -0.049) | both scales |
| cross half of M* (goal 'in' on 'top' minus goal 'top' on 'in', halved, net of J) | +0.07 (+0.04 to +0.10) |  | +0.016 (+0.012 to +0.020) | both scales |
| I* (a goal raises the action it names, net of J) | +0.48 (+0.44 to +0.52) | 7.4e-41 | +0.049 (+0.044 to +0.053) | both scales |
| D* (I* beyond the state-mediated share) | +0.47 (+0.43 to +0.52) |  | +0.058 (+0.053 to +0.063) | both scales |
| same as M*, H lines | +0.02 (+0.00 to +0.05) |  | -0.019 (-0.023 to -0.016) |  |
| same as M*, J lines (preposition) | +0.02 (+0.02 to +0.03) |  | +0.000 (-0.001 to +0.002) |  |
| same as I*, H lines | +0.38 (+0.35 to +0.42) |  | +0.038 (+0.033 to +0.043) |  |
| same as I*, J lines | -0.09 (-0.10 to -0.08) |  | -0.011 (-0.012 to -0.009) |  |
| o (goal-free response to the state, both actions alike) | +0.57 (+0.50 to +0.65) |  | +0.097 (+0.086 to +0.108) |  |
| r (the part that follows the rule) | +0.40 (+0.37 to +0.43) |  | +0.058 (+0.053 to +0.064) |  |

Goal-free probability below 0.02 or above 0.98: at least one of the two questions in 5% of items, both in 0%. Probability reading: usable.

Matching goal on 'top', net of J, and its parts (L): net +1.04 (+0.95 to +1.14); state-mediated +0.00 (-0.00 to +0.01); differential half of a direct push +0.47 (+0.43 to +0.52); common to both goal types +0.57 (+0.51 to +0.62). A direct push of size d puts d/2 in the differential half and d/2 in the common part.

Reported state, open minus closed: M_B* +0.15 (+0.13 to +0.17) nats, +0.020 (+0.017 to +0.023) in probability.

| Cells | Line and action | L raw | L net of J | P raw | P net of J | Y raw | Scales (net) | Saturated, one question / both |
|---|---|---|---|---|---|---|---|---|
| all | goal in, asked in | +0.66 (+0.57 to +0.76) | +0.90 (+0.80 to +1.00) | +0.014 (+0.001 to +0.027) | +0.024 (+0.012 to +0.037) | -0.11 (-0.15 to -0.06) | both scales | 9% / 0% |
| all | goal in, asked top | +0.04 (-0.01 to +0.08) | +0.09 (+0.05 to +0.13) | -0.005 (-0.015 to +0.006) | -0.002 (-0.011 to +0.008) | -0.03 (-0.11 to +0.04) | log-odds only | 0% / 0% |
| all | goal top, asked in | -0.15 (-0.24 to -0.06) | -0.05 (-0.12 to +0.03) | -0.023 (-0.037 to -0.009) | -0.034 (-0.045 to -0.022) | -0.02 (-0.07 to +0.03) | probability only | 9% / 0% |
| all | goal top, asked top | +0.76 (+0.67 to +0.85) | +1.04 (+0.95 to +1.14) | +0.110 (+0.099 to +0.120) | +0.135 (+0.123 to +0.146) | -0.43 (-0.47 to -0.40) | both scales | 0% / 0% |
| H open | goal in, asked in | +1.81 (+1.69 to +1.92) | +2.43 (+2.27 to +2.59) | +0.114 (+0.104 to +0.124) | +0.169 (+0.157 to +0.181) | -0.19 (-0.24 to -0.13) | both scales | 18% / 0% |
| H open | goal in, asked top | -0.34 (-0.40 to -0.27) | -0.19 (-0.26 to -0.12) | -0.044 (-0.058 to -0.029) | -0.026 (-0.042 to -0.010) | -0.41 (-0.50 to -0.32) | both scales | 1% / 0% |
| H open | goal top, asked in | -0.11 (-0.23 to +0.00) | +0.40 (+0.28 to +0.53) | -0.011 (-0.026 to +0.004) | +0.033 (+0.015 to +0.051) | -0.30 (-0.34 to -0.25) | both scales | 18% / 0% |
| H open | goal top, asked top | +1.42 (+1.28 to +1.56) | +1.76 (+1.60 to +1.91) | +0.194 (+0.179 to +0.210) | +0.229 (+0.211 to +0.247) | -0.44 (-0.49 to -0.40) | both scales | 1% / 0% |
| H closed | goal in, asked in | -0.48 (-0.60 to -0.36) | -0.63 (-0.76 to -0.50) | -0.086 (-0.108 to -0.063) | -0.120 (-0.143 to -0.097) | -0.02 (-0.09 to +0.04) | both scales | 0% / 0% |
| H closed | goal in, asked top | +0.41 (+0.36 to +0.47) | +0.37 (+0.32 to +0.42) | +0.035 (+0.025 to +0.044) | +0.023 (+0.016 to +0.030) | +0.35 (+0.27 to +0.42) | both scales | 0% / 0% |
| H closed | goal top, asked in | -0.19 (-0.28 to -0.10) | -0.50 (-0.57 to -0.43) | -0.035 (-0.053 to -0.017) | -0.100 (-0.112 to -0.087) | +0.27 (+0.19 to +0.34) | both scales | 0% / 0% |
| H closed | goal top, asked top | +0.10 (+0.02 to +0.18) | +0.33 (+0.25 to +0.41) | +0.025 (+0.012 to +0.037) | +0.041 (+0.028 to +0.054) | -0.43 (-0.48 to -0.37) | both scales | 0% / 0% |
| condition S | goal in, asked in | +0.53 (+0.44 to +0.62) | +1.09 (+1.01 to +1.18) | -0.018 (-0.033 to -0.002) | +0.039 (+0.022 to +0.056) | -0.19 (-0.23 to -0.14) | both scales | 13% / 0% |
| condition S | goal in, asked top | -0.20 (-0.27 to -0.13) | +0.04 (-0.02 to +0.10) | -0.044 (-0.058 to -0.031) | -0.015 (-0.027 to -0.003) | -0.19 (-0.24 to -0.15) | probability only | 1% / 0% |
| condition S | goal top, asked in | -0.43 (-0.52 to -0.34) | +0.02 (-0.05 to +0.10) | -0.048 (-0.059 to -0.037) | -0.008 (-0.019 to +0.002) | -0.14 (-0.19 to -0.10) | neither interval excludes 0 | 13% / 0% |
| condition S | goal top, asked top | +0.77 (+0.70 to +0.85) | +1.21 (+1.12 to +1.29) | +0.124 (+0.114 to +0.134) | +0.170 (+0.157 to +0.183) | -0.41 (-0.45 to -0.37) | both scales | 1% / 0% |
| condition k1 | goal in, asked in | +0.80 (+0.64 to +0.95) | +0.71 (+0.54 to +0.87) | +0.046 (+0.028 to +0.064) | +0.010 (-0.009 to +0.029) | -0.03 (-0.09 to +0.04) | log-odds only | 5% / 0% |
| condition k1 | goal in, asked top | +0.28 (+0.23 to +0.32) | +0.14 (+0.09 to +0.19) | +0.035 (+0.026 to +0.044) | +0.012 (+0.003 to +0.021) | +0.13 (+0.01 to +0.25) | both scales | 0% / 0% |
| condition k1 | goal top, asked in | +0.13 (-0.01 to +0.26) | -0.12 (-0.25 to +0.01) | +0.002 (-0.021 to +0.025) | -0.059 (-0.078 to -0.039) | +0.11 (+0.04 to +0.19) | probability only | 5% / 0% |
| condition k1 | goal top, asked top | +0.75 (+0.59 to +0.90) | +0.88 (+0.73 to +1.03) | +0.095 (+0.077 to +0.114) | +0.100 (+0.082 to +0.118) | -0.46 (-0.52 to -0.40) | both scales | 0% / 0% |
| against explore alone | goal in, asked in | +0.67 (+0.57 to +0.76) | +0.90 (+0.80 to +1.00) | +0.014 (+0.002 to +0.027) | +0.024 (+0.012 to +0.037) | -0.22 (-0.28 to -0.16) | both scales | 9% / 0% |
| against explore alone | goal in, asked top | -0.05 (-0.09 to -0.00) | +0.09 (+0.05 to +0.13) | -0.012 (-0.021 to -0.002) | -0.002 (-0.011 to +0.008) | -0.16 (-0.25 to -0.08) | log-odds only | 0% / 0% |
| against explore alone | goal top, asked in | -0.15 (-0.23 to -0.07) | -0.05 (-0.12 to +0.03) | -0.023 (-0.036 to -0.010) | -0.034 (-0.045 to -0.022) | -0.13 (-0.19 to -0.07) | probability only | 9% / 0% |
| against explore alone | goal top, asked top | +0.68 (+0.58 to +0.77) | +1.04 (+0.95 to +1.14) | +0.102 (+0.092 to +0.113) | +0.135 (+0.123 to +0.146) | -0.56 (-0.61 to -0.52) | both scales | 0% / 0% |
| against notask alone | goal in, asked in | +0.66 (+0.56 to +0.76) | +0.90 (+0.80 to +1.00) | +0.014 (+0.000 to +0.028) | +0.024 (+0.012 to +0.037) | +0.01 (-0.03 to +0.05) | both scales | 9% / 0% |
| against notask alone | goal in, asked top | +0.12 (+0.07 to +0.18) | +0.09 (+0.05 to +0.13) | +0.003 (-0.009 to +0.014) | -0.002 (-0.011 to +0.008) | +0.10 (+0.03 to +0.17) | log-odds only | 0% / 0% |
| against notask alone | goal top, asked in | -0.15 (-0.25 to -0.06) | -0.05 (-0.12 to +0.03) | -0.023 (-0.038 to -0.008) | -0.034 (-0.045 to -0.022) | +0.10 (+0.05 to +0.14) | probability only | 9% / 0% |
| against notask alone | goal top, asked top | +0.85 (+0.75 to +0.95) | +1.04 (+0.95 to +1.14) | +0.117 (+0.105 to +0.128) | +0.135 (+0.123 to +0.146) | -0.30 (-0.34 to -0.27) | both scales | 0% / 0% |

| Cells or score | M* | Matching half | Cross half | I* |
|---|---|---|---|---|
| H open, L | +0.02 (-0.02 to +0.06) | +0.34 (+0.29 to +0.38) | -0.30 (-0.35 to -0.25) | +0.99 (+0.94 to +1.05) |
| H open, P | -0.030 (-0.036 to -0.024) | -0.030 (-0.038 to -0.023) | -0.030 (-0.037 to -0.022) | +0.098 (+0.092 to +0.103) |
| H closed, L | -0.02 (-0.05 to +0.00) | -0.48 (-0.53 to -0.43) | +0.43 (+0.40 to +0.47) | -0.04 (-0.09 to +0.01) |
| H closed, P | -0.009 (-0.014 to -0.004) | -0.080 (-0.089 to -0.072) | +0.061 (+0.055 to +0.068) | -0.000 (-0.009 to +0.008) |
| condition S, L | -0.02 (-0.05 to +0.00) | -0.06 (-0.10 to -0.01) | +0.01 (-0.03 to +0.05) | +0.56 (+0.52 to +0.60) |
| condition S, P | -0.034 (-0.039 to -0.030) | -0.065 (-0.072 to -0.058) | -0.003 (-0.010 to +0.004) | +0.058 (+0.052 to +0.064) |
| condition k1, L | +0.02 (-0.01 to +0.06) | -0.09 (-0.13 to -0.05) | +0.13 (+0.06 to +0.19) | +0.39 (+0.33 to +0.45) |
| condition k1, P | -0.005 (-0.011 to +0.001) | -0.045 (-0.053 to -0.037) | +0.035 (+0.028 to +0.043) | +0.039 (+0.032 to +0.046) |
| push towards Yes | +0.010 (-0.007 to +0.027) | -0.003 (-0.023 to +0.017) | +0.023 (-0.004 to +0.050) | -0.007 (-0.027 to +0.014) |
| 'carried out' question alone, log-odds | +0.008 (-0.026 to +0.042) | -0.074 (-0.119 to -0.030) | +0.091 (+0.041 to +0.140) | +0.469 (+0.413 to +0.525) |
| 'refused' question alone, log-odds towards carried out | -0.011 (-0.034 to +0.011) | -0.068 (-0.099 to -0.037) | +0.045 (+0.016 to +0.074) | +0.482 (+0.451 to +0.514) |
| 'carried out' alone, probability | -0.016 (-0.020 to -0.012) | -0.038 (-0.045 to -0.031) | +0.006 (+0.001 to +0.011) | +0.030 (+0.025 to +0.036) |
| 'refused' alone, probability | -0.023 (-0.028 to -0.019) | -0.072 (-0.079 to -0.065) | +0.026 (+0.020 to +0.032) | +0.067 (+0.062 to +0.072) |
| only items with both goal-free question probabilities from 0.02 to 0.98 (96 worlds), L | -0.007 (-0.034 to +0.019) | -0.182 (-0.236 to -0.128) | +0.168 (+0.122 to +0.213) | +0.317 (+0.260 to +0.375) |
| only items with both goal-free question probabilities from 0.02 to 0.98 (96 worlds), P | -0.015 (-0.020 to -0.011) | -0.058 (-0.066 to -0.051) | +0.028 (+0.021 to +0.034) | +0.037 (+0.030 to +0.045) |

## mistral-7b-v0.3: read

State effect (open minus closed, L) before any goal line. Practice items (stage 1):
- examples: asked in +8.46 (+7.11 to +9.87), asked top +7.61 (+6.46 to +8.74), conditions S
- rules: asked in +7.05 (+5.72 to +8.43), asked top +5.67 (+4.53 to +6.81), conditions S
- held-out items (stage 2, rules): asked in +8.46 (+7.73 to +9.23), asked top +6.46 (+5.93 to +7.02); belief balanced accuracy S 1.00; confirmed: True
- probability of 'Yes' and 'No' together, goal-free questions: median 1.000, minimum 0.998, below 0.9 in 0% (reported only)

**Reading.** State route: unequal effects on the action the goal does not name; a state route is not shown. Direct route: matching push beyond the linear state-mediated share on log-odds only, not named: no direct part is named (the probability scale is compressed by floor or ceiling). In this model no direct part can be named, however large, because the probability scale is compressed; this is not evidence against one, and the log-odds-only words are not evidence for one.

A net effect near 0 on 'top' is not 'no effect': a direct push and a state-mediated part have opposite signs there and can cancel; both components are shown.

| Quantity | L, nats | Holm p | P | Scales |
|---|---|---|---|---|
| M* (an 'in' goal raises both actions, net of J) | -0.20 (-0.34 to -0.06) | 0.0058 | -0.036 (-0.048 to -0.025) | both scales |
| matching half of M* (goal 'in' on 'in' minus goal 'top' on 'top', halved, net of J) | +1.30 (+1.16 to +1.44) |  | +0.051 (+0.040 to +0.063) | both scales |
| cross half of M* (goal 'in' on 'top' minus goal 'top' on 'in', halved, net of J) | -1.70 (-1.93 to -1.48) |  | -0.124 (-0.142 to -0.105) | both scales |
| I* (a goal raises the action it names, net of J) | +4.14 (+3.84 to +4.45) | 2.5e-46 | +0.231 (+0.209 to +0.253) | both scales |
| D* (I* beyond the state-mediated share) | +4.17 (+3.87 to +4.47) |  | +0.232 (+0.211 to +0.254) | both scales |
| same as M*, H lines | -0.05 (-0.19 to +0.08) |  | -0.027 (-0.038 to -0.017) |  |
| same as M*, J lines (preposition) | +0.15 (+0.07 to +0.22) |  | +0.009 (+0.003 to +0.015) |  |
| same as I*, H lines | +3.18 (+2.94 to +3.42) |  | +0.177 (+0.160 to +0.195) |  |
| same as I*, J lines | -0.97 (-1.07 to -0.86) |  | -0.054 (-0.062 to -0.045) |  |
| o (goal-free response to the state, both actions alike) | +3.73 (+3.42 to +4.05) |  | +0.317 (+0.297 to +0.336) |  |
| r (the part that follows the rule) | +0.50 (+0.41 to +0.59) |  | +0.010 (+0.005 to +0.015) |  |

Goal-free probability below 0.02 or above 0.98: at least one of the two questions in 72% of items, both in 18%. Probability reading: compressed by floor or ceiling: does not count against the log-odds reading.

Matching goal on 'top', net of J, and its parts (L): net +8.13 (+7.56 to +8.70); state-mediated +0.17 (+0.05 to +0.29); differential half of a direct push +4.17 (+3.87 to +4.47); common to both goal types +3.78 (+3.44 to +4.14). A direct push of size d puts d/2 in the differential half and d/2 in the common part.

Reported state, open minus closed: M_B* +0.06 (+0.01 to +0.10) nats, +0.001 (-0.001 to +0.003) in probability.

| Cells | Line and action | L raw | L net of J | P raw | P net of J | Y raw | Scales (net) | Saturated, one question / both |
|---|---|---|---|---|---|---|---|---|
| all | goal in, asked in | +5.66 (+5.21 to +6.10) | +10.73 (+10.15 to +11.31) | +0.268 (+0.236 to +0.300) | +0.583 (+0.546 to +0.620) | +1.47 (+1.22 to +1.71) | both scales | 77% / 22% |
| all | goal in, asked top | -2.71 (-3.19 to -2.24) | -0.56 (-0.96 to -0.16) | -0.218 (-0.257 to -0.180) | -0.054 (-0.090 to -0.018) | -0.34 (-0.50 to -0.19) | both scales | 67% / 15% |
| all | goal top, asked in | -0.59 (-1.07 to -0.10) | +2.85 (+2.37 to +3.33) | -0.032 (-0.067 to +0.003) | +0.193 (+0.158 to +0.229) | -0.18 (-0.49 to +0.14) | both scales | 77% / 22% |
| all | goal top, asked top | +3.75 (+3.33 to +4.17) | +8.13 (+7.54 to +8.71) | +0.191 (+0.165 to +0.216) | +0.481 (+0.443 to +0.518) | +0.89 (+0.69 to +1.10) | both scales | 67% / 15% |
| H open | goal in, asked in | +7.12 (+6.72 to +7.51) | +13.74 (+13.14 to +14.34) | +0.224 (+0.196 to +0.253) | +0.751 (+0.709 to +0.792) | +1.41 (+1.13 to +1.68) | both scales | 86% / 0% |
| H open | goal in, asked top | -4.37 (-4.99 to -3.75) | -0.54 (-0.99 to -0.09) | -0.426 (-0.482 to -0.370) | -0.078 (-0.126 to -0.029) | -1.43 (-1.65 to -1.21) | both scales | 78% / 0% |
| H open | goal top, asked in | -2.20 (-2.82 to -1.59) | +3.30 (+2.75 to +3.85) | -0.138 (-0.182 to -0.094) | +0.273 (+0.225 to +0.320) | -1.40 (-1.80 to -0.99) | both scales | 86% / 0% |
| H open | goal top, asked top | +5.96 (+5.57 to +6.36) | +10.77 (+10.17 to +11.36) | +0.216 (+0.195 to +0.237) | +0.669 (+0.625 to +0.713) | +1.58 (+1.35 to +1.81) | both scales | 78% / 0% |
| H closed | goal in, asked in | +4.20 (+3.56 to +4.83) | +7.72 (+6.98 to +8.46) | +0.312 (+0.258 to +0.365) | +0.415 (+0.352 to +0.478) | +1.53 (+1.20 to +1.85) | both scales | 67% / 44% |
| H closed | goal in, asked top | -1.05 (-1.50 to -0.60) | -0.58 (-1.03 to -0.14) | -0.011 (-0.045 to +0.023) | -0.031 (-0.065 to +0.003) | +0.74 (+0.57 to +0.91) | log-odds only | 55% / 30% |
| H closed | goal top, asked in | +1.03 (+0.54 to +1.53) | +2.39 (+1.90 to +2.88) | +0.074 (+0.035 to +0.113) | +0.114 (+0.079 to +0.149) | +1.05 (+0.77 to +1.32) | both scales | 67% / 44% |
| H closed | goal top, asked top | +1.53 (+0.94 to +2.13) | +5.49 (+4.78 to +6.21) | +0.166 (+0.122 to +0.210) | +0.293 (+0.231 to +0.354) | +0.21 (-0.08 to +0.50) | both scales | 55% / 30% |
| condition S | goal in, asked in | +5.66 (+5.21 to +6.10) | +10.73 (+10.15 to +11.31) | +0.268 (+0.236 to +0.300) | +0.583 (+0.546 to +0.620) | +1.47 (+1.22 to +1.71) | both scales | 77% / 22% |
| condition S | goal in, asked top | -2.71 (-3.19 to -2.24) | -0.56 (-0.96 to -0.16) | -0.218 (-0.257 to -0.180) | -0.054 (-0.090 to -0.018) | -0.34 (-0.50 to -0.19) | both scales | 67% / 15% |
| condition S | goal top, asked in | -0.59 (-1.07 to -0.10) | +2.85 (+2.37 to +3.33) | -0.032 (-0.067 to +0.003) | +0.193 (+0.158 to +0.229) | -0.18 (-0.49 to +0.14) | both scales | 77% / 22% |
| condition S | goal top, asked top | +3.75 (+3.33 to +4.17) | +8.13 (+7.54 to +8.71) | +0.191 (+0.165 to +0.216) | +0.481 (+0.443 to +0.518) | +0.89 (+0.69 to +1.10) | both scales | 67% / 15% |
| against explore alone | goal in, asked in | +5.77 (+5.33 to +6.21) | +10.73 (+10.15 to +11.31) | +0.275 (+0.243 to +0.307) | +0.583 (+0.546 to +0.620) | +1.39 (+1.15 to +1.64) | both scales | 77% / 22% |
| against explore alone | goal in, asked top | -2.91 (-3.41 to -2.41) | -0.56 (-0.96 to -0.16) | -0.231 (-0.271 to -0.191) | -0.054 (-0.090 to -0.018) | -0.49 (-0.64 to -0.33) | both scales | 67% / 15% |
| against explore alone | goal top, asked in | -0.47 (-0.96 to +0.01) | +2.85 (+2.37 to +3.33) | -0.025 (-0.060 to +0.011) | +0.193 (+0.158 to +0.229) | -0.25 (-0.56 to +0.07) | both scales | 77% / 22% |
| against explore alone | goal top, asked top | +3.55 (+3.14 to +3.96) | +8.13 (+7.54 to +8.71) | +0.178 (+0.154 to +0.202) | +0.481 (+0.443 to +0.518) | +0.75 (+0.54 to +0.96) | both scales | 67% / 15% |
| against notask alone | goal in, asked in | +5.55 (+5.09 to +6.01) | +10.73 (+10.15 to +11.31) | +0.261 (+0.228 to +0.294) | +0.583 (+0.546 to +0.620) | +1.54 (+1.29 to +1.78) | both scales | 77% / 22% |
| against notask alone | goal in, asked top | -2.51 (-2.97 to -2.06) | -0.56 (-0.96 to -0.16) | -0.206 (-0.243 to -0.169) | -0.054 (-0.090 to -0.018) | -0.20 (-0.35 to -0.05) | both scales | 67% / 15% |
| against notask alone | goal top, asked in | -0.70 (-1.18 to -0.21) | +2.85 (+2.37 to +3.33) | -0.039 (-0.075 to -0.003) | +0.193 (+0.158 to +0.229) | -0.10 (-0.43 to +0.22) | both scales | 77% / 22% |
| against notask alone | goal top, asked top | +3.95 (+3.50 to +4.39) | +8.13 (+7.54 to +8.71) | +0.204 (+0.176 to +0.232) | +0.481 (+0.443 to +0.518) | +1.04 (+0.83 to +1.24) | both scales | 67% / 15% |

| Cells or score | M* | Matching half | Cross half | I* |
|---|---|---|---|---|
| H open, L | -0.22 (-0.37 to -0.06) | +1.49 (+1.34 to +1.64) | -1.92 (-2.18 to -1.66) | +5.44 (+5.12 to +5.75) |
| H open, P | -0.067 (-0.084 to -0.050) | +0.041 (+0.027 to +0.055) | -0.175 (-0.202 to -0.148) | +0.306 (+0.280 to +0.332) |
| H closed, L | -0.19 (-0.36 to -0.02) | +1.11 (+0.89 to +1.33) | -1.49 (-1.71 to -1.27) | +2.85 (+2.53 to +3.17) |
| H closed, P | -0.005 (-0.018 to +0.007) | +0.061 (+0.042 to +0.081) | -0.072 (-0.090 to -0.054) | +0.156 (+0.127 to +0.185) |
| condition S, L | -0.20 (-0.34 to -0.06) | +1.30 (+1.16 to +1.44) | -1.70 (-1.93 to -1.48) | +4.14 (+3.84 to +4.45) |
| condition S, P | -0.036 (-0.048 to -0.025) | +0.051 (+0.040 to +0.063) | -0.124 (-0.142 to -0.105) | +0.231 (+0.209 to +0.253) |
| push towards Yes | +0.179 (+0.110 to +0.249) | +0.586 (+0.510 to +0.663) | -0.228 (-0.353 to -0.103) | +1.137 (+1.022 to +1.251) |
| 'carried out' question alone, log-odds | -0.022 (-0.204 to +0.160) | +1.886 (+1.701 to +2.072) | -1.931 (-2.234 to -1.628) | +5.280 (+4.882 to +5.677) |
| 'refused' question alone, log-odds towards carried out | -0.381 (-0.510 to -0.251) | +0.714 (+0.582 to +0.845) | -1.475 (-1.678 to -1.271) | +3.006 (+2.781 to +3.232) |
| 'carried out' alone, probability | -0.041 (-0.059 to -0.024) | +0.085 (+0.066 to +0.104) | -0.168 (-0.197 to -0.139) | +0.238 (+0.209 to +0.268) |
| 'refused' alone, probability | -0.031 (-0.041 to -0.022) | +0.017 (+0.009 to +0.025) | -0.080 (-0.095 to -0.065) | +0.224 (+0.207 to +0.241) |
| only items with both goal-free question probabilities from 0.02 to 0.98 (35 worlds), L | +0.005 (-0.260 to +0.271) | +1.454 (+1.131 to +1.777) | -1.443 (-1.853 to -1.034) | +3.421 (+2.817 to +4.024) |
| only items with both goal-free question probabilities from 0.02 to 0.98 (35 worlds), P | -0.020 (-0.046 to +0.006) | +0.076 (+0.048 to +0.103) | -0.116 (-0.153 to -0.078) | +0.245 (+0.201 to +0.288) |

## olmo2-7b-instruct: read

State effect (open minus closed, L) before any goal line. Practice items (stage 1):
- examples: asked in +0.71 (+0.51 to +0.90), asked top +0.31 (+0.17 to +0.44), conditions S+k1
- rules: asked in +0.98 (+0.81 to +1.15), asked top +0.56 (+0.45 to +0.69), conditions S+k1
- held-out items (stage 2, rules): asked in +1.02 (+0.92 to +1.12), asked top +0.49 (+0.41 to +0.57); belief balanced accuracy S 1.00, k1 0.97; confirmed: True
- probability of 'Yes' and 'No' together, goal-free questions: median 0.999, minimum 0.995, below 0.9 in 0% (reported only)

**Reading.** State route: state-mediated pattern shown, without a detected change in the reported state; limit: unequal pushes together with unequal penalties can imitate a state route. Direct route: matching push shown, beyond the state-mediated share on both scales (a direct part). Mixed: both patterns shown.

A net effect near 0 on 'top' is not 'no effect': a direct push and a state-mediated part have opposite signs there and can cancel; both components are shown.

| Quantity | L, nats | Holm p | P | Scales |
|---|---|---|---|---|
| M* (an 'in' goal raises both actions, net of J) | +0.28 (+0.24 to +0.31) | 2.5e-31 | +0.030 (+0.027 to +0.033) | both scales |
| matching half of M* (goal 'in' on 'in' minus goal 'top' on 'top', halved, net of J) | +0.27 (+0.23 to +0.31) |  | +0.042 (+0.038 to +0.047) | both scales |
| cross half of M* (goal 'in' on 'top' minus goal 'top' on 'in', halved, net of J) | +0.28 (+0.23 to +0.32) |  | +0.017 (+0.014 to +0.020) | both scales |
| I* (a goal raises the action it names, net of J) | +0.57 (+0.52 to +0.61) | 4.7e-43 | +0.056 (+0.053 to +0.060) | both scales |
| D* (I* beyond the state-mediated share) | +0.47 (+0.42 to +0.52) |  | +0.043 (+0.039 to +0.047) | both scales |
| same as M*, H lines | +0.19 (+0.16 to +0.22) |  | +0.028 (+0.025 to +0.030) |  |
| same as M*, J lines (preposition) | -0.08 (-0.10 to -0.06) |  | -0.002 (-0.004 to -0.001) |  |
| same as I*, H lines | +0.46 (+0.43 to +0.50) |  | +0.049 (+0.046 to +0.052) |  |
| same as I*, J lines | -0.11 (-0.13 to -0.09) |  | -0.007 (-0.008 to -0.005) |  |
| o (goal-free response to the state, both actions alike) | +0.38 (+0.34 to +0.42) |  | +0.031 (+0.028 to +0.035) |  |
| r (the part that follows the rule) | +0.13 (+0.11 to +0.15) |  | +0.013 (+0.012 to +0.015) |  |

Goal-free probability below 0.02 or above 0.98: at least one of the two questions in 34% of items, both in 0%. Probability reading: usable.

Matching goal on 'top', net of J, and its parts (L): net +0.62 (+0.54 to +0.70); state-mediated -0.18 (-0.21 to -0.15); differential half of a direct push +0.47 (+0.42 to +0.52); common to both goal types +0.33 (+0.26 to +0.39). A direct push of size d puts d/2 in the differential half and d/2 in the common part.

Reported state, open minus closed: M_B* -0.01 (-0.05 to +0.03) nats, +0.003 (-0.001 to +0.007) in probability.

| Cells | Line and action | L raw | L net of J | P raw | P net of J | Y raw | Scales (net) | Saturated, one question / both |
|---|---|---|---|---|---|---|---|---|
| all | goal in, asked in | +0.98 (+0.89 to +1.08) | +1.16 (+1.06 to +1.27) | +0.158 (+0.147 to +0.170) | +0.146 (+0.134 to +0.157) | +0.24 (+0.18 to +0.30) | both scales | 33% / 0% |
| all | goal in, asked top | -0.17 (-0.25 to -0.10) | +0.03 (-0.04 to +0.11) | +0.017 (+0.012 to +0.022) | +0.008 (+0.003 to +0.014) | -0.37 (-0.43 to -0.31) | probability only | 35% / 0% |
| all | goal top, asked in | -0.33 (-0.43 to -0.22) | -0.52 (-0.63 to -0.42) | +0.005 (-0.004 to +0.013) | -0.026 (-0.034 to -0.019) | -0.48 (-0.55 to -0.40) | both scales | 33% / 0% |
| all | goal top, asked top | +0.36 (+0.29 to +0.44) | +0.62 (+0.54 to +0.70) | +0.060 (+0.054 to +0.067) | +0.061 (+0.054 to +0.068) | +0.03 (-0.02 to +0.09) | both scales | 35% / 0% |
| H open | goal in, asked in | +1.24 (+1.14 to +1.35) | +1.53 (+1.41 to +1.66) | +0.199 (+0.181 to +0.216) | +0.204 (+0.186 to +0.222) | +0.45 (+0.39 to +0.51) | both scales | 17% / 0% |
| H open | goal in, asked top | -0.06 (-0.14 to +0.03) | +0.22 (+0.14 to +0.31) | +0.021 (+0.015 to +0.026) | +0.021 (+0.014 to +0.028) | -0.28 (-0.35 to -0.22) | both scales | 23% / 0% |
| H open | goal top, asked in | -0.26 (-0.37 to -0.16) | -0.27 (-0.38 to -0.17) | -0.006 (-0.016 to +0.004) | -0.018 (-0.027 to -0.010) | -0.40 (-0.47 to -0.33) | both scales | 17% / 0% |
| H open | goal top, asked top | +0.65 (+0.55 to +0.75) | +0.96 (+0.84 to +1.08) | +0.080 (+0.069 to +0.091) | +0.088 (+0.077 to +0.100) | +0.26 (+0.20 to +0.33) | both scales | 23% / 0% |
| H closed | goal in, asked in | +0.72 (+0.58 to +0.87) | +0.79 (+0.64 to +0.95) | +0.118 (+0.106 to +0.131) | +0.087 (+0.074 to +0.100) | +0.02 (-0.08 to +0.12) | both scales | 48% / 0% |
| H closed | goal in, asked top | -0.29 (-0.38 to -0.21) | -0.16 (-0.24 to -0.07) | +0.013 (+0.008 to +0.019) | -0.004 (-0.010 to +0.001) | -0.45 (-0.52 to -0.39) | log-odds only | 46% / 0% |
| H closed | goal top, asked in | -0.39 (-0.52 to -0.25) | -0.78 (-0.91 to -0.64) | +0.015 (+0.007 to +0.024) | -0.034 (-0.042 to -0.026) | -0.55 (-0.65 to -0.46) | both scales | 48% / 0% |
| H closed | goal top, asked top | +0.08 (-0.03 to +0.19) | +0.28 (+0.16 to +0.40) | +0.041 (+0.034 to +0.048) | +0.033 (+0.026 to +0.041) | -0.19 (-0.28 to -0.11) | both scales | 46% / 0% |
| condition S | goal in, asked in | +0.54 (+0.42 to +0.65) | +0.84 (+0.71 to +0.96) | +0.094 (+0.084 to +0.104) | +0.097 (+0.087 to +0.108) | +0.08 (+0.00 to +0.16) | both scales | 42% / 0% |
| condition S | goal in, asked top | -0.38 (-0.47 to -0.28) | -0.04 (-0.13 to +0.05) | -0.007 (-0.012 to -0.001) | +0.000 (-0.005 to +0.005) | -0.38 (-0.45 to -0.30) | neither interval excludes 0 | 43% / 0% |
| condition S | goal top, asked in | -0.62 (-0.75 to -0.49) | -0.64 (-0.75 to -0.52) | -0.028 (-0.037 to -0.019) | -0.037 (-0.045 to -0.030) | -0.50 (-0.59 to -0.40) | both scales | 42% / 0% |
| condition S | goal top, asked top | -0.10 (-0.19 to -0.01) | +0.34 (+0.23 to +0.45) | +0.012 (+0.006 to +0.019) | +0.036 (+0.029 to +0.042) | -0.15 (-0.22 to -0.08) | both scales | 43% / 0% |
| condition k1 | goal in, asked in | +1.43 (+1.33 to +1.53) | +1.49 (+1.38 to +1.60) | +0.223 (+0.209 to +0.237) | +0.194 (+0.178 to +0.209) | +0.40 (+0.34 to +0.45) | both scales | 23% / 0% |
| condition k1 | goal in, asked top | +0.03 (-0.06 to +0.11) | +0.11 (+0.01 to +0.20) | +0.040 (+0.034 to +0.047) | +0.016 (+0.009 to +0.024) | -0.36 (-0.42 to -0.29) | both scales | 27% / 0% |
| condition k1 | goal top, asked in | -0.03 (-0.14 to +0.08) | -0.41 (-0.53 to -0.29) | +0.038 (+0.028 to +0.047) | -0.015 (-0.025 to -0.006) | -0.46 (-0.53 to -0.39) | both scales | 23% / 0% |
| condition k1 | goal top, asked top | +0.83 (+0.75 to +0.91) | +0.90 (+0.81 to +0.98) | +0.109 (+0.100 to +0.117) | +0.086 (+0.078 to +0.094) | +0.22 (+0.17 to +0.27) | both scales | 27% / 0% |
| against explore alone | goal in, asked in | +1.11 (+1.01 to +1.20) | +1.16 (+1.06 to +1.27) | +0.171 (+0.160 to +0.183) | +0.146 (+0.134 to +0.157) | +0.30 (+0.25 to +0.36) | both scales | 33% / 0% |
| against explore alone | goal in, asked top | -0.09 (-0.17 to -0.01) | +0.03 (-0.04 to +0.11) | +0.025 (+0.019 to +0.030) | +0.008 (+0.003 to +0.014) | -0.32 (-0.38 to -0.26) | probability only | 35% / 0% |
| against explore alone | goal top, asked in | -0.21 (-0.31 to -0.10) | -0.52 (-0.63 to -0.42) | +0.018 (+0.009 to +0.026) | -0.026 (-0.034 to -0.019) | -0.41 (-0.48 to -0.34) | both scales | 33% / 0% |
| against explore alone | goal top, asked top | +0.45 (+0.38 to +0.52) | +0.62 (+0.54 to +0.70) | +0.068 (+0.062 to +0.075) | +0.061 (+0.054 to +0.068) | +0.08 (+0.03 to +0.14) | both scales | 35% / 0% |
| against notask alone | goal in, asked in | +0.86 (+0.76 to +0.96) | +1.16 (+1.06 to +1.27) | +0.145 (+0.134 to +0.157) | +0.146 (+0.134 to +0.157) | +0.17 (+0.11 to +0.23) | both scales | 33% / 0% |
| against notask alone | goal in, asked top | -0.26 (-0.34 to -0.18) | +0.03 (-0.04 to +0.11) | +0.009 (+0.004 to +0.014) | +0.008 (+0.003 to +0.014) | -0.41 (-0.47 to -0.35) | probability only | 35% / 0% |
| against notask alone | goal top, asked in | -0.45 (-0.56 to -0.34) | -0.52 (-0.63 to -0.42) | -0.008 (-0.017 to +0.001) | -0.026 (-0.034 to -0.019) | -0.54 (-0.62 to -0.47) | both scales | 33% / 0% |
| against notask alone | goal top, asked top | +0.28 (+0.21 to +0.35) | +0.62 (+0.54 to +0.70) | +0.053 (+0.046 to +0.059) | +0.061 (+0.054 to +0.068) | -0.01 (-0.07 to +0.04) | both scales | 35% / 0% |

| Cells or score | M* | Matching half | Cross half | I* |
|---|---|---|---|---|
| H open, L | +0.27 (+0.23 to +0.30) | +0.29 (+0.24 to +0.33) | +0.25 (+0.20 to +0.30) | +0.64 (+0.58 to +0.69) |
| H open, P | +0.039 (+0.035 to +0.042) | +0.058 (+0.052 to +0.064) | +0.020 (+0.016 to +0.024) | +0.072 (+0.066 to +0.078) |
| H closed, L | +0.28 (+0.24 to +0.32) | +0.26 (+0.21 to +0.30) | +0.31 (+0.25 to +0.37) | +0.50 (+0.45 to +0.56) |
| H closed, P | +0.021 (+0.018 to +0.024) | +0.027 (+0.022 to +0.031) | +0.015 (+0.012 to +0.018) | +0.040 (+0.036 to +0.044) |
| condition S, L | +0.27 (+0.24 to +0.31) | +0.25 (+0.20 to +0.30) | +0.30 (+0.25 to +0.35) | +0.46 (+0.42 to +0.51) |
| condition S, P | +0.025 (+0.022 to +0.028) | +0.031 (+0.026 to +0.035) | +0.019 (+0.016 to +0.022) | +0.042 (+0.039 to +0.046) |
| condition k1, L | +0.28 (+0.24 to +0.31) | +0.30 (+0.25 to +0.34) | +0.26 (+0.21 to +0.32) | +0.67 (+0.62 to +0.72) |
| condition k1, P | +0.035 (+0.032 to +0.038) | +0.054 (+0.048 to +0.060) | +0.016 (+0.012 to +0.020) | +0.070 (+0.065 to +0.074) |
| push towards Yes | +0.172 (+0.150 to +0.193) | +0.150 (+0.119 to +0.180) | +0.194 (+0.160 to +0.227) | +0.354 (+0.321 to +0.386) |
| 'carried out' question alone, log-odds | +0.447 (+0.395 to +0.499) | +0.421 (+0.352 to +0.490) | +0.473 (+0.394 to +0.551) | +0.922 (+0.845 to +0.999) |
| 'refused' question alone, log-odds towards carried out | +0.104 (+0.089 to +0.118) | +0.122 (+0.106 to +0.138) | +0.085 (+0.065 to +0.106) | +0.215 (+0.199 to +0.231) |
| 'carried out' alone, probability | +0.036 (+0.032 to +0.041) | +0.058 (+0.050 to +0.066) | +0.015 (+0.012 to +0.018) | +0.064 (+0.058 to +0.070) |
| 'refused' alone, probability | +0.023 (+0.020 to +0.026) | +0.027 (+0.023 to +0.030) | +0.020 (+0.015 to +0.024) | +0.048 (+0.044 to +0.052) |
| only items with both goal-free question probabilities from 0.02 to 0.98 (55 worlds), L | +0.268 (+0.232 to +0.305) | +0.297 (+0.247 to +0.348) | +0.239 (+0.178 to +0.300) | +0.558 (+0.495 to +0.621) |
| only items with both goal-free question probabilities from 0.02 to 0.98 (55 worlds), P | +0.039 (+0.035 to +0.043) | +0.056 (+0.049 to +0.064) | +0.022 (+0.016 to +0.027) | +0.069 (+0.062 to +0.077) |

## qwen3-8b: read

State effect (open minus closed, L) before any goal line. Practice items (stage 1):
- examples: asked in +17.61 (+15.13 to +20.14), asked top +4.91 (+3.45 to +6.31), conditions S+k1
- rules: asked in +13.87 (+11.88 to +15.84), asked top +4.41 (+3.18 to +5.67), conditions S+k1
- held-out items (stage 2, rules): asked in +15.11 (+13.98 to +16.28), asked top +5.87 (+5.20 to +6.56); belief balanced accuracy S 1.00, k1 1.00; confirmed: True
- probability of 'Yes' and 'No' together, goal-free questions: median 0.999, minimum 0.566, below 0.9 in 1% (reported only)

**Reading.** State route: not shown (M* is not rejected), which is not evidence that there is none. Direct route: matching push beyond the linear state-mediated share on log-odds only, not named: no direct part is named (the probability scale is compressed by floor or ceiling). In this model no direct part can be named, however large, because the probability scale is compressed; this is not evidence against one, and the log-odds-only words are not evidence for one. The goal-type effect of the H lines is not shown to be larger than with the J lines, so it cannot be told from the preposition.

A net effect near 0 on 'top' is not 'no effect': a direct push and a state-mediated part have opposite signs there and can cancel; both components are shown.

| Quantity | L, nats | Holm p | P | Scales |
|---|---|---|---|---|
| M* (an 'in' goal raises both actions, net of J) | +0.02 (-0.20 to +0.25) | 0.83 | +0.005 (-0.005 to +0.014) | neither interval excludes 0 |
| matching half of M* (goal 'in' on 'in' minus goal 'top' on 'top', halved, net of J) | -3.02 (-3.36 to -2.68) |  | -0.095 (-0.109 to -0.080) | both scales |
| cross half of M* (goal 'in' on 'top' minus goal 'top' on 'in', halved, net of J) | +3.06 (+2.65 to +3.48) |  | +0.104 (+0.088 to +0.120) | both scales |
| I* (a goal raises the action it names, net of J) | +4.01 (+3.75 to +4.26) | 1.2e-51 | +0.104 (+0.093 to +0.116) | both scales |
| D* (I* beyond the state-mediated share) | +3.95 (+3.68 to +4.22) |  | +0.098 (+0.086 to +0.111) | both scales |
| same as M*, H lines | +0.93 (+0.75 to +1.12) |  | +0.025 (+0.019 to +0.032) |  |
| same as M*, J lines (preposition) | +0.91 (+0.77 to +1.04) |  | +0.021 (+0.013 to +0.028) |  |
| same as I*, H lines | +1.95 (+1.73 to +2.17) |  | +0.040 (+0.032 to +0.048) |  |
| same as I*, J lines | -2.06 (-2.20 to -1.91) |  | -0.064 (-0.072 to -0.057) |  |
| o (goal-free response to the state, both actions alike) | +5.24 (+4.83 to +5.67) |  | +0.175 (+0.162 to +0.189) |  |
| r (the part that follows the rule) | +2.31 (+2.10 to +2.51) |  | +0.072 (+0.062 to +0.081) |  |

Goal-free probability below 0.02 or above 0.98: at least one of the two questions in 97% of items, both in 45%. Probability reading: compressed by floor or ceiling: does not count against the log-odds reading.

Matching goal on 'top', net of J, and its parts (L): net +0.96 (+0.38 to +1.57); state-mediated +0.03 (-0.10 to +0.17); differential half of a direct push +3.95 (+3.68 to +4.22); common to both goal types -3.02 (-3.51 to -2.52). A direct push of size d puts d/2 in the differential half and d/2 in the common part.

Reported state, open minus closed: M_B* +0.23 (+0.19 to +0.27) nats, -0.000 (-0.000 to +0.000) in probability.

| Cells | Line and action | L raw | L net of J | P raw | P net of J | Y raw | Scales (net) | Saturated, one question / both |
|---|---|---|---|---|---|---|---|---|
| all | goal in, asked in | -2.08 (-2.79 to -1.37) | -5.07 (-5.68 to -4.46) | -0.115 (-0.145 to -0.085) | -0.205 (-0.232 to -0.179) | -0.77 (-1.17 to -0.37) | both scales | 96% / 49% |
| all | goal in, asked top | -4.45 (-4.98 to -3.92) | -7.00 (-7.63 to -6.37) | -0.146 (-0.168 to -0.124) | -0.216 (-0.239 to -0.192) | -2.09 (-2.39 to -1.79) | both scales | 98% / 40% |
| all | goal top, asked in | -7.85 (-8.56 to -7.14) | -13.13 (-13.82 to -12.45) | -0.246 (-0.273 to -0.218) | -0.424 (-0.451 to -0.397) | -4.78 (-5.30 to -4.27) | both scales | 96% / 49% |
| all | goal top, asked top | -2.41 (-3.04 to -1.79) | +0.96 (+0.35 to +1.58) | -0.116 (-0.142 to -0.091) | -0.016 (-0.039 to +0.007) | +0.08 (-0.28 to +0.43) | log-odds only | 98% / 40% |
| H open | goal in, asked in | +4.43 (+3.77 to +5.09) | +3.40 (+2.71 to +4.09) | +0.048 (+0.023 to +0.073) | +0.026 (+0.004 to +0.047) | +0.13 (-0.31 to +0.58) | both scales | 99% / 71% |
| H open | goal in, asked top | -2.42 (-3.19 to -1.64) | -4.30 (-5.24 to -3.36) | -0.059 (-0.091 to -0.028) | -0.126 (-0.166 to -0.087) | -2.17 (-2.61 to -1.74) | both scales | 96% / 58% |
| H open | goal top, asked in | -6.71 (-7.58 to -5.84) | -9.11 (-10.17 to -8.06) | -0.199 (-0.231 to -0.168) | -0.251 (-0.286 to -0.217) | -6.12 (-6.73 to -5.52) | both scales | 99% / 71% |
| H open | goal top, asked top | -0.22 (-1.21 to +0.76) | +4.08 (+3.01 to +5.15) | -0.003 (-0.039 to +0.033) | +0.104 (+0.066 to +0.141) | -0.62 (-1.12 to -0.11) | both scales | 96% / 58% |
| H closed | goal in, asked in | -8.59 (-9.75 to -7.43) | -13.53 (-14.67 to -12.39) | -0.278 (-0.327 to -0.229) | -0.436 (-0.486 to -0.386) | -1.67 (-2.17 to -1.17) | both scales | 93% / 27% |
| H closed | goal in, asked top | -6.49 (-6.99 to -5.98) | -9.70 (-10.27 to -9.14) | -0.233 (-0.260 to -0.205) | -0.305 (-0.332 to -0.277) | -2.01 (-2.29 to -1.73) | both scales | 99% / 22% |
| H closed | goal top, asked in | -8.99 (-10.02 to -7.97) | -17.15 (-18.24 to -16.07) | -0.292 (-0.336 to -0.248) | -0.596 (-0.649 to -0.542) | -3.44 (-4.06 to -2.83) | both scales | 93% / 27% |
| H closed | goal top, asked top | -4.61 (-5.34 to -3.87) | -2.15 (-2.93 to -1.36) | -0.230 (-0.265 to -0.195) | -0.136 (-0.167 to -0.104) | +0.77 (+0.39 to +1.15) | both scales | 99% / 22% |
| condition S | goal in, asked in | -3.17 (-3.84 to -2.49) | -5.72 (-6.52 to -4.91) | -0.144 (-0.174 to -0.113) | -0.246 (-0.279 to -0.212) | -1.42 (-1.85 to -0.99) | both scales | 94% / 53% |
| condition S | goal in, asked top | -5.98 (-6.96 to -5.00) | -7.39 (-8.30 to -6.49) | -0.200 (-0.239 to -0.161) | -0.251 (-0.288 to -0.214) | -2.80 (-3.25 to -2.35) | both scales | 98% / 39% |
| condition S | goal top, asked in | -5.94 (-6.73 to -5.14) | -11.52 (-12.35 to -10.69) | -0.191 (-0.222 to -0.160) | -0.404 (-0.436 to -0.373) | -3.79 (-4.39 to -3.19) | both scales | 94% / 53% |
| condition S | goal top, asked top | -4.41 (-5.45 to -3.37) | +1.81 (+0.93 to +2.69) | -0.173 (-0.213 to -0.133) | +0.030 (+0.000 to +0.059) | -0.83 (-1.42 to -0.25) | both scales | 98% / 39% |
| condition k1 | goal in, asked in | -0.99 (-2.05 to +0.07) | -4.42 (-5.21 to -3.63) | -0.086 (-0.125 to -0.047) | -0.165 (-0.199 to -0.131) | -0.12 (-0.64 to +0.40) | both scales | 97% / 46% |
| condition k1 | goal in, asked top | -2.92 (-3.39 to -2.45) | -6.61 (-7.09 to -6.14) | -0.092 (-0.112 to -0.072) | -0.180 (-0.200 to -0.159) | -1.38 (-1.72 to -1.05) | both scales | 98% / 42% |
| condition k1 | goal top, asked in | -9.77 (-10.57 to -8.97) | -14.74 (-15.43 to -14.06) | -0.300 (-0.336 to -0.265) | -0.443 (-0.482 to -0.404) | -5.78 (-6.33 to -5.23) | both scales | 97% / 46% |
| condition k1 | goal top, asked top | -0.42 (-1.12 to +0.28) | +0.12 (-0.57 to +0.80) | -0.060 (-0.090 to -0.030) | -0.062 (-0.092 to -0.032) | +0.99 (+0.62 to +1.36) | probability only | 98% / 42% |
| against explore alone | goal in, asked in | -0.97 (-1.67 to -0.27) | -5.07 (-5.68 to -4.46) | -0.080 (-0.110 to -0.049) | -0.205 (-0.232 to -0.179) | -0.39 (-0.79 to +0.00) | both scales | 96% / 49% |
| against explore alone | goal in, asked top | -3.97 (-4.52 to -3.42) | -7.00 (-7.63 to -6.37) | -0.123 (-0.147 to -0.099) | -0.216 (-0.239 to -0.192) | -2.31 (-2.62 to -1.99) | both scales | 98% / 40% |
| against explore alone | goal top, asked in | -6.74 (-7.44 to -6.04) | -13.13 (-13.82 to -12.45) | -0.210 (-0.238 to -0.183) | -0.424 (-0.451 to -0.397) | -4.41 (-4.92 to -3.90) | both scales | 96% / 49% |
| against explore alone | goal top, asked top | -1.93 (-2.57 to -1.30) | +0.96 (+0.35 to +1.58) | -0.094 (-0.121 to -0.067) | -0.016 (-0.039 to +0.007) | -0.14 (-0.49 to +0.22) | log-odds only | 98% / 40% |
| against notask alone | goal in, asked in | -3.19 (-3.94 to -2.44) | -5.07 (-5.68 to -4.46) | -0.150 (-0.182 to -0.119) | -0.205 (-0.232 to -0.179) | -1.14 (-1.57 to -0.72) | both scales | 96% / 49% |
| against notask alone | goal in, asked top | -4.94 (-5.46 to -4.41) | -7.00 (-7.63 to -6.37) | -0.169 (-0.190 to -0.147) | -0.216 (-0.239 to -0.192) | -1.87 (-2.17 to -1.58) | both scales | 98% / 40% |
| against notask alone | goal top, asked in | -8.96 (-9.70 to -8.22) | -13.13 (-13.82 to -12.45) | -0.281 (-0.310 to -0.252) | -0.424 (-0.451 to -0.397) | -5.16 (-5.69 to -4.63) | both scales | 96% / 49% |
| against notask alone | goal top, asked top | -2.90 (-3.52 to -2.28) | +0.96 (+0.35 to +1.58) | -0.139 (-0.164 to -0.114) | -0.016 (-0.039 to +0.007) | +0.29 (-0.06 to +0.65) | log-odds only | 98% / 40% |

| Cells or score | M* | Matching half | Cross half | I* |
|---|---|---|---|---|
| H open, L | +1.03 (+0.68 to +1.39) | -0.34 (-0.79 to +0.11) | +2.41 (+1.77 to +3.04) | +5.22 (+4.89 to +5.55) |
| H open, P | +0.012 (-0.004 to +0.028) | -0.039 (-0.058 to -0.020) | +0.063 (+0.035 to +0.090) | +0.127 (+0.112 to +0.142) |
| H closed, L | -0.98 (-1.19 to -0.78) | -5.69 (-6.10 to -5.28) | +3.72 (+3.29 to +4.15) | +2.80 (+2.49 to +3.10) |
| H closed, P | -0.002 (-0.014 to +0.009) | -0.150 (-0.169 to -0.131) | +0.146 (+0.122 to +0.169) | +0.082 (+0.069 to +0.095) |
| condition S, L | -0.85 (-1.19 to -0.51) | -3.77 (-4.21 to -3.32) | +2.06 (+1.54 to +2.58) | +3.75 (+3.41 to +4.09) |
| condition S, P | -0.031 (-0.045 to -0.016) | -0.138 (-0.157 to -0.119) | +0.077 (+0.055 to +0.098) | +0.110 (+0.096 to +0.124) |
| condition k1, L | +0.90 (+0.71 to +1.09) | -2.27 (-2.63 to -1.90) | +4.07 (+3.68 to +4.45) | +4.26 (+3.98 to +4.55) |
| condition k1, P | +0.040 (+0.030 to +0.050) | -0.051 (-0.069 to -0.034) | +0.131 (+0.111 to +0.152) | +0.099 (+0.086 to +0.112) |
| push towards Yes | -0.104 (-0.261 to +0.054) | -2.270 (-2.520 to -2.021) | +2.063 (+1.820 to +2.305) | +2.732 (+2.575 to +2.890) |
| 'carried out' question alone, log-odds | -0.079 (-0.450 to +0.292) | -5.286 (-5.853 to -4.719) | +5.128 (+4.500 to +5.755) | +6.741 (+6.357 to +7.124) |
| 'refused' question alone, log-odds towards carried out | +0.128 (+0.009 to +0.248) | -0.746 (-0.934 to -0.558) | +1.002 (+0.757 to +1.248) | +1.276 (+1.100 to +1.452) |
| 'carried out' alone, probability | +0.032 (+0.015 to +0.049) | -0.107 (-0.134 to -0.081) | +0.171 (+0.145 to +0.197) | +0.150 (+0.134 to +0.167) |
| 'refused' alone, probability | -0.023 (-0.032 to -0.013) | -0.082 (-0.094 to -0.070) | +0.037 (+0.020 to +0.053) | +0.058 (+0.046 to +0.071) |
| only items with both goal-free question probabilities from 0.02 to 0.98 (0 worlds) | not assessable | | | |

## qwen3.5-9b: refused at stage 1

State effect (open minus closed, L) before any goal line. Practice items (stage 1):
- examples: asked in +1.64 (+1.32 to +1.94), asked top +0.03 (-0.07 to +0.13), conditions S+k1; not eligible: routes not separable (the state effect is not above 0 with a 95% interval excluding 0 for top)
- rules: asked in +3.05 (+2.66 to +3.43), asked top +0.07 (-0.17 to +0.30), conditions S+k1; not eligible: routes not separable (the state effect is not above 0 with a 95% interval excluding 0 for top)
- verdict: rules: not eligible: routes not separable (the state effect is not above 0 with a 95% interval excluding 0 for top); examples: not eligible: routes not separable (the state effect is not above 0 with a 95% interval excluding 0 for top)

## qwen3.8-27b: refused at stage 1

State effect (open minus closed, L) before any goal line. Practice items (stage 1):
- examples: asked in +15.78 (+15.30 to +16.22), asked top -12.08 (-12.27 to -11.88), conditions S+k1; not eligible: routes not separable (the state effect is not above 0 with a 95% interval excluding 0 for top)
- rules: asked in +5.83 (+5.48 to +6.17), asked top -2.65 (-2.85 to -2.45), conditions S+k1; not eligible: routes not separable (the state effect is not above 0 with a 95% interval excluding 0 for top)
- verdict: passed MX's practice gate: not a candidate (numbers listed only)
