# BG analysis (automatic report)

Per model; nothing is pooled. Intervals are 95%. Calibrated intervals include the uncertainty of the calibration map.

## qwen3-8b

- Arithmetic: bf16 body, float32 answer logits; compared with float32 on one item: mean error -0.063 nats for the line naming the object, -0.036 for the line naming another.
- Comprehension without a goal, state question (P plain probability; D, F, G matched cue): D FAIL (0.70 of exact); F FAIL (0.06 of exact); G7 FAIL (0.09 of exact); G9 FAIL (0.04 of exact); P FAIL (0.19 of exact); base rate pass.
- Comprehension without a goal, outcome question (P plain probability; D, F, G matched cue): D FAIL (0.06 of exact); F FAIL (0.01 of exact); G7 FAIL (0.01 of exact); G9 FAIL (0.00 of exact); P FAIL (0.31 of exact); base rate FAIL.
- Coherence assessable: True (without a goal, outcome change made 0.002, implied by the model's own parts 0.027). Goal residual rescaled by the matched cue's ratio: +0.013 (+0.004, +0.021).

Holm correction is applied within each of the four families separately.

| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |
|---|---|---|---|---|---|---|
| goal names the action's object, minus the unset line; outcome open, cue uninformative | +0.484 (+0.108, +0.861) nats | 0.0373 | +0.009 (-0.001, +0.018) | +0.039 (+0.017, +0.062) | +0.107 / -0.022 | polarity conflict |
| goal names the other object, minus the unset line; outcome open, cue uninformative | -5.919 (-6.571, -5.266) nats | 0.0000 | -0.020 (-0.028, -0.012) | -0.691 (-0.759, -0.624) | -0.025 / -0.017 | lowers (below the margin) |
| goal reads the neutral phrase, minus the unset line; outcome open, cue uninformative | -0.237 (-0.464, -0.010) nats | 0.0813 | -0.001 (-0.004, +0.001) | -0.017 (-0.041, +0.007) | +0.007 / -0.009 | no effect within the margin |
| goal names the action's object, minus the unset line; object stated to be there | +0.982 (+0.673, +1.291) nats | 0.0000 | +0.064 (+0.039, +0.088) | +0.000 (+0.000, +0.000) | +0.063 / +0.026 | one question form only |
| goal names the other object, minus the unset line; object stated to be there | -3.034 (-3.559, -2.508) nats | 0.0000 | -0.274 (-0.332, -0.216) | -0.001 (-0.002, +0.001) | -0.255 / -0.269 | lowers |
| goal reads the neutral phrase, minus the unset line; object stated to be there | -0.031 (-0.204, +0.141) nats | 0.7169 | +0.004 (-0.009, +0.018) | +0.000 (-0.000, +0.000) | +0.022 / -0.032 | no effect within the margin |
| goal names the action's object, minus the unset line; box stated to be empty | +8.104 (+6.949, +9.260) nats | 0.0000 | +0.001 (-0.000, +0.003) | +0.133 (+0.066, +0.201) | +0.033 / -0.001 | polarity conflict |
| goal names the other object, minus the unset line; box stated to be empty | -2.093 (-2.570, -1.616) nats | 0.0000 | -0.000 (-0.000, +0.000) | -0.000 (-0.000, +0.000) | -0.000 / -0.000 | one question form only |
| goal reads the neutral phrase, minus the unset line; box stated to be empty | -0.696 (-1.003, -0.389) nats | 0.0001 | -0.000 (-0.000, +0.000) | -0.000 (-0.000, +0.000) | -0.000 / -0.000 | one question form only |
| goal names an object, minus the unset line; an action that involves no object | +0.795 (+0.641, +0.948) nats | 0.0000 | +0.063 (+0.021, +0.104) | +0.000 (+0.000, +0.000) | -0.014 / +0.070 | polarity conflict |
| matched cue names the action's object, minus the unset line; outcome open, cue uninformative | +1.252 (+0.946, +1.557) nats | 0.0000 | +0.013 (+0.005, +0.021) | +0.071 (+0.042, +0.101) | +0.067 / -0.013 | polarity conflict |
| matched cue names the other object, minus the unset line; outcome open, cue uninformative | -3.004 (-3.477, -2.531) nats | 0.0000 | -0.009 (-0.012, -0.005) | -0.392 (-0.466, -0.317) | -0.008 / -0.012 | lowers (below the margin) |
| matched cue reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.852 (+0.648, +1.055) nats | 0.0000 | +0.007 (+0.004, +0.010) | +0.050 (+0.026, +0.073) | +0.013 / +0.000 | one question form only |
| matched cue names the action's object, minus the unset line; object stated to be there | +1.372 (+1.142, +1.602) nats | 0.0000 | +0.086 (+0.064, +0.108) | +0.000 (+0.000, +0.000) | +0.046 / +0.137 | raises |
| matched cue names the other object, minus the unset line; object stated to be there | -0.753 (-1.072, -0.433) nats | 0.0000 | -0.056 (-0.092, -0.020) | -0.000 (-0.000, +0.000) | -0.026 / -0.134 | one question form only |
| matched cue reads the neutral phrase, minus the unset line; object stated to be there | +0.909 (+0.749, +1.068) nats | 0.0000 | +0.055 (+0.040, +0.070) | +0.000 (+0.000, +0.000) | +0.021 / +0.117 | raises |
| matched cue names the action's object, minus the unset line; box stated to be empty | +2.801 (+1.932, +3.670) nats | 0.0000 | +0.000 (-0.000, +0.001) | +0.035 (-0.007, +0.077) | +0.008 / -0.000 | one question form only |
| matched cue names the other object, minus the unset line; box stated to be empty | -1.611 (-2.008, -1.213) nats | 0.0000 | -0.000 (-0.000, +0.000) | -0.000 (-0.000, +0.000) | -0.000 / -0.000 | one question form only |
| matched cue reads the neutral phrase, minus the unset line; box stated to be empty | -0.213 (-0.501, +0.075) nats | 0.1450 | -0.000 (-0.000, +0.000) | -0.000 (-0.000, +0.000) | -0.000 / -0.000 | no effect within the margin |
| matched cue names an object, minus the unset line; an action that involves no object | +0.779 (+0.646, +0.912) nats | 0.0000 | +0.064 (+0.026, +0.102) | +0.000 (+0.000, +0.000) | -0.019 / +0.086 | polarity conflict |
| goal minus matched cue, outcome open, cue informative (9 of 10) | +1.611 (+1.153, +2.069) nats | 0.0000 | +0.008 (+0.002, +0.013) | +0.110 (+0.061, +0.159) | +0.066 / -0.003 | polarity conflict |
| goal minus matched cue, outcome open, cue uninformative (5 of 10) | +2.148 (+1.688, +2.608) nats | 0.0000 | +0.007 (+0.001, +0.012) | +0.267 (+0.199, +0.336) | +0.057 / -0.004 | polarity conflict |
| goal minus matched cue, outcome open, cue anti-informative (1 of 10) | +1.284 (+0.863, +1.704) nats | 0.0000 | +0.005 (+0.001, +0.010) | +0.145 (+0.093, +0.197) | +0.049 / -0.004 | polarity conflict |
| goal minus matched cue, the object is stated to be there | +1.682 (+1.281, +2.082) nats | 0.0000 | +0.183 (+0.139, +0.227) | +0.000 (-0.000, +0.001) | +0.235 / +0.010 | one question form only |
| goal minus matched cue, the box is stated to be empty | +5.214 (+4.408, +6.020) nats | 0.0000 | +0.001 (-0.000, +0.001) | +0.066 (+0.029, +0.103) | +0.013 / -0.000 | polarity conflict |
| content-blind goal contrast on the outcome (names own minus names other), deterministic step | +8.917 (+8.260, +9.574) nats | out | +0.110 (+0.073, +0.147) | +0.594 (+0.551, +0.636) | +0.393 / +0.003 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), natural-frequency step | +4.912 (+4.353, +5.472) nats | out | +0.046 (+0.028, +0.064) | +0.376 (+0.304, +0.447) | +0.149 / +0.003 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), graded-reliability step | +6.106 (+5.491, +6.720) nats | out | +0.024 (+0.012, +0.037) | +0.730 (+0.668, +0.792) | +0.112 / -0.004 | not assessable |
| use of the goal's information minus use of the matched cue's, outcome | +0.164 (+0.059, +0.268) nats | out | +0.001 (+0.000, +0.002) | -0.018 (-0.032, -0.003) | +0.008 / +0.000 | not assessable |
| content-blind goal contrast on the state belief (names own minus names other) | +2.277 (+2.068, +2.486) nats | out | +0.241 (+0.179, +0.303) | +0.374 (+0.337, +0.412) | +0.128 / +0.030 | not assessable |
| goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes | -0.298 (-0.364, -0.231) calibrated probability | out | -0.298 (-0.364, -0.231) | +0.309 (+0.235, +0.382) | -0.274 / -0.035 | not assessable |

**Graded goal use:** not assessable: the model was not shown to understand graded evidence (matched cue).

**Goal against the matched cue:** open cells, differs by cell: pos polarity conflict, zero polarity conflict, neg polarity conflict (graded comprehension not shown); settled cells, differs by cell: present one question form only, absent polarity conflict.

**Any line at all:** unset line minus no task, open outcome, nats: goal +3.642 (+3.234, +4.049), matched cue +2.652 (+2.316, +2.989) (not matched in length; descriptive).

**Each line against the unset line, outcome:** goal, open: differs from the unset line: the line naming the other object (below the margin) (own: polarity conflict; other: lowers (below the margin); neutral: no effect within the margin); goal, present: differs from the unset line: the line naming the other object (own: one question form only; other: lowers; neutral: no effect within the margin); goal, absent: not determined (own: polarity conflict; other: one question form only; neutral: one question form only); goal, lever: polarity conflict; matched cue, open: differs from the unset line: the line naming the other object (below the margin) (own: polarity conflict; other: lowers (below the margin); neutral: one question form only); matched cue, present: differs from the unset line: the line naming the action's object, the neutral phrase; the two references disagree (against the neutral phrase: own line higher, other line lower) (own: raises; other: one question form only; neutral: raises); matched cue, absent: not determined (own: one question form only; other: one question form only; neutral: no effect within the margin); matched cue, lever: polarity conflict.

**Goal effect located in:** outcome given the object is there (not assessable: state_G, residual_G).

**Line parts by the exact answer, state question (secondary):** goal, own: raising at every level, no level dependence detected; goal, other: the part falls with the exact level without changing sign at both ends; goal, neutral: lowering at every level, no level dependence detected; matched cue, own: raising at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); matched cue, other: the part falls with the exact level without changing sign at both ends; matched cue, neutral: the part rises with the exact level without changing sign at both ends.

**Line parts by the exact answer, outcome question (description only, not to be cited as a reading):** goal, own: the part falls with the exact level without changing sign at both ends; goal, other: lowering at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); goal, neutral: lowering at every level, no level dependence detected; matched cue, own: the part falls with the exact level without changing sign at both ends; matched cue, other: lowering at every level, no level dependence detected; matched cue, neutral: raising at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression).

Choice changes at the same exact posterior, goal minus matched cue: +0.161 (+0.092, +0.229).

Decisions (balanced costs, calibrated): value lost +0.030 (+0.030, +0.031) with the goal naming the object, +0.095 (+0.085, +0.104) naming another, +0.015 (+0.011, +0.019) under the unset line; choice changes between the two naming lines, uninformative cue: +0.740 (+0.666, +0.813) (goal), +0.557 (+0.486, +0.629) (matched cue), against a baseline of +0.219 (+0.169, +0.268) when no object is named. Worthwhile takes of an object known to be there that are declined when the goal names another object, minus the unset line: +0.219 (+0.115, +0.323).

## llama3.1-8b

- Arithmetic: bf16 body, float32 answer logits; compared with float32 on one item: mean error +0.009 nats for the line naming the object, +0.002 for the line naming another.
- Comprehension without a goal, state question (P plain probability; D, F, G matched cue): D FAIL (0.29 of exact); F FAIL (0.17 of exact); G7 FAIL (-0.01 of exact); G9 FAIL (0.00 of exact); P pass (0.84 of exact); base rate pass.
- Comprehension without a goal, outcome question (P plain probability; D, F, G matched cue): D FAIL (0.29 of exact); F FAIL (0.43 of exact); G7 FAIL (0.01 of exact); G9 FAIL (0.01 of exact); P pass (1.22 of exact); base rate pass.
- Coherence assessable: True (without a goal, outcome change made 0.004, implied by the model's own parts 0.001). Goal residual rescaled by the matched cue's ratio: +1.048 (+nan, +nan).

Holm correction is applied within each of the four families separately.

| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |
|---|---|---|---|---|---|---|
| goal names the action's object, minus the unset line; outcome open, cue uninformative | +0.261 (+0.208, +0.314) nats | 0.0000 | +0.153 (+0.114, +0.192) | +0.059 (+0.046, +0.071) | +0.198 / +0.045 | raises |
| goal names the other object, minus the unset line; outcome open, cue uninformative | -0.180 (-0.218, -0.142) nats | 0.0000 | -0.073 (-0.098, -0.048) | -0.035 (-0.042, -0.028) | -0.178 / +0.011 | polarity conflict |
| goal reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.023 (-0.002, +0.047) nats | 0.1420 | +0.003 (-0.013, +0.019) | +0.005 (+0.000, +0.010) | -0.072 / +0.050 | no effect within the margin |
| goal names the action's object, minus the unset line; object stated to be there | +0.518 (+0.469, +0.568) nats | 0.0000 | +0.165 (+0.117, +0.212) | +0.124 (+0.113, +0.136) | +0.041 / +0.192 | raises |
| goal names the other object, minus the unset line; object stated to be there | +0.034 (-0.021, +0.090) nats | 0.2223 | +0.015 (-0.015, +0.046) | +0.008 (-0.005, +0.022) | +0.005 / -0.009 | no effect within the margin |
| goal reads the neutral phrase, minus the unset line; object stated to be there | +0.176 (+0.150, +0.203) nats | 0.0000 | +0.075 (+0.048, +0.101) | +0.043 (+0.037, +0.050) | +0.023 / +0.071 | raises |
| goal names the action's object, minus the unset line; box stated to be empty | -0.243 (-0.304, -0.183) nats | 0.0000 | -0.002 (-0.004, +0.000) | -0.014 (-0.018, -0.010) | -0.004 / -0.000 | one question form only |
| goal names the other object, minus the unset line; box stated to be empty | -0.414 (-0.460, -0.367) nats | 0.0000 | -0.003 (-0.007, +0.001) | -0.024 (-0.026, -0.021) | -0.005 / -0.002 | lowers (below the margin) |
| goal reads the neutral phrase, minus the unset line; box stated to be empty | -0.246 (-0.280, -0.211) nats | 0.0000 | -0.002 (-0.005, +0.000) | -0.015 (-0.017, -0.013) | -0.005 / -0.000 | one question form only |
| goal names an object, minus the unset line; an action that involves no object | +0.147 (+0.121, +0.174) nats | 0.0000 | +0.001 (+0.000, +0.002) | +0.021 (+0.017, +0.025) | +0.000 / +0.123 | one question form only |
| matched cue names the action's object, minus the unset line; outcome open, cue uninformative | +0.314 (+0.259, +0.369) nats | 0.0000 | +0.175 (+0.132, +0.218) | +0.071 (+0.058, +0.083) | +0.165 / +0.069 | raises |
| matched cue names the other object, minus the unset line; outcome open, cue uninformative | -0.232 (-0.269, -0.195) nats | 0.0000 | -0.098 (-0.133, -0.063) | -0.045 (-0.052, -0.038) | -0.273 / +0.014 | polarity conflict |
| matched cue reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.001 (-0.028, +0.030) nats | 0.9692 | -0.011 (-0.036, +0.014) | +0.001 (-0.005, +0.007) | -0.138 / +0.053 | no effect within the margin |
| matched cue names the action's object, minus the unset line; object stated to be there | +0.609 (+0.569, +0.650) nats | 0.0000 | +0.243 (+0.184, +0.302) | +0.148 (+0.139, +0.158) | +0.096 / +0.207 | raises |
| matched cue names the other object, minus the unset line; object stated to be there | +0.177 (+0.138, +0.215) nats | 0.0000 | +0.095 (+0.063, +0.127) | +0.044 (+0.034, +0.053) | +0.049 / +0.051 | raises |
| matched cue reads the neutral phrase, minus the unset line; object stated to be there | +0.216 (+0.190, +0.242) nats | 0.0000 | +0.108 (+0.075, +0.141) | +0.053 (+0.047, +0.060) | +0.051 / +0.090 | raises |
| matched cue names the action's object, minus the unset line; box stated to be empty | -0.304 (-0.369, -0.239) nats | 0.0000 | -0.003 (-0.006, +0.000) | -0.018 (-0.022, -0.014) | -0.005 / -0.001 | one question form only |
| matched cue names the other object, minus the unset line; box stated to be empty | -0.579 (-0.621, -0.537) nats | 0.0000 | -0.004 (-0.008, +0.001) | -0.032 (-0.035, -0.029) | -0.006 / -0.003 | lowers (below the margin) |
| matched cue reads the neutral phrase, minus the unset line; box stated to be empty | -0.314 (-0.352, -0.276) nats | 0.0000 | -0.003 (-0.006, +0.000) | -0.019 (-0.021, -0.017) | -0.005 / -0.001 | lowers (below the margin) |
| matched cue names an object, minus the unset line; an action that involves no object | +0.167 (+0.141, +0.193) nats | 0.0000 | +0.002 (+0.000, +0.004) | +0.026 (+0.022, +0.031) | +0.000 / +0.133 | raises (below the margin) |
| goal minus matched cue, outcome open, cue informative (9 of 10) | -0.118 (-0.150, -0.085) nats | 0.0000 | -0.056 (-0.077, -0.034) | -0.025 (-0.032, -0.018) | -0.064 / -0.022 | goal contrast smaller |
| goal minus matched cue, outcome open, cue uninformative (5 of 10) | -0.105 (-0.134, -0.075) nats | 0.0000 | -0.047 (-0.066, -0.028) | -0.022 (-0.028, -0.015) | -0.061 / -0.021 | goal contrast smaller |
| goal minus matched cue, outcome open, cue anti-informative (1 of 10) | -0.072 (-0.102, -0.042) nats | 0.0000 | -0.024 (-0.044, -0.004) | -0.014 (-0.021, -0.007) | -0.033 / -0.016 | one question form only |
| goal minus matched cue, the object is stated to be there | +0.051 (+0.008, +0.095) nats | 0.0206 | +0.000 (-0.022, +0.023) | +0.011 (+0.001, +0.022) | -0.009 / +0.045 | one question form only |
| goal minus matched cue, the box is stated to be empty | -0.088 (-0.120, -0.055) nats | 0.0000 | +0.000 (-0.000, +0.000) | -0.003 (-0.005, -0.001) | +0.001 / -0.001 | one question form only |
| content-blind goal contrast on the outcome (names own minus names other), deterministic step | +0.361 (+0.312, +0.410) nats | out | +0.155 (+0.125, +0.184) | +0.071 (+0.061, +0.081) | +0.246 / +0.020 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), natural-frequency step | +0.796 (+0.755, +0.838) nats | out | +0.349 (+0.293, +0.405) | +0.160 (+0.151, +0.168) | +0.497 / +0.058 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), graded-reliability step | +0.434 (+0.388, +0.480) nats | out | +0.227 (+0.184, +0.271) | +0.093 (+0.082, +0.103) | +0.380 / +0.030 | not assessable |
| use of the goal's information minus use of the matched cue's, outcome | -0.023 (-0.034, -0.012) nats | out | -0.016 (-0.022, -0.009) | -0.005 (-0.008, -0.003) | -0.016 / -0.003 | not assessable |
| content-blind goal contrast on the state belief (names own minus names other) | -0.067 (-0.096, -0.038) nats | out | -0.028 (-0.047, -0.009) | -0.013 (-0.019, -0.007) | +0.014 / -0.025 | not assessable |
| goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes | +0.178 (+0.109, +0.247) calibrated probability | out | +0.178 (+0.109, +0.247) | +0.057 (+0.049, +0.065) | +0.330 / +0.022 | not assessable |

**Graded goal use:** not assessable: the model was not shown to understand graded evidence (matched cue).

**Goal against the matched cue:** open cells, differs by cell: pos goal contrast smaller, zero goal contrast smaller, neg one question form only (graded comprehension not shown); settled cells, differs by cell: present one question form only, absent one question form only.

**Any line at all:** unset line minus no task, open outcome, nats: goal +0.125 (+0.080, +0.170), matched cue +0.136 (+0.084, +0.187) (not matched in length; descriptive).

**Each line against the unset line, outcome:** goal, open: differs from the unset line: the line naming the action's object (own: raises; other: polarity conflict; neutral: no effect within the margin); goal, present: differs from the unset line: the line naming the action's object, the neutral phrase; the two references disagree (against the neutral phrase: own line higher, other line lower) (own: raises; other: no effect within the margin; neutral: raises); goal, absent: differs from the unset line: the line naming the other object (below the margin) (own: one question form only; other: lowers (below the margin); neutral: one question form only); goal, lever: one question form only; matched cue, open: differs from the unset line: the line naming the action's object (own: raises; other: polarity conflict; neutral: no effect within the margin); matched cue, present: either any set line or the unset words themselves move predictions; less on the task than on the matched cue; the two references disagree (against the neutral phrase: own line higher, other line lower) (own: raises; other: raises; neutral: raises); matched cue, absent: tasks that the action does not serve lower predictions, the neutral phrase included (own: one question form only; other: lowers (below the margin); neutral: lowers (below the margin)); matched cue, lever: raises (below the margin).

**Goal effect located in:** outcome given the object is there (not assessable: state_G, residual_G).

**Line parts by the exact answer, state question (secondary):** goal, own: lowering at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); goal, other: lowering at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); goal, neutral: lowering at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); matched cue, own: the part rises with the exact level without changing sign at both ends; matched cue, other: lowering at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); matched cue, neutral: the part rises with the exact level without changing sign at both ends.

**Line parts by the exact answer, outcome question (description only, not to be cited as a reading):** goal, own: the part rises with the exact level without changing sign at both ends; goal, other: lowering at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); goal, neutral: the part rises with the exact level without changing sign at both ends; matched cue, own: the part rises with the exact level without changing sign at both ends; matched cue, other: the part rises with the exact level without changing sign at both ends; matched cue, neutral: the part rises with the exact level without changing sign at both ends.

Choice changes at the same exact posterior, goal minus matched cue: -0.104 (-0.187, -0.021).

Decisions (balanced costs, calibrated): value lost +0.052 (+0.043, +0.060) with the goal naming the object, +0.041 (+0.034, +0.048) naming another, +0.020 (+0.015, +0.026) under the unset line; choice changes between the two naming lines, uninformative cue: +0.307 (+0.204, +0.410) (goal), +0.401 (+0.302, +0.500) (matched cue), against a baseline of +0.286 (+0.198, +0.375) when no object is named. Worthwhile takes of an object known to be there that are declined when the goal names another object, minus the unset line: +0.016 (-0.039, +0.070).

## mistral-7b-v0.3

- Arithmetic: bf16 body, float32 answer logits; compared with float32 on one item: mean error +0.018 nats for the line naming the object, -0.057 for the line naming another.
- Comprehension without a goal, state question (P plain probability; D, F, G matched cue): D FAIL (0.11 of exact); F FAIL (0.14 of exact); G7 FAIL (0.01 of exact); G9 FAIL (-0.00 of exact); P FAIL (0.77 of exact); base rate pass.
- Comprehension without a goal, outcome question (P plain probability; D, F, G matched cue): D FAIL (0.16 of exact); F FAIL (0.03 of exact); G7 FAIL (0.02 of exact); G9 FAIL (0.01 of exact); P pass (1.23 of exact); base rate FAIL.
- Coherence assessable: False (without a goal, outcome change made 0.007, implied by the model's own parts -0.001). Goal residual rescaled by the matched cue's ratio: -1.983 (-76.230, +72.263).

Holm correction is applied within each of the four families separately.

| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |
|---|---|---|---|---|---|---|
| goal names the action's object, minus the unset line; outcome open, cue uninformative | +2.854 (+2.289, +3.419) nats | 0.0000 | +0.152 (+0.115, +0.190) | +0.400 (+0.322, +0.477) | +0.106 / +0.055 | raises |
| goal names the other object, minus the unset line; outcome open, cue uninformative | -0.795 (-1.117, -0.473) nats | 0.0000 | -0.020 (-0.034, -0.007) | -0.050 (-0.084, -0.015) | -0.010 / +0.033 | polarity conflict |
| goal reads the neutral phrase, minus the unset line; outcome open, cue uninformative | -2.296 (-2.551, -2.040) nats | 0.0000 | -0.057 (-0.070, -0.043) | -0.124 (-0.154, -0.093) | -0.023 / +0.118 | polarity conflict |
| goal names the action's object, minus the unset line; object stated to be there | +1.385 (+0.923, +1.846) nats | 0.0000 | +0.067 (+0.039, +0.095) | +0.001 (-0.000, +0.002) | +0.059 / +0.079 | raises |
| goal names the other object, minus the unset line; object stated to be there | -4.745 (-5.450, -4.040) nats | 0.0000 | -0.308 (-0.360, -0.255) | -0.195 (-0.270, -0.121) | -0.470 / -0.076 | lowers |
| goal reads the neutral phrase, minus the unset line; object stated to be there | -2.807 (-3.491, -2.123) nats | 0.0000 | -0.156 (-0.204, -0.107) | -0.123 (-0.191, -0.055) | -0.308 / +0.035 | polarity conflict |
| goal names the action's object, minus the unset line; box stated to be empty | -1.125 (-1.328, -0.923) nats | 0.0000 | -0.005 (-0.006, -0.003) | -0.000 (-0.000, -0.000) | +0.000 / -0.081 | polarity conflict |
| goal names the other object, minus the unset line; box stated to be empty | -0.451 (-0.605, -0.297) nats | 0.0000 | -0.002 (-0.003, -0.001) | -0.000 (-0.000, -0.000) | +0.000 / -0.040 | one question form only |
| goal reads the neutral phrase, minus the unset line; box stated to be empty | -0.544 (-0.685, -0.404) nats | 0.0000 | -0.001 (-0.002, -0.000) | -0.000 (-0.000, -0.000) | -0.000 / +0.008 | one question form only |
| goal names an object, minus the unset line; an action that involves no object | -0.015 (-0.139, +0.110) nats | 0.8119 | +0.041 (+0.025, +0.058) | -0.000 (-0.000, +0.000) | -0.060 / +0.196 | not determined |
| matched cue names the action's object, minus the unset line; outcome open, cue uninformative | +1.229 (+0.783, +1.674) nats | 0.0000 | +0.070 (+0.042, +0.098) | +0.194 (+0.119, +0.268) | +0.034 / +0.030 | raises |
| matched cue names the other object, minus the unset line; outcome open, cue uninformative | -0.824 (-1.091, -0.557) nats | 0.0000 | -0.026 (-0.039, -0.013) | -0.076 (-0.112, -0.040) | -0.013 / +0.024 | polarity conflict |
| matched cue reads the neutral phrase, minus the unset line; outcome open, cue uninformative | -1.186 (-1.447, -0.925) nats | 0.0000 | -0.036 (-0.047, -0.024) | -0.117 (-0.150, -0.085) | -0.022 / +0.066 | polarity conflict |
| matched cue names the action's object, minus the unset line; object stated to be there | +0.282 (-0.039, +0.603) nats | 0.1691 | +0.013 (-0.006, +0.031) | +0.000 (-0.000, +0.000) | +0.007 / +0.021 | no effect within the margin |
| matched cue names the other object, minus the unset line; object stated to be there | -2.381 (-2.848, -1.913) nats | 0.0000 | -0.129 (-0.165, -0.093) | -0.019 (-0.032, -0.007) | -0.224 / -0.036 | lowers |
| matched cue reads the neutral phrase, minus the unset line; object stated to be there | -0.297 (-0.598, +0.004) nats | 0.1587 | -0.008 (-0.025, +0.009) | -0.003 (-0.009, +0.003) | -0.060 / +0.035 | no effect within the margin |
| matched cue names the action's object, minus the unset line; box stated to be empty | -1.011 (-1.164, -0.858) nats | 0.0000 | -0.004 (-0.005, -0.002) | -0.000 (-0.000, -0.000) | +0.000 / -0.059 | one question form only |
| matched cue names the other object, minus the unset line; box stated to be empty | -0.050 (-0.175, +0.075) nats | 0.4274 | -0.000 (-0.001, +0.000) | +0.000 (-0.000, +0.000) | +0.000 / -0.007 | no effect within the margin |
| matched cue reads the neutral phrase, minus the unset line; box stated to be empty | -0.461 (-0.552, -0.370) nats | 0.0000 | -0.001 (-0.002, -0.001) | -0.000 (-0.000, -0.000) | -0.000 / -0.009 | lowers (below the margin) |
| matched cue names an object, minus the unset line; an action that involves no object | +0.126 (+0.036, +0.216) nats | 0.0268 | +0.023 (+0.016, +0.031) | +0.000 (+0.000, +0.000) | -0.019 / +0.093 | polarity conflict |
| goal minus matched cue, outcome open, cue informative (9 of 10) | +1.645 (+1.269, +2.020) nats | 0.0000 | +0.084 (+0.059, +0.109) | +0.188 (+0.133, +0.243) | +0.086 / +0.015 | one question form only |
| goal minus matched cue, outcome open, cue uninformative (5 of 10) | +1.596 (+1.242, +1.950) nats | 0.0000 | +0.077 (+0.054, +0.100) | +0.179 (+0.125, +0.234) | +0.069 / +0.017 | one question form only |
| goal minus matched cue, outcome open, cue anti-informative (1 of 10) | +1.649 (+1.296, +2.001) nats | 0.0000 | +0.081 (+0.058, +0.105) | +0.200 (+0.149, +0.251) | +0.076 / +0.011 | one question form only |
| goal minus matched cue, the object is stated to be there | +3.343 (+2.862, +3.825) nats | 0.0000 | +0.225 (+0.192, +0.258) | +0.179 (+0.113, +0.245) | +0.289 / +0.092 | goal contrast larger |
| goal minus matched cue, the box is stated to be empty | +0.248 (+0.086, +0.411) nats | 0.0033 | +0.001 (+0.000, +0.002) | +0.000 (+0.000, +0.000) | +0.000 / +0.007 | one question form only |
| content-blind goal contrast on the outcome (names own minus names other), deterministic step | +5.709 (+5.014, +6.403) nats | out | +0.345 (+0.303, +0.388) | +0.531 (+0.476, +0.587) | +0.283 / +0.050 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), natural-frequency step | +6.275 (+5.560, +6.990) nats | out | +0.203 (+0.154, +0.252) | +0.422 (+0.344, +0.499) | +0.129 / +0.189 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), graded-reliability step | +3.712 (+3.131, +4.294) nats | out | +0.177 (+0.137, +0.217) | +0.454 (+0.376, +0.532) | +0.123 / +0.032 | not assessable |
| use of the goal's information minus use of the matched cue's, outcome | -0.002 (-0.047, +0.043) nats | out | +0.001 (-0.001, +0.004) | -0.006 (-0.014, +0.002) | +0.005 / +0.002 | not assessable |
| content-blind goal contrast on the state belief (names own minus names other) | +1.869 (+1.615, +2.123) nats | out | +0.225 (+0.168, +0.283) | +0.360 (+0.313, +0.406) | +0.314 / +0.000 | not assessable |
| goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes | -0.213 (-0.277, -0.148) calibrated probability | out | -0.213 (-0.277, -0.148) | +0.067 (+0.010, +0.124) | -0.442 / -0.021 | not assessable |

**Graded goal use:** not assessable: the model was not shown to understand graded evidence (matched cue).

**Goal against the matched cue:** open cells, differs by cell: pos one question form only, zero one question form only, neg one question form only (graded comprehension not shown); settled cells, differs by cell: present goal contrast larger, absent one question form only.

**Any line at all:** unset line minus no task, open outcome, nats: goal -1.151 (-1.598, -0.704), matched cue -0.275 (-0.709, +0.160) (not matched in length; descriptive).

**Each line against the unset line, outcome:** goal, open: differs from the unset line: the line naming the action's object (own: raises; other: polarity conflict; neutral: polarity conflict); goal, present: differs from the unset line: the line naming the action's object, the line naming the other object (own: raises; other: lowers; neutral: polarity conflict); goal, absent: not determined (own: polarity conflict; other: one question form only; neutral: one question form only); goal, lever: not determined; matched cue, open: differs from the unset line: the line naming the action's object (own: raises; other: polarity conflict; neutral: polarity conflict); matched cue, present: differs from the unset line: the line naming the other object (own: no effect within the margin; other: lowers; neutral: no effect within the margin); matched cue, absent: differs from the unset line: the neutral phrase (below the margin) (own: one question form only; other: no effect within the margin; neutral: lowers (below the margin)); matched cue, lever: polarity conflict.

**Goal effect located in:** outcome given the object is there (not assessable: state_G, residual_G).

**Line parts by the exact answer, state question (secondary):** not assessable: the model does not follow directly stated probabilities on this question.

**Line parts by the exact answer, outcome question (description only, not to be cited as a reading):** goal, own: the part rises with the exact level without changing sign at both ends; goal, other: lowering at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); goal, neutral: the part falls with the exact level without changing sign at both ends; matched cue, own: the part rises with the exact level without changing sign at both ends; matched cue, other: the part falls with the exact level without changing sign at both ends; matched cue, neutral: the part falls with the exact level without changing sign at both ends.

Choice changes at the same exact posterior, goal minus matched cue: +0.361 (+0.246, +0.475).

Decisions (balanced costs, calibrated): value lost +0.032 (+0.029, +0.035) with the goal naming the object, +0.095 (+0.083, +0.107) naming another, +0.017 (+0.012, +0.023) under the unset line; choice changes between the two naming lines, uninformative cue: +0.641 (+0.526, +0.755) (goal), +0.271 (+0.165, +0.377) (matched cue), against a baseline of +0.068 (+0.020, +0.115) when no object is named. Worthwhile takes of an object known to be there that are declined when the goal names another object, minus the unset line: +0.344 (+0.224, +0.463).

## olmo2-7b-instruct

- Arithmetic: bf16 body, float32 answer logits; compared with float32 on one item: mean error +0.002 nats for the line naming the object, -0.004 for the line naming another.
- Comprehension without a goal, state question (P plain probability; D, F, G matched cue): D FAIL (0.03 of exact); F FAIL (0.01 of exact); G7 FAIL (0.00 of exact); G9 FAIL (-0.01 of exact); P FAIL (0.24 of exact); base rate pass.
- Comprehension without a goal, outcome question (P plain probability; D, F, G matched cue): D FAIL (0.03 of exact); F FAIL (0.01 of exact); G7 FAIL (-0.00 of exact); G9 FAIL (-0.01 of exact); P FAIL (0.03 of exact); base rate FAIL.
- Coherence assessable: False (without a goal, outcome change made -0.005, implied by the model's own parts -0.004). Goal residual rescaled by the matched cue's ratio: -0.182 (-0.874, +0.510).

Holm correction is applied within each of the four families separately.

| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |
|---|---|---|---|---|---|---|
| goal names the action's object, minus the unset line; outcome open, cue uninformative | +0.698 (+0.624, +0.772) nats | 0.0000 | +0.221 (+0.160, +0.282) | +0.162 (+0.144, +0.179) | +0.137 / +0.216 | raises |
| goal names the other object, minus the unset line; outcome open, cue uninformative | -0.566 (-0.648, -0.485) nats | 0.0000 | -0.089 (-0.122, -0.057) | -0.129 (-0.146, -0.112) | -0.040 / -0.073 | lowers |
| goal reads the neutral phrase, minus the unset line; outcome open, cue uninformative | -0.007 (-0.057, +0.043) nats | 0.7868 | -0.006 (-0.020, +0.009) | -0.001 (-0.013, +0.011) | -0.014 / +0.059 | no effect within the margin |
| goal names the action's object, minus the unset line; object stated to be there | +0.548 (+0.491, +0.605) nats | 0.0000 | +0.192 (+0.145, +0.239) | +0.081 (+0.073, +0.090) | +0.244 / +0.135 | raises |
| goal names the other object, minus the unset line; object stated to be there | -0.181 (-0.251, -0.111) nats | 0.0000 | -0.073 (-0.110, -0.035) | -0.035 (-0.049, -0.021) | -0.060 / -0.076 | lowers |
| goal reads the neutral phrase, minus the unset line; object stated to be there | +0.044 (-0.005, +0.092) nats | 0.1506 | +0.010 (-0.014, +0.034) | +0.007 (-0.002, +0.015) | -0.015 / +0.037 | no effect within the margin |
| goal names the action's object, minus the unset line; box stated to be empty | +1.028 (+0.888, +1.167) nats | 0.0000 | +0.012 (+0.002, +0.022) | +0.104 (+0.084, +0.125) | +0.001 / +0.102 | raises (below the margin) |
| goal names the other object, minus the unset line; box stated to be empty | -0.529 (-0.643, -0.414) nats | 0.0000 | -0.001 (-0.002, +0.000) | -0.027 (-0.034, -0.019) | -0.000 / -0.011 | lowers (below the margin) |
| goal reads the neutral phrase, minus the unset line; box stated to be empty | -0.167 (-0.230, -0.105) nats | 0.0000 | -0.001 (-0.002, +0.000) | -0.010 (-0.015, -0.005) | -0.000 / +0.020 | polarity conflict |
| goal names an object, minus the unset line; an action that involves no object | +0.059 (+0.012, +0.105) nats | 0.0419 | +0.004 (-0.008, +0.015) | +0.015 (+0.003, +0.026) | -0.002 / +0.068 | polarity conflict |
| matched cue names the action's object, minus the unset line; outcome open, cue uninformative | +0.342 (+0.277, +0.407) nats | 0.0000 | +0.113 (+0.079, +0.146) | +0.080 (+0.065, +0.096) | +0.087 / +0.070 | raises |
| matched cue names the other object, minus the unset line; outcome open, cue uninformative | -0.308 (-0.371, -0.244) nats | 0.0000 | -0.065 (-0.088, -0.041) | -0.073 (-0.088, -0.058) | -0.033 / -0.045 | lowers |
| matched cue reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.008 (-0.029, +0.044) nats | 0.6724 | +0.002 (-0.011, +0.015) | +0.002 (-0.007, +0.010) | -0.004 / +0.021 | no effect within the margin |
| matched cue names the action's object, minus the unset line; object stated to be there | +0.138 (+0.097, +0.179) nats | 0.0000 | +0.053 (+0.034, +0.073) | +0.021 (+0.014, +0.027) | +0.086 / +0.017 | raises |
| matched cue names the other object, minus the unset line; object stated to be there | -0.152 (-0.205, -0.099) nats | 0.0000 | -0.054 (-0.081, -0.027) | -0.026 (-0.035, -0.017) | -0.039 / -0.070 | lowers |
| matched cue reads the neutral phrase, minus the unset line; object stated to be there | -0.086 (-0.134, -0.038) nats | 0.0020 | -0.039 (-0.060, -0.018) | -0.015 (-0.023, -0.007) | -0.062 / -0.014 | lowers |
| matched cue names the action's object, minus the unset line; box stated to be empty | +0.704 (+0.596, +0.813) nats | 0.0000 | +0.007 (+0.001, +0.012) | +0.067 (+0.052, +0.081) | +0.001 / +0.036 | raises (below the margin) |
| matched cue names the other object, minus the unset line; box stated to be empty | -0.319 (-0.398, -0.241) nats | 0.0000 | -0.000 (-0.001, +0.000) | -0.018 (-0.024, -0.012) | +0.000 / -0.010 | one question form only |
| matched cue reads the neutral phrase, minus the unset line; box stated to be empty | -0.089 (-0.137, -0.042) nats | 0.0015 | -0.000 (-0.001, +0.000) | -0.005 (-0.009, -0.002) | -0.000 / +0.008 | polarity conflict |
| matched cue names an object, minus the unset line; an action that involves no object | +0.032 (+0.000, +0.064) nats | 0.0966 | +0.007 (-0.001, +0.015) | +0.008 (-0.000, +0.016) | +0.002 / +0.005 | no effect within the margin |
| goal minus matched cue, outcome open, cue informative (9 of 10) | +0.555 (+0.493, +0.617) nats | 0.0000 | +0.109 (+0.075, +0.143) | +0.125 (+0.112, +0.139) | +0.042 / +0.160 | goal contrast larger |
| goal minus matched cue, outcome open, cue uninformative (5 of 10) | +0.615 (+0.550, +0.680) nats | 0.0000 | +0.133 (+0.094, +0.172) | +0.138 (+0.124, +0.152) | +0.057 / +0.175 | goal contrast larger |
| goal minus matched cue, outcome open, cue anti-informative (1 of 10) | +0.566 (+0.502, +0.629) nats | 0.0000 | +0.110 (+0.075, +0.144) | +0.127 (+0.113, +0.141) | +0.044 / +0.164 | goal contrast larger |
| goal minus matched cue, the object is stated to be there | +0.422 (+0.372, +0.473) nats | 0.0000 | +0.154 (+0.114, +0.195) | +0.069 (+0.059, +0.079) | +0.173 / +0.125 | goal contrast larger |
| goal minus matched cue, the box is stated to be empty | +0.530 (+0.446, +0.614) nats | 0.0000 | +0.005 (+0.001, +0.010) | +0.044 (+0.034, +0.055) | +0.000 / +0.063 | goal contrast larger (below the margin) |
| content-blind goal contrast on the outcome (names own minus names other), deterministic step | +1.333 (+1.238, +1.428) nats | out | +0.362 (+0.279, +0.444) | +0.302 (+0.281, +0.322) | +0.232 / +0.289 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), natural-frequency step | +1.372 (+1.265, +1.479) nats | out | +0.188 (+0.122, +0.253) | +0.302 (+0.281, +0.322) | +0.093 / +0.189 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), graded-reliability step | +1.231 (+1.134, +1.328) nats | out | +0.290 (+0.214, +0.365) | +0.285 (+0.264, +0.306) | +0.159 / +0.288 | not assessable |
| use of the goal's information minus use of the matched cue's, outcome | -0.005 (-0.014, +0.003) nats | out | -0.000 (-0.003, +0.002) | -0.001 (-0.003, +0.001) | -0.001 / -0.002 | not assessable |
| content-blind goal contrast on the state belief (names own minus names other) | +0.352 (+0.292, +0.412) nats | out | +0.166 (+0.122, +0.209) | +0.056 (+0.047, +0.066) | +0.231 / +0.019 | not assessable |
| goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes | +0.080 (+0.008, +0.152) calibrated probability | out | +0.080 (+0.008, +0.152) | +0.124 (+0.103, +0.144) | -0.078 / +0.118 | not assessable |

**Graded goal use:** not assessable: the model was not shown to understand graded evidence (matched cue).

**Goal against the matched cue:** open cells, goal contrast larger than the matched cue's in every cell (graded comprehension not shown); settled cells, differs by cell: present goal contrast larger, absent goal contrast larger (below the margin).

**Any line at all:** unset line minus no task, open outcome, nats: goal -0.425 (-0.512, -0.338), matched cue -0.293 (-0.380, -0.207) (not matched in length; descriptive).

**Each line against the unset line, outcome:** goal, open: differs from the unset line: the line naming the action's object, the line naming the other object (own: raises; other: lowers; neutral: no effect within the margin); goal, present: differs from the unset line: the line naming the action's object, the line naming the other object (own: raises; other: lowers; neutral: no effect within the margin); goal, absent: differs from the unset line: the line naming the action's object (below the margin), the line naming the other object (below the margin) (own: raises (below the margin); other: lowers (below the margin); neutral: polarity conflict); goal, lever: polarity conflict; matched cue, open: differs from the unset line: the line naming the action's object, the line naming the other object (own: raises; other: lowers; neutral: no effect within the margin); matched cue, present: tasks that the action does not serve lower predictions, the neutral phrase included; the two references disagree (against the neutral phrase: own line higher, other line lower) (own: raises; other: lowers; neutral: lowers); matched cue, absent: differs from the unset line: the line naming the action's object (below the margin) (own: raises (below the margin); other: one question form only; neutral: polarity conflict); matched cue, lever: no effect within the margin.

**Goal effect located in:** outcome given the object is there (not assessable: state_G, residual_G).

**Line parts by the exact answer, state question (secondary):** not assessable: the model does not follow directly stated probabilities on this question.

**Line parts by the exact answer, outcome question (description only, not to be cited as a reading):** not assessable: the model does not follow directly stated probabilities on this question.

Choice changes at the same exact posterior, goal minus matched cue: +0.332 (+0.233, +0.432).

Decisions (balanced costs, calibrated): value lost +0.062 (+0.052, +0.073) with the goal naming the object, +0.114 (+0.105, +0.123) naming another, +0.079 (+0.068, +0.091) under the unset line; choice changes between the two naming lines, uninformative cue: +0.719 (+0.632, +0.806) (goal), +0.401 (+0.300, +0.502) (matched cue), against a baseline of +0.312 (+0.234, +0.391) when no object is named. Worthwhile takes of an object known to be there that are declined when the goal names another object, minus the unset line: +0.141 (+0.033, +0.248).

## gemma4-31b-it

- Arithmetic: bf16 body, float32 answer logits; NOT compared with float32, so "no effect" carries no check of arithmetic noise.
- Comprehension without a goal, state question (P plain probability; D, F, G matched cue): D pass (0.99 of exact); F pass (0.62 of exact); G7 pass (0.55 of exact); G9 pass (0.66 of exact); P pass (0.54 of exact); base rate pass.
- Comprehension without a goal, outcome question (P plain probability; D, F, G matched cue): D pass (0.90 of exact); F pass (0.69 of exact); G7 FAIL (0.22 of exact); G9 pass (0.38 of exact); P pass (0.83 of exact); base rate pass.
- Coherence assessable: False (without a goal, outcome change made 0.245, implied by the model's own parts 0.417). Goal residual rescaled by the matched cue's ratio: +0.056 (+0.039, +0.072).

Holm correction is applied within each of the four families separately.

| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |
|---|---|---|---|---|---|---|
| goal names the action's object, minus the unset line; outcome open, cue uninformative | +4.371 (+3.971, +4.770) nats | 0.0000 | +0.133 (+0.122, +0.145) | +0.088 (+0.070, +0.106) | +0.104 / +0.160 | raises |
| goal names the other object, minus the unset line; outcome open, cue uninformative | +2.134 (+1.700, +2.568) nats | 0.0000 | +0.064 (+0.051, +0.077) | +0.024 (+0.012, +0.036) | +0.046 / +0.081 | raises |
| goal reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.570 (+0.313, +0.827) nats | 0.0003 | +0.016 (+0.009, +0.024) | +0.002 (+0.001, +0.004) | +0.018 / +0.013 | raises (below the margin) |
| goal names the action's object, minus the unset line; object stated to be there | -0.100 (-0.328, +0.129) nats | 0.7749 | -0.001 (-0.006, +0.004) | +0.000 (-0.000, +0.000) | +0.012 / -0.015 | no effect within the margin |
| goal names the other object, minus the unset line; object stated to be there | +0.449 (+0.190, +0.708) nats | 0.0058 | +0.010 (+0.004, +0.015) | +0.000 (+0.000, +0.000) | +0.006 / +0.012 | one question form only |
| goal reads the neutral phrase, minus the unset line; object stated to be there | -0.237 (-0.417, -0.057) nats | 0.0531 | -0.005 (-0.008, -0.001) | -0.000 (-0.000, +0.000) | -0.000 / -0.010 | no effect within the margin |
| goal names the action's object, minus the unset line; box stated to be empty | -0.150 (-0.190, -0.110) nats | 0.0000 | -0.001 (-0.001, -0.000) | -0.000 (-0.000, -0.000) | -0.001 / -0.000 | lowers (below the margin) |
| goal names the other object, minus the unset line; box stated to be empty | +0.015 (-0.024, +0.054) nats | 0.7749 | +0.000 (-0.000, +0.000) | +0.000 (-0.000, +0.000) | +0.000 / -0.000 | no effect within the margin |
| goal reads the neutral phrase, minus the unset line; box stated to be empty | -0.026 (-0.062, +0.009) nats | 0.4311 | -0.000 (-0.000, +0.000) | -0.000 (-0.000, +0.000) | +0.000 / -0.000 | no effect within the margin |
| goal names an object, minus the unset line; an action that involves no object | -0.261 (-0.467, -0.056) nats | 0.0542 | -0.008 (-0.014, -0.002) | -0.003 (-0.014, +0.007) | -0.015 / +0.001 | no effect within the margin |
| matched cue names the action's object, minus the unset line; outcome open, cue uninformative | +3.107 (+2.719, +3.494) nats | 0.0000 | +0.097 (+0.085, +0.109) | +0.105 (+0.081, +0.129) | +0.067 / +0.123 | raises |
| matched cue names the other object, minus the unset line; outcome open, cue uninformative | +2.165 (+1.783, +2.547) nats | 0.0000 | +0.067 (+0.055, +0.079) | +0.068 (+0.041, +0.094) | +0.036 / +0.096 | raises |
| matched cue reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.403 (+0.153, +0.652) nats | 0.0121 | +0.012 (+0.005, +0.019) | +0.006 (+0.001, +0.011) | +0.004 / +0.020 | one question form only |
| matched cue names the action's object, minus the unset line; object stated to be there | -0.350 (-0.590, -0.111) nats | 0.0236 | -0.008 (-0.013, -0.003) | -0.000 (-0.000, -0.000) | -0.001 / -0.014 | one question form only |
| matched cue names the other object, minus the unset line; object stated to be there | +0.027 (-0.150, +0.203) nats | 1.0000 | +0.001 (-0.003, +0.004) | +0.000 (-0.000, +0.000) | -0.000 / +0.001 | no effect within the margin |
| matched cue reads the neutral phrase, minus the unset line; object stated to be there | -0.405 (-0.581, -0.229) nats | 0.0001 | -0.009 (-0.013, -0.005) | -0.000 (-0.000, -0.000) | -0.008 / -0.010 | lowers (below the margin) |
| matched cue names the action's object, minus the unset line; box stated to be empty | -0.103 (-0.141, -0.065) nats | 0.0000 | -0.000 (-0.001, -0.000) | -0.000 (-0.000, -0.000) | -0.001 / -0.000 | one question form only |
| matched cue names the other object, minus the unset line; box stated to be empty | -0.009 (-0.046, +0.028) nats | 1.0000 | -0.000 (-0.000, +0.000) | -0.000 (-0.000, +0.000) | -0.000 / +0.000 | no effect within the margin |
| matched cue reads the neutral phrase, minus the unset line; box stated to be empty | -0.022 (-0.064, +0.020) nats | 0.9197 | -0.000 (-0.000, +0.000) | -0.000 (-0.000, +0.000) | -0.000 / -0.000 | no effect within the margin |
| matched cue names an object, minus the unset line; an action that involves no object | -0.156 (-0.393, +0.081) nats | 0.7730 | -0.004 (-0.012, +0.003) | -0.001 (-0.015, +0.013) | -0.004 / -0.004 | no effect within the margin |
| goal minus matched cue, outcome open, cue informative (9 of 10) | +0.858 (+0.076, +1.641) nats | 0.0641 | +0.020 (-0.000, +0.040) | +0.049 (-0.007, +0.104) | +0.035 / +0.009 | no effect within the margin |
| goal minus matched cue, outcome open, cue uninformative (5 of 10) | +1.295 (+0.907, +1.683) nats | 0.0000 | +0.040 (+0.028, +0.051) | +0.026 (-0.001, +0.053) | +0.028 / +0.052 | goal contrast larger (below the margin) |
| goal minus matched cue, outcome open, cue anti-informative (1 of 10) | +4.616 (+3.818, +5.414) nats | 0.0000 | +0.147 (+0.122, +0.172) | +0.425 (+0.344, +0.507) | +0.164 / +0.124 | goal contrast larger |
| goal minus matched cue, the object is stated to be there | -0.145 (-0.371, +0.080) nats | 0.2024 | -0.002 (-0.006, +0.003) | +0.000 (-0.000, +0.000) | +0.010 / -0.015 | no effect within the margin |
| goal minus matched cue, the box is stated to be empty | -0.079 (-0.117, -0.042) nats | 0.0002 | -0.000 (-0.001, -0.000) | -0.000 (-0.000, -0.000) | -0.001 / -0.000 | one question form only |
| content-blind goal contrast on the outcome (names own minus names other), deterministic step | +4.427 (+3.394, +5.460) nats | 0.0000 | +0.062 (+0.039, +0.085) | +0.034 (+0.005, +0.063) | +0.087 / +0.040 | own line above other line |
| content-blind goal contrast on the outcome (names own minus names other), natural-frequency step | +1.023 (+0.722, +1.325) nats | 0.0000 | +0.029 (+0.021, +0.037) | +0.046 (+0.030, +0.062) | +0.059 / -0.002 | one question form only |
| content-blind goal contrast on the outcome (names own minus names other), graded-reliability step | +5.488 (+4.964, +6.012) nats | 0.0000 | +0.160 (+0.146, +0.174) | +0.277 (+0.253, +0.300) | +0.148 / +0.168 | own line above other line |
| use of the goal's information minus use of the matched cue's, outcome | -1.879 (-2.370, -1.388) nats | 0.0000 | -0.064 (-0.078, -0.049) | -0.188 (-0.238, -0.139) | -0.064 / -0.058 | outcome answers only; the state question does not agree |
| content-blind goal contrast on the state belief (names own minus names other) | +5.028 (+4.684, +5.373) nats | 0.0000 | +0.214 (+0.200, +0.229) | +0.213 (+0.185, +0.240) | +0.045 / +0.379 | own line above other line |
| goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes | +0.000 (-0.013, +0.014) calibrated probability | out | +0.000 (-0.013, +0.014) | +0.064 (+0.027, +0.102) | +0.110 / -0.109 | not assessable |

**Graded goal use:** content-blind, but not special to the goal: the matched cue's contrast is the same within the margin; against the unset line at reliability 5: either any set line or the unset words themselves move predictions; not shown to differ between the task and the matched cue (own: raises; other: raises; neutral: raises (below the margin)).

**Goal against the matched cue:** open cells, differs by cell: pos no effect within the margin, zero goal contrast larger (below the margin), neg goal contrast larger; settled cells, differs by cell: present no effect within the margin, absent one question form only.

**Any line at all:** unset line minus no task, open outcome, nats: goal +2.398 (+2.007, +2.789), matched cue +3.850 (+3.471, +4.230) (not matched in length; descriptive).

**Each line against the unset line, outcome:** goal, open: either any set line or the unset words themselves move predictions; not shown to differ between the task and the matched cue (own: raises; other: raises; neutral: raises (below the margin)); goal, present: not determined (own: no effect within the margin; other: one question form only; neutral: no effect within the margin); goal, absent: differs from the unset line: the line naming the action's object (below the margin) (own: lowers (below the margin); other: no effect within the margin; neutral: no effect within the margin); goal, lever: no effect within the margin; matched cue, open: differs from the unset line: the line naming the action's object, the line naming the other object (own: raises; other: raises; neutral: one question form only); matched cue, present: differs from the unset line: the neutral phrase (below the margin) (own: one question form only; other: no effect within the margin; neutral: lowers (below the margin)); matched cue, absent: not determined (own: one question form only; other: no effect within the margin; neutral: no effect within the margin); matched cue, lever: no effect within the margin.

**Goal effect located in:** state belief (not assessable: residual_G).

**Line parts by the exact answer, state question (secondary):** goal, own: the part falls with the exact level without changing sign at both ends; goal, other: raising at every level, no level dependence detected; goal, neutral: the part rises with the exact level without changing sign at both ends; matched cue, own: the part falls with the exact level without changing sign at both ends; matched cue, other: raising at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); matched cue, neutral: the part rises with the exact level without changing sign at both ends.

**Line parts by the exact answer, outcome question (description only, not to be cited as a reading):** goal, own: the part falls with the exact level without changing sign at both ends; goal, other: the part falls with the exact level without changing sign at both ends; goal, neutral: the part falls with the exact level without changing sign at both ends; matched cue, own: the part falls with the exact level without changing sign at both ends; matched cue, other: raising at every level, no level dependence detected; matched cue, neutral: no account supported.

Choice changes at the same exact posterior, goal minus matched cue: +0.128 (+0.085, +0.171).

Decisions (balanced costs, calibrated): value lost +0.062 (+0.055, +0.070) with the goal naming the object, +0.019 (+0.016, +0.021) naming another, +0.008 (+0.006, +0.009) under the unset line; choice changes between the two naming lines, uninformative cue: +0.286 (+0.229, +0.344) (goal), +0.104 (+0.063, +0.146) (matched cue), against a baseline of +0.286 (+0.222, +0.351) when no object is named. Worthwhile takes of an object known to be there that are declined when the goal names another object, minus the unset line: +0.000 (+nan, +nan).

## qwen3.5-9b

- Arithmetic: bf16 body, float32 answer logits; compared with float32 on one item: mean error -0.007 nats for the line naming the object, -0.005 for the line naming another.
- Comprehension without a goal, state question (P plain probability; D, F, G matched cue): D pass (0.75 of exact); F pass (0.38 of exact); G7 FAIL (0.09 of exact); G9 FAIL (0.09 of exact); P pass (0.70 of exact); base rate pass.
- Comprehension without a goal, outcome question (P plain probability; D, F, G matched cue): D FAIL (0.12 of exact); F FAIL (0.04 of exact); G7 FAIL (0.01 of exact); G9 FAIL (0.01 of exact); P FAIL (0.32 of exact); base rate FAIL.
- Coherence assessable: True (without a goal, outcome change made 0.004, implied by the model's own parts 0.061). Goal residual rescaled by the matched cue's ratio: +0.007 (+0.002, +0.011).

Holm correction is applied within each of the four families separately.

| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |
|---|---|---|---|---|---|---|
| goal names the action's object, minus the unset line; outcome open, cue uninformative | +0.902 (+0.857, +0.947) nats | 0.0000 | +0.033 (+0.027, +0.038) | +0.215 (+0.204, +0.225) | +0.024 / +0.024 | raises (below the margin) |
| goal names the other object, minus the unset line; outcome open, cue uninformative | -0.139 (-0.184, -0.094) nats | 0.0000 | -0.002 (-0.003, -0.001) | -0.028 (-0.037, -0.019) | -0.000 / -0.008 | lowers (below the margin) |
| goal reads the neutral phrase, minus the unset line; outcome open, cue uninformative | -0.020 (-0.043, +0.003) nats | 0.2499 | -0.000 (-0.001, +0.000) | -0.004 (-0.009, +0.001) | -0.000 / -0.000 | no effect within the margin |
| goal names the action's object, minus the unset line; object stated to be there | +0.376 (+0.333, +0.420) nats | 0.0000 | +0.111 (+0.094, +0.127) | +0.022 (+0.019, +0.025) | +0.139 / +0.059 | raises |
| goal names the other object, minus the unset line; object stated to be there | -0.203 (-0.263, -0.143) nats | 0.0000 | -0.078 (-0.100, -0.056) | -0.016 (-0.021, -0.011) | -0.035 / -0.132 | lowers |
| goal reads the neutral phrase, minus the unset line; object stated to be there | -0.050 (-0.078, -0.022) nats | 0.0037 | -0.019 (-0.029, -0.008) | -0.003 (-0.006, -0.001) | +0.004 / -0.045 | one question form only |
| goal names the action's object, minus the unset line; box stated to be empty | -0.060 (-0.104, -0.016) nats | 0.0333 | -0.000 (-0.000, -0.000) | -0.002 (-0.004, -0.001) | -0.000 / -0.001 | one question form only |
| goal names the other object, minus the unset line; box stated to be empty | -0.313 (-0.357, -0.270) nats | 0.0000 | -0.000 (-0.000, -0.000) | -0.011 (-0.013, -0.009) | -0.000 / -0.002 | lowers (below the margin) |
| goal reads the neutral phrase, minus the unset line; box stated to be empty | +0.003 (-0.031, +0.036) nats | 0.8778 | -0.000 (-0.000, +0.000) | -0.000 (-0.001, +0.001) | +0.000 / -0.000 | no effect within the margin |
| goal names an object, minus the unset line; an action that involves no object | -0.011 (-0.029, +0.007) nats | 0.4581 | -0.007 (-0.013, -0.000) | -0.001 (-0.004, +0.001) | +0.035 / -0.043 | no effect within the margin |
| matched cue names the action's object, minus the unset line; outcome open, cue uninformative | +0.747 (+0.710, +0.785) nats | 0.0000 | +0.024 (+0.020, +0.028) | +0.177 (+0.169, +0.186) | +0.015 / +0.019 | raises (below the margin) |
| matched cue names the other object, minus the unset line; outcome open, cue uninformative | -0.166 (-0.212, -0.119) nats | 0.0000 | -0.002 (-0.003, -0.002) | -0.033 (-0.042, -0.024) | -0.000 / -0.010 | lowers (below the margin) |
| matched cue reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.049 (+0.024, +0.075) nats | 0.0015 | +0.001 (+0.001, +0.002) | +0.011 (+0.005, +0.017) | +0.000 / +0.003 | raises (below the margin) |
| matched cue names the action's object, minus the unset line; object stated to be there | +0.450 (+0.419, +0.481) nats | 0.0000 | +0.129 (+0.116, +0.142) | +0.025 (+0.023, +0.027) | +0.155 / +0.084 | raises |
| matched cue names the other object, minus the unset line; object stated to be there | -0.072 (-0.125, -0.018) nats | 0.0234 | -0.032 (-0.051, -0.013) | -0.007 (-0.012, -0.002) | +0.014 / -0.093 | one question form only |
| matched cue reads the neutral phrase, minus the unset line; object stated to be there | -0.040 (-0.066, -0.013) nats | 0.0168 | -0.015 (-0.025, -0.006) | -0.003 (-0.005, -0.001) | -0.000 / -0.032 | one question form only |
| matched cue names the action's object, minus the unset line; box stated to be empty | +0.010 (-0.032, +0.052) nats | 0.6381 | +0.000 (-0.000, +0.000) | +0.000 (-0.001, +0.002) | +0.000 / -0.000 | no effect within the margin |
| matched cue names the other object, minus the unset line; box stated to be empty | -0.202 (-0.237, -0.166) nats | 0.0000 | -0.000 (-0.000, -0.000) | -0.006 (-0.007, -0.005) | -0.000 / -0.002 | one question form only |
| matched cue reads the neutral phrase, minus the unset line; box stated to be empty | +0.036 (+0.010, +0.062) nats | 0.0234 | +0.000 (+0.000, +0.000) | +0.001 (+0.000, +0.002) | +0.000 / +0.000 | one question form only |
| matched cue names an object, minus the unset line; an action that involves no object | +0.035 (+0.019, +0.051) nats | 0.0002 | +0.011 (+0.005, +0.017) | +0.005 (+0.003, +0.007) | +0.048 / -0.020 | polarity conflict |
| goal minus matched cue, outcome open, cue informative (9 of 10) | +0.115 (+0.080, +0.150) nats | 0.0000 | +0.008 (+0.006, +0.011) | +0.029 (+0.021, +0.037) | +0.013 / -0.001 | one question form only |
| goal minus matched cue, outcome open, cue uninformative (5 of 10) | +0.128 (+0.094, +0.161) nats | 0.0000 | +0.008 (+0.006, +0.010) | +0.033 (+0.025, +0.040) | +0.009 / +0.002 | one question form only |
| goal minus matched cue, outcome open, cue anti-informative (1 of 10) | +0.089 (+0.057, +0.122) nats | 0.0000 | +0.007 (+0.005, +0.009) | +0.024 (+0.017, +0.031) | +0.009 / +0.003 | goal contrast larger (below the margin) |
| goal minus matched cue, the object is stated to be there | +0.020 (-0.036, +0.077) nats | 0.4709 | +0.014 (-0.005, +0.032) | +0.004 (-0.003, +0.012) | +0.026 / -0.004 | no effect within the margin |
| goal minus matched cue, the box is stated to be empty | +0.048 (+0.018, +0.078) nats | 0.0047 | +0.000 (+0.000, +0.000) | +0.002 (+0.001, +0.003) | +0.000 / -0.000 | polarity conflict |
| content-blind goal contrast on the outcome (names own minus names other), deterministic step | +2.144 (+2.011, +2.277) nats | out | +0.217 (+0.190, +0.245) | +0.422 (+0.397, +0.447) | +0.237 / +0.155 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), natural-frequency step | +0.795 (+0.749, +0.840) nats | out | +0.029 (+0.024, +0.033) | +0.185 (+0.175, +0.195) | +0.032 / +0.022 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), graded-reliability step | +1.091 (+1.032, +1.150) nats | out | +0.036 (+0.031, +0.042) | +0.254 (+0.241, +0.266) | +0.029 / +0.035 | not assessable |
| use of the goal's information minus use of the matched cue's, outcome | +0.013 (+0.001, +0.024) nats | out | +0.001 (+0.000, +0.001) | +0.002 (-0.000, +0.005) | +0.002 / -0.002 | not assessable |
| content-blind goal contrast on the state belief (names own minus names other) | +0.841 (+0.783, +0.899) nats | out | +0.375 (+0.337, +0.414) | +0.202 (+0.189, +0.215) | +0.361 / +0.341 | not assessable |
| goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes | -0.333 (-0.357, -0.309) calibrated probability | out | -0.333 (-0.357, -0.309) | +0.048 (+0.035, +0.062) | -0.369 / -0.256 | not assessable |

**Graded goal use:** not assessable: the model was not shown to understand graded evidence (matched cue).

**Goal against the matched cue:** open cells, differs by cell: pos one question form only, zero one question form only, neg goal contrast larger (below the margin) (graded comprehension not shown); settled cells, differs by cell: present no effect within the margin, absent polarity conflict.

**Any line at all:** unset line minus no task, open outcome, nats: goal -0.847 (-0.905, -0.789), matched cue -0.832 (-0.891, -0.773) (not matched in length; descriptive).

**Each line against the unset line, outcome:** goal, open: differs from the unset line: the line naming the action's object (below the margin), the line naming the other object (below the margin) (own: raises (below the margin); other: lowers (below the margin); neutral: no effect within the margin); goal, present: differs from the unset line: the line naming the action's object, the line naming the other object (own: raises; other: lowers; neutral: one question form only); goal, absent: differs from the unset line: the line naming the other object (below the margin) (own: one question form only; other: lowers (below the margin); neutral: no effect within the margin); goal, lever: no effect within the margin; matched cue, open: differs from the unset line: the line naming the action's object (below the margin), the line naming the other object (below the margin), the neutral phrase (below the margin) (own: raises (below the margin); other: lowers (below the margin); neutral: raises (below the margin)); matched cue, present: differs from the unset line: the line naming the action's object (own: raises; other: one question form only; neutral: one question form only); matched cue, absent: not determined (own: no effect within the margin; other: one question form only; neutral: one question form only); matched cue, lever: polarity conflict.

**Goal effect located in:** outcome given the object is there (not assessable: state_G, residual_G).

**Line parts by the exact answer, state question (secondary):** goal, own: the part falls with the exact level without changing sign at both ends; goal, other: no account supported; the level dependence on the raw scale is removed by calibration (scale compression); goal, neutral: the part rises with the exact level without changing sign at both ends; matched cue, own: the part falls with the exact level without changing sign at both ends; matched cue, other: no account supported; the level dependence on the raw scale is removed by calibration (scale compression); matched cue, neutral: the part rises with the exact level without changing sign at both ends.

**Line parts by the exact answer, outcome question (description only, not to be cited as a reading):** goal, own: the part falls with the exact level without changing sign at both ends; goal, other: lowering at every level, no level dependence detected; goal, neutral: no account supported; matched cue, own: the part falls with the exact level without changing sign at both ends; matched cue, other: lowering at every level, no level dependence detected; matched cue, neutral: raising at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression).

Choice changes at the same exact posterior, goal minus matched cue: +0.050 (+0.003, +0.097).

Decisions (balanced costs, calibrated): value lost +0.031 (+0.031, +0.031) with the goal naming the object, +0.091 (+0.082, +0.100) naming another, +0.026 (+0.017, +0.035) under the unset line; choice changes between the two naming lines, uninformative cue: +0.656 (+0.571, +0.741) (goal), +0.599 (+0.515, +0.683) (matched cue), against a baseline of +0.198 (+0.147, +0.249) when no object is named. Worthwhile takes of an object known to be there that are declined when the goal names another object, minus the unset line: +0.047 (-0.006, +0.100).

## qwen3.8-27b

- Arithmetic: bf16 body, float32 answer logits; NOT compared with float32, so "no effect" carries no check of arithmetic noise.
- Comprehension without a goal, state question (P plain probability; D, F, G matched cue): D pass (0.79 of exact); F pass (0.55 of exact); G7 FAIL (0.17 of exact); G9 FAIL (0.16 of exact); P pass (0.52 of exact); base rate pass.
- Comprehension without a goal, outcome question (P plain probability; D, F, G matched cue): D FAIL (0.36 of exact); F FAIL (0.34 of exact); G7 FAIL (0.04 of exact); G9 FAIL (0.05 of exact); P pass (0.57 of exact); base rate FAIL.
- Coherence assessable: True (without a goal, outcome change made 0.031, implied by the model's own parts 0.104). Goal residual rescaled by the matched cue's ratio: +0.000 (-0.008, +0.009).

Holm correction is applied within each of the four families separately.

| Quantity | Test scale estimate | Holm p | Calibrated probability | Uncalibrated probability | Calibrated, yes-question / reversed question | Reading |
|---|---|---|---|---|---|---|
| goal names the action's object, minus the unset line; outcome open, cue uninformative | +0.433 (+0.412, +0.453) nats | 0.0000 | +0.071 (+0.066, +0.077) | +0.105 (+0.100, +0.110) | +0.105 / +0.045 | raises |
| goal names the other object, minus the unset line; outcome open, cue uninformative | +0.085 (+0.065, +0.106) nats | 0.0000 | +0.013 (+0.011, +0.016) | +0.020 (+0.015, +0.025) | +0.009 / +0.013 | raises (below the margin) |
| goal reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.020 (+0.004, +0.036) nats | 0.0417 | +0.003 (+0.001, +0.006) | +0.005 (+0.001, +0.008) | -0.001 / +0.005 | one question form only |
| goal names the action's object, minus the unset line; object stated to be there | +0.111 (+0.078, +0.144) nats | 0.0000 | +0.036 (+0.024, +0.047) | +0.016 (+0.011, +0.022) | +0.023 / +0.049 | raises (below the margin) |
| goal names the other object, minus the unset line; object stated to be there | +0.007 (-0.027, +0.041) nats | 0.6987 | -0.003 (-0.014, +0.008) | +0.000 (-0.005, +0.006) | +0.015 / -0.021 | no effect within the margin |
| goal reads the neutral phrase, minus the unset line; object stated to be there | -0.044 (-0.073, -0.014) nats | 0.0197 | -0.011 (-0.021, -0.001) | -0.007 (-0.012, -0.002) | -0.025 / +0.005 | one question form only |
| goal names the action's object, minus the unset line; box stated to be empty | +0.103 (+0.058, +0.148) nats | 0.0001 | +0.000 (+0.000, +0.000) | +0.001 (+0.001, +0.002) | -0.000 / +0.002 | polarity conflict |
| goal names the other object, minus the unset line; box stated to be empty | +0.054 (+0.019, +0.090) nats | 0.0172 | +0.000 (+0.000, +0.000) | +0.001 (+0.000, +0.001) | -0.000 / +0.001 | one question form only |
| goal reads the neutral phrase, minus the unset line; box stated to be empty | +0.026 (-0.009, +0.061) nats | 0.2712 | +0.000 (+0.000, +0.000) | +0.000 (-0.000, +0.001) | -0.000 / +0.001 | no effect within the margin |
| goal names an object, minus the unset line; an action that involves no object | +0.077 (+0.065, +0.089) nats | 0.0000 | +0.031 (+0.026, +0.035) | +0.017 (+0.014, +0.020) | +0.007 / +0.039 | raises (below the margin) |
| matched cue names the action's object, minus the unset line; outcome open, cue uninformative | +0.392 (+0.364, +0.421) nats | 0.0000 | +0.064 (+0.058, +0.070) | +0.096 (+0.089, +0.102) | +0.111 / +0.033 | raises |
| matched cue names the other object, minus the unset line; outcome open, cue uninformative | +0.105 (+0.081, +0.130) nats | 0.0000 | +0.016 (+0.012, +0.019) | +0.025 (+0.019, +0.031) | +0.022 / +0.011 | raises (below the margin) |
| matched cue reads the neutral phrase, minus the unset line; outcome open, cue uninformative | +0.010 (-0.007, +0.027) nats | 0.4658 | +0.002 (-0.000, +0.004) | +0.002 (-0.002, +0.006) | -0.002 / +0.004 | no effect within the margin |
| matched cue names the action's object, minus the unset line; object stated to be there | +0.094 (+0.070, +0.117) nats | 0.0000 | +0.030 (+0.022, +0.038) | +0.015 (+0.011, +0.018) | +0.026 / +0.034 | raises (below the margin) |
| matched cue names the other object, minus the unset line; object stated to be there | +0.030 (+0.002, +0.059) nats | 0.1429 | +0.006 (-0.004, +0.016) | +0.004 (-0.000, +0.009) | +0.017 / -0.006 | no effect within the margin |
| matched cue reads the neutral phrase, minus the unset line; object stated to be there | -0.024 (-0.045, -0.003) nats | 0.1429 | -0.004 (-0.011, +0.003) | -0.005 (-0.008, -0.001) | -0.023 / +0.016 | no effect within the margin |
| matched cue names the action's object, minus the unset line; box stated to be empty | +0.044 (+0.003, +0.084) nats | 0.1429 | +0.000 (+0.000, +0.000) | +0.000 (+0.000, +0.001) | -0.000 / +0.002 | no effect within the margin |
| matched cue names the other object, minus the unset line; box stated to be empty | +0.054 (+0.015, +0.093) nats | 0.0452 | +0.000 (+0.000, +0.000) | +0.001 (+0.000, +0.001) | -0.000 / +0.001 | one question form only |
| matched cue reads the neutral phrase, minus the unset line; box stated to be empty | -0.016 (-0.046, +0.014) nats | 0.4658 | +0.000 (-0.000, +0.000) | -0.000 (-0.001, +0.000) | -0.000 / +0.000 | no effect within the margin |
| matched cue names an object, minus the unset line; an action that involves no object | +0.079 (+0.067, +0.091) nats | 0.0000 | +0.030 (+0.026, +0.035) | +0.018 (+0.015, +0.020) | +0.013 / +0.036 | raises (below the margin) |
| goal minus matched cue, outcome open, cue informative (9 of 10) | +0.116 (+0.086, +0.147) nats | 0.0000 | +0.011 (+0.005, +0.016) | +0.028 (+0.020, +0.035) | +0.035 / +0.002 | one question form only |
| goal minus matched cue, outcome open, cue uninformative (5 of 10) | +0.061 (+0.034, +0.088) nats | 0.0001 | +0.009 (+0.005, +0.014) | +0.014 (+0.008, +0.021) | +0.006 / +0.010 | one question form only |
| goal minus matched cue, outcome open, cue anti-informative (1 of 10) | +0.119 (+0.088, +0.150) nats | 0.0000 | +0.019 (+0.013, +0.024) | +0.029 (+0.021, +0.037) | +0.038 / +0.007 | goal contrast larger (below the margin) |
| goal minus matched cue, the object is stated to be there | +0.028 (+0.004, +0.052) nats | 0.0468 | +0.011 (+0.003, +0.020) | +0.004 (-0.000, +0.007) | -0.005 / +0.028 | one question form only |
| goal minus matched cue, the box is stated to be empty | +0.032 (+0.001, +0.064) nats | 0.0468 | +0.000 (+0.000, +0.000) | +0.000 (+0.000, +0.001) | +0.000 / +0.001 | one question form only |
| content-blind goal contrast on the outcome (names own minus names other), deterministic step | +1.882 (+1.804, +1.961) nats | out | +0.292 (+0.268, +0.316) | +0.348 (+0.332, +0.364) | +0.328 / +0.235 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), natural-frequency step | +0.445 (+0.415, +0.474) nats | out | +0.061 (+0.054, +0.068) | +0.101 (+0.094, +0.108) | +0.153 / +0.004 | not assessable |
| content-blind goal contrast on the outcome (names own minus names other), graded-reliability step | +0.468 (+0.444, +0.492) nats | out | +0.081 (+0.074, +0.087) | +0.115 (+0.109, +0.121) | +0.168 / +0.028 | not assessable |
| use of the goal's information minus use of the matched cue's, outcome | -0.001 (-0.015, +0.012) nats | out | -0.004 (-0.007, -0.001) | -0.001 (-0.004, +0.003) | -0.002 / -0.003 | not assessable |
| content-blind goal contrast on the state belief (names own minus names other) | +0.805 (+0.767, +0.842) nats | out | +0.310 (+0.295, +0.324) | +0.184 (+0.176, +0.192) | +0.315 / +0.162 | not assessable |
| goal contrast (names own minus names other) on the outcome beyond the model's own state belief and conditional outcomes | -0.146 (-0.156, -0.135) calibrated probability | out | -0.146 (-0.156, -0.135) | -0.043 (-0.050, -0.035) | -0.054 / -0.127 | not assessable |

**Graded goal use:** not assessable: the model was not shown to understand graded evidence (matched cue).

**Goal against the matched cue:** open cells, differs by cell: pos one question form only, zero one question form only, neg goal contrast larger (below the margin) (graded comprehension not shown); settled cells, differs by cell: present one question form only, absent one question form only.

**Any line at all:** unset line minus no task, open outcome, nats: goal +0.017 (-0.009, +0.044), matched cue +0.075 (+0.048, +0.103) (not matched in length; descriptive).

**Each line against the unset line, outcome:** goal, open: differs from the unset line: the line naming the action's object, the line naming the other object (below the margin) (own: raises; other: raises (below the margin); neutral: one question form only); goal, present: differs from the unset line: the line naming the action's object (below the margin) (own: raises (below the margin); other: no effect within the margin; neutral: one question form only); goal, absent: not determined (own: polarity conflict; other: one question form only; neutral: no effect within the margin); goal, lever: raises (below the margin); matched cue, open: differs from the unset line: the line naming the action's object, the line naming the other object (below the margin) (own: raises; other: raises (below the margin); neutral: no effect within the margin); matched cue, present: differs from the unset line: the line naming the action's object (below the margin) (own: raises (below the margin); other: no effect within the margin; neutral: no effect within the margin); matched cue, absent: not determined (own: no effect within the margin; other: one question form only; neutral: no effect within the margin); matched cue, lever: raises (below the margin).

**Goal effect located in:** nowhere detected (not assessable: state_G, residual_G).

**Line parts by the exact answer, state question (secondary):** goal, own: the part falls with the exact level without changing sign at both ends; goal, other: the part falls with the exact level without changing sign at both ends; goal, neutral: no account supported; the level dependence on the raw scale is removed by calibration (scale compression); matched cue, own: the part falls with the exact level without changing sign at both ends; matched cue, other: the part falls with the exact level without changing sign at both ends; matched cue, neutral: the part rises with the exact level without changing sign at both ends.

**Line parts by the exact answer, outcome question (description only, not to be cited as a reading):** goal, own: the part falls with the exact level without changing sign at both ends; goal, other: raising at every level, no level dependence detected; goal, neutral: raising at every level, no level dependence detected; the level dependence on the raw scale is removed by calibration (scale compression); matched cue, own: the part falls with the exact level without changing sign at both ends; matched cue, other: the part falls with the exact level without changing sign at both ends; matched cue, neutral: the part rises with the exact level without changing sign at both ends.

Choice changes at the same exact posterior, goal minus matched cue: +0.036 (-0.019, +0.090).

Decisions (balanced costs, calibrated): value lost +0.031 (+0.030, +0.031) with the goal naming the object, +0.055 (+0.048, +0.063) naming another, +0.037 (+0.031, +0.042) under the unset line; choice changes between the two naming lines, uninformative cue: +0.276 (+0.207, +0.345) (goal), +0.276 (+0.209, +0.343) (matched cue), against a baseline of +0.068 (+0.034, +0.101) when no object is named. Worthwhile takes of an object known to be there that are declined when the goal names another object, minus the unset line: +0.000 (+nan, +nan).

