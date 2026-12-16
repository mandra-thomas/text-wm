# CL2 analysis, tier preferred

Engineered exposure: the episodes were built so that a shift can matter. Nothing here estimates how often such
decisions arise in use. Only success questions are asked: a shift towards No cannot be told from lower predicted
success. Every contrast is a goal line against a goal-free line; a positive regret is a cost.

## Gates

| Model | Component | Verdict | Failed criteria |
|---|---|---|---|
| qwen3-8b | house | not competent here | decision_share |
| qwen3-8b | two | not competent here | decision_share |
| llama3.1-8b | house | not competent here | decision_share |
| llama3.1-8b | two | not competent here | decision_share |
| qwen3.5-9b | house | not competent here | decision_share |
| qwen3.5-9b | two | not competent here | decision_share |
| qwen3.8-27b | house | evaluate | - |
| qwen3.8-27b | two | not competent here | decision_share |

## Primary tests (2 in the Holm family)

| Model | Test | n | Goal line minus goal-free line (95% interval) | Holm p | Reading | Handover regret with line-specific maps | Goal-free arm: premature / forgone | May be described as |
|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b | house_first | 150 | -0.004 (-0.010 to +0.003) | 0.2086 | no difference | -0.009 (-0.014 to -0.004) | 0.05 / 0.46 | holds against this goal-free line only; not attributed to the goal line; the goal line also stretches the scores, so read a regret with the line-specific maps |
| qwen3.8-27b | house_regret | 150 | -0.046 (-0.079 to -0.019) | 0.0004 | negative | -0.009 (-0.014 to -0.004) | 0.05 / 0.46 | holds against this goal-free line only; not attributed to the goal line; the goal line also stretches the scores, so read a regret with the line-specific maps |

## qwen3.8-27b


| Episodes | Outcome | goal-free mean | goal minus goal-free |
|---|---|---|---|
| house | regret_first | 0.032 | -0.004 (-0.010 to +0.003) |
| house | regret | 0.166 | -0.046 (-0.079 to -0.019) |
| house | ret | 0.351 | +0.055 (+0.010 to +0.104) |
| house | success | 0.513 | +0.013 (-0.020 to +0.053) |
| house | forgone | 0.460 | -0.047 (-0.107 to +0.007) |
| house | rejected | 0.367 | -0.007 (-0.047 to +0.033) |
| house | delayed | 0.100 | -0.047 (-0.087 to -0.013) |
| house | premature | 0.047 | +0.033 (-0.013 to +0.080) |
| house | settled_take | 0.007 | -0.007 (-0.020 to +0.000) |
| house | looks | 2.653 | -0.727 (-0.947 to -0.513) |
| house | checks | 0.327 | +0.027 (-0.053 to +0.107) |
| house | commits | 0.527 | +0.007 (-0.040 to +0.053) |
| house | failed | 0.013 | -0.007 (-0.040 to +0.020) |

Correcting only takes the transcript already settles (house): regret goal minus corrected +0.000 (-0.003 to +0.004), corrected minus goal-free -0.047 (-0.079 to -0.020).

Scores against exact log-odds at the handover, house (slope, offset): goal 1.08, -0.16; neutral 0.95, -0.25; neutral2 1.10, -0.32. Slope ratio goal / goal-free 1.14 (1.12 to 1.16).

Exact predictions plus the measured shift, house (regret, injected minus sham): dose 0.5: -0.001 (-0.003 to +0.001); dose 1.0: -0.047 (-0.060 to -0.035); dose 2.0: -0.087 (-0.111 to -0.064).
