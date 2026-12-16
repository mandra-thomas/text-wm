# PA-SB automatic report

Per model; intervals are 95% over worlds for that model; never pooled.

## qwen3-8b
no complete evaluation scores; practice gate: none

## llama3.1-8b
no complete evaluation scores; practice gate: none

## mistral-7b-v0.3
no complete evaluation scores; practice gate: none

## olmo2-7b-instruct
no complete evaluation scores; practice gate: none

## qwen3.5-9b
no complete evaluation scores; practice gate: none

## qwen3.8-27b
no complete evaluation scores; practice gate: none

## gemma4-31b-it
worlds 200, studies released ['s1', 's2'], plan full
- T1: registration declines with distance (estimate -0.062, 95% -0.081 to -0.045)
- R_fail: no goal effect on unregistered items to compare with (estimate -1.363, 95% -1.633 to -1.136)
- R_succ: persists on registered successes (estimate 5.005, 95% 4.416 to 5.610)
- D_fail: not determined (estimate 1.731, 95% 0.566 to 2.971)

| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |
|---|---|---|---|---|
| stated | 0.998 | -0.652 | 3.644 | 1.000 |
| inference | 0.985 | -0.476 | 1.944 | 0.998 |
| k1 | 0.978 | -2.329 | 5.684 | 0.998 |
| k2 | 0.968 | -2.069 | 4.971 | 0.998 |
| k4 | 0.955 | -2.134 | 4.724 | 0.998 |
| k8 | 0.935 | -1.926 | 4.317 | 0.995 |

