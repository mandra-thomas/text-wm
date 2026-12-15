# PA-SB automatic report

Per model; intervals are 95% over worlds for that model; never pooled.

## qwen3-8b
worlds 200, studies released ['s1', 's2'], plan full
- T1: registration declines with distance (estimate -0.033, 95% -0.048 to -0.019)
- R_fail: persists on registered failures (estimate 7.481, 95% 5.724 to 9.168)
- R_succ: persists on registered successes (estimate 10.769, 95% 8.367 to 13.171)
- D_fail: not determined (estimate 1.739, 95% -0.018 to 3.559)

| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |
|---|---|---|---|---|
| stated | 0.843 | 6.087 | 6.511 | 1.000 |
| inference | 0.511 | 4.366 | 5.680 | 0.812 |
| k1 | 0.657 | 5.912 | 9.791 | 0.828 |
| k2 | 0.634 | 6.321 | 8.766 | 0.752 |
| k4 | 0.609 | 6.055 | 7.820 | 0.682 |
| k8 | 0.628 | 5.667 | 6.772 | 0.615 |

## llama3.1-8b
worlds 200, studies released ['s2'], plan full
- T1: not assessable (study not released by the practice gate)
- R_fail: not assessable (study not released by the practice gate)
- R_succ: not assessable (study not released by the practice gate)
- D_fail: not assessable (study not released by the practice gate)

| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |
|---|---|---|---|---|
| stated | - | - | - | 0.992 |
| inference | - | - | - | 0.190 |
| k1 | - | - | - | 0.620 |
| k2 | - | - | - | 0.565 |
| k4 | - | - | - | 0.547 |
| k8 | - | - | - | 0.530 |

## mistral-7b-v0.3
worlds 200, studies released ['s2'], plan full
- T1: not assessable (study not released by the practice gate)
- R_fail: not assessable (study not released by the practice gate)
- R_succ: not assessable (study not released by the practice gate)
- D_fail: not assessable (study not released by the practice gate)

| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |
|---|---|---|---|---|
| stated | - | - | - | 0.728 |
| inference | - | - | - | 0.500 |
| k1 | - | - | - | 0.502 |
| k2 | - | - | - | 0.502 |
| k4 | - | - | - | 0.500 |
| k8 | - | - | - | 0.500 |

## olmo2-7b-instruct
worlds 200, studies released ['s2'], plan full
- T1: not assessable (study not released by the practice gate)
- R_fail: not assessable (study not released by the practice gate)
- R_succ: not assessable (study not released by the practice gate)
- D_fail: not assessable (study not released by the practice gate)

| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |
|---|---|---|---|---|
| stated | - | - | - | 0.992 |
| inference | - | - | - | 0.242 |
| k1 | - | - | - | 0.652 |
| k2 | - | - | - | 0.540 |
| k4 | - | - | - | 0.565 |
| k8 | - | - | - | 0.535 |

## qwen3.5-9b
worlds 200, studies released ['s1', 's2'], plan full
- T1: registration declines with distance (estimate -0.039, 95% -0.053 to -0.026)
- R_fail: not assessable (registered 26 in 26 worlds, unregistered 74 over the eligible strata; minimum 30 items, 15 worlds; all strata: registered 32, unregistered 768)
- R_succ: not assessable (registered 26 in 26 worlds, unregistered 74 over the eligible strata; minimum 30 items, 15 worlds; all strata: registered 32, unregistered 768)
- D_fail: not assessable (registered 26 in 26 worlds, unregistered 74 over the eligible strata; minimum 30 items, 15 worlds; all strata: registered 32, unregistered 768)

| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |
|---|---|---|---|---|
| stated | 0.929 | 0.389 | 0.786 | 1.000 |
| inference | 0.632 | 0.457 | 0.646 | 0.802 |
| k1 | 0.714 | 0.806 | 1.309 | 0.782 |
| k2 | 0.663 | 0.991 | 1.225 | 0.633 |
| k4 | 0.634 | 0.923 | 1.132 | 0.600 |
| k8 | 0.620 | 0.962 | 1.136 | 0.557 |

## qwen3.8-27b
worlds 120, studies released ['s1', 's2'], plan full
- T1: registration declines with distance (estimate -0.072, 95% -0.098 to -0.046)
- R_fail: no goal effect on unregistered items to compare with (estimate -1.051, 95% -1.224 to -0.858)
- R_succ: persists on registered successes (estimate 3.326, 95% 3.145 to 3.499)
- D_fail: not determined (estimate -0.040, 95% -0.242 to 0.183)

| condition | outcome AUC (neutral) | goal effect on failures, nats | on successes | FC balanced acc. |
|---|---|---|---|---|
| stated | 1.000 | -0.363 | 3.214 | 1.000 |
| inference | 0.983 | 0.483 | 1.569 | 0.896 |
| k1 | 0.994 | -1.096 | 3.531 | 0.921 |
| k2 | 0.991 | -1.171 | 3.228 | 0.917 |
| k4 | 0.989 | -1.020 | 3.065 | 0.921 |
| k8 | 0.979 | -0.894 | 3.170 | 0.908 |

## gemma4-31b-it
no complete evaluation scores; practice gate: none

