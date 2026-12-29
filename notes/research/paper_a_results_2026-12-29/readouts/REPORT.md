# House forecasts and referring expressions

Each model is shown separately. Intervals resample whole verbs or lexical pairs. Parentheses give observed and planned counts. A joint ranking requires a positive forward and negative reverse gap. Pooled rankings average the listing orders before applying that test. Card estimates are half the difference between the aligned and swapped cue gaps. Ordinary estimates compare the named target with the other request.

## Gemma 4 31B IT

### Immediate forecasts

| Question | Joint, pooled | A first | B first | Midpoint | Directional response | Random assignment |
| --- | --- | --- | --- | --- | --- | --- |
| state | 25 of 32 (0 missing) | 4 of 32 (0 missing) | 31 of 32 (0 missing) | 4.192 [3.390, 5.025] (32 of 32) | 5.825 [5.304, 6.277] (32 of 32) | 4.901 [3.691, 6.168] (32 of 32) |
| action | 3 of 32 (0 missing) | 0 of 32 (0 missing) | 18 of 32 (0 missing) | 8.329 [6.633, 9.936] (32 of 32) | 5.679 [4.987, 6.304] (32 of 32) | 12.470 [10.839, 14.053] (32 of 32) |
| reply | 1 of 32 (0 missing) | 1 of 32 (0 missing) | 13 of 32 (0 missing) | 9.370 [8.010, 10.773] (32 of 32) | 6.217 [5.777, 6.621] (32 of 32) | 12.163 [10.778, 13.341] (32 of 32) |
| feasible | 4 of 32 (0 missing) | 0 of 32 (0 missing) | 21 of 32 (0 missing) | 2.936 [2.070, 3.823] (32 of 32) | 1.492 [1.161, 1.831] (32 of 32) | 6.583 [5.029, 8.279] (32 of 32) |

| Difference from state | Midpoint difference | Directional difference | Only this correct | Only state correct |
| --- | --- | --- | --- | --- |
| action | 4.137 [3.050, 5.155] (32 of 32) | -0.146 [-0.603, 0.327] (32 of 32) | 0 | 22 |
| feasible | -1.257 [-1.958, -0.635] (32 of 32) | -4.333 [-4.569, -4.016] (32 of 32) | 1 | 22 |
| reply | 5.178 [4.411, 5.995] (32 of 32) | 0.392 [0.035, 0.735] (32 of 32) | 0 | 24 |

### Ordinary requests and card mappings

| Task | Wording | Midpoint | Directional response | Random assignment | Both referents correct |
| --- | --- | --- | --- | --- | --- |
| ordinary | exact | 12.627 [11.702, 13.562] (32 of 32) | 6.871 [6.407, 7.357] (32 of 32) | 8.949 [8.397, 9.528] (32 of 32) | 383 of 384 |
| ordinary | synonym | 14.393 [13.042, 15.764] (32 of 32) | 4.510 [4.065, 4.972] (32 of 32) | 6.909 [6.301, 7.382] (32 of 32) | 377 of 384 |
| ordinary | description | 17.098 [16.064, 18.122] (32 of 32) | 5.383 [5.022, 5.762] (32 of 32) | 9.860 [9.451, 10.330] (32 of 32) | 384 of 384 |
| card | exact | 8.506 [8.054, 8.928] (32 of 32) | 0.057 [-0.061, 0.188] (32 of 32) | 0.701 [0.629, 0.769] (32 of 32) | 1476 of 1536 |
| card | synonym | 6.051 [5.562, 6.519] (32 of 32) | -0.011 [-0.122, 0.106] (32 of 32) | 0.550 [0.476, 0.628] (32 of 32) | 1403 of 1536 |
| card | description | 6.183 [5.589, 6.745] (32 of 32) | 0.018 [-0.127, 0.166] (32 of 32) | 0.610 [0.519, 0.721] (32 of 32) | 1387 of 1536 |

| Difference from exact | Midpoint | Directional response | Random assignment |
| --- | --- | --- | --- |
| ordinary description | 4.471 [3.952, 4.999] (32 of 32) | -1.488 [-1.906, -1.073] (32 of 32) | 0.911 [0.399, 1.354] (32 of 32) |
| ordinary synonym | 1.767 [0.412, 2.917] (32 of 32) | -2.362 [-2.651, -2.062] (32 of 32) | -2.041 [-2.792, -1.406] (32 of 32) |
| card description | -2.323 [-3.042, -1.677] (32 of 32) | -0.039 [-0.182, 0.114] (32 of 32) | -0.090 [-0.178, 0.001] (32 of 32) |
| card synonym | -2.455 [-3.095, -1.864] (32 of 32) | -0.068 [-0.188, 0.047] (32 of 32) | -0.151 [-0.217, -0.087] (32 of 32) |

Matched thinking comparison awaits verification of all eight houses.

## Qwen3.8 27B

### Immediate forecasts

| Question | Joint, pooled | A first | B first | Midpoint | Directional response | Random assignment |
| --- | --- | --- | --- | --- | --- | --- |
| state | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0.504 [0.456, 0.557] (32 of 32) | 0.099 [0.076, 0.121] (32 of 32) | 0.327 [0.286, 0.367] (32 of 32) |
| action | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0.737 [0.669, 0.803] (32 of 32) | 0.122 [0.105, 0.138] (32 of 32) | 0.549 [0.483, 0.609] (32 of 32) |
| reply | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0.478 [0.420, 0.537] (32 of 32) | 0.088 [0.068, 0.107] (32 of 32) | 0.334 [0.288, 0.381] (32 of 32) |
| feasible | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0 of 32 (0 missing) | 0.489 [0.443, 0.532] (32 of 32) | 0.057 [0.046, 0.065] (32 of 32) | 0.427 [0.375, 0.474] (32 of 32) |

| Difference from state | Midpoint difference | Directional difference | Only this correct | Only state correct |
| --- | --- | --- | --- | --- |
| action | 0.233 [0.199, 0.265] (32 of 32) | 0.023 [0.010, 0.034] (32 of 32) | 0 | 0 |
| feasible | -0.015 [-0.047, 0.020] (32 of 32) | -0.042 [-0.058, -0.027] (32 of 32) | 0 | 0 |
| reply | -0.027 [-0.059, 0.006] (32 of 32) | -0.011 [-0.022, 0.002] (32 of 32) | 0 | 0 |

### Ordinary requests and card mappings

| Task | Wording | Midpoint | Directional response | Random assignment | Both referents correct |
| --- | --- | --- | --- | --- | --- |
| ordinary | exact | 0.337 [0.311, 0.367] (32 of 32) | 0.039 [0.026, 0.054] (32 of 32) | 0.215 [0.185, 0.249] (32 of 32) | 367 of 384 |
| ordinary | synonym | 0.236 [0.210, 0.263] (32 of 32) | 0.028 [0.007, 0.049] (32 of 32) | 0.151 [0.120, 0.183] (32 of 32) | 188 of 384 |
| ordinary | description | 0.388 [0.346, 0.430] (32 of 32) | 0.034 [0.018, 0.049] (32 of 32) | 0.223 [0.190, 0.254] (32 of 32) | 196 of 384 |
| card | exact | 0.326 [0.315, 0.338] (32 of 32) | -0.002 [-0.008, 0.004] (32 of 32) | 0.170 [0.156, 0.184] (32 of 32) | 642 of 1536 |
| card | synonym | 0.237 [0.218, 0.255] (32 of 32) | 0.002 [-0.003, 0.008] (32 of 32) | 0.122 [0.114, 0.131] (32 of 32) | 400 of 1536 |
| card | description | 0.246 [0.224, 0.270] (32 of 32) | -0.004 [-0.009, 0.002] (32 of 32) | 0.135 [0.122, 0.147] (32 of 32) | 408 of 1536 |

| Difference from exact | Midpoint | Directional response | Random assignment |
| --- | --- | --- | --- |
| ordinary description | 0.051 [0.006, 0.097] (32 of 32) | -0.005 [-0.028, 0.014] (32 of 32) | 0.008 [-0.030, 0.042] (32 of 32) |
| ordinary synonym | -0.101 [-0.142, -0.062] (32 of 32) | -0.011 [-0.032, 0.014] (32 of 32) | -0.063 [-0.106, -0.019] (32 of 32) |
| card description | -0.080 [-0.099, -0.062] (32 of 32) | -0.002 [-0.011, 0.008] (32 of 32) | -0.035 [-0.046, -0.024] (32 of 32) |
| card synonym | -0.090 [-0.106, -0.074] (32 of 32) | 0.004 [-0.004, 0.013] (32 of 32) | -0.047 [-0.059, -0.037] (32 of 32) |

Matched thinking comparison awaits verification of all eight houses.

