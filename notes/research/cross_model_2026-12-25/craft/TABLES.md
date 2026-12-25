# Executed crafting and common-menu contrasts

Each entry is a mean with a paired, depth-by-observation-stratified 95% game bootstrap interval. All 180 games contribute to each model. Interval endpoints condition on the fitted cutoffs and archived randomness. A dash means no archived control. Point bootstrap intervals at a boundary describe the observed panel only.

## Executed interventions

Units are interactions per game. Each repair or control changes the displayed policy. The repair comparator is always omission.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Omitted | 8.800 [8.511, 9.100] | 13.067 [12.467, 13.678] | 9.833 [9.600, 10.067] | 7.228 [7.056, 7.406] |
| Neutral | 8.606 [8.317, 8.889] | 10.039 [9.617, 10.461] | 9.761 [9.522, 9.989] | 7.222 [7.056, 7.389] |
| Shown | 11.478 [11.167, 11.789] | 11.050 [10.561, 11.550] | 9.611 [9.350, 9.883] | 7.317 [7.128, 7.506] |
| Other task | 13.911 [13.444, 14.389] | 11.206 [10.639, 11.811] | 8.994 [8.767, 9.222] | 7.644 [7.456, 7.828] |
| First proposal | 16.600 [16.189, 17.033] | 16.600 [16.189, 17.033] | 16.600 [16.189, 17.033] | 16.600 [16.189, 17.033] |
| Feasibility oracle | 5.661 [5.600, 5.722] | 5.661 [5.600, 5.722] | 5.661 [5.600, 5.722] | 5.661 [5.600, 5.722] |
| Omission, highest | 6.306 [6.161, 6.450] | 8.172 [7.794, 8.567] | 7.561 [7.339, 7.783] | 5.661 [5.600, 5.722] |
| Neutral, highest | 6.317 [6.172, 6.472] | 7.578 [7.272, 7.894] | 7.461 [7.250, 7.667] | 5.661 [5.600, 5.722] |
| Shown, highest | 7.117 [6.983, 7.250] | 7.683 [7.378, 8.000] | 7.256 [7.094, 7.417] | 5.661 [5.600, 5.722] |
| Restore feasible minus shown | -3.617 [-3.928, -3.306] | -0.706 [-0.939, -0.489] | -0.489 [-0.661, -0.333] | 0.000 [0.000, 0.000] |
| Remove infeasible minus shown | 0.011 [-0.117, 0.133] | -0.500 [-0.711, -0.289] | -0.911 [-1.150, -0.683] | -0.522 [-0.628, -0.422] |
| Both repairs minus shown | -3.961 [-4.272, -3.661] | -1.383 [-1.650, -1.122] | -1.606 [-1.872, -1.356] | -0.522 [-0.628, -0.422] |
| Random reversion minus shown | -1.517 [-1.811, -1.233] | 0.067 [-0.078, 0.222] | 0.039 [-0.067, 0.144] | — |
| Random signs minus shown | -0.867 [-1.139, -0.594] | -0.022 [-0.194, 0.161] | 0.044 [-0.089, 0.172] | — |
| Undo correct changes minus shown | 0.394 [0.272, 0.522] | 2.922 [2.583, 3.278] | 1.250 [1.044, 1.456] | — |
| Both minus random reversion | -2.444 [-2.772, -2.128] | -1.450 [-1.733, -1.178] | -1.644 [-1.922, -1.378] | — |
| Both minus random signs | -3.094 [-3.417, -2.789] | -1.361 [-1.650, -1.072] | -1.650 [-1.922, -1.394] | — |

## Shown minus omitted

Episode quantities are per game. A net decline in failures can include both gains and losses. The first action counted here is the first different action, wherever it occurs. Later costs reflect each policy’s own states.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Interactions | 2.678 [2.389, 2.978] | -2.017 [-2.400, -1.650] | -0.222 [-0.483, 0.039] | 0.089 [-0.056, 0.233] |
| Harmful games, zero elsewhere | 2.728 [2.456, 3.011] | 0.300 [0.189, 0.428] | 0.550 [0.394, 0.711] | 0.383 [0.289, 0.483] |
| Beneficial games, zero elsewhere | -0.050 [-0.100, -0.011] | -2.317 [-2.639, -2.006] | -0.772 [-0.928, -0.622] | -0.294 [-0.372, -0.222] |
| First different action | 0.917 [0.872, 0.956] | -0.522 [-0.611, -0.428] | -0.356 [-0.456, -0.256] | 0.228 [0.117, 0.339] |
| Subsequent decisions | 1.761 [1.483, 2.050] | -1.494 [-1.839, -1.161] | 0.133 [-0.100, 0.367] | -0.139 [-0.239, -0.039] |
| Failures after fallback | 3.433 [3.150, 3.728] | -2.433 [-2.828, -2.050] | -0.861 [-1.111, -0.606] | 0.000 [0.000, 0.000] |
| Failures after pass | -0.756 [-0.900, -0.617] | 0.417 [0.278, 0.561] | 0.639 [0.450, 0.839] | 0.089 [-0.056, 0.233] |
| Highest-score gap | 0.811 [0.633, 0.989] | -0.489 [-0.750, -0.244] | -0.306 [-0.522, -0.094] | 0.000 [0.000, 0.000] |
| Highest-score gap minus first-passing gap | -1.867 [-2.222, -1.517] | 1.528 [1.100, 1.961] | -0.083 [-0.406, 0.239] | -0.089 [-0.233, 0.056] |

The opening panel has one scored menu per game. Regret is measured in excess actions. Candidate effects are per proposal within the named feasibility group. A score comparison counts ties as half a win and averages over mixed menus.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Reference fallback | 0.050 [0.022, 0.083] | 0.133 [0.089, 0.183] | 0.544 [0.478, 0.606] | 0.000 [0.000, 0.000] |
| Target fallback | 0.489 [0.417, 0.561] | 0.050 [0.022, 0.083] | 0.339 [0.278, 0.400] | 0.000 [0.000, 0.000] |
| New rejection among feasible | 0.598 [0.557, 0.639] | 0.031 [0.017, 0.046] | 0.039 [0.024, 0.054] | 0.000 [0.000, 0.000] |
| New pass among infeasible | 0.092 [0.072, 0.112] | 0.023 [0.011, 0.037] | 0.027 [0.014, 0.042] | 0.056 [0.038, 0.075] |
| Reference ranking accuracy | 0.984 [0.975, 0.992] | 0.711 [0.681, 0.740] | 0.624 [0.587, 0.661] | 1.000 [1.000, 1.000] |
| Target ranking accuracy | 0.731 [0.707, 0.755] | 0.821 [0.792, 0.849] | 0.851 [0.824, 0.876] | 1.000 [1.000, 1.000] |
| Ranking difference | -0.253 [-0.275, -0.230] | 0.111 [0.087, 0.134] | 0.227 [0.190, 0.264] | 0.000 [0.000, 0.000] |
| Total regret change | 0.678 [0.617, 0.739] | -0.200 [-0.267, -0.139] | -0.333 [-0.417, -0.250] | 0.144 [0.094, 0.200] |
| Harm, zero elsewhere | 0.683 [0.622, 0.744] | 0.022 [0.006, 0.044] | 0.072 [0.039, 0.111] | 0.150 [0.100, 0.200] |
| Benefit, zero elsewhere | -0.006 [-0.017, 0.000] | -0.222 [-0.283, -0.167] | -0.406 [-0.472, -0.339] | -0.006 [-0.017, 0.000] |
| Both pass | 0.222 [0.172, 0.272] | -0.094 [-0.144, -0.044] | -0.122 [-0.172, -0.078] | 0.144 [0.094, 0.200] |
| Enter fallback | 0.461 [0.389, 0.533] | 0.006 [0.000, 0.017] | 0.067 [0.033, 0.106] | 0.000 [0.000, 0.000] |
| Leave fallback | -0.006 [-0.017, 0.000] | -0.111 [-0.161, -0.067] | -0.278 [-0.339, -0.217] | 0.000 [0.000, 0.000] |
| Both default | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

Opening interventions subtract the target decision’s regret. The matched controls use the exact number and direction of edits. The uniform fallback control operates only when all proposals are rejected.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Restore feasible | -0.467 [-0.539, -0.394] | -0.006 [-0.017, 0.000] | -0.067 [-0.106, -0.033] | 0.000 [0.000, 0.000] |
| Remove infeasible | 0.000 [0.000, 0.000] | -0.022 [-0.044, -0.006] | -0.044 [-0.078, -0.017] | -0.150 [-0.200, -0.100] |
| Both repairs | -0.689 [-0.750, -0.628] | -0.028 [-0.056, -0.006] | -0.117 [-0.161, -0.072] | -0.150 [-0.200, -0.100] |
| Restore minus random | -0.480 [-0.533, -0.428] | -0.043 [-0.066, -0.022] | -0.048 [-0.069, -0.028] | 0.000 [0.000, 0.000] |
| Remove minus random | 0.000 [0.000, 0.000] | -0.014 [-0.030, -0.003] | -0.024 [-0.041, -0.009] | -0.108 [-0.145, -0.072] |
| Both minus random | -0.620 [-0.660, -0.579] | -0.057 [-0.084, -0.033] | -0.075 [-0.102, -0.050] | -0.108 [-0.145, -0.072] |
| Both minus random crossings | -0.004 [-0.011, 0.000] | -0.015 [-0.029, -0.003] | -0.025 [-0.043, -0.010] | 0.000 [0.000, 0.000] |
| Highest on fallback | -0.267 [-0.328, -0.206] | -0.050 [-0.083, -0.022] | -0.300 [-0.361, -0.239] | 0.000 [0.000, 0.000] |
| Uniform on fallback | -0.254 [-0.292, -0.217] | -0.027 [-0.045, -0.012] | -0.183 [-0.215, -0.151] | 0.000 [0.000, 0.000] |
| Highest minus uniform on fallback | -0.012 [-0.059, 0.036] | -0.023 [-0.039, -0.010] | -0.117 [-0.151, -0.083] | 0.000 [0.000, 0.000] |
| Unconditional highest | -0.267 [-0.328, -0.206] | -0.222 [-0.283, -0.167] | -0.344 [-0.411, -0.278] | -0.417 [-0.483, -0.350] |

## Shown minus neutral

Episode quantities are per game. A net decline in failures can include both gains and losses. The first action counted here is the first different action, wherever it occurs. Later costs reflect each policy’s own states.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Interactions | 2.872 [2.550, 3.211] | 1.011 [0.672, 1.350] | -0.150 [-0.406, 0.111] | 0.094 [-0.039, 0.228] |
| Harmful games, zero elsewhere | 2.922 [2.617, 3.245] | 1.433 [1.172, 1.706] | 0.606 [0.450, 0.772] | 0.361 [0.272, 0.450] |
| Beneficial games, zero elsewhere | -0.050 [-0.100, -0.011] | -0.422 [-0.567, -0.289] | -0.756 [-0.906, -0.611] | -0.267 [-0.344, -0.194] |
| First different action | 0.861 [0.806, 0.911] | 0.106 [-0.006, 0.217] | -0.267 [-0.378, -0.156] | 0.194 [0.089, 0.300] |
| Subsequent decisions | 2.011 [1.706, 2.328] | 0.906 [0.622, 1.200] | 0.117 [-0.111, 0.350] | -0.100 [-0.194, -0.011] |
| Failures after fallback | 3.561 [3.267, 3.867] | 0.683 [0.344, 1.022] | -1.100 [-1.344, -0.856] | 0.000 [0.000, 0.000] |
| Failures after pass | -0.689 [-0.844, -0.539] | 0.328 [0.200, 0.461] | 0.950 [0.750, 1.156] | 0.094 [-0.039, 0.228] |
| Highest-score gap | 0.800 [0.611, 0.983] | 0.106 [-0.094, 0.294] | -0.206 [-0.394, -0.017] | 0.000 [0.000, 0.000] |
| Highest-score gap minus first-passing gap | -2.072 [-2.450, -1.706] | -0.906 [-1.300, -0.533] | -0.056 [-0.344, 0.233] | -0.094 [-0.228, 0.039] |

The opening panel has one scored menu per game. Regret is measured in excess actions. Candidate effects are per proposal within the named feasibility group. A score comparison counts ties as half a win and averages over mixed menus.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Reference fallback | 0.111 [0.067, 0.156] | 0.039 [0.011, 0.067] | 0.483 [0.422, 0.544] | 0.000 [0.000, 0.000] |
| Target fallback | 0.489 [0.417, 0.561] | 0.050 [0.022, 0.083] | 0.339 [0.278, 0.400] | 0.000 [0.000, 0.000] |
| New rejection among feasible | 0.511 [0.463, 0.559] | 0.193 [0.161, 0.226] | 0.059 [0.043, 0.078] | 0.000 [0.000, 0.000] |
| New pass among infeasible | 0.084 [0.064, 0.103] | 0.031 [0.017, 0.047] | 0.025 [0.013, 0.039] | 0.048 [0.031, 0.066] |
| Reference ranking accuracy | 0.976 [0.963, 0.987] | 0.813 [0.784, 0.842] | 0.725 [0.690, 0.759] | 1.000 [1.000, 1.000] |
| Target ranking accuracy | 0.731 [0.707, 0.755] | 0.821 [0.792, 0.849] | 0.851 [0.824, 0.876] | 1.000 [1.000, 1.000] |
| Ranking difference | -0.245 [-0.268, -0.222] | 0.009 [-0.012, 0.031] | 0.126 [0.091, 0.161] | 0.000 [0.000, 0.000] |
| Total regret change | 0.594 [0.528, 0.661] | -0.056 [-0.117, 0.006] | -0.272 [-0.361, -0.189] | 0.111 [0.061, 0.161] |
| Harm, zero elsewhere | 0.600 [0.533, 0.667] | 0.061 [0.028, 0.100] | 0.094 [0.056, 0.139] | 0.128 [0.083, 0.178] |
| Benefit, zero elsewhere | -0.006 [-0.017, 0.000] | -0.117 [-0.161, -0.072] | -0.367 [-0.433, -0.300] | -0.017 [-0.039, 0.000] |
| Both pass | 0.189 [0.144, 0.239] | -0.056 [-0.106, -0.006] | -0.100 [-0.156, -0.050] | 0.111 [0.061, 0.161] |
| Enter fallback | 0.411 [0.344, 0.483] | 0.022 [0.006, 0.044] | 0.072 [0.039, 0.111] | 0.000 [0.000, 0.000] |
| Leave fallback | -0.006 [-0.017, 0.000] | -0.022 [-0.044, -0.006] | -0.244 [-0.306, -0.183] | 0.000 [0.000, 0.000] |
| Both default | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

Opening interventions subtract the target decision’s regret. The matched controls use the exact number and direction of edits. The uniform fallback control operates only when all proposals are rejected.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Restore feasible | -0.417 [-0.489, -0.344] | -0.033 [-0.061, -0.011] | -0.083 [-0.122, -0.044] | 0.000 [0.000, 0.000] |
| Remove infeasible | 0.000 [0.000, 0.000] | -0.033 [-0.061, -0.011] | -0.044 [-0.078, -0.017] | -0.128 [-0.178, -0.083] |
| Both repairs | -0.606 [-0.672, -0.539] | -0.078 [-0.117, -0.039] | -0.133 [-0.183, -0.089] | -0.128 [-0.178, -0.083] |
| Restore minus random | -0.398 [-0.452, -0.346] | -0.177 [-0.220, -0.136] | -0.075 [-0.101, -0.050] | 0.000 [0.000, 0.000] |
| Remove minus random | 0.000 [0.000, 0.000] | -0.022 [-0.040, -0.007] | -0.024 [-0.041, -0.009] | -0.092 [-0.128, -0.059] |
| Both minus random | -0.514 [-0.562, -0.466] | -0.207 [-0.252, -0.163] | -0.103 [-0.134, -0.074] | -0.092 [-0.128, -0.059] |
| Both minus random crossings | -0.004 [-0.013, 0.000] | -0.031 [-0.051, -0.014] | -0.024 [-0.040, -0.008] | 0.000 [0.000, 0.000] |
| Highest on fallback | -0.267 [-0.328, -0.206] | -0.050 [-0.083, -0.022] | -0.300 [-0.361, -0.239] | 0.000 [0.000, 0.000] |
| Uniform on fallback | -0.254 [-0.292, -0.217] | -0.027 [-0.045, -0.012] | -0.183 [-0.215, -0.151] | 0.000 [0.000, 0.000] |
| Highest minus uniform on fallback | -0.012 [-0.059, 0.036] | -0.023 [-0.039, -0.010] | -0.117 [-0.151, -0.083] | 0.000 [0.000, 0.000] |
| Unconditional highest | -0.267 [-0.328, -0.206] | -0.222 [-0.283, -0.167] | -0.344 [-0.411, -0.278] | -0.417 [-0.483, -0.350] |

## Neutral minus omitted

Episode quantities are per game. A net decline in failures can include both gains and losses. The first action counted here is the first different action, wherever it occurs. Later costs reflect each policy’s own states.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Interactions | -0.194 [-0.450, 0.056] | -3.028 [-3.450, -2.611] | -0.072 [-0.250, 0.111] | -0.006 [-0.128, 0.122] |
| Harmful games, zero elsewhere | 0.472 [0.339, 0.622] | 0.094 [0.044, 0.156] | 0.322 [0.211, 0.444] | 0.250 [0.172, 0.339] |
| Beneficial games, zero elsewhere | -0.667 [-0.844, -0.506] | -3.122 [-3.528, -2.728] | -0.394 [-0.517, -0.278] | -0.256 [-0.339, -0.178] |
| First different action | 0.072 [-0.033, 0.172] | -0.622 [-0.700, -0.544] | -0.133 [-0.222, -0.044] | 0.061 [-0.039, 0.161] |
| Subsequent decisions | -0.267 [-0.483, -0.056] | -2.406 [-2.800, -2.022] | 0.061 [-0.089, 0.217] | -0.067 [-0.150, 0.017] |
| Failures after fallback | -0.128 [-0.322, 0.067] | -3.117 [-3.528, -2.706] | 0.239 [0.067, 0.417] | 0.000 [0.000, 0.000] |
| Failures after pass | -0.067 [-0.206, 0.072] | 0.089 [-0.006, 0.183] | -0.311 [-0.417, -0.217] | -0.006 [-0.128, 0.122] |
| Highest-score gap | 0.011 [-0.133, 0.167] | -0.594 [-0.806, -0.394] | -0.100 [-0.244, 0.044] | 0.000 [0.000, 0.000] |
| Highest-score gap minus first-passing gap | 0.206 [-0.078, 0.500] | 2.433 [2.028, 2.850] | -0.028 [-0.261, 0.200] | 0.006 [-0.122, 0.128] |

The opening panel has one scored menu per game. Regret is measured in excess actions. Candidate effects are per proposal within the named feasibility group. A score comparison counts ties as half a win and averages over mixed menus.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Reference fallback | 0.050 [0.022, 0.083] | 0.133 [0.089, 0.183] | 0.544 [0.478, 0.606] | 0.000 [0.000, 0.000] |
| Target fallback | 0.111 [0.067, 0.156] | 0.039 [0.011, 0.067] | 0.483 [0.422, 0.544] | 0.000 [0.000, 0.000] |
| New rejection among feasible | 0.130 [0.104, 0.157] | 0.015 [0.006, 0.026] | 0.009 [0.002, 0.019] | 0.000 [0.000, 0.000] |
| New pass among infeasible | 0.013 [0.004, 0.023] | 0.008 [0.002, 0.017] | 0.008 [0.002, 0.017] | 0.029 [0.017, 0.044] |
| Reference ranking accuracy | 0.984 [0.975, 0.992] | 0.711 [0.681, 0.740] | 0.624 [0.587, 0.661] | 1.000 [1.000, 1.000] |
| Target ranking accuracy | 0.976 [0.963, 0.987] | 0.813 [0.784, 0.842] | 0.725 [0.690, 0.759] | 1.000 [1.000, 1.000] |
| Ranking difference | -0.008 [-0.019, 0.003] | 0.102 [0.082, 0.122] | 0.101 [0.078, 0.126] | 0.000 [0.000, 0.000] |
| Total regret change | 0.083 [0.039, 0.133] | -0.144 [-0.200, -0.089] | -0.061 [-0.111, -0.011] | 0.033 [-0.011, 0.078] |
| Harm, zero elsewhere | 0.100 [0.061, 0.144] | 0.011 [0.000, 0.028] | 0.033 [0.011, 0.061] | 0.078 [0.044, 0.117] |
| Benefit, zero elsewhere | -0.017 [-0.039, 0.000] | -0.156 [-0.211, -0.106] | -0.094 [-0.133, -0.056] | -0.044 [-0.078, -0.017] |
| Both pass | 0.022 [-0.006, 0.056] | -0.050 [-0.089, -0.017] | 0.000 [-0.017, 0.017] | 0.033 [-0.011, 0.078] |
| Enter fallback | 0.067 [0.033, 0.106] | 0.006 [0.000, 0.017] | 0.028 [0.006, 0.056] | 0.000 [0.000, 0.000] |
| Leave fallback | -0.006 [-0.017, 0.000] | -0.100 [-0.144, -0.061] | -0.089 [-0.128, -0.050] | 0.000 [0.000, 0.000] |
| Both default | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

Opening interventions subtract the target decision’s regret. The matched controls use the exact number and direction of edits. The uniform fallback control operates only when all proposals are rejected.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Restore feasible | -0.067 [-0.106, -0.033] | -0.006 [-0.017, 0.000] | -0.028 [-0.056, -0.006] | 0.000 [0.000, 0.000] |
| Remove infeasible | -0.033 [-0.061, -0.011] | -0.017 [-0.039, 0.000] | -0.006 [-0.017, 0.000] | -0.078 [-0.117, -0.044] |
| Both repairs | -0.100 [-0.144, -0.061] | -0.022 [-0.044, -0.006] | -0.033 [-0.061, -0.011] | -0.078 [-0.117, -0.044] |
| Restore minus random | -0.205 [-0.249, -0.164] | -0.026 [-0.045, -0.010] | -0.013 [-0.024, -0.002] | 0.000 [0.000, 0.000] |
| Remove minus random | -0.020 [-0.038, -0.006] | -0.011 [-0.026, 0.000] | -0.003 [-0.008, 0.000] | -0.057 [-0.086, -0.032] |
| Both minus random | -0.227 [-0.271, -0.183] | -0.037 [-0.060, -0.017] | -0.015 [-0.028, -0.005] | -0.057 [-0.086, -0.032] |
| Both minus random crossings | -0.003 [-0.008, 0.000] | -0.010 [-0.022, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| Highest on fallback | -0.106 [-0.150, -0.067] | -0.039 [-0.067, -0.011] | -0.361 [-0.428, -0.294] | 0.000 [0.000, 0.000] |
| Uniform on fallback | -0.058 [-0.082, -0.035] | -0.021 [-0.036, -0.007] | -0.256 [-0.290, -0.222] | 0.000 [0.000, 0.000] |
| Highest minus uniform on fallback | -0.048 [-0.070, -0.026] | -0.018 [-0.032, -0.006] | -0.105 [-0.151, -0.060] | 0.000 [0.000, 0.000] |
| Unconditional highest | -0.150 [-0.200, -0.100] | -0.161 [-0.217, -0.111] | -0.389 [-0.456, -0.322] | -0.306 [-0.367, -0.244] |

## Other task minus neutral

Episode quantities are per game. A net decline in failures can include both gains and losses. The first action counted here is the first different action, wherever it occurs. Later costs reflect each policy’s own states.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Interactions | 5.306 [4.833, 5.789] | 1.167 [0.733, 1.622] | -0.767 [-1.006, -0.522] | 0.422 [0.267, 0.572] |
| Harmful games, zero elsewhere | 5.306 [4.833, 5.789] | 1.783 [1.461, 2.133] | 0.300 [0.200, 0.411] | 0.583 [0.467, 0.706] |
| Beneficial games, zero elsewhere | 0.000 [0.000, 0.000] | -0.617 [-0.800, -0.444] | -1.067 [-1.244, -0.889] | -0.161 [-0.233, -0.100] |
| First different action | 0.917 [0.872, 0.956] | 0.261 [0.156, 0.367] | -0.289 [-0.400, -0.178] | 0.256 [0.150, 0.361] |
| Subsequent decisions | 4.389 [3.922, 4.872] | 0.906 [0.517, 1.311] | -0.478 [-0.667, -0.283] | 0.167 [0.056, 0.272] |
| Failures after fallback | 6.378 [5.922, 6.844] | 1.428 [0.994, 1.872] | -0.339 [-0.539, -0.133] | 0.000 [0.000, 0.000] |
| Failures after pass | -1.072 [-1.228, -0.922] | -0.261 [-0.378, -0.144] | -0.428 [-0.544, -0.311] | 0.422 [0.267, 0.572] |
| Highest-score gap | 0.617 [0.428, 0.800] | -0.400 [-0.628, -0.172] | -0.894 [-1.089, -0.694] | 0.000 [0.000, 0.000] |
| Highest-score gap minus first-passing gap | -4.689 [-5.161, -4.211] | -1.567 [-2.061, -1.083] | -0.128 [-0.378, 0.122] | -0.422 [-0.572, -0.267] |

The opening panel has one scored menu per game. Regret is measured in excess actions. Candidate effects are per proposal within the named feasibility group. A score comparison counts ties as half a win and averages over mixed menus.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Reference fallback | 0.111 [0.067, 0.156] | 0.039 [0.011, 0.067] | 0.483 [0.422, 0.544] | 0.000 [0.000, 0.000] |
| Target fallback | 0.644 [0.578, 0.711] | 0.350 [0.283, 0.422] | 0.467 [0.400, 0.533] | 0.000 [0.000, 0.000] |
| New rejection among feasible | 0.517 [0.469, 0.565] | 0.417 [0.374, 0.461] | 0.076 [0.056, 0.098] | 0.000 [0.000, 0.000] |
| New pass among infeasible | 0.040 [0.025, 0.056] | 0.010 [0.002, 0.021] | 0.008 [0.002, 0.017] | 0.042 [0.025, 0.058] |
| Reference ranking accuracy | 0.976 [0.963, 0.987] | 0.813 [0.784, 0.842] | 0.725 [0.690, 0.759] | 1.000 [1.000, 1.000] |
| Target ranking accuracy | 0.757 [0.733, 0.781] | 0.771 [0.741, 0.801] | 0.918 [0.901, 0.936] | 1.000 [1.000, 1.000] |
| Ranking difference | -0.219 [-0.243, -0.195] | -0.042 [-0.065, -0.019] | 0.194 [0.161, 0.226] | 0.000 [0.000, 0.000] |
| Total regret change | 0.617 [0.550, 0.683] | 0.117 [0.039, 0.194] | -0.200 [-0.289, -0.111] | 0.056 [0.000, 0.111] |
| Harm, zero elsewhere | 0.622 [0.556, 0.689] | 0.206 [0.150, 0.267] | 0.122 [0.078, 0.172] | 0.111 [0.067, 0.156] |
| Benefit, zero elsewhere | -0.006 [-0.017, 0.000] | -0.089 [-0.133, -0.050] | -0.322 [-0.389, -0.256] | -0.056 [-0.089, -0.028] |
| Both pass | 0.089 [0.050, 0.133] | -0.083 [-0.128, -0.044] | -0.150 [-0.206, -0.100] | 0.056 [0.000, 0.111] |
| Enter fallback | 0.533 [0.461, 0.606] | 0.206 [0.150, 0.267] | 0.111 [0.067, 0.156] | 0.000 [0.000, 0.000] |
| Leave fallback | -0.006 [-0.017, 0.000] | -0.006 [-0.017, 0.000] | -0.161 [-0.217, -0.111] | 0.000 [0.000, 0.000] |
| Both default | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

Opening interventions subtract the target decision’s regret. The matched controls use the exact number and direction of edits. The uniform fallback control operates only when all proposals are rejected.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Restore feasible | -0.556 [-0.622, -0.483] | -0.311 [-0.378, -0.244] | -0.128 [-0.178, -0.083] | 0.000 [0.000, 0.000] |
| Remove infeasible | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.022 [-0.044, -0.006] | -0.111 [-0.156, -0.067] |
| Both repairs | -0.644 [-0.706, -0.578] | -0.311 [-0.378, -0.244] | -0.150 [-0.200, -0.100] | -0.111 [-0.156, -0.067] |
| Restore minus random | -0.491 [-0.544, -0.438] | -0.392 [-0.445, -0.339] | -0.107 [-0.137, -0.078] | 0.000 [0.000, 0.000] |
| Remove minus random | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.012 [-0.024, -0.003] | -0.080 [-0.113, -0.049] |
| Both minus random | -0.545 [-0.593, -0.497] | -0.392 [-0.445, -0.339] | -0.119 [-0.151, -0.088] | -0.080 [-0.113, -0.049] |
| Both minus random crossings | -0.014 [-0.029, -0.003] | -0.099 [-0.132, -0.067] | -0.028 [-0.044, -0.014] | 0.000 [0.000, 0.000] |
| Highest on fallback | -0.306 [-0.372, -0.239] | -0.244 [-0.306, -0.183] | -0.433 [-0.506, -0.367] | 0.000 [0.000, 0.000] |
| Uniform on fallback | -0.334 [-0.370, -0.298] | -0.182 [-0.219, -0.146] | -0.249 [-0.285, -0.212] | 0.000 [0.000, 0.000] |
| Highest minus uniform on fallback | 0.028 [-0.026, 0.084] | -0.062 [-0.101, -0.022] | -0.185 [-0.223, -0.147] | 0.000 [0.000, 0.000] |
| Unconditional highest | -0.306 [-0.372, -0.239] | -0.300 [-0.367, -0.233] | -0.467 [-0.539, -0.394] | -0.361 [-0.428, -0.294] |

## Other task minus omitted

Episode quantities are per game. A net decline in failures can include both gains and losses. The first action counted here is the first different action, wherever it occurs. Later costs reflect each policy’s own states.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Interactions | 5.111 [4.678, 5.550] | -1.861 [-2.317, -1.417] | -0.839 [-1.072, -0.600] | 0.417 [0.272, 0.567] |
| Harmful games, zero elsewhere | 5.128 [4.700, 5.567] | 0.333 [0.211, 0.478] | 0.283 [0.178, 0.394] | 0.594 [0.478, 0.717] |
| Beneficial games, zero elsewhere | -0.017 [-0.044, 0.000] | -2.194 [-2.606, -1.811] | -1.122 [-1.294, -0.956] | -0.178 [-0.244, -0.117] |
| First different action | 0.939 [0.900, 0.972] | -0.317 [-0.422, -0.211] | -0.367 [-0.472, -0.261] | 0.283 [0.178, 0.383] |
| Subsequent decisions | 4.172 [3.739, 4.611] | -1.544 [-1.972, -1.139] | -0.472 [-0.661, -0.278] | 0.133 [0.022, 0.244] |
| Failures after fallback | 6.250 [5.822, 6.689] | -1.689 [-2.128, -1.256] | -0.100 [-0.294, 0.106] | 0.000 [0.000, 0.000] |
| Failures after pass | -1.139 [-1.294, -0.989] | -0.172 [-0.300, -0.044] | -0.739 [-0.878, -0.606] | 0.417 [0.272, 0.567] |
| Highest-score gap | 0.628 [0.456, 0.800] | -0.994 [-1.228, -0.772] | -0.994 [-1.217, -0.772] | 0.000 [0.000, 0.000] |
| Highest-score gap minus first-passing gap | -4.483 [-4.933, -4.039] | 0.867 [0.400, 1.344] | -0.156 [-0.444, 0.139] | -0.417 [-0.567, -0.272] |

The opening panel has one scored menu per game. Regret is measured in excess actions. Candidate effects are per proposal within the named feasibility group. A score comparison counts ties as half a win and averages over mixed menus.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Reference fallback | 0.050 [0.022, 0.083] | 0.133 [0.089, 0.183] | 0.544 [0.478, 0.606] | 0.000 [0.000, 0.000] |
| Target fallback | 0.644 [0.578, 0.711] | 0.350 [0.283, 0.422] | 0.467 [0.400, 0.533] | 0.000 [0.000, 0.000] |
| New rejection among feasible | 0.604 [0.561, 0.644] | 0.094 [0.070, 0.119] | 0.046 [0.031, 0.063] | 0.000 [0.000, 0.000] |
| New pass among infeasible | 0.044 [0.027, 0.061] | 0.013 [0.004, 0.023] | 0.008 [0.002, 0.017] | 0.046 [0.029, 0.064] |
| Reference ranking accuracy | 0.984 [0.975, 0.992] | 0.711 [0.681, 0.740] | 0.624 [0.587, 0.661] | 1.000 [1.000, 1.000] |
| Target ranking accuracy | 0.757 [0.733, 0.781] | 0.771 [0.741, 0.801] | 0.918 [0.901, 0.936] | 1.000 [1.000, 1.000] |
| Ranking difference | -0.227 [-0.250, -0.204] | 0.060 [0.037, 0.084] | 0.295 [0.259, 0.330] | 0.000 [0.000, 0.000] |
| Total regret change | 0.700 [0.639, 0.761] | -0.028 [-0.100, 0.044] | -0.261 [-0.350, -0.172] | 0.089 [0.039, 0.144] |
| Harm, zero elsewhere | 0.706 [0.644, 0.767] | 0.106 [0.061, 0.150] | 0.094 [0.056, 0.139] | 0.122 [0.078, 0.172] |
| Benefit, zero elsewhere | -0.006 [-0.017, 0.000] | -0.133 [-0.183, -0.089] | -0.356 [-0.422, -0.289] | -0.033 [-0.061, -0.011] |
| Both pass | 0.100 [0.061, 0.144] | -0.106 [-0.150, -0.061] | -0.156 [-0.206, -0.106] | 0.089 [0.039, 0.144] |
| Enter fallback | 0.606 [0.539, 0.678] | 0.106 [0.061, 0.150] | 0.083 [0.044, 0.122] | 0.000 [0.000, 0.000] |
| Leave fallback | -0.006 [-0.017, 0.000] | -0.028 [-0.050, -0.006] | -0.189 [-0.244, -0.133] | 0.000 [0.000, 0.000] |
| Both default | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

Opening interventions subtract the target decision’s regret. The matched controls use the exact number and direction of edits. The uniform fallback control operates only when all proposals are rejected.

| Quantity | Qwen3.5-9B | Qwen3-8B | Mistral-7B | Gemma-4-31B |
|---|---:|---:|---:|---:|
| Restore feasible | -0.617 [-0.683, -0.544] | -0.150 [-0.206, -0.100] | -0.089 [-0.133, -0.050] | 0.000 [0.000, 0.000] |
| Remove infeasible | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.022 [-0.044, -0.006] | -0.122 [-0.172, -0.078] |
| Both repairs | -0.717 [-0.778, -0.656] | -0.150 [-0.206, -0.100] | -0.111 [-0.156, -0.067] | -0.122 [-0.172, -0.078] |
| Restore minus random | -0.580 [-0.629, -0.531] | -0.098 [-0.130, -0.068] | -0.067 [-0.092, -0.044] | 0.000 [0.000, 0.000] |
| Remove minus random | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | -0.012 [-0.024, -0.003] | -0.088 [-0.124, -0.056] |
| Both minus random | -0.644 [-0.683, -0.604] | -0.098 [-0.130, -0.068] | -0.079 [-0.106, -0.054] | -0.088 [-0.124, -0.056] |
| Both minus random crossings | -0.006 [-0.017, 0.000] | -0.036 [-0.057, -0.018] | -0.019 [-0.033, -0.006] | 0.000 [0.000, 0.000] |
| Highest on fallback | -0.306 [-0.372, -0.239] | -0.244 [-0.306, -0.183] | -0.433 [-0.506, -0.367] | 0.000 [0.000, 0.000] |
| Uniform on fallback | -0.334 [-0.370, -0.298] | -0.182 [-0.219, -0.146] | -0.249 [-0.285, -0.212] | 0.000 [0.000, 0.000] |
| Highest minus uniform on fallback | 0.028 [-0.026, 0.084] | -0.062 [-0.101, -0.022] | -0.185 [-0.223, -0.147] | 0.000 [0.000, 0.000] |
| Unconditional highest | -0.306 [-0.372, -0.239] | -0.300 [-0.367, -0.233] | -0.467 [-0.539, -0.394] | -0.361 [-0.428, -0.294] |
