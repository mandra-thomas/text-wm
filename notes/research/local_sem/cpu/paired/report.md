# Paired closed-loop diagnostic intervals

Retrospective. Oracle corrections are not a deployable mitigation.

## gemma4-31b-it

| Contrast | Steps | Fails | Fallback events |
|---|---|---|---|
| corr_suppression minus aware | 0.000 [0.000, 0.000] (n=180) | 0.000 [0.000, 0.000] (n=180) | 0.000 [0.000, 0.000] (n=180) |
| corr_inflation minus aware | -0.522 [-0.639, -0.417] (n=180) | -0.522 [-0.639, -0.417] (n=180) | 0.000 [0.000, 0.000] (n=180) |
| corr_both minus aware | -0.522 [-0.639, -0.417] (n=180) | -0.522 [-0.639, -0.417] (n=180) | 0.000 [0.000, 0.000] (n=180) |
| corr_suppression minus blind | 0.089 [-0.050, 0.228] (n=180) | 0.089 [-0.050, 0.228] (n=180) | 0.000 [0.000, 0.000] (n=180) |
| corr_suppression minus corr_sham_rand | NA | NA | NA |
| corr_suppression minus corr_sham_signflip | NA | NA | NA |
| corr_suppression minus corr_sham_anti | NA | NA | NA |
| aware minus blind | 0.089 [-0.050, 0.228] (n=180) | 0.089 [-0.050, 0.228] (n=180) | 0.000 [0.000, 0.000] (n=180) |

## mistral-7b-v0.3

| Contrast | Steps | Fails | Fallback events |
|---|---|---|---|
| corr_suppression minus aware | -0.489 [-0.667, -0.333] (n=180) | -0.489 [-0.667, -0.333] (n=180) | -0.500 [-0.678, -0.344] (n=180) |
| corr_inflation minus aware | -0.911 [-1.161, -0.678] (n=180) | -0.911 [-1.161, -0.678] (n=180) | 0.256 [0.100, 0.417] (n=180) |
| corr_both minus aware | -1.606 [-1.906, -1.328] (n=180) | -1.606 [-1.906, -1.328] (n=180) | -0.450 [-0.678, -0.239] (n=180) |
| corr_suppression minus blind | -0.711 [-0.967, -0.461] (n=180) | -0.711 [-0.967, -0.461] (n=180) | -1.367 [-1.594, -1.161] (n=180) |
| corr_suppression minus corr_sham_rand | -0.528 [-0.733, -0.339] (n=180) | -0.528 [-0.733, -0.339] (n=180) | -0.556 [-0.744, -0.372] (n=180) |
| corr_suppression minus corr_sham_signflip | -0.533 [-0.722, -0.367] (n=180) | -0.533 [-0.722, -0.367] (n=180) | -0.428 [-0.594, -0.278] (n=180) |
| corr_suppression minus corr_sham_anti | -1.739 [-2.033, -1.472] (n=180) | -1.739 [-2.033, -1.472] (n=180) | -1.367 [-1.606, -1.150] (n=180) |
| aware minus blind | -0.222 [-0.483, 0.044] (n=180) | -0.222 [-0.483, 0.044] (n=180) | -0.867 [-1.117, -0.617] (n=180) |

## qwen3-8b

| Contrast | Steps | Fails | Fallback events |
|---|---|---|---|
| corr_suppression minus aware | -0.706 [-0.944, -0.478] (n=180) | -0.706 [-0.944, -0.478] (n=180) | -0.778 [-1.044, -0.522] (n=180) |
| corr_inflation minus aware | -0.500 [-0.717, -0.289] (n=180) | -0.500 [-0.717, -0.289] (n=180) | 0.028 [-0.200, 0.272] (n=180) |
| corr_both minus aware | -1.383 [-1.694, -1.083] (n=180) | -1.383 [-1.694, -1.083] (n=180) | -0.944 [-1.267, -0.628] (n=180) |
| corr_suppression minus blind | -2.722 [-3.178, -2.294] (n=180) | -2.722 [-3.178, -2.294] (n=180) | -4.011 [-4.550, -3.478] (n=180) |
| corr_suppression minus corr_sham_rand | -0.772 [-1.033, -0.533] (n=180) | -0.772 [-1.033, -0.533] (n=180) | -0.828 [-1.106, -0.556] (n=180) |
| corr_suppression minus corr_sham_signflip | -0.683 [-0.972, -0.406] (n=180) | -0.683 [-0.972, -0.406] (n=180) | -0.683 [-0.994, -0.378] (n=180) |
| corr_suppression minus corr_sham_anti | -3.628 [-4.089, -3.178] (n=180) | -3.628 [-4.089, -3.178] (n=180) | -4.433 [-4.967, -3.928] (n=180) |
| aware minus blind | -2.017 [-2.422, -1.622] (n=180) | -2.017 [-2.422, -1.622] (n=180) | -3.233 [-3.767, -2.722] (n=180) |

## qwen3.5-9b

| Contrast | Steps | Fails | Fallback events |
|---|---|---|---|
| corr_suppression minus aware | -3.617 [-3.994, -3.267] (n=180) | -3.617 [-3.994, -3.267] (n=180) | -4.878 [-5.306, -4.478] (n=180) |
| corr_inflation minus aware | 0.011 [-0.111, 0.139] (n=180) | 0.011 [-0.111, 0.139] (n=180) | 0.333 [0.194, 0.478] (n=180) |
| corr_both minus aware | -3.961 [-4.317, -3.628] (n=180) | -3.961 [-4.317, -3.628] (n=180) | -4.867 [-5.272, -4.478] (n=180) |
| corr_suppression minus blind | -0.939 [-1.211, -0.661] (n=180) | -0.939 [-1.211, -0.661] (n=180) | -0.422 [-0.639, -0.200] (n=180) |
| corr_suppression minus corr_sham_rand | -2.100 [-2.428, -1.789] (n=180) | -2.100 [-2.428, -1.789] (n=180) | -2.356 [-2.711, -2.022] (n=180) |
| corr_suppression minus corr_sham_signflip | -2.750 [-3.072, -2.439] (n=180) | -2.750 [-3.072, -2.439] (n=180) | -3.261 [-3.639, -2.911] (n=180) |
| corr_suppression minus corr_sham_anti | -4.011 [-4.400, -3.622] (n=180) | -4.011 [-4.400, -3.622] (n=180) | -4.667 [-5.100, -4.244] (n=180) |
| aware minus blind | 2.678 [2.367, 3.022] (n=180) | 2.678 [2.367, 3.022] (n=180) | 4.456 [4.111, 4.822] (n=180) |
