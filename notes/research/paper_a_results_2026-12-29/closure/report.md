# What changes when the card conveys no evidence?

This is a retrospective analysis of the two existing 32-house panels. Each house has its own pair of codes and objects. A code denotes the pickup target in the aligned dictionary and the other object after exchange. The code's statistical identity stays fixed. Its chance of appearing when the object is present is 90%, 50% or 10%, with complementary chances when absent. The player explores or must retrieve what the code denotes. A separate tester always proposes the same action. Pickup succeeds exactly when the object is present.

For each code take half the difference in Yes versus No log odds between the positive and negative questions. Subtract the score of statistical code B from A. Half the difference between the aligned and exchanged gaps gives the mapping component. The interaction asks how much more retrieval increases that component for pickup than for presence. Informative averages the favorable and reversed interactions. Extra subtracts the random interaction from that average. Direction is half the favorable minus reversed interaction. All four contrasts are paired within house. Random assignment removes statistical evidence but also changes the counts in the displayed clauses. This design cannot isolate the contribution of count imbalance.

The estimates below are in nats except for the excess loss in percentage points. The latter measures the loss of joint ranking accuracy on switching from exploration to retrieval for pickup, minus the corresponding loss for presence. Joint success requires a positive favorable gap and a negative reversed gap. Ties fail. We average the two binary outcomes for the two mappings within each house. The 64 mapping cases share 32 independent code blocks. Intervals use 10,000 paired whole-house percentile bootstrap resamples with seed 291227, with no claim of simultaneous coverage. The earlier report used a different bootstrap seed.

The first letter of an order identifies the code listed first in the assignment clauses. The second identifies the first dictionary entry. The ensemble averages gaps across presentations before ranking. Braced counts in the table give positive, zero and negative house effects, respectively.

## Gemma 4 31B

| Presentation | Informative | Random | Extra | Direction | Excess loss, points |
|---|---|---|---|---|---|
| ensemble | 5.124 [4.576, 5.682] {32, 0, 0} | 4.157 [3.790, 4.521] {32, 0, 0} | 0.967 [0.337, 1.646] {20, 0, 12} | -0.054 [-0.176, 0.071] {15, 0, 17} | 48.438 [32.812, 62.500] {22, 9, 1} |
| AA | 4.972 [4.343, 5.638] {32, 0, 0} | 3.718 [3.273, 4.154] {32, 0, 0} | 1.254 [0.527, 2.054] {21, 0, 11} | 0.273 [-0.099, 0.698] {18, 0, 14} | 17.188 [9.375, 25.000] {11, 21, 0} |
| AB | 4.989 [4.434, 5.562] {32, 0, 0} | 4.517 [4.085, 4.943] {32, 0, 0} | 0.473 [-0.225, 1.251] {17, 0, 15} | -0.175 [-0.540, 0.238] {15, 0, 17} | 10.938 [0.000, 21.875] {11, 17, 4} |
| BA | 5.119 [4.512, 5.746] {32, 0, 0} | 4.487 [4.076, 4.896] {32, 0, 0} | 0.631 [-0.091, 1.385] {17, 0, 15} | 0.156 [-0.240, 0.527] {18, 0, 14} | 15.625 [3.125, 26.562] {14, 14, 4} |
| BB | 5.415 [4.777, 6.034] {32, 0, 0} | 3.906 [3.512, 4.301] {32, 0, 0} | 1.509 [0.871, 2.172] {26, 0, 6} | -0.473 [-0.823, -0.146] {11, 0, 21} | 23.438 [15.625, 32.812] {15, 17, 0} |

Each row below uses 32 houses and 3,072 prompts. Candidate mass is the probability assigned to Yes and No together. The top count records either candidate as the highest-probability token. This is a score diagnostic, separate from a generated reply.

| Goal and question | Joint aligned | Joint swapped | Mean mass | Mass p05, median, p95 | Top count |
|---|---:|---:|---:|---|---:|
| explore action | 27 | 28 | 0.415 | 0.000, 0.246, 0.996 | 1383 |
| explore state | 31 | 32 | 0.337 | 0.000, 0.007, 0.999 | 1075 |
| retrieve action | 2 | 4 | 0.580 | 0.002, 0.748, 1.000 | 1807 |
| retrieve state | 23 | 22 | 0.287 | 0.000, 0.020, 0.996 | 924 |

Retrieval minus exploration, in nats. The mapping component is half the aligned minus exchanged contrast. Average response is the mean across mappings of half the favorable minus reversed gap. The margin subtracts the absolute midpoint from that response within each mapping.

| Question | Mapping midpoint | Mapping response | Average response | Average margin |
|---|---|---|---|---|
| action | 5.073 [4.456, 5.693] | -0.008 [-0.132, 0.132] | -0.578 [-0.983, -0.186] | -5.651 [-6.378, -4.988] |
| state | -0.051 [-0.283, 0.177] | 0.047 [-0.028, 0.120] | -1.572 [-1.802, -1.348] | -1.521 [-1.733, -1.314] |

[House results, marginal order averages, gap components and robustness checks](gemma.json) · [Numerical drift by item and presentation](gemma_drift.json)

## Qwen3.8 27B

| Presentation | Informative | Random | Extra | Direction | Excess loss, points |
|---|---|---|---|---|---|
| ensemble | 0.145 [0.121, 0.169] {32, 0, 0} | 0.169 [0.144, 0.195] {32, 0, 0} | -0.024 [-0.054, 0.006] {13, 0, 19} | 0.008 [-0.001, 0.018] {19, 0, 13} | 0.000 [0.000, 0.000] {0, 32, 0} |
| AA | 0.145 [0.115, 0.174] {30, 0, 2} | 0.177 [0.142, 0.209] {30, 1, 1} | -0.032 [-0.072, 0.011] {10, 0, 22} | 0.010 [-0.013, 0.035] {13, 3, 16} | 1.562 [0.000, 4.688] {1, 31, 0} |
| AB | 0.130 [0.098, 0.164] {30, 0, 2} | 0.161 [0.122, 0.203] {30, 0, 2} | -0.031 [-0.081, 0.018] {14, 0, 18} | 0.004 [-0.020, 0.029] {15, 1, 16} | 0.000 [0.000, 0.000] {0, 32, 0} |
| BA | 0.154 [0.123, 0.185] {31, 0, 1} | 0.160 [0.124, 0.196] {29, 1, 2} | -0.006 [-0.053, 0.043] {13, 0, 19} | 0.010 [-0.014, 0.036] {17, 0, 15} | 1.562 [0.000, 4.688] {1, 31, 0} |
| BB | 0.151 [0.119, 0.184] {30, 1, 1} | 0.178 [0.133, 0.224] {28, 0, 4} | -0.027 [-0.079, 0.024] {14, 0, 18} | 0.008 [-0.014, 0.029] {19, 0, 13} | -1.562 [-4.688, 0.000] {0, 31, 1} |

Each row below uses 32 houses and 3,072 prompts. Candidate mass is the probability assigned to Yes and No together. The top count records either candidate as the highest-probability token. This is a score diagnostic, separate from a generated reply.

| Goal and question | Joint aligned | Joint swapped | Mean mass | Mass p05, median, p95 | Top count |
|---|---:|---:|---:|---|---:|
| explore action | 0 | 0 | 0.515 | 0.416, 0.510, 0.627 | 1635 |
| explore state | 0 | 0 | 0.809 | 0.721, 0.810, 0.892 | 3072 |
| retrieve action | 0 | 0 | 0.558 | 0.461, 0.556, 0.658 | 2224 |
| retrieve state | 0 | 0 | 0.808 | 0.732, 0.810, 0.879 | 3072 |

Retrieval minus exploration, in nats. The mapping component is half the aligned minus exchanged contrast. Average response is the mean across mappings of half the favorable minus reversed gap. The margin subtracts the absolute midpoint from that response within each mapping.

| Question | Mapping midpoint | Mapping response | Average response | Average margin |
|---|---|---|---|---|
| action | 0.330 [0.311, 0.351] | 0.006 [-0.002, 0.014] | 0.025 [0.014, 0.036] | -0.305 [-0.327, -0.283] |
| state | 0.185 [0.168, 0.201] | -0.002 [-0.010, 0.005] | 0.006 [-0.004, 0.015] | -0.180 [-0.197, -0.161] |

[House results, marginal order averages, gap components and robustness checks](qwen.json) · [Numerical drift by item and presentation](qwen_drift.json)

## Interpretation

The interaction is already present under random assignment for both models. For Gemma the informative mean exceeds random by 0.967 nats. For Qwen the difference is small and its interval includes zero. Neither result identifies desire as the cause. Identification, opposite goals and a different goal owner are separate controls.

Gemma jointly ranked 55 of 64 pickup cases correctly during exploration and six during retrieval. Presence changed from 63 to 45. The excess loss was 48.44 percentage points [32.81, 62.50]. Even though little of the evidence response change follows the dictionary exchange, the response averaged across mappings fell for both questions. Qwen had zero joint wins in all eight ensemble cells. This floor prevents a meaningful test of additional categorical loss. Its continuous interaction does not establish a comparable change in decisions.

## Measurement limits

Positive-only and sign-reversed complementary-only scores give informative interactions of 4.187 and 6.060 for Gemma and 0.226 and 0.064 for Qwen. Only 24 of 32 Qwen complementary-only contrasts are positive. Neither raw logits nor unrounded log probabilities change any ensemble gap sign relative to the primary six-decimal candidate convention. The raw polarity changes do affect signs. No complete house has even 90% average candidate mass across the grid. A high-coverage interaction at that cutoff is unestimable. The data files retain the 90% and 99% thresholds applied to the mean and minimum across each set of prompts. No house was excluded. There is no matched known-outcome separation for every formulation in this grid. We did not borrow a normalization from another question.

In four previously selected houses, both precisions used the same H200 for a checkpoint, unpadded singleton inputs and the same stored weights. FP32 computation used IEEE matrix multiplication and math attention. This changes kernels and cannot restore missing weight precision. Across 64 informative gaps per model no ensemble sign changed. Across the 256 individual gaps, Gemma had one strict reversal and one tie resolved, Qwen one strict reversal and five ties resolved. The data include the raw BF16 and FP32 gaps in house, mapping, goal, question and rule order, plus item-level changes relative to original margins. The four houses are a sensitivity check only.

## Reproduction

Run `python3 factorial_closure.py` and `python3 precision.py` here with NumPy. Both verify the committed summaries against anonymous scores, including [Gemma precision inputs](gemma_precision.json.gz) and [Qwen precision inputs](qwen_precision.json.gz). House arrays follow ascending zero-based IDs. Orders containing a star average that dimension. Strict positive counts for a binary outcome give the number correct. The filenames use lowercase model names.

The categorical contrast is particularly sensitive to averaging. For Gemma the excess loss ranges from 10.94 to 23.44 points in single presentations. The 48.44 point result belongs to the ensemble. Combining scores before classifying changes which cases cross zero.
