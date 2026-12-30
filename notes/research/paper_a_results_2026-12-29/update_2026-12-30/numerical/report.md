# Numerical checks and unsuccessful behavioral controls

These two development studies tested different parts of the measurement procedure. The first repeated the model computation. The second changed how the same output logits were normalized. Neither study opened a confirmation sample or changed an earlier decision.

## Can the models use the sensor evidence under a neutral task?

Qwen3 8B, Qwen3.5 9B and OLMo 2 7B Instruct each received two technical test families and 48 independent development families with an even prior. Each family contained 184 prompts. The development analysis pairs five mappings, three task lines, and complementary success and failure questions. It orients both scores toward success and subtracts the score following a neutral scan from that following an informative scan. A positive scan favors success. A negative scan favors failure.

All three checkpoints passed the registered repeat and higher-precision forward checks on the tested samples. Each failed the neutral behavioral requirement. A family counted toward the joint control only when both question forms moved in the expected direction after averaging mappings. The minimum was 36 of 48 families. Each individual form also had a minimum directional count and a lower confidence bound requirement.

| Model | Negative scan, both forms | Positive scan, both forms | Positive scan, success form | Positive scan, failure form |
|---|---:|---:|---:|---:|
| Qwen3 8B | 36/48 | 0/48 | 10/48 | 0/48 |
| Qwen3.5 9B | 48/48 | 0/48 | 0/48 | 0/48 |
| OLMo 2 7B Instruct | 18/48 | 0/48 | 9/48 | 0/48 |

OLMo also answered only 10 of 48 success questions correctly when success was already settled in the positive control. The primary task-dependent evidence interpretation is **not assessable** for each checkpoint. The following means describe the strongest positive scan in natural log units. Each task comparison uses neutral exploration as its reference. The observations cannot establish that either task selectively disrupts otherwise competent inference.

| Model | Neutral response | Matching task minus neutral | Other-object task minus neutral |
|---|---:|---:|---:|
| Qwen3 8B | −0.168 | −0.005 | 0.021 |
| Qwen3.5 9B | −0.145 | 0.022 | −0.004 |
| OLMo 2 7B Instruct | −0.238 | −0.073 | 0.005 |

The primary and repeat passes used float32. The separate higher-precision reference widened the stored parameters to float64 on the same H200. Precision agreement applies to the measured contrasts. The sample checks give no guarantee for other inputs.

## Are Gemma's code probabilities numerically valid?

Gemma 4 31B IT supplied one bfloat16 forward pass per row. Both normalizations used those same logits. Each development panel contains 32 families, 2,112 scored rows and 2,048 distinct prompts. Counts include repeated rows. A row fails if a code log probability is above the registered tolerance or if aggregate mass lies outside its permitted range. The tolerance was one billionth.

| Development panel | Float32 score violations | Float32 mass violations | Rows with either | Float64 rows with either |
|---|---:|---:|---:|---:|
| Replay | 5 | 5 | 5 | 0 |
| Fresh prompts | 6 | 7 | 7 | 0 |

The largest absolute score changes were 0.00000125 and 0.00000127 natural log units, respectively. The float64 calculation removed the invalid values in both panels. The fresh panel reuses the development target pool. This check does not reopen a historical claim or establish a change in behavior.

## Reproduction

Run `python3 -B replay.py` here with NumPy and SciPy. [The summary](summary.json) contains all measured control checks, mean diagnostic contrasts and numerical bounds. The model-specific family files contain the scores and probability masses. Their associated metrics retain the original decisions, paired estimates and uncertainty. The technical test files use the suffix smoke. The development files use dev. The Gemma rows give the family and within-family indices followed by the float32 and float64 candidate calculations.

The script verifies the 42 development vectors per model, the controls, the paired Gemma maxima and the violation counts. The recorded independent forward checks and full-vocabulary reference calculations were verified before export. Repeating those computations requires the original model environment and full logits, which are outside this score release.
