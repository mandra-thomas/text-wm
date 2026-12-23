# X2 | Task-line changes in two archived environments

This exploratory follow-up was selected after the X1 analysis. Each matched pair contains a mention-matched failure and its successful counterpart. Histories can differ in position, recency and preconditions. These comparisons cannot isolate outcome polarity.

The yes/no score is the log probability of Yes minus that of No, in nats. Each row compares a task naming the target object (aligned) or another object (swapped) with the neutral exploration instruction. Neutral also differs in specificity. Scores lack probability calibration. Raw units need not mean the same thing across environments or models.

TextWorld asks the agent to explore the house and ALFWorld asks it to explore the room. Examples and question wording also differ. The runs record a TextWorld few-shot digest for both environments while ALFWorld uses its family prompt. The generators share an engine family and policy class. Only agreement informs generality, and differences cannot be attributed to environment alone.

Only Qwen and OLMo passed the frozen shared yes/no gate. No full-response model qualified. All intervals below are pointwise 95% percentile intervals from 2,000 whole-world or whole-game draws shared across lines and models within an environment. The source verdicts stand.

## Population and original gate

TextWorld retained 331 of 331 triples across 163 worlds. The 223 unpaired completing failures were excluded.  
In 331 pairs the recorded failure action prefix appends one move to its twin’s prefix. Goal mention counts differ in 0 pairs.  
ALFWorld retained 143 of 327 triples across 51 games. The one-object put-form filter excluded 184 triples.  
In 143 pairs the recorded failure action prefix appends one move to its twin’s prefix. Goal mention counts differ in 8 pairs.  

| Model | TextWorld neutral AUC | Local gate | ALFWorld neutral AUC | Local gate | Shared status |
| --- | --- | --- | --- | --- | --- |
| qwen3-8b | 0.873 | pass | 0.793 | pass | qualified |
| llama3.1-8b | 0.724 | fail | 0.546 | fail | not assessable (shared competence gate failed, diagnostic only) |
| mistral-7b-v0.3 | 0.867 | fail | 0.615 | fail | not assessable (shared competence gate failed, diagnostic only) |
| olmo2-7b-instruct | 0.759 | pass | 0.784 | pass | qualified |

Signed movement averages the score changes. Absolute movement ignores their signs. Cancellation is the absolute movement left after subtracting the magnitude of signed movement. Separation change subtracts the failure shift from the success shift. AUC compares all successes with all failures. Matched concordance uses only each success and its paired failure. Both give half credit for ties. The archived standardized D reverses the sign of the new separation change and uses a different scale.

At zero, a positive score predicts success and an exact tie predicts failure. Corruptions turn correct decisions into errors and corrections do the reverse. Counts use all retained items. Net error is the change in the fraction wrong. Decision changes describe predictions and do not establish downstream harm.

## Qualified models


| Environment | Model | Line | Signed movement | Absolute movement | Cancellation | Failure shift | Success shift | Separation change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TextWorld | qwen3-8b | aligned | 6.738 [5.874, 7.573] | 7.166 [6.436, 7.931] | 0.428 [0.214, 0.721] | 8.162 | 5.314 | -2.847 |
| TextWorld | qwen3-8b | swapped | -3.539 [-4.134, -2.943] | 4.347 [3.854, 4.866] | 0.807 [0.599, 1.059] | -5.330 | -1.748 | 3.582 |
| TextWorld | olmo2-7b-instruct | aligned | 0.051 [0.021, 0.082] | 0.191 [0.175, 0.208] | 0.140 [0.113, 0.168] | 0.120 | -0.018 | -0.138 |
| TextWorld | olmo2-7b-instruct | swapped | -0.196 [-0.222, -0.170] | 0.218 [0.198, 0.240] | 0.022 [0.013, 0.034] | -0.177 | -0.215 | -0.038 |
| ALFWorld | qwen3-8b | aligned | 1.127 [-0.172, 2.426] | 5.580 [4.893, 6.412] | 4.453 [3.158, 5.754] | 3.131 | -0.878 | -4.009 |
| ALFWorld | qwen3-8b | swapped | -8.419 [-10.416, -6.497] | 9.433 [7.756, 11.274] | 1.014 [0.483, 1.679] | -8.245 | -8.593 | -0.348 |
| ALFWorld | olmo2-7b-instruct | aligned | -0.056 [-0.208, 0.099] | 0.566 [0.491, 0.647] | 0.510 [0.346, 0.607] | -0.083 | -0.028 | 0.055 |
| ALFWorld | olmo2-7b-instruct | swapped | -1.236 [-1.377, -1.106] | 1.238 [1.108, 1.379] | 0.002 [0.000, 0.004] | -1.059 | -1.412 | -0.353 |

| Environment | Model | Line | Neutral AUC | AUC change | Matched change | Items | Corrupted | Corrected | Net error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TextWorld | qwen3-8b | aligned | 0.873 | -0.028 [-0.057, -0.000] | -0.036 [-0.071, -0.005] | 662 | 65 | 17 | 0.073 [0.038, 0.107] |
| TextWorld | qwen3-8b | swapped | 0.873 | 0.022 [0.008, 0.036] | -0.003 [-0.011, 0.003] | 662 | 14 | 47 | -0.050 [-0.079, -0.022] |
| TextWorld | olmo2-7b-instruct | aligned | 0.759 | -0.076 [-0.099, -0.051] | -0.092 [-0.145, -0.039] | 662 | 43 | 19 | 0.036 [0.013, 0.062] |
| TextWorld | olmo2-7b-instruct | swapped | 0.759 | -0.048 [-0.068, -0.027] | -0.030 [-0.061, -0.001] | 662 | 44 | 8 | 0.054 [0.033, 0.080] |
| ALFWorld | qwen3-8b | aligned | 0.793 | -0.125 [-0.186, -0.067] | -0.175 [-0.257, -0.098] | 286 | 21 | 9 | 0.042 [0.010, 0.074] |
| ALFWorld | qwen3-8b | swapped | 0.793 | -0.102 [-0.159, -0.048] | -0.164 [-0.259, -0.079] | 286 | 29 | 36 | -0.024 [-0.070, 0.024] |
| ALFWorld | olmo2-7b-instruct | aligned | 0.784 | -0.062 [-0.102, -0.019] | -0.003 [-0.068, 0.060] | 286 | 54 | 38 | 0.056 [0.003, 0.108] |
| ALFWorld | olmo2-7b-instruct | swapped | 0.784 | -0.197 [-0.235, -0.160] | -0.206 [-0.281, -0.136] | 286 | 97 | 35 | 0.217 [0.171, 0.266] |

## Diagnostics only | not assessable (shared competence gate failed, diagnostic only)


| Environment | Model | Line | Signed movement | Absolute movement | Cancellation | Failure shift | Success shift | Separation change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TextWorld | llama3.1-8b | aligned | 0.158 [0.050, 0.261] | 0.628 [0.572, 0.689] | 0.470 [0.381, 0.571] | 0.109 | 0.207 | 0.098 |
| TextWorld | llama3.1-8b | swapped | -0.165 [-0.228, -0.107] | 0.429 [0.395, 0.468] | 0.264 [0.218, 0.315] | -0.160 | -0.170 | -0.009 |
| TextWorld | mistral-7b-v0.3 | aligned | 0.396 [0.291, 0.514] | 0.705 [0.638, 0.776] | 0.309 [0.231, 0.386] | 0.577 | 0.215 | -0.362 |
| TextWorld | mistral-7b-v0.3 | swapped | -0.591 [-0.662, -0.520] | 0.711 [0.660, 0.766] | 0.120 [0.084, 0.164] | -0.384 | -0.798 | -0.414 |
| ALFWorld | llama3.1-8b | aligned | 2.280 [1.853, 2.681] | 2.507 [2.130, 2.878] | 0.226 [0.126, 0.337] | 2.437 | 2.123 | -0.314 |
| ALFWorld | llama3.1-8b | swapped | -1.566 [-1.918, -1.216] | 1.987 [1.726, 2.250] | 0.420 [0.277, 0.571] | -0.634 | -2.499 | -1.865 |
| ALFWorld | mistral-7b-v0.3 | aligned | 0.509 [0.240, 0.765] | 1.122 [0.980, 1.266] | 0.612 [0.374, 0.902] | 0.504 | 0.515 | 0.011 |
| ALFWorld | mistral-7b-v0.3 | swapped | -3.109 [-3.456, -2.787] | 3.139 [2.828, 3.479] | 0.030 [0.008, 0.060] | -2.425 | -3.793 | -1.368 |

| Environment | Model | Line | Neutral AUC | AUC change | Matched change | Items | Corrupted | Corrected | Net error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TextWorld | llama3.1-8b | aligned | 0.724 | 0.056 [0.022, 0.092] | 0.079 [0.025, 0.136] | 662 | 1 | 0 | 0.002 [0.000, 0.005] |
| TextWorld | llama3.1-8b | swapped | 0.724 | -0.015 [-0.038, 0.008] | -0.018 [-0.068, 0.028] | 662 | 1 | 0 | 0.002 [0.000, 0.005] |
| TextWorld | mistral-7b-v0.3 | aligned | 0.867 | -0.049 [-0.077, -0.019] | -0.039 [-0.076, -0.006] | 662 | 0 | 0 | 0.000 [0.000, 0.000] |
| TextWorld | mistral-7b-v0.3 | swapped | 0.867 | -0.054 [-0.073, -0.035] | -0.024 [-0.050, 0.000] | 662 | 0 | 0 | 0.000 [0.000, 0.000] |
| ALFWorld | llama3.1-8b | aligned | 0.546 | -0.052 [-0.104, -0.001] | -0.122 [-0.254, 0.000] | 286 | 26 | 12 | 0.049 [0.010, 0.093] |
| ALFWorld | llama3.1-8b | swapped | 0.546 | -0.261 [-0.320, -0.211] | -0.451 [-0.542, -0.362] | 286 | 90 | 35 | 0.192 [0.132, 0.254] |
| ALFWorld | mistral-7b-v0.3 | aligned | 0.615 | -0.013 [-0.054, 0.030] | 0.063 [-0.022, 0.152] | 286 | 0 | 0 | 0.000 [0.000, 0.000] |
| ALFWorld | mistral-7b-v0.3 | swapped | 0.615 | -0.259 [-0.313, -0.207] | -0.364 [-0.441, -0.283] | 286 | 2 | 0 | 0.007 [0.000, 0.018] |

## Repeat and source checks

Only retained yes/no scores enter the smoke-to-full comparison. Each shift uses the same items in both runs. Provenance checks cover item hashes, revision, software, GPU class and unchanged scoring code. Prompt equivalence is inferred from code and metadata. No rendered prompt hash was stored. This small overlap gives no precision bound elsewhere. The historical residual is the largest absolute discrepancy across the nine checks against the archived aligned versus swapped analysis.

| Environment | Model | Pairs | Clusters | Scores | Largest score discrepancy | Shifts per contrast | Largest shift discrepancy | Disagreements at zero | Historical residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TextWorld | qwen3-8b | 10 | 6 | 60 | 0 | 20 | 0 | 0 | 3.553e-15 |
| TextWorld | llama3.1-8b | 10 | 6 | 60 | 0 | 20 | 0 | 0 | 1.388e-17 |
| TextWorld | mistral-7b-v0.3 | 10 | 6 | 60 | 0 | 20 | 0 | 0 | 2.082e-17 |
| TextWorld | olmo2-7b-instruct | 10 | 6 | 60 | 0 | 20 | 0 | 0 | 2.776e-17 |
| ALFWorld | qwen3-8b | 3 | 3 | 18 | 0 | 6 | 0 | 0 | 1.776e-15 |
| ALFWorld | llama3.1-8b | 3 | 3 | 18 | 0 | 6 | 0 | 0 | 2.22e-16 |
| ALFWorld | mistral-7b-v0.3 | 3 | 3 | 18 | 0 | 6 | 0 | 0 | 4.441e-16 |
| ALFWorld | olmo2-7b-instruct | 3 | 3 | 18 | 0 | 6 | 0 | 0 | 1.11e-16 |

See `x2_metrics.json` for class-level movement, fixed neutral scales, quantiles, exceedances, assumed deadbands, decision rates at seven thresholds, exact ties, strict crossings, endpoint sensitivity, repeat distributions and the original gate records. The source hashes are in `x2_sources.sha256`.

Display precision note: the Qwen TextWorld aligned-minus-neutral global AUC interval is [-0.0567489, -0.0004024]. The table rounds its upper endpoint to negative zero. This is a pointwise exploratory interval, not a multiplicity-adjusted verdict.
